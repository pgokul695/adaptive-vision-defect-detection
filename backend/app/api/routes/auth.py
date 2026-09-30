"""Authentication API routes: signup, login, logout, me, and password reset."""

import uuid
from typing import Optional
from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from pydantic import BaseModel, ConfigDict, EmailStr, Field
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.core.config import settings
from backend.app.core.deps import get_current_session_context, get_current_user
from backend.app.core.security import hash_password
from backend.app.db.models import TokenPurpose, User, UserRole
from backend.app.db.session import get_db
from backend.app.services.auth import (
    authenticate_user,
    consume_verification_token,
    create_session,
    create_user,
    create_verification_token,
    email_resend_rate_limiter,
    get_user_by_email,
    get_user_by_id,
    invalidate_unused_verification_tokens,
    login_rate_limiter,
    revoke_all_user_sessions,
    revoke_session,
)
from backend.app.services.email import send_email
from backend.app.templates.email import render_password_reset_email, render_verification_email

router = APIRouter(prefix="/auth", tags=["auth"])


# Schemas
class SignupRequest(BaseModel):
    email: EmailStr
    password: str = Field(min_length=8, description="Password must be at least 8 characters")


class LoginRequest(BaseModel):
    email: EmailStr
    password: str


class PasswordResetRequest(BaseModel):
    email: EmailStr


class PasswordResetConfirm(BaseModel):
    token: str
    new_password: str = Field(min_length=8, description="New password must be at least 8 characters")


class ResendVerificationRequest(BaseModel):
    email: EmailStr


class VerifyEmailRequest(BaseModel):
    token: str


class UserResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    email: str
    role: str
    email_verified: bool
    created_at: str
    csrf_token: Optional[str] = None


class LoginResponse(BaseModel):
    message: str
    csrf_token: str
    user: dict


@router.post("/signup", status_code=status.HTTP_201_CREATED)
async def signup(
    data: SignupRequest,
    db: AsyncSession = Depends(get_db),
):
    """Register a new user account, creates verification token, and logs to console."""
    existing_user = await get_user_by_email(db, data.email)
    if existing_user:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="A user with this email already exists",
        )

    user = await create_user(
        db=db,
        email=data.email,
        password=data.password,
        role=UserRole.USER,
        email_verified=False,
    )

    # Generate verification token
    raw_token = await create_verification_token(
        db=db,
        user_id=user.id,
        purpose=TokenPurpose.EMAIL_VERIFY,
        expires_in_seconds=86400,  # 24 hours
    )

    # Build verification URL
    verification_link = f"{settings.FRONTEND_BASE_URL.rstrip('/')}/verify?token={raw_token}"
    subject, html_body, text_body = render_verification_email(user.email, verification_link)

    # Dispatch email via Resend (non-blocking for registration success)
    email_sent = send_email(
        to=user.email,
        subject=subject,
        html=html_body,
        text=text_body,
    )

    # Console logging for dev inspection
    print("\n" + "=" * 70)
    print(">>> [EMAIL DISPATCH - Resend] <<<")
    print(f"To: {user.email}")
    print(f"Status: {'SENT' if email_sent else 'FAILED'}")
    print(f"Verification link: {verification_link}")
    print(f"Token: {raw_token}")
    print("=" * 70 + "\n")

    return {
        "message": "User registered successfully. Please check your email to verify your account.",
        "user_id": str(user.id),
        "email": user.email,
        "email_sent": email_sent,
    }


@router.post("/login", response_model=LoginResponse)
async def login(
    request: Request,
    response: Response,
    data: LoginRequest,
    db: AsyncSession = Depends(get_db),
):
    """Authenticate user, set secure session cookie, and return CSRF token."""
    client_ip = request.client.host if request.client else "unknown"
    rate_limit_key = f"{client_ip}:{data.email.strip().lower()}"

    # Rate limit check
    is_limited, retry_after = login_rate_limiter.is_rate_limited(rate_limit_key)
    if is_limited:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"Too many failed login attempts. Please try again in {retry_after} seconds.",
        )

    user = await authenticate_user(db, data.email, data.password)
    if not user:
        login_rate_limiter.record_attempt(rate_limit_key)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password",
        )

    # Clear rate limit attempts on success
    login_rate_limiter.clear(rate_limit_key)

    # Create session
    raw_token, session = await create_session(db, user.id)

    # Set httpOnly, Secure, SameSite=Lax cookie for session token
    is_prod = settings.ENVIRONMENT.lower() == "production"
    response.set_cookie(
        key=settings.SESSION_COOKIE_NAME,
        value=raw_token,
        max_age=settings.SESSION_MAX_AGE_SECONDS,
        httponly=True,
        secure=is_prod,
        samesite="lax",
        path="/",
    )
    # Set readable non-httpOnly cookie for CSRF token
    response.set_cookie(
        key="csrf_token",
        value=session.csrf_token,
        max_age=settings.SESSION_MAX_AGE_SECONDS,
        httponly=False,
        secure=is_prod,
        samesite="lax",
        path="/",
    )

    return LoginResponse(
        message="Login successful",
        csrf_token=session.csrf_token,
        user={
            "id": str(user.id),
            "email": user.email,
            "role": user.role.value,
            "email_verified": user.email_verified,
        },
    )


@router.post("/logout")
async def logout(
    response: Response,
    session_ctx=Depends(get_current_session_context),
    db: AsyncSession = Depends(get_db),
):
    """Revoke active session row and clear session cookie."""
    _, _, raw_token = session_ctx
    await revoke_session(db, raw_token)

    is_prod = settings.ENVIRONMENT.lower() == "production"
    response.delete_cookie(
        key=settings.SESSION_COOKIE_NAME,
        path="/",
        httponly=True,
        secure=is_prod,
        samesite="lax",
    )
    response.delete_cookie(
        key="csrf_token",
        path="/",
        httponly=False,
        secure=is_prod,
        samesite="lax",
    )
    return {"message": "Logged out successfully"}


@router.get("/me", response_model=UserResponse)
async def get_me(
    response: Response,
    session_ctx=Depends(get_current_session_context),
):
    """Return currently authenticated user information and active CSRF token."""
    current_user, session, _ = session_ctx
    is_prod = settings.ENVIRONMENT.lower() == "production"
    response.set_cookie(
        key="csrf_token",
        value=session.csrf_token,
        max_age=settings.SESSION_MAX_AGE_SECONDS,
        httponly=False,
        secure=is_prod,
        samesite="lax",
        path="/",
    )
    return UserResponse(
        id=current_user.id,
        email=current_user.email,
        role=current_user.role.value,
        email_verified=current_user.email_verified,
        created_at=current_user.created_at.isoformat(),
        csrf_token=session.csrf_token,
    )


@router.post("/request-password-reset")
async def request_password_reset(
    data: PasswordResetRequest,
    db: AsyncSession = Depends(get_db),
):
    """Generate a password reset token, dispatch reset email via Resend, and log to console."""
    user = await get_user_by_email(db, data.email)
    email_sent = False
    if user:
        raw_token = await create_verification_token(
            db=db,
            user_id=user.id,
            purpose=TokenPurpose.PASSWORD_RESET,
            expires_in_seconds=3600,  # 1 hour
        )
        reset_link = f"{settings.FRONTEND_BASE_URL.rstrip('/')}/reset-password?token={raw_token}"
        subject, html_body, text_body = render_password_reset_email(user.email, reset_link)

        email_sent = send_email(
            to=user.email,
            subject=subject,
            html=html_body,
            text=text_body,
        )

        print("\n" + "=" * 70)
        print(">>> [PASSWORD RESET DISPATCH - Resend] <<<")
        print(f"To: {user.email}")
        print(f"Status: {'SENT' if email_sent else 'FAILED'}")
        print(f"Reset Link: {reset_link}")
        print(f"Token: {raw_token}")
        print("=" * 70 + "\n")

    # Consistent return message to prevent account enumeration
    return {
        "message": "If that email is registered, a password reset link has been sent to it.",
        "email_sent": email_sent,
    }


@router.post("/resend-verification")
async def resend_verification(
    data: ResendVerificationRequest,
    db: AsyncSession = Depends(get_db),
):
    """Resend an email verification link for an unverified account.

    Rate limited per email address to prevent inbox spam.
    """
    normalized_email = data.email.strip().lower()

    # Rate limit check (e.g. max 3 attempts per hour)
    is_limited, retry_after = email_resend_rate_limiter.is_rate_limited(normalized_email)
    if is_limited:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"Too many verification requests for this email address. Please try again in {retry_after} seconds.",
        )

    user = await get_user_by_email(db, normalized_email)
    if not user:
        return {
            "message": "If that email is registered and unverified, a verification email has been sent.",
            "email_sent": False,
        }

    if user.email_verified:
        return {
            "message": "This account is already verified. You may log in directly.",
            "email_sent": False,
        }

    # Invalidate any previously issued unused verification tokens
    await invalidate_unused_verification_tokens(
        db=db,
        user_id=user.id,
        purpose=TokenPurpose.EMAIL_VERIFY,
    )

    # Issue fresh verification token
    raw_token = await create_verification_token(
        db=db,
        user_id=user.id,
        purpose=TokenPurpose.EMAIL_VERIFY,
        expires_in_seconds=86400,  # 24 hours
    )

    verification_link = f"{settings.FRONTEND_BASE_URL.rstrip('/')}/verify?token={raw_token}"
    subject, html_body, text_body = render_verification_email(user.email, verification_link)

    email_sent = send_email(
        to=user.email,
        subject=subject,
        html=html_body,
        text=text_body,
    )

    # Record rate limit attempt
    email_resend_rate_limiter.record_attempt(normalized_email)

    print("\n" + "=" * 70)
    print(">>> [RESEND VERIFICATION DISPATCH - Resend] <<<")
    print(f"To: {user.email}")
    print(f"Status: {'SENT' if email_sent else 'FAILED'}")
    print(f"Verification link: {verification_link}")
    print(f"Token: {raw_token}")
    print("=" * 70 + "\n")

    return {
        "message": "A new verification email has been sent.",
        "email_sent": email_sent,
    }


@router.post("/verify-email")
async def verify_email(
    data: VerifyEmailRequest,
    db: AsyncSession = Depends(get_db),
):
    """Verify account email address using a one-time token."""
    user_id = await consume_verification_token(
        db=db,
        raw_token=data.token,
        purpose=TokenPurpose.EMAIL_VERIFY,
    )
    if not user_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid, expired, or already used verification token",
        )

    user = await get_user_by_id(db, user_id)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User not found",
        )

    user.email_verified = True
    await db.commit()

    return {"message": "Email address successfully verified. You may now log in."}


@router.post("/reset-password")
async def reset_password(
    data: PasswordResetConfirm,
    db: AsyncSession = Depends(get_db),
):
    """Verify reset token, update password with Argon2id, and revoke existing sessions."""
    user_id = await consume_verification_token(
        db=db,
        raw_token=data.token,
        purpose=TokenPurpose.PASSWORD_RESET,
    )
    if not user_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid, expired, or already used password reset token",
        )

    user = await get_user_by_id(db, user_id)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User not found",
        )

    user.hashed_password = hash_password(data.new_password)
    await db.commit()

    # Invalidate all active sessions for security
    await revoke_all_user_sessions(db, user.id)

    return {
        "message": "Password has been successfully reset. Please log in with your new password."
    }

