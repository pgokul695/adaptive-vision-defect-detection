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
    get_user_by_email,
    get_user_by_id,
    login_rate_limiter,
    revoke_all_user_sessions,
    revoke_session,
)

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


class UserResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    email: str
    role: str
    email_verified: bool
    created_at: str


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

    # Email simulation logging (Prompt 2 will wire real Resend email sending)
    print("\n" + "=" * 70)
    print(">>> [EMAIL SIMULATION - Resend integration in Prompt 2] <<<")
    print(f"WOULD HAVE EMAILED VERIFICATION TOKEN TO: {user.email}")
    print(f"Token: {raw_token}")
    print(f"Verification link preview: https://app.adaptivevision.local/verify-email?token={raw_token}")
    print("=" * 70 + "\n")

    return {
        "message": "User registered successfully. Verification token logged to console.",
        "user_id": str(user.id),
        "email": user.email,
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

    # Set httpOnly, Secure, SameSite=Lax cookie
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
    return {"message": "Logged out successfully"}


@router.get("/me", response_model=UserResponse)
async def get_me(
    current_user: User = Depends(get_current_user),
):
    """Return currently authenticated user information."""
    return UserResponse(
        id=current_user.id,
        email=current_user.email,
        role=current_user.role.value,
        email_verified=current_user.email_verified,
        created_at=current_user.created_at.isoformat(),
    )


@router.post("/request-password-reset")
async def request_password_reset(
    data: PasswordResetRequest,
    db: AsyncSession = Depends(get_db),
):
    """Generate a password reset token and log to console (email simulation)."""
    user = await get_user_by_email(db, data.email)
    if user:
        raw_token = await create_verification_token(
            db=db,
            user_id=user.id,
            purpose=TokenPurpose.PASSWORD_RESET,
            expires_in_seconds=3600,  # 1 hour
        )
        print("\n" + "=" * 70)
        print(">>> [EMAIL SIMULATION - Resend integration in Prompt 2] <<<")
        print(f"WOULD HAVE EMAILED PASSWORD RESET TOKEN TO: {user.email}")
        print(f"Reset Token: {raw_token}")
        print(f"Password reset link preview: https://app.adaptivevision.local/reset-password?token={raw_token}")
        print("=" * 70 + "\n")

    # Consistent return message to prevent account enumeration
    return {
        "message": "If that email is registered, a password reset token has been generated."
    }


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
