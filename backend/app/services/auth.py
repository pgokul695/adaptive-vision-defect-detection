"""Authentication and session management services."""

import time
import uuid
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from typing import Optional, Tuple

from sqlalchemy import delete, select, update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from backend.app.core.config import settings
from backend.app.core.security import (
    generate_csrf_token,
    generate_random_token,
    hash_password,
    hash_token,
    verify_password,
)
from backend.app.db.models import Session, TokenPurpose, User, UserRole


class LoginRateLimiter:
    """In-memory rate limiter for failed login attempts to mitigate brute-force attacks."""

    def __init__(self, max_attempts: int = 5, window_seconds: int = 300) -> None:
        self.max_attempts = max_attempts
        self.window_seconds = window_seconds
        self._attempts: dict[str, list[float]] = defaultdict(list)

    def _clean(self, key: str, now: float) -> None:
        cutoff = now - self.window_seconds
        self._attempts[key] = [t for t in self._attempts[key] if t > cutoff]
        if not self._attempts[key]:
            del self._attempts[key]

    def is_rate_limited(self, key: str) -> Tuple[bool, int]:
        """Check if key is rate limited. Returns (is_limited, retry_after_seconds)."""
        now = time.time()
        self._clean(key, now)
        timestamps = self._attempts.get(key, [])
        if len(timestamps) >= self.max_attempts:
            oldest = timestamps[0]
            retry_after = max(1, int(self.window_seconds - (now - oldest)))
            return True, retry_after
        return False, 0

    def record_attempt(self, key: str) -> None:
        """Record a failed login attempt."""
        now = time.time()
        self._attempts[key].append(now)

    def clear(self, key: str) -> None:
        """Clear rate limit attempts upon successful authentication."""
        if key in self._attempts:
            del self._attempts[key]


login_rate_limiter = LoginRateLimiter(
    max_attempts=settings.LOGIN_RATE_LIMIT_MAX_ATTEMPTS,
    window_seconds=settings.LOGIN_RATE_LIMIT_WINDOW_SECONDS,
)


class EmailResendRateLimiter:
    """In-memory rate limiter for verification email resends to prevent inbox flooding."""

    def __init__(self, max_attempts: int = 3, window_seconds: int = 3600) -> None:
        self.max_attempts = max_attempts
        self.window_seconds = window_seconds
        self._attempts: dict[str, list[float]] = defaultdict(list)

    def _clean(self, key: str, now: float) -> None:
        cutoff = now - self.window_seconds
        self._attempts[key] = [t for t in self._attempts[key] if t > cutoff]
        if not self._attempts[key]:
            del self._attempts[key]

    def is_rate_limited(self, key: str) -> Tuple[bool, int]:
        """Check if resend limit is exceeded. Returns (is_limited, retry_after_seconds)."""
        now = time.time()
        self._clean(key, now)
        timestamps = self._attempts.get(key, [])
        if len(timestamps) >= self.max_attempts:
            oldest = timestamps[0]
            retry_after = max(1, int(self.window_seconds - (now - oldest)))
            return True, retry_after
        return False, 0

    def record_attempt(self, key: str) -> None:
        """Record an email resend attempt."""
        now = time.time()
        self._attempts[key].append(now)


email_resend_rate_limiter = EmailResendRateLimiter(
    max_attempts=settings.EMAIL_RESEND_RATE_LIMIT_MAX_ATTEMPTS,
    window_seconds=settings.EMAIL_RESEND_RATE_LIMIT_WINDOW_SECONDS,
)


async def get_user_by_email(db: AsyncSession, email: str) -> Optional[User]:
    """Retrieve a user by normalized email address."""
    normalized_email = email.strip().lower()
    stmt = select(User).where(User.email == normalized_email)
    result = await db.execute(stmt)
    return result.scalar_one_or_none()


async def get_user_by_id(db: AsyncSession, user_id: uuid.UUID) -> Optional[User]:
    """Retrieve a user by UUID."""
    stmt = select(User).where(User.id == user_id)
    result = await db.execute(stmt)
    return result.scalar_one_or_none()


async def create_user(
    db: AsyncSession,
    email: str,
    password: str,
    role: UserRole = UserRole.USER,
    email_verified: bool = False,
) -> User:
    """Create a new user with Argon2id password hash."""
    normalized_email = email.strip().lower()
    hashed = hash_password(password)
    user = User(
        email=normalized_email,
        hashed_password=hashed,
        role=role,
        email_verified=email_verified,
    )
    db.add(user)
    await db.commit()
    await db.refresh(user)
    return user


async def authenticate_user(
    db: AsyncSession, email: str, password: str
) -> Optional[User]:
    """Authenticate user credentials using Argon2id."""
    user = await get_user_by_email(db, email)
    if not user:
        return None
    if not verify_password(user.hashed_password, password):
        return None
    return user


async def create_session(
    db: AsyncSession, user_id: uuid.UUID
) -> Tuple[str, Session]:
    """Create a new session row with SHA-256 hashed token and return (raw_token, session)."""
    raw_token = generate_random_token(32)
    token_hash_val = hash_token(raw_token)
    csrf_token = generate_csrf_token()
    expires_at = datetime.now(timezone.utc) + timedelta(
        seconds=settings.SESSION_MAX_AGE_SECONDS
    )

    session = Session(
        user_id=user_id,
        token_hash=token_hash_val,
        csrf_token=csrf_token,
        expires_at=expires_at,
    )
    db.add(session)
    await db.commit()
    await db.refresh(session)
    return raw_token, session


async def get_session_by_token(
    db: AsyncSession, raw_token: str
) -> Optional[Session]:
    """Look up active session by raw session token and delete if expired."""
    if not raw_token:
        return None
    token_hash_val = hash_token(raw_token)
    stmt = (
        select(Session)
        .options(selectinload(Session.user))
        .where(Session.token_hash == token_hash_val)
    )
    result = await db.execute(stmt)
    session = result.scalar_one_or_none()

    if not session:
        return None

    # Check expiration
    now = datetime.now(timezone.utc)
    if session.expires_at <= now:
        await db.delete(session)
        await db.commit()
        return None

    return session


async def revoke_session(db: AsyncSession, raw_token: str) -> bool:
    """Revoke (delete) session row by raw session token."""
    if not raw_token:
        return False
    token_hash_val = hash_token(raw_token)
    stmt = delete(Session).where(Session.token_hash == token_hash_val)
    result = await db.execute(stmt)
    await db.commit()
    return result.rowcount > 0


async def revoke_all_user_sessions(db: AsyncSession, user_id: uuid.UUID) -> None:
    """Revoke all active sessions for a user (e.g. after password reset)."""
    stmt = delete(Session).where(Session.user_id == user_id)
    await db.execute(stmt)
    await db.commit()


async def create_verification_token(
    db: AsyncSession,
    user_id: uuid.UUID,
    purpose: TokenPurpose,
    expires_in_seconds: int = 86400,  # 24 hours default
) -> str:
    """Generate and store a hashed verification or password reset token, returning raw token."""
    from backend.app.db.models import VerificationToken

    raw_token = generate_random_token(32)
    token_hash_val = hash_token(raw_token)
    expires_at = datetime.now(timezone.utc) + timedelta(seconds=expires_in_seconds)

    token_obj = VerificationToken(
        user_id=user_id,
        token_hash=token_hash_val,
        purpose=purpose,
        expires_at=expires_at,
    )
    db.add(token_obj)
    await db.commit()
    return raw_token


async def consume_verification_token(
    db: AsyncSession, raw_token: str, purpose: TokenPurpose
) -> Optional[uuid.UUID]:
    """Validate, consume, and return user_id for a one-time verification token."""
    from backend.app.db.models import VerificationToken

    if not raw_token:
        return None

    token_hash_val = hash_token(raw_token)
    now = datetime.now(timezone.utc)

    stmt = select(VerificationToken).where(
        VerificationToken.token_hash == token_hash_val,
        VerificationToken.purpose == purpose,
        VerificationToken.used_at.is_(None),
        VerificationToken.expires_at > now,
    )
    result = await db.execute(stmt)
    token_obj = result.scalar_one_or_none()

    if not token_obj:
        return None

    token_obj.used_at = now
    await db.commit()
    return token_obj.user_id


async def invalidate_unused_verification_tokens(
    db: AsyncSession,
    user_id: uuid.UUID,
    purpose: TokenPurpose,
) -> int:
    """Invalidate any existing active, unused verification tokens for a given user."""
    from backend.app.db.models import VerificationToken

    now = datetime.now(timezone.utc)
    stmt = (
        update(VerificationToken)
        .where(
            VerificationToken.user_id == user_id,
            VerificationToken.purpose == purpose,
            VerificationToken.used_at.is_(None),
        )
        .values(used_at=now)
    )
    result = await db.execute(stmt)
    await db.commit()
    return result.rowcount

