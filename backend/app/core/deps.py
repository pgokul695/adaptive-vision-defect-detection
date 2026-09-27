"""FastAPI dependencies for authentication, role-based authorization, and CSRF protection."""

from typing import Tuple
from fastapi import Depends, Header, HTTPException, Request, status
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.core.config import settings
from backend.app.core.security import verify_csrf_token
from backend.app.db.models import Session, User, UserRole
from backend.app.db.session import get_db
from backend.app.services.auth import get_session_by_token

MUTATING_METHODS = {"POST", "PUT", "DELETE", "PATCH"}


async def get_current_session_context(
    request: Request,
    db: AsyncSession = Depends(get_db),
) -> Tuple[User, Session, str]:
    """Validate session cookie and CSRF token (for mutating methods), returning (user, session, raw_token)."""
    raw_token = request.cookies.get(settings.SESSION_COOKIE_NAME)
    if not raw_token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Not authenticated: missing session cookie",
        )

    session = await get_session_by_token(db, raw_token)
    if not session or not session.user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired session",
        )

    # CSRF protection on state-changing requests
    if request.method in MUTATING_METHODS:
        csrf_header = (
            request.headers.get("x-csrf-token")
            or request.headers.get("X-CSRF-Token")
            or request.headers.get(settings.CSRF_HEADER_NAME)
        )
        if not csrf_header or not verify_csrf_token(csrf_header, session.csrf_token):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Invalid or missing CSRF token",
            )

    return session.user, session, raw_token


async def get_current_user(
    session_ctx: Tuple[User, Session, str] = Depends(get_current_session_context),
) -> User:
    """FastAPI dependency to extract and return the authenticated User."""
    user, _, _ = session_ctx
    return user


async def require_admin(
    current_user: User = Depends(get_current_user),
) -> User:
    """FastAPI dependency ensuring current user has admin role, raising 403 otherwise."""
    if current_user.role != UserRole.ADMIN:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Forbidden: admin access required",
        )
    return current_user


class Principal:
    """Represents an authenticated entity (User) and the authentication mechanism used."""

    def __init__(
        self,
        user: User,
        auth_method: str,  # "api_key" or "session"
        api_key: Session | None = None,
        session: Session | None = None,
    ) -> None:
        self.user = user
        self.auth_method = auth_method
        self.api_key = api_key
        self.session = session

    @property
    def api_key_id(self):
        return self.api_key.id if self.api_key else None


async def get_current_principal(
    request: Request,
    db: AsyncSession = Depends(get_db),
) -> Principal:
    """Authenticate request using API key (Bearer token) or session cookie (+ CSRF).

    Priority:
    1. Authorization header (Bearer <api_key>) -> no CSRF check needed.
    2. Session cookie -> CSRF header required for mutating methods.
    Raises 401 if neither is valid or present.
    """
    from datetime import datetime, timezone
    from sqlalchemy import select
    from sqlalchemy.orm import selectinload
    from backend.app.core.security import hash_token
    from backend.app.db.models import APIKey

    auth_header = request.headers.get("authorization") or request.headers.get("Authorization")

    # 1. Try API key authentication
    if auth_header and auth_header.lower().startswith("bearer "):
        raw_key = auth_header[7:].strip()
        key_hash_val = hash_token(raw_key)

        stmt = (
            select(APIKey)
            .options(selectinload(APIKey.user))
            .where(APIKey.key_hash == key_hash_val)
        )
        result = await db.execute(stmt)
        api_key_obj = result.scalar_one_or_none()

        if not api_key_obj or api_key_obj.revoked_at is not None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or revoked API key",
            )

        # Update last used timestamp
        api_key_obj.last_used_at = datetime.now(timezone.utc)
        await db.commit()

        return Principal(
            user=api_key_obj.user,
            auth_method="api_key",
            api_key=api_key_obj,
        )

    # 2. Fallback to session cookie authentication
    raw_token = request.cookies.get(settings.SESSION_COOKIE_NAME)
    if raw_token:
        session = await get_session_by_token(db, raw_token)
        if not session or not session.user:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or expired session cookie",
            )

        # CSRF check on mutating methods
        if request.method in MUTATING_METHODS:
            csrf_header = (
                request.headers.get("x-csrf-token")
                or request.headers.get("X-CSRF-Token")
                or request.headers.get(settings.CSRF_HEADER_NAME)
            )
            if not csrf_header or not verify_csrf_token(csrf_header, session.csrf_token):
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="Invalid or missing CSRF token",
                )

        return Principal(
            user=session.user,
            auth_method="session",
            session=session,
        )

    # Neither provided
    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Authentication required. Provide an API key via 'Authorization: Bearer <key>' or a session cookie.",
    )

