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
