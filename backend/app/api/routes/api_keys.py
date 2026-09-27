"""API key management endpoints for programmatic access (session-authenticated)."""

import uuid
from datetime import datetime, timezone
from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.core.deps import get_current_user
from backend.app.core.security import generate_api_key
from backend.app.db.models import APIKey, User
from backend.app.db.session import get_db

router = APIRouter(prefix="/api-keys", tags=["api-keys"])


class CreateAPIKeyRequest(BaseModel):
    label: str = Field(min_length=1, max_length=255, description="Descriptive label for this API key")


class CreatedAPIKeyResponse(BaseModel):
    message: str
    id: uuid.UUID
    raw_key: str
    key_prefix: str
    label: str
    created_at: str


class APIKeyItem(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    key_prefix: str
    label: str
    created_at: str
    last_used_at: Optional[str]
    revoked_at: Optional[str]
    is_active: bool


@router.post("", response_model=CreatedAPIKeyResponse, status_code=status.HTTP_201_CREATED)
async def create_new_api_key(
    data: CreateAPIKeyRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Generate a new programmatic API key.

    IMPORTANT: The raw key is returned ONCE in this response. It is hashed before storage
    and cannot be recovered or displayed again.
    """
    raw_key, key_prefix, key_hash = generate_api_key()

    api_key_obj = APIKey(
        user_id=current_user.id,
        key_hash=key_hash,
        key_prefix=key_prefix,
        label=data.label.strip(),
    )
    db.add(api_key_obj)
    await db.commit()
    await db.refresh(api_key_obj)

    return CreatedAPIKeyResponse(
        message="API key created successfully. Store this secret key safely; it cannot be retrieved again.",
        id=api_key_obj.id,
        raw_key=raw_key,
        key_prefix=api_key_obj.key_prefix,
        label=api_key_obj.label,
        created_at=api_key_obj.created_at.isoformat(),
    )


@router.get("", response_model=List[APIKeyItem])
async def list_user_api_keys(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """List all API keys belonging to the authenticated user.

    Returns key identification prefix and status; never returns raw keys or hashes.
    """
    stmt = (
        select(APIKey)
        .where(APIKey.user_id == current_user.id)
        .order_by(APIKey.created_at.desc())
    )
    result = await db.execute(stmt)
    keys = result.scalars().all()

    return [
        APIKeyItem(
            id=k.id,
            key_prefix=k.key_prefix,
            label=k.label,
            created_at=k.created_at.isoformat(),
            last_used_at=k.last_used_at.isoformat() if k.last_used_at else None,
            revoked_at=k.revoked_at.isoformat() if k.revoked_at else None,
            is_active=k.is_active,
        )
        for k in keys
    ]


@router.delete("/{api_key_id}")
async def revoke_api_key(
    api_key_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Revoke an active API key by ID."""
    stmt = select(APIKey).where(
        APIKey.id == api_key_id,
        APIKey.user_id == current_user.id,
    )
    result = await db.execute(stmt)
    api_key_obj = result.scalar_one_or_none()

    if not api_key_obj:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="API key not found",
        )

    if api_key_obj.revoked_at is None:
        api_key_obj.revoked_at = datetime.now(timezone.utc)
        await db.commit()

    return {
        "message": "API key revoked successfully",
        "id": str(api_key_obj.id),
        "revoked_at": api_key_obj.revoked_at.isoformat(),
    }
