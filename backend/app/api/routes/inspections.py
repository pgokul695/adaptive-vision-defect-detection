"""Inspections API endpoints: paginated history and full inspection detail retrieval."""

import math
import uuid
from datetime import datetime
from typing import Dict, List, Optional
from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.core.deps import Principal, get_current_principal
from backend.app.db.models import Inspection
from backend.app.db.session import get_db

router = APIRouter(prefix="/inspections", tags=["inspections"])


class InspectionListItem(BaseModel):
    """Lightweight projection for paginated list view — overlays omitted."""
    id: uuid.UUID = Field(..., description="Inspection unique identifier")
    created_at: datetime = Field(..., description="Timestamp of inspection")
    decision: str = Field(..., description="Classification outcome: 'anomalous' or 'normal'")
    confidence: float = Field(..., description="Anomaly confidence score")
    severity: str = Field(..., description="Severity level: low, medium, high, critical")
    defect_type: Optional[str] = Field(None, description="Subclassifier defect type if anomalous")
    defect_confidence: Optional[float] = Field(None, description="Subclassifier confidence score")
    thumbnail: str = Field(..., description="Base64 data URI of downscaled thumbnail")
    credits_consumed: int = Field(..., description="Credits billed for this run")

    model_config = ConfigDict(from_attributes=True)


class InspectionListResponse(BaseModel):
    """Paginated list of historical inspection results."""
    items: List[InspectionListItem]
    total: int
    page: int
    page_size: int
    total_pages: int


class InspectionDetailResponse(BaseModel):
    """Full detail of an inspection, including all explainability overlays and reasoning."""
    id: uuid.UUID
    user_id: uuid.UUID
    created_at: datetime
    decision: str
    confidence: float
    severity: str
    defect_type: Optional[str] = None
    defect_confidence: Optional[float] = None
    reasoning_text: Optional[str] = None
    reasoning_source: Optional[str] = None
    thumbnail: str
    anomaly_map_overlay: str
    gradcam_overlay: str
    attention_overlay: str
    fusion_importance: Dict[str, float]
    credits_consumed: int

    model_config = ConfigDict(from_attributes=True)


@router.get("", response_model=InspectionListResponse)
@router.get("/", response_model=InspectionListResponse)
async def list_inspections(
    page: int = Query(1, ge=1, description="Page number (1-indexed)"),
    page_size: int = Query(20, ge=1, le=100, description="Items per page"),
    principal: Principal = Depends(get_current_principal),
    db: AsyncSession = Depends(get_db),
):
    """Fetch paginated inspection history for the authenticated user, newest first.

    Excludes heavy overlay payloads from the list response to maintain low latency and bandwidth.
    """
    user_id = principal.user.id

    # Compute total count
    count_stmt = select(func.count(Inspection.id)).where(Inspection.user_id == user_id)
    total_result = await db.execute(count_stmt)
    total = int(total_result.scalar_one() or 0)
    total_pages = max(1, math.ceil(total / page_size)) if total > 0 else 1
    offset = (page - 1) * page_size

    # Query only list fields (excluding large overlays and reasoning text)
    stmt = (
        select(
            Inspection.id,
            Inspection.created_at,
            Inspection.decision,
            Inspection.confidence,
            Inspection.severity,
            Inspection.defect_type,
            Inspection.defect_confidence,
            Inspection.thumbnail,
            Inspection.credits_consumed,
        )
        .where(Inspection.user_id == user_id)
        .order_by(Inspection.created_at.desc())
        .offset(offset)
        .limit(page_size)
    )
    result = await db.execute(stmt)
    rows = result.all()

    items = [
        InspectionListItem(
            id=row.id,
            created_at=row.created_at,
            decision=row.decision,
            confidence=row.confidence,
            severity=row.severity,
            defect_type=row.defect_type,
            defect_confidence=row.defect_confidence,
            thumbnail=row.thumbnail,
            credits_consumed=row.credits_consumed,
        )
        for row in rows
    ]

    return InspectionListResponse(
        items=items,
        total=total,
        page=page,
        page_size=page_size,
        total_pages=total_pages,
    )


@router.get("/{id}", response_model=InspectionDetailResponse)
async def get_inspection(
    id: uuid.UUID,
    principal: Principal = Depends(get_current_principal),
    db: AsyncSession = Depends(get_db),
):
    """Retrieve complete inspection record including explainability overlays and reasoning.

    Returns 404 (NOT 403) if the inspection does not exist or belongs to another user
    to prevent existence probing.
    """
    stmt = select(Inspection).where(Inspection.id == id)
    result = await db.execute(stmt)
    inspection = result.scalar_one_or_none()

    # Do not leak record existence to unauthorized users
    if not inspection or inspection.user_id != principal.user.id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Inspection not found",
        )

    return InspectionDetailResponse(
        id=inspection.id,
        user_id=inspection.user_id,
        created_at=inspection.created_at,
        decision=inspection.decision,
        confidence=inspection.confidence,
        severity=inspection.severity,
        defect_type=inspection.defect_type,
        defect_confidence=inspection.defect_confidence,
        reasoning_text=inspection.reasoning_text,
        reasoning_source=inspection.reasoning_source,
        thumbnail=inspection.thumbnail,
        anomaly_map_overlay=inspection.anomaly_map_overlay,
        gradcam_overlay=inspection.gradcam_overlay,
        attention_overlay=inspection.attention_overlay,
        fusion_importance=inspection.fusion_importance,
        credits_consumed=inspection.credits_consumed,
    )
