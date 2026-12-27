"""Version 2 multi-category AD1 closed-set prediction endpoint."""
from __future__ import annotations

import io
import logging
import threading
import time
import uuid
from typing import Any, Dict, Optional

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile, status
from PIL import Image
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.concurrency import run_in_threadpool

from backend.app.core.config import settings
from backend.app.core.deps import Principal, get_current_principal
from backend.app.db.session import get_db
from backend.app.services.credits import consume_credits, log_usage_failure
from model.stage5.ad1_live_pipeline import AD1LivePipeline

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/v2", tags=["prediction-v2"])

_PIPELINE_LOCK = threading.Lock()
_PIPELINE_INSTANCE: Optional[AD1LivePipeline] = None


def get_ad1_live_pipeline() -> AD1LivePipeline:
    """Thread-safe lazy singleton for the bounded-bank AD1 live pipeline."""
    global _PIPELINE_INSTANCE
    with _PIPELINE_LOCK:
        if _PIPELINE_INSTANCE is None:
            _PIPELINE_INSTANCE = AD1LivePipeline(max_resident_banks=4)
        return _PIPELINE_INSTANCE


class PredictV2Response(BaseModel):
    prediction_id: str
    predicted_product: str
    routing_mode: str = Field(..., description="closed_set_15 (no unknown-product rejection)")
    routing_confidence: float
    detector_score: float = Field(..., description="Raw unbounded P0 1-NN distance score")
    detector_threshold: float
    decision: str = Field(..., description="anomaly or normal")
    typing_available: bool
    defect_type: Optional[str] = None
    defect_confidence: Optional[float] = None
    overlay_mime: Optional[str] = None
    anomaly_map_overlay: str
    heatmap_semantics: str
    model_versions: Dict[str, str]
    stage_timings_ms: Dict[str, float]
    credits_consumed: int
    credits_remaining: int
    latency_ms: float


@router.post("/predict", response_model=PredictV2Response)
async def predict_v2(
    request: Request,
    file: UploadFile = File(..., description="Image file to inspect (PNG, JPEG, WebP)"),
    principal: Principal = Depends(get_current_principal),
    db: AsyncSession = Depends(get_db),
):
    """Run live AD1 closed-set routing -> P0 detector -> Stage 3 full-image defect classifier."""
    start_time = time.perf_counter()
    endpoint_name = "/v2/predict"
    required_credits = settings.PREDICT_CREDIT_COST

    if file.content_type and not file.content_type.startswith("image/"):
        elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)
        await log_usage_failure(
            db=db,
            user_id=principal.user.id,
            endpoint=endpoint_name,
            api_key_id=principal.api_key_id,
            latency_ms=elapsed_ms,
            status_label="error",
        )
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file format '{file.content_type}'. Must be an image (JPEG, PNG, WebP).",
        )

    image_bytes = await file.read()
    if not image_bytes:
        elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)
        await log_usage_failure(
            db=db,
            user_id=principal.user.id,
            endpoint=endpoint_name,
            api_key_id=principal.api_key_id,
            latency_ms=elapsed_ms,
            status_label="error",
        )
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Empty image file provided.",
        )

    try:
        test_img = Image.open(io.BytesIO(image_bytes))
        test_img.verify()
    except Exception as exc:
        elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)
        await log_usage_failure(
            db=db,
            user_id=principal.user.id,
            endpoint=endpoint_name,
            api_key_id=principal.api_key_id,
            latency_ms=elapsed_ms,
            status_label="error",
        )
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Corrupted or invalid image file: {exc}",
        )

    try:
        pipe = await run_in_threadpool(get_ad1_live_pipeline)
    except Exception as exc:
        logger.error("Failed to initialize AD1LivePipeline: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"AD1 model artifacts unavailable: {exc}",
        )

    new_balance = await consume_credits(
        db=db,
        user_id=principal.user.id,
        amount=required_credits,
        endpoint=endpoint_name,
        api_key_id=principal.api_key_id,
        latency_ms=0.0,
    )

    try:
        result = await run_in_threadpool(pipe.predict, image_bytes, None, True, False)
    except Exception as exc:
        logger.error("AD1LivePipeline prediction failed: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Inference failed: {exc}",
        )

    total_ms = round((time.perf_counter() - start_time) * 1000, 2)
    return PredictV2Response(
        prediction_id=str(uuid.uuid4()),
        predicted_product=result["predicted_product"],
        routing_mode=result["routing_mode"],
        routing_confidence=result["routing_confidence"],
        detector_score=result["detector_score"],
        detector_threshold=result["detector_threshold"],
        decision=result["decision"],
        typing_available=result["typing_available"],
        defect_type=result["defect_type"],
        defect_confidence=result["defect_confidence"],
        overlay_mime=result["overlay_mime"],
        anomaly_map_overlay=result["anomaly_map_overlay"],
        heatmap_semantics=result["heatmap_semantics"],
        model_versions=result["model_versions"],
        stage_timings_ms=result["stage_timings_ms"],
        credits_consumed=required_credits,
        credits_remaining=new_balance,
        latency_ms=total_ms,
    )

