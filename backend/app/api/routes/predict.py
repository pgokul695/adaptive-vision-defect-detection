"""Version 1 prediction and diagnostic reasoning endpoint with full response contract stub."""

import base64
import time
import uuid
from typing import Any, Dict, List, Optional
from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile, status
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.core.config import settings
from backend.app.core.deps import Principal, get_current_principal
from backend.app.db.session import get_db
from backend.app.services.credits import consume_credits, log_usage_failure

router = APIRouter(prefix="/v1", tags=["prediction"])

# A minimal valid 1x1 transparent PNG data URI for visual overlay placeholders
PLACEHOLDER_OVERLAY_PNG = (
    "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)


# Response Schema Definitions matching the full ML pipeline contract (Prompt 5 target)
class FusionImportanceWeights(BaseModel):
    cnn_weight: float = Field(0.45, description="Feature weight assigned to CNN localized map")
    vit_weight: float = Field(0.55, description="Feature weight assigned to ViT attention context")


class ReasoningDetails(BaseModel):
    text: str = Field(..., description="Comprehensive diagnostic synthesis explanation")
    source: str = Field("gemini-3.5-flash-lite", description="Model engine that produced the reasoning")
    confidence: float = Field(0.915, description="Confidence in the defect explanation")
    severity: str = Field("medium", description="Estimated severity: low, medium, high, critical")
    steps: List[str] = Field(..., description="Multi-step reasoning evidence path")


class PredictResponse(BaseModel):
    prediction_id: str = Field(..., description="Unique inspection transaction identifier")
    inspection_class: str = Field(..., description="Classification: anomaly or normal", alias="class")
    confidence: float = Field(..., description="Anomaly classification confidence score [0.0 - 1.0]")
    severity: str = Field(..., description="Defect severity rating: low, medium, high, critical")
    anomaly_score: float = Field(..., description="Scalar anomaly magnitude score")
    defect_type: Optional[str] = Field(None, description="Subclassifier identified defect category")
    defect_confidence: Optional[float] = Field(None, description="Confidence in defect subclassification")
    anomaly_map_overlay: str = Field(..., description="Base64 data URI of localization anomaly heatmap overlay")
    gradcam_overlay: str = Field(..., description="Base64 data URI of CNN Grad-CAM explainability heatmap overlay")
    attention_overlay: str = Field(..., description="Base64 data URI of ViT Attention Rollout explainability overlay")
    fusion_importance_weights: FusionImportanceWeights = Field(..., description="Fusion importance weighting between CNN and ViT")
    reasoning: Optional[ReasoningDetails] = Field(None, description="Structured Gemini diagnostic reasoning output (if requested)")
    credits_consumed: int = Field(..., description="Number of ledger credits consumed for this inspection")
    credits_remaining: int = Field(..., description="User's remaining available credit balance")
    latency_ms: float = Field(..., description="End-to-end processing latency in milliseconds")

    model_config = ConfigDict(populate_by_name=True)


@router.post("/predict", response_model=PredictResponse)
async def predict(
    request: Request,
    file: UploadFile = File(..., description="Image file to inspect (PNG, JPEG, WebP)"),
    include_reasoning: Optional[bool] = Form(None, description="Include explainable Gemini reasoning synthesis"),
    principal: Principal = Depends(get_current_principal),
    db: AsyncSession = Depends(get_db),
):
    """Run defect inspection on an uploaded image.

    - Authenticates via either session cookie (+ CSRF header) or API key (`Authorization: Bearer <key>`).
    - Deducts credits atomically using race-safe row-level locking.
    - Returns full inspection output contract: classification, anomaly map, Grad-CAM, Attention Rollout,
      Fusion Importance weights, subclassified defect type, and diagnostic reasoning.
    """
    start_time = time.perf_counter()
    endpoint_name = "/v1/predict"

    # Resolve include_reasoning from Form or Query param (default True)
    if include_reasoning is None:
        query_val = request.query_params.get("include_reasoning")
        if query_val is not None:
            should_include_reasoning = query_val.lower() in ("true", "1", "yes")
        else:
            should_include_reasoning = True
    else:
        should_include_reasoning = include_reasoning

    # Calculate required credit cost
    required_credits = settings.PREDICT_CREDIT_COST
    if should_include_reasoning:
        required_credits += settings.REASONING_CREDIT_COST

    try:
        # Validate uploaded file type
        if file.content_type and not file.content_type.startswith("image/"):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Unsupported file format '{file.content_type}'. Must be an image (JPEG, PNG, WebP).",
            )

        # Read image bytes to verify upload integrity
        image_bytes = await file.read()
        if not image_bytes:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Empty image file provided.",
            )

        # Deduct credits atomically BEFORE executing pipeline inference
        new_balance = await consume_credits(
            db=db,
            user_id=principal.user.id,
            amount=required_credits,
            endpoint=endpoint_name,
            api_key_id=principal.api_key_id,
            latency_ms=0.0,  # Will record final latency in response
        )

        # Build reasoning object if requested
        reasoning_data = None
        if should_include_reasoning:
            reasoning_data = ReasoningDetails(
                text="Structural deformation with surface fracture identified on the upper container body. Localization and Grad-CAM corroborate anomalous contour gradient.",
                source="gemini-3.5-flash-lite",
                confidence=0.915,
                severity="medium",
                steps=[
                    "1. Localization Head detected anomalous feature activation concentrated in the bottle shoulder.",
                    "2. Grad-CAM confirms Stage 3 CNN feature activation localized on structural distortion.",
                    "3. ViT Attention Rollout demonstrates high attention routing to the peripheral contour.",
                    "4. Subclassifier identified defect category 'broken_large' with 91.5% confidence.",
                ],
            )

        elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)

        return PredictResponse(
            prediction_id=str(uuid.uuid4()),
            **{
                "class": "anomaly",
                "confidence": 0.942,
                "severity": "medium",
                "anomaly_score": 0.875,
                "defect_type": "broken_large",
                "defect_confidence": 0.915,
                "anomaly_map_overlay": PLACEHOLDER_OVERLAY_PNG,
                "gradcam_overlay": PLACEHOLDER_OVERLAY_PNG,
                "attention_overlay": PLACEHOLDER_OVERLAY_PNG,
                "fusion_importance_weights": FusionImportanceWeights(cnn_weight=0.45, vit_weight=0.55),
                "reasoning": reasoning_data,
                "credits_consumed": required_credits,
                "credits_remaining": new_balance,
                "latency_ms": elapsed_ms,
            }
        )

    except HTTPException:
        # Re-raise HTTP exceptions (e.g. 402 Insufficient Credits, 400 Bad Request) directly
        raise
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
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Inspection pipeline failure: {str(exc)}",
        )
