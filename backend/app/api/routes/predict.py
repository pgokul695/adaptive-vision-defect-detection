"""Version 1 prediction and diagnostic reasoning endpoint wiring real ML inference pipeline."""

import base64
import io
import time
import uuid
from typing import Any, Dict, List, Optional
from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile, status
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.core.config import settings
from backend.app.core.deps import Principal, get_current_principal
from backend.app.db.session import get_db
from backend.app.services.credits import consume_credits, log_usage_failure
from backend.app.services.inference_service import run_inference

router = APIRouter(prefix="/v1", tags=["prediction"])


# Response Schema Definitions matching the full ML pipeline contract
class FusionImportanceWeights(BaseModel):
    cnn_weight: float = Field(..., description="Feature weight assigned to CNN localized map")
    vit_weight: float = Field(..., description="Feature weight assigned to ViT attention context")


class ReasoningDetails(BaseModel):
    text: str = Field(..., description="Comprehensive diagnostic synthesis explanation")
    source: str = Field(..., description="Model engine that produced the reasoning")
    confidence: float = Field(..., description="Confidence in the defect explanation")
    severity: str = Field(..., description="Estimated severity: low, medium, high, critical")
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
    category: Optional[str] = Form(None, description="Product category (only 'bottle' is supported)"),
    principal: Principal = Depends(get_current_principal),
    db: AsyncSession = Depends(get_db),
):
    """Run real defect inspection on an uploaded image.

    - Authenticates via either session cookie (+ CSRF header) or API key (`Authorization: Bearer <key>`).
    - Validates category ('bottle' only) and file format.
    - Deducts credits atomically using race-safe row-level locking BEFORE inference.
    - Runs real Stage 2 localization, Stage 3 Linear SVM (with 5-view TTA), Grad-CAM, Attention Rollout,
      Fusion Importance gating, and multimodal Gemini reasoning (with timeout fallback).
    - Returns full inspection output contract.
    """
    start_time = time.perf_counter()
    endpoint_name = "/v1/predict"

    # Resolve category from Form or Query param
    resolved_category = category or request.query_params.get("category")
    if resolved_category is not None and resolved_category.strip().lower() != settings.PRODUCT_CATEGORY.lower():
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
            detail=f"Only '{settings.PRODUCT_CATEGORY}' is currently supported.",
        )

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

        # Read image bytes to verify upload integrity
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

        # Validate that image is decodable before deducting credits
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
                detail=f"Corrupted or invalid image file: {str(exc)}",
            )

        # Deduct credits atomically BEFORE executing pipeline inference
        new_balance = await consume_credits(
            db=db,
            user_id=principal.user.id,
            amount=required_credits,
            endpoint=endpoint_name,
            api_key_id=principal.api_key_id,
            latency_ms=0.0,
        )

        # Execute real ML inference pipeline (Stage 2, Stage 3 SVM with TTA, Explainability, Reasoning)
        inference_result = await run_inference(
            image_bytes=image_bytes,
            include_reasoning=should_include_reasoning,
            category=resolved_category,
        )

        # Format reasoning object if generated
        reasoning_data = None
        if inference_result.get("reasoning"):
            r_info = inference_result["reasoning"]
            reasoning_data = ReasoningDetails(
                text=r_info["text"],
                source=r_info["source"],
                confidence=r_info["confidence"],
                severity=r_info["severity"],
                steps=r_info["steps"],
            )

        elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)

        return PredictResponse(
            prediction_id=str(uuid.uuid4()),
            **{
                "class": inference_result["class"],
                "confidence": inference_result["confidence"],
                "severity": inference_result["severity"],
                "anomaly_score": inference_result["anomaly_score"],
                "defect_type": inference_result["defect_type"],
                "defect_confidence": inference_result["defect_confidence"],
                "anomaly_map_overlay": inference_result["anomaly_map_overlay"],
                "gradcam_overlay": inference_result["gradcam_overlay"],
                "attention_overlay": inference_result["attention_overlay"],
                "fusion_importance_weights": FusionImportanceWeights(
                    **inference_result["fusion_importance_weights"]
                ),
                "reasoning": reasoning_data,
                "credits_consumed": required_credits,
                "credits_remaining": new_balance,
                "latency_ms": elapsed_ms,
            },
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
