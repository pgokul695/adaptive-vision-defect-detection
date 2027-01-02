"""Opt-in, disabled-by-default POST /v3/predict endpoint for frozen S0_58 + Phase 9B explanations."""

from __future__ import annotations

import asyncio
import atexit
from collections import deque
import fcntl
import io
import logging
import os
import threading
import time
import uuid
from typing import Any, Deque, Dict, List, Optional

import numpy as np
from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile, status
from PIL import Image, ImageOps
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.concurrency import run_in_threadpool

from backend.app.core.config import settings
from backend.app.core.deps import Principal, get_current_principal
from backend.app.db.session import AsyncSessionLocal, get_db
from backend.app.services.credits import consume_credits, get_user_credit_balance, log_usage_failure, refund_credits_once
from model.category_classifier.classifier import CategoryClassifier
from model.stage5.ad1_live_pipeline import render_display_overlay_jpeg
from model.explainability.s0_58_explainer import build_s0_58_explanation, validate_s0_58_explanation
from model.stage5.s0_58_adapter import ELIGIBLE_14, ROOT, S058Adapter

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/v3", tags=["prediction-v3"])

EXPECTED_ROUTER_SHA256 = "a33d87203454ad7da782aaef590c19cca9d415d7fd90e4c998748f093c87a6b7"

_ADAPTER_LOCK = threading.Lock()
_ADAPTER_INSTANCE: Optional[S058Adapter] = None
_ROUTER_INSTANCE: Optional[CategoryClassifier] = None
_GPU_LOCK_FD: Optional[int] = None
_GPU_LOCK_PATH_ACTIVE: Optional[str] = None
_BACKGROUND_REFUND_TASKS: set[asyncio.Task[Any]] = set()


def get_background_session_maker():
    """Return async session maker for post-disconnect failure refunds."""
    return AsyncSessionLocal


async def _refund_after_disconnect(
    user_id: uuid.UUID,
    amount: int,
    endpoint: str,
    refund_ref: str,
    charge_ref: str,
    api_key_id: Optional[uuid.UUID],
    latency_ms: float,
) -> None:
    try:
        session_maker = get_background_session_maker()
        async with session_maker() as bg_db:
            await refund_credits_once(
                db=bg_db,
                user_id=user_id,
                amount=amount,
                endpoint=endpoint,
                refund_reference=refund_ref,
                charge_reference=charge_ref,
                api_key_id=api_key_id,
                latency_ms=latency_ms,
            )
    except Exception as exc:
        logger.error("Post-disconnect refund failed for %s: %s", refund_ref, exc)


class V3GpuOwnershipError(RuntimeError):
    """Raised when another process already owns the v3 GPU model lock."""


class V3QueueFullError(RuntimeError):
    """Raised when the bounded v3 inference queue (1 active + N waiting) is saturated."""


class BoundedInferenceQueue:
    """Bounds concurrent v3 inference to 1 active worker and at most max_waiting queued jobs."""

    def __init__(self, max_waiting: int = 2) -> None:
        self.max_waiting = max_waiting
        self._active: int = 0
        self._waiting: Deque[asyncio.Future[None]] = deque()
        self._state_lock = threading.Lock()

    def stats(self) -> Dict[str, int]:
        with self._state_lock:
            return {"active": self._active, "waiting": len(self._waiting)}

    async def acquire(self) -> None:
        loop = asyncio.get_running_loop()
        waiter: Optional[asyncio.Future[None]] = None
        with self._state_lock:
            if self._active == 0 and not self._waiting:
                self._active = 1
                return
            if len(self._waiting) >= self.max_waiting:
                raise V3QueueFullError(
                    f"v3 inference queue saturated (1 active, {len(self._waiting)} waiting)"
                )
            waiter = loop.create_future()
            self._waiting.append(waiter)

        try:
            await waiter
        except BaseException:
            handed_slot = False
            with self._state_lock:
                if waiter in self._waiting:
                    self._waiting.remove(waiter)
                elif waiter.done() and not waiter.cancelled() and waiter.exception() is None:
                    handed_slot = True
            if handed_slot:
                self.release()
            raise

    def release(self) -> None:
        while True:
            next_waiter: Optional[asyncio.Future[None]] = None
            with self._state_lock:
                if self._waiting:
                    next_waiter = self._waiting.popleft()
                else:
                    self._active = 0
                    return
            if next_waiter is not None and not next_waiter.done():
                loop = next_waiter.get_loop()
                if not loop.is_closed():
                    loop.call_soon_threadsafe(
                        lambda fut=next_waiter: None if fut.done() else fut.set_result(None)
                    )
                    return


_V3_QUEUE = BoundedInferenceQueue(max_waiting=settings.V3_MAX_WAITING_JOBS)


def _resolve_gpu_lock_path() -> str:
    if settings.V3_GPU_LOCK_PATH:
        return settings.V3_GPU_LOCK_PATH
    device_key = "cpu"
    try:
        import torch

        if torch.cuda.is_available():
            device_key = f"cuda_{torch.cuda.current_device()}"
    except Exception:
        pass
    return f"/tmp/s0_58_gpu_owner_{device_key}.lock"


def _acquire_gpu_ownership(lock_path: str) -> int:
    parent = os.path.dirname(lock_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        os.close(fd)
        raise V3GpuOwnershipError(
            f"v3 GPU model ownership already held by another process ({lock_path})."
        ) from exc
    os.ftruncate(fd, 0)
    os.write(fd, f"{os.getpid()}\n".encode("ascii"))
    return fd


def release_s058_adapter() -> None:
    """Release cached S058Adapter, Stage 1 router, and cross-process GPU ownership lock."""
    global _ADAPTER_INSTANCE, _ROUTER_INSTANCE, _GPU_LOCK_FD, _GPU_LOCK_PATH_ACTIVE
    with _ADAPTER_LOCK:
        _ADAPTER_INSTANCE = None
        _ROUTER_INSTANCE = None
        if _GPU_LOCK_FD is not None:
            try:
                fcntl.flock(_GPU_LOCK_FD, fcntl.LOCK_UN)
            except OSError:
                pass
            try:
                os.close(_GPU_LOCK_FD)
            except OSError:
                pass
            _GPU_LOCK_FD = None
            _GPU_LOCK_PATH_ACTIVE = None
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


atexit.register(release_s058_adapter)


def get_s058_adapter() -> S058Adapter:
    """Thread-safe lazy singleton for S058Adapter protected by cross-process flock."""
    global _ADAPTER_INSTANCE, _GPU_LOCK_FD, _GPU_LOCK_PATH_ACTIVE
    with _ADAPTER_LOCK:
        if _ADAPTER_INSTANCE is not None:
            return _ADAPTER_INSTANCE
        lock_path = _resolve_gpu_lock_path()
        fd = _acquire_gpu_ownership(lock_path)
        try:
            adapter = S058Adapter(max_resident_products=settings.V3_MAX_RESIDENT_BANKS)
        except Exception:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
                os.close(fd)
            except OSError:
                pass
            raise
        _GPU_LOCK_FD = fd
        _GPU_LOCK_PATH_ACTIVE = lock_path
        _ADAPTER_INSTANCE = adapter
        return _ADAPTER_INSTANCE


def get_s058_router(adapter: S058Adapter) -> CategoryClassifier:
    """Thread-safe lazy singleton for the frozen Phase 9D Stage 1 router (never loaded when disabled)."""
    global _ROUTER_INSTANCE
    with _ADAPTER_LOCK:
        if _ROUTER_INSTANCE is not None:
            return _ROUTER_INSTANCE
        router_path = ROOT / "runs/phase2/artifacts/closed_set_router.joblib"
        if not router_path.is_file():
            raise FileNotFoundError(f"Missing Stage 1 router artifact: {router_path}")
        import hashlib

        h = hashlib.sha256(router_path.read_bytes()).hexdigest()
        if h != EXPECTED_ROUTER_SHA256:
            raise ValueError(f"Stage 1 router SHA-256 mismatch: {h} != {EXPECTED_ROUTER_SHA256}")
        _ROUTER_INSTANCE = CategoryClassifier.load(router_path, device=adapter.device, load_backbone=True)
        return _ROUTER_INSTANCE


async def _read_bounded_upload(upload: UploadFile, max_bytes: int) -> bytes:
    """Read upload stream in chunks, aborting immediately if max_bytes is exceeded."""
    chunks: List[bytes] = []
    total = 0
    chunk_size = 65536
    while True:
        chunk = await upload.read(chunk_size)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"Image exceeds max upload size ({max_bytes} bytes).",
            )
        chunks.append(chunk)
    return b"".join(chunks)


def _validate_image_bytes(image_bytes: bytes) -> None:
    """Enforce frame-count, width, height, pixel limits and full decode integrity."""
    try:
        with Image.open(io.BytesIO(image_bytes)) as im:
            n_frames = int(getattr(im, "n_frames", 1))
            is_animated = bool(getattr(im, "is_animated", False))
            if is_animated or n_frames > settings.V3_MAX_IMAGE_FRAMES:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Multi-frame images are not supported (frames={n_frames}, max={settings.V3_MAX_IMAGE_FRAMES}).",
                )
            w, h = im.size
            if w < 1 or h < 1:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Invalid image dimensions ({w}x{h}).",
                )
            if (
                w > settings.V3_MAX_IMAGE_WIDTH
                or h > settings.V3_MAX_IMAGE_HEIGHT
                or (w * h) > settings.V3_MAX_IMAGE_PIXELS
            ):
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=(
                        f"Image dimensions ({w}x{h}, {w * h} px) exceed maximum allowed "
                        f"({settings.V3_MAX_IMAGE_WIDTH}x{settings.V3_MAX_IMAGE_HEIGHT}, {settings.V3_MAX_IMAGE_PIXELS} px)."
                    ),
                )
    except HTTPException:
        raise
    except Image.DecompressionBombError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"Image exceeds decompression limit: {exc}")
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"Invalid image file: {exc}")

    try:
        with Image.open(io.BytesIO(image_bytes)) as im:
            im.verify()
        with Image.open(io.BytesIO(image_bytes)) as im:
            im.load()
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"Corrupt or truncated image file: {exc}")


class PredictV3Response(BaseModel):
    prediction_id: str
    detector_id: str
    recipe_id: str = "S0_58"
    product_id: str
    product_source: str = Field("user_supplied", description="Explicitly supplied by client; not verified from image")
    typing_status: str = "not_run"
    score: float
    threshold: float
    signed_margin: float
    decision: str
    explanation_valid: bool
    explanation_validation_errors: List[str]
    inspector_text: str
    technical_evidence: Dict[str, Any]
    overlay_mime: str = "image/jpeg"
    anomaly_map_overlay: str
    display_region_label: str
    timings_ms: Dict[str, float]
    credits_consumed: int
    credits_remaining: int
    latency_ms: float


class PredictV3AutoResponse(BaseModel):
    prediction_id: str
    status: str  # "predicted" | "abstained"
    abstain_reason: Optional[str] = None
    detector_id: str = "S0_58_A448_G3"
    recipe_id: str = "S0_58"
    router_id: str = "r_closed_mobilenetv3_small_logreg"
    router_sha256_prefix: str = EXPECTED_ROUTER_SHA256[:16]
    product_id: Optional[str] = None
    product_source: str = "model_predicted"
    routing_confidence: Optional[float] = None
    typing_status: str = "not_run"
    score: Optional[float] = None
    threshold: Optional[float] = None
    signed_margin: Optional[float] = None
    decision: str
    explanation_valid: bool = False
    explanation_validation_errors: List[str] = Field(default_factory=list)
    inspector_text: str
    technical_evidence: Optional[Dict[str, Any]] = None
    overlay_mime: Optional[str] = None
    anomaly_map_overlay: Optional[str] = None
    display_region_label: Optional[str] = None
    timings_ms: Dict[str, float]
    credits_consumed: int
    credits_remaining: int
    latency_ms: float


def _run_v3_sync(adapter: S058Adapter, product_id: str, image_bytes: bytes) -> Dict[str, Any]:
    """Atomic single-request inference + Phase 9B explanation + EXIF-aligned overlay rendering."""
    with Image.open(io.BytesIO(image_bytes)) as im:
        transposed = ImageOps.exif_transpose(im)
        pil_rgb = transposed.convert("RGB")
    rgb = np.asarray(pil_rgb)

    res = adapter.predict(product_id, pil_rgb)
    te0 = time.perf_counter()
    pkg = build_s0_58_explanation(
        product=product_id,
        raw_score=res["score"],
        threshold=res["threshold"],
        map_448=res["map_448"],
        orig_hw=res["native_shape"],
        artifact_sha256=res["provenance"]["bank_sha256"],
        detector_id=res["detector_id"],
    )
    val_errs = validate_s0_58_explanation(pkg)
    exp_ms = (time.perf_counter() - te0) * 1000.0

    overlay_uri = render_display_overlay_jpeg(rgb, res["map_448"])

    ev = pkg["evidence"]
    sanitized_tech = {
        "detector_id": ev["detector_id"],
        "orig_hw": ev["orig_hw"],
        "decision_rule": ev["decision_rule"],
        "scale_attribution_status": ev["scale_attribution_status"],
        "topk_support": ev["topk_support"],
        "peak_and_display_region": ev["peak_and_display_region"],
        "artifact_sha256_prefix": ev["artifact_sha256"][:16],
    }
    inspector_text = (
        pkg["inspector_text"]
        if not val_errs
        else "Explanation validation failed; inspect technical_evidence and detector decision separately."
    )
    return {
        "res": res,
        "val_errs": val_errs,
        "inspector_text": inspector_text,
        "technical_evidence": sanitized_tech,
        "overlay_uri": overlay_uri,
        "explanation_ms": round(exp_ms, 2),
    }


@router.post("/predict", response_model=PredictV3Response)
async def predict_v3(
    request: Request,
    product_id: str = Form(..., description="Explicit S0_58 product ID (14 eligible AD1 products)"),
    file: UploadFile = File(..., description="Image file (PNG, JPEG, WebP)"),
    routing_mode: Optional[str] = Form(None, description="Optional guard; must be omitted or 'manual'"),
    principal: Principal = Depends(get_current_principal),
    db: AsyncSession = Depends(get_db),
):
    """Opt-in S0_58 detection + Phase 9B deterministic explanation endpoint."""
    start_time = time.perf_counter()
    endpoint_name = "/v3/predict"

    if routing_mode is not None and routing_mode.strip().lower() != "manual":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Contradictory request: manual /v3/predict cannot be combined with automatic routing.",
        )

    if not settings.ENABLE_V3_PREDICT:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="v3_predict_disabled: Opt-in /v3/predict is disabled by default.",
        )

    if product_id not in ELIGIBLE_14:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported or unknown product_id '{product_id}'. Must be one of the 14 S0_58 products.",
        )

    if file.content_type and not file.content_type.startswith("image/"):
        await log_usage_failure(
            db=db, user_id=principal.user.id, endpoint=endpoint_name,
            api_key_id=principal.api_key_id, latency_ms=0.0, status_label="error",
        )
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file format '{file.content_type}'. Must be an image.",
        )

    image_bytes = await _read_bounded_upload(file, settings.V3_MAX_UPLOAD_BYTES)
    if not image_bytes:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Empty image file provided.")

    await run_in_threadpool(_validate_image_bytes, image_bytes)

    try:
        adapter = await run_in_threadpool(get_s058_adapter)
    except V3GpuOwnershipError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
            headers={"Retry-After": str(settings.V3_RETRY_AFTER_SECONDS)},
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"S0_58 artifacts unavailable: {exc}",
        )

    try:
        await _V3_QUEUE.acquire()
    except V3QueueFullError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
            headers={"Retry-After": str(settings.V3_RETRY_AFTER_SECONDS)},
        )
    except asyncio.CancelledError:
        raise HTTPException(status_code=499, detail="Request canceled before inference started.")

    slot_released_by_worker = False
    request_id = str(uuid.uuid4())
    charge_ref = f"v3_charge:{request_id}"
    refund_ref = f"v3_refund:{request_id}"
    required_credits = settings.PREDICT_CREDIT_COST
    charged = False

    try:
        if await request.is_disconnected():
            raise HTTPException(status_code=499, detail="Client disconnected before inference started.")

        new_balance = await consume_credits(
            db=db,
            user_id=principal.user.id,
            amount=required_credits,
            endpoint=endpoint_name,
            api_key_id=principal.api_key_id,
            latency_ms=0.0,
            reference=charge_ref,
        )
        charged = True

        worker_task = asyncio.create_task(
            run_in_threadpool(_run_v3_sync, adapter, product_id, image_bytes)
        )
        slot_released_by_worker = True
        worker_task.add_done_callback(lambda _t: _V3_QUEUE.release())
        out = await asyncio.shield(worker_task)
    except asyncio.CancelledError:
        # Policy: once GPU work has started (charge committed), slot stays held until worker finishes
        # and the charge stands if the worker succeeds. If the disconnected worker fails, refund once.
        if charged:
            def _on_disconnected_worker_done(t: asyncio.Task[Any]) -> None:
                if not t.cancelled() and t.exception() is not None:
                    loop = t.get_loop()
                    if not loop.is_closed():
                        bg_task = loop.create_task(
                            _refund_after_disconnect(
                                user_id=principal.user.id,
                                amount=required_credits,
                                endpoint=endpoint_name,
                                refund_ref=refund_ref,
                                charge_ref=charge_ref,
                                api_key_id=principal.api_key_id,
                                latency_ms=round((time.perf_counter() - start_time) * 1000.0, 2),
                            )
                        )
                        _BACKGROUND_REFUND_TASKS.add(bg_task)
                        bg_task.add_done_callback(_BACKGROUND_REFUND_TASKS.discard)

            worker_task.add_done_callback(_on_disconnected_worker_done)
        raise
    except HTTPException:
        if not slot_released_by_worker:
            _V3_QUEUE.release()
        raise
    except Exception as exc:
        if not slot_released_by_worker:
            _V3_QUEUE.release()
        if charged:
            try:
                await refund_credits_once(
                    db=db,
                    user_id=principal.user.id,
                    amount=required_credits,
                    endpoint=endpoint_name,
                    refund_reference=refund_ref,
                    charge_reference=charge_ref,
                    api_key_id=principal.api_key_id,
                    latency_ms=round((time.perf_counter() - start_time) * 1000.0, 2),
                )
            except Exception as refund_exc:
                logger.error("Failed to refund credits for failed v3 request %s: %s", request_id, refund_exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"S0_58 inference failed: {exc}",
        )

    res = out["res"]
    timings = dict(res["timings_ms"])
    timings["explanation"] = out["explanation_ms"]
    total_ms = round((time.perf_counter() - start_time) * 1000.0, 2)

    return PredictV3Response(
        prediction_id=request_id,
        detector_id=res["detector_id"],
        product_id=product_id,
        score=res["score"],
        threshold=res["threshold"],
        signed_margin=res["score"] - res["threshold"],
        decision=res["decision"],
        explanation_valid=len(out["val_errs"]) == 0,
        explanation_validation_errors=out["val_errs"],
        inspector_text=out["inspector_text"],
        technical_evidence=out["technical_evidence"],
        anomaly_map_overlay=out["overlay_uri"],
        display_region_label="Display region (>=0.85 * peak): visual guide only, distinct from top-2008 scoring support and not a defect segmentation mask.",
        timings_ms=timings,
        credits_consumed=required_credits,
        credits_remaining=new_balance,
        latency_ms=total_ms,
    )


def _run_v3_auto_sync(adapter: S058Adapter, s1_router: CategoryClassifier, image_bytes: bytes) -> Dict[str, Any]:
    """Run Stage 1 router + S0_58 detector in one atomic job using original-resolution EXIF-aligned RGB."""
    with Image.open(io.BytesIO(image_bytes)) as im:
        pil_rgb = ImageOps.exif_transpose(im).convert("RGB")
    rgb = np.asarray(pil_rgb)

    tr0 = time.perf_counter()
    s1_pred = s1_router.predict(pil_rgb)
    router_ms = round((time.perf_counter() - tr0) * 1000.0, 2)
    pred_prod = s1_pred.best_candidate_category
    routing_conf = float(s1_pred.calibrated_confidence) if s1_pred.calibrated_confidence is not None else None

    if not isinstance(pred_prod, str) or not pred_prod.strip():
        return {
            "status": "abstained",
            "abstain_reason": "missing_or_invalid_route",
            "predicted_product": None,
            "routing_confidence": routing_conf,
            "router_ms": router_ms,
        }
    if pred_prod == "toothbrush":
        return {
            "status": "abstained",
            "abstain_reason": "toothbrush_excluded",
            "predicted_product": "toothbrush",
            "routing_confidence": routing_conf,
            "router_ms": router_ms,
        }
    if pred_prod not in ELIGIBLE_14:
        return {
            "status": "abstained",
            "abstain_reason": "unsupported_product",
            "predicted_product": pred_prod,
            "routing_confidence": routing_conf,
            "router_ms": router_ms,
        }

    try:
        res = adapter.predict(pred_prod, pil_rgb)
    except (FileNotFoundError, KeyError, RuntimeError, ValueError) as exc:
        return {
            "status": "abstained",
            "abstain_reason": f"unavailable_bank_or_adapter: {exc}",
            "predicted_product": pred_prod,
            "routing_confidence": routing_conf,
            "router_ms": router_ms,
        }

    te0 = time.perf_counter()
    pkg = build_s0_58_explanation(
        product=pred_prod,
        raw_score=res["score"],
        threshold=res["threshold"],
        map_448=res["map_448"],
        orig_hw=res["native_shape"],
        artifact_sha256=res["provenance"]["bank_sha256"],
        detector_id=res["detector_id"],
    )
    val_errs = validate_s0_58_explanation(pkg)
    exp_ms = (time.perf_counter() - te0) * 1000.0
    overlay_uri = render_display_overlay_jpeg(rgb, res["map_448"])
    ev = pkg["evidence"]
    sanitized_tech = {
        "detector_id": ev["detector_id"],
        "orig_hw": ev["orig_hw"],
        "decision_rule": ev["decision_rule"],
        "scale_attribution_status": ev["scale_attribution_status"],
        "topk_support": ev["topk_support"],
        "peak_and_display_region": ev["peak_and_display_region"],
        "artifact_sha256_prefix": ev["artifact_sha256"][:16],
    }
    inspector_text = (
        pkg["inspector_text"]
        if not val_errs
        else "Explanation validation failed; inspect technical_evidence and detector decision separately."
    )
    return {
        "status": "predicted",
        "predicted_product": pred_prod,
        "routing_confidence": routing_conf,
        "router_ms": router_ms,
        "res": res,
        "val_errs": val_errs,
        "inspector_text": inspector_text,
        "technical_evidence": sanitized_tech,
        "overlay_uri": overlay_uri,
        "explanation_ms": round(exp_ms, 2),
    }


@router.post("/predict/auto", response_model=PredictV3AutoResponse)
async def predict_v3_auto(
    request: Request,
    file: UploadFile = File(..., description="Image file (PNG, JPEG, WebP)"),
    product_id: Optional[str] = Form(None, description="Must be omitted; supplying product_id is rejected"),
    principal: Principal = Depends(get_current_principal),
    db: AsyncSession = Depends(get_db),
):
    """Opt-in automatic product routing + S0_58 detection + Phase 9B explanation endpoint."""
    start_time = time.perf_counter()
    endpoint_name = "/v3/predict/auto"

    if not settings.ENABLE_V3_AUTO_ROUTE:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="v3_auto_route_disabled: Opt-in /v3/predict/auto is disabled by default.",
        )

    if product_id is not None and product_id.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Contradictory request: /v3/predict/auto does not accept a manual product_id.",
        )

    if file.content_type and not file.content_type.startswith("image/"):
        await log_usage_failure(
            db=db, user_id=principal.user.id, endpoint=endpoint_name,
            api_key_id=principal.api_key_id, latency_ms=0.0, status_label="error",
        )
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file format '{file.content_type}'. Must be an image.",
        )

    image_bytes = await _read_bounded_upload(file, settings.V3_MAX_UPLOAD_BYTES)
    if not image_bytes:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Empty image file provided.")

    await run_in_threadpool(_validate_image_bytes, image_bytes)

    try:
        adapter = await run_in_threadpool(get_s058_adapter)
        s1_router = await run_in_threadpool(get_s058_router, adapter)
    except V3GpuOwnershipError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
            headers={"Retry-After": str(settings.V3_RETRY_AFTER_SECONDS)},
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"S0_58 auto-routing artifacts unavailable: {exc}",
        )

    try:
        await _V3_QUEUE.acquire()
    except V3QueueFullError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
            headers={"Retry-After": str(settings.V3_RETRY_AFTER_SECONDS)},
        )
    except asyncio.CancelledError:
        raise HTTPException(status_code=499, detail="Request canceled before inference started.")

    slot_released_by_worker = False
    request_id = str(uuid.uuid4())
    charge_ref = f"v3_auto_charge:{request_id}"
    refund_ref = f"v3_auto_refund:{request_id}"
    required_credits = settings.PREDICT_CREDIT_COST
    charged = False

    try:
        if await request.is_disconnected():
            raise HTTPException(status_code=499, detail="Client disconnected before inference started.")

        new_balance = await consume_credits(
            db=db,
            user_id=principal.user.id,
            amount=required_credits,
            endpoint=endpoint_name,
            api_key_id=principal.api_key_id,
            latency_ms=0.0,
            reference=charge_ref,
        )
        charged = True

        worker_task = asyncio.create_task(
            run_in_threadpool(_run_v3_auto_sync, adapter, s1_router, image_bytes)
        )
        slot_released_by_worker = True
        worker_task.add_done_callback(lambda _t: _V3_QUEUE.release())
        out = await asyncio.shield(worker_task)
    except asyncio.CancelledError:
        if charged:
            def _on_disconnected_worker_done(t: asyncio.Task[Any]) -> None:
                refund_needed = False
                if not t.cancelled():
                    if t.exception() is not None:
                        refund_needed = True
                    else:
                        try:
                            if t.result().get("status") == "abstained":
                                refund_needed = True
                        except Exception:
                            refund_needed = True
                if refund_needed:
                    loop = t.get_loop()
                    if not loop.is_closed():
                        bg_task = loop.create_task(
                            _refund_after_disconnect(
                                user_id=principal.user.id,
                                amount=required_credits,
                                endpoint=endpoint_name,
                                refund_ref=refund_ref,
                                charge_ref=charge_ref,
                                api_key_id=principal.api_key_id,
                                latency_ms=round((time.perf_counter() - start_time) * 1000.0, 2),
                            )
                        )
                        _BACKGROUND_REFUND_TASKS.add(bg_task)
                        bg_task.add_done_callback(_BACKGROUND_REFUND_TASKS.discard)

            worker_task.add_done_callback(_on_disconnected_worker_done)
        raise
    except HTTPException:
        if not slot_released_by_worker:
            _V3_QUEUE.release()
        raise
    except Exception as exc:
        if not slot_released_by_worker:
            _V3_QUEUE.release()
        if charged:
            try:
                await refund_credits_once(
                    db=db,
                    user_id=principal.user.id,
                    amount=required_credits,
                    endpoint=endpoint_name,
                    refund_reference=refund_ref,
                    charge_reference=charge_ref,
                    api_key_id=principal.api_key_id,
                    latency_ms=round((time.perf_counter() - start_time) * 1000.0, 2),
                )
            except Exception as refund_exc:
                logger.error("Failed to refund credits for failed v3 auto request %s: %s", request_id, refund_exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"S0_58 auto-routed inference failed: {exc}",
        )

    total_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
    if out["status"] == "abstained":
        refunded_balance = await refund_credits_once(
            db=db,
            user_id=principal.user.id,
            amount=required_credits,
            endpoint=endpoint_name,
            refund_reference=refund_ref,
            charge_reference=charge_ref,
            api_key_id=principal.api_key_id,
            latency_ms=total_ms,
        )
        return PredictV3AutoResponse(
            prediction_id=request_id,
            status="abstained",
            abstain_reason=out["abstain_reason"],
            product_id=out["predicted_product"],
            routing_confidence=out["routing_confidence"],
            decision="abstained",
            explanation_valid=False,
            inspector_text=(
                f"Automatic routing abstained ({out['abstain_reason']}); no anomaly or normal verdict was issued. "
                "Select a supported product manually if appropriate."
            ),
            timings_ms={"router": out["router_ms"]},
            credits_consumed=0,
            credits_remaining=refunded_balance,
            latency_ms=total_ms,
        )

    res = out["res"]
    timings = {"router": out["router_ms"]}
    timings.update(res["timings_ms"])
    timings["explanation"] = out["explanation_ms"]

    return PredictV3AutoResponse(
        prediction_id=request_id,
        status="predicted",
        detector_id=res["detector_id"],
        product_id=out["predicted_product"],
        routing_confidence=out["routing_confidence"],
        score=res["score"],
        threshold=res["threshold"],
        signed_margin=res["score"] - res["threshold"],
        decision=res["decision"],
        explanation_valid=len(out["val_errs"]) == 0,
        explanation_validation_errors=out["val_errs"],
        inspector_text=out["inspector_text"],
        technical_evidence=out["technical_evidence"],
        overlay_mime="image/jpeg",
        anomaly_map_overlay=out["overlay_uri"],
        display_region_label="Display region (>=0.85 * peak): visual guide only, distinct from top-2008 scoring support and not a defect segmentation mask.",
        timings_ms=timings,
        credits_consumed=required_credits,
        credits_remaining=new_balance,
        latency_ms=total_ms,
    )
