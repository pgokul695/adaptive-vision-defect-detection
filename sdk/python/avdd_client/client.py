"""Synchronous and asynchronous client interface for AVDD API."""

from pathlib import Path
from typing import Optional, Union
import httpx

from .exceptions import (
    APIError,
    AuthenticationError,
    AVDDError,
    InsufficientCreditsError,
    ServerError,
    ValidationError,
)
from .models import FusionImportanceWeights, PredictResult, ReasoningDetails


class AVDDClient:
    """Client for interacting with the Adaptive Vision Defect Detection (AVDD) API.

    Usage:
        client = AVDDClient(api_key="avdd_live_...", base_url="http://localhost:8000")
        result = client.predict("sample_bottle.png", include_reasoning=True)
        print(result.classification, result.confidence, result.credits_remaining)
    """

    def __init__(
        self,
        api_key: str,
        base_url: str = "http://localhost:8000",
        timeout: float = 30.0,
    ) -> None:
        if not api_key:
            raise ValueError("API key must not be empty.")
        self.api_key = api_key.strip()
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._client = httpx.Client(
            base_url=self.base_url,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "User-Agent": "avdd-python-sdk/0.1.0",
            },
            timeout=self.timeout,
        )

    def close(self) -> None:
        """Close the underlying HTTP client session."""
        self._client.close()

    def __enter__(self) -> "AVDDClient":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def predict(
        self,
        image_path: Union[str, Path],
        include_reasoning: bool = True,
    ) -> PredictResult:
        """Upload an image file for defect inspection and optional Gemini diagnostic reasoning.

        Args:
            image_path: Path to the image file (PNG, JPEG, WebP).
            include_reasoning: Whether to include LLM reasoning synthesis (costs extra credits).

        Returns:
            PredictResult: Full structured defect prediction and explainability result.

        Raises:
            AuthenticationError: 401 Unauthorized (invalid or revoked API key).
            InsufficientCreditsError: 402 Payment Required (insufficient credits).
            ValidationError: 400 or 422 Bad Request.
            ServerError: 5xx Server Error.
            AVDDError: Any other client/network failure.
        """
        path = Path(image_path)
        if not path.is_file():
            raise FileNotFoundError(f"Inspection image file does not exist: {path}")

        # Guess MIME type
        ext = path.suffix.lower()
        mime_type = "image/png"
        if ext in (".jpg", ".jpeg"):
            mime_type = "image/jpeg"
        elif ext == ".webp":
            mime_type = "image/webp"

        with open(path, "rb") as f:
            files = {"file": (path.name, f, mime_type)}
            data = {"include_reasoning": "true" if include_reasoning else "false"}

            try:
                response = self._client.post(
                    "/v1/predict",
                    files=files,
                    data=data,
                )
            except httpx.RequestError as exc:
                raise AVDDError(f"HTTP network request failed: {exc}") from exc

        if response.status_code == 200:
            payload = response.json()
            fusion = payload.get("fusion_importance_weights", {})
            reasoning_raw = payload.get("reasoning")
            reasoning_obj = None
            if reasoning_raw:
                reasoning_obj = ReasoningDetails(
                    text=reasoning_raw.get("text", ""),
                    source=reasoning_raw.get("source", ""),
                    confidence=float(reasoning_raw.get("confidence", 0.0)),
                    severity=reasoning_raw.get("severity", ""),
                    steps=reasoning_raw.get("steps", []),
                )

            return PredictResult(
                prediction_id=payload.get("prediction_id", ""),
                classification=payload.get("class", ""),
                confidence=float(payload.get("confidence", 0.0)),
                severity=payload.get("severity", ""),
                anomaly_score=float(payload.get("anomaly_score", 0.0)),
                defect_type=payload.get("defect_type"),
                defect_confidence=(
                    float(payload["defect_confidence"])
                    if payload.get("defect_confidence") is not None
                    else None
                ),
                anomaly_map_overlay=payload.get("anomaly_map_overlay", ""),
                gradcam_overlay=payload.get("gradcam_overlay", ""),
                attention_overlay=payload.get("attention_overlay", ""),
                fusion_importance_weights=FusionImportanceWeights(
                    cnn_weight=float(fusion.get("cnn_weight", 0.45)),
                    vit_weight=float(fusion.get("vit_weight", 0.55)),
                ),
                reasoning=reasoning_obj,
                credits_consumed=int(payload.get("credits_consumed", 0)),
                credits_remaining=int(payload.get("credits_remaining", 0)),
                latency_ms=float(payload.get("latency_ms", 0.0)),
            )

        elif response.status_code == 401:
            try:
                detail = response.json().get("detail", "Invalid API key")
            except Exception:
                detail = response.text
            raise AuthenticationError(f"Authentication failed: {detail}")

        elif response.status_code == 402:
            try:
                body = response.json()
                detail = body.get("detail", {})
                if isinstance(detail, dict):
                    msg = detail.get("message", "Insufficient credits")
                    bal = detail.get("current_balance")
                    req = detail.get("required_credits")
                else:
                    msg = str(detail)
                    bal = None
                    req = None
            except Exception:
                msg = response.text
                bal = None
                req = None
            raise InsufficientCreditsError(
                message=msg,
                current_balance=bal,
                required_credits=req,
            )

        elif response.status_code in (400, 422):
            raise ValidationError(f"Request validation failed: {response.text}")

        elif response.status_code >= 500:
            raise ServerError(f"Server error ({response.status_code}): {response.text}")

        else:
            raise APIError(
                message=response.text,
                status_code=response.status_code,
                response_body=response.text,
            )
