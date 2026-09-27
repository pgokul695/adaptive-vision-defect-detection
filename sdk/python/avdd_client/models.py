"""Data models for AVDD Client SDK responses."""

from dataclasses import dataclass
from typing import List, Optional


@dataclass
class FusionImportanceWeights:
    """Feature importance weighting between localization CNN maps and global ViT attention context."""
    cnn_weight: float
    vit_weight: float


@dataclass
class ReasoningDetails:
    """Diagnostic reasoning and step-by-step evidence produced by multimodal LLM."""
    text: str
    source: str
    confidence: float
    severity: str
    steps: List[str]


@dataclass
class PredictResult:
    """Inspection prediction and explainability result."""
    prediction_id: str
    classification: str  # "anomaly" or "normal"
    confidence: float
    severity: str
    anomaly_score: float
    defect_type: Optional[str]
    defect_confidence: Optional[float]
    anomaly_map_overlay: str
    gradcam_overlay: str
    attention_overlay: str
    fusion_importance_weights: FusionImportanceWeights
    reasoning: Optional[ReasoningDetails]
    credits_consumed: int
    credits_remaining: int
    latency_ms: float
