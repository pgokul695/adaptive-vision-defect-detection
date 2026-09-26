"""Explainability suite for dual-branch CNN and Vision Transformer interpretations."""

from model.explainability.attention_rollout import (
    AttentionRolloutResult,
    compute_attention_rollout,
)
from model.explainability.fusion_importance import (
    FusionImportanceResult,
    compute_fusion_importance,
)
from model.explainability.gradcam import (
    GradCAMResult,
    compute_gradcam,
)

__all__ = [
    "compute_gradcam",
    "GradCAMResult",
    "compute_attention_rollout",
    "AttentionRolloutResult",
    "compute_fusion_importance",
    "FusionImportanceResult",
]
