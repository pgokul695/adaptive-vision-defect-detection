"""Phase 3 Universal Category-Conditioned Stage 2 Anomaly Detection package."""

from model.stage2.architectures import (
    ARCHITECTURE_REGISTRY,
    UniversalStage2Model,
    build_stage2_variant,
)
from model.stage2.conditioning import (
    CategoryEmbeddingModule,
    CategoryResidualAdapter,
    FiLMBlock,
    UnknownCategoryError,
)

__all__ = [
    "ARCHITECTURE_REGISTRY",
    "UniversalStage2Model",
    "build_stage2_variant",
    "CategoryEmbeddingModule",
    "CategoryResidualAdapter",
    "FiLMBlock",
    "UnknownCategoryError",
]

