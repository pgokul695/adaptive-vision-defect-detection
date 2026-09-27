"""Adaptive Vision Defect Detection (AVDD) Python SDK."""

from .client import AVDDClient
from .exceptions import (
    APIError,
    AuthenticationError,
    AVDDError,
    InsufficientCreditsError,
    ServerError,
    ValidationError,
)
from .models import (
    FusionImportanceWeights,
    PredictResult,
    ReasoningDetails,
)

__version__ = "0.1.0"
__all__ = [
    "AVDDClient",
    "PredictResult",
    "FusionImportanceWeights",
    "ReasoningDetails",
    "AVDDError",
    "AuthenticationError",
    "InsufficientCreditsError",
    "ValidationError",
    "ServerError",
    "APIError",
]
