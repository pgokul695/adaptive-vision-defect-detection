"""Multimodal reasoning explanation module using Gemini API & Template Fallback."""

from model.reasoning.consistency import check_consistency
from model.reasoning.evidence import (
    EvidencePackage,
    build_evidence,
    compute_region_phrase,
    render_overlay_image,
)
from model.reasoning.gemini_client import GeminiClient, get_gemini_client
from model.reasoning.iad_r1_reasoning import generate_reasoning
from model.reasoning.schema import ReasoningOutput
from model.reasoning.template_fallback import (
    generate_template_output,
    generate_template_reasoning,
)

__all__ = [
    "generate_reasoning",
    "EvidencePackage",
    "build_evidence",
    "compute_region_phrase",
    "render_overlay_image",
    "ReasoningOutput",
    "GeminiClient",
    "get_gemini_client",
    "check_consistency",
    "generate_template_reasoning",
    "generate_template_output",
]
