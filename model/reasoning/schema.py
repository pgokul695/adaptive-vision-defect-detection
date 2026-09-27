"""Structured output schema for multimodal diagnostic reasoning."""

from typing import List, Literal, Optional
from pydantic import BaseModel, Field


class ReasoningOutput(BaseModel):
    """Structured diagnostic reasoning payload produced by Gemini or template fallback.

    Grounded directly in pipeline telemetry (localization score, Stage 3 defect classifier,
    multiscale fusion gate weights, and spatial region phrase).
    """

    observations: List[str] = Field(
        ...,
        description=(
            "List of factual observations grounded directly in specific evidence fields or visual inspection. "
            "Each observation must cite the evidence source it derives from (e.g. '[Anomaly Score]', '[Stage 3]', "
            "'[Multiscale Fusion]', or '[Visual Overlay]')."
        ),
    )
    reasoning: str = Field(
        ...,
        description="Cohesive diagnostic paragraph logically connecting the observations to the final verdict.",
    )
    verdict_class: Literal["anomalous", "normal"] = Field(
        ...,
        description="Final inspection verdict class ('anomalous' or 'normal').",
    )
    verdict_defect_type: Optional[str] = Field(
        default=None,
        description="Specific defect type name if anomalous (e.g., 'broken_large', 'contamination'), or None if normal.",
    )
    confidence_commentary: str = Field(
        ...,
        description="Assessment of overall pipeline confidence, cross-branch evidence agreement, and certainty.",
    )

    def to_natural_language(self) -> str:
        """Compose the structured fields into a fluid, human-readable natural language diagnostic paragraph."""
        obs_text = " ".join(self.observations)
        defect_part = f" identified as '{self.verdict_defect_type}'" if self.verdict_defect_type else ""
        verdict_statement = f"Final Verdict: {self.verdict_class.upper()}{defect_part}."

        paragraph = f"{verdict_statement} {self.reasoning} {self.confidence_commentary} Key Findings: {obs_text}"
        return paragraph
