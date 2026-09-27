"""Consistency verification between Gemini reasoning output and pipeline telemetry."""

import logging
from typing import Optional

from model.reasoning.evidence import EvidencePackage
from model.reasoning.schema import ReasoningOutput

logger = logging.getLogger(__name__)


def check_consistency(output: ReasoningOutput, evidence: EvidencePackage) -> bool:
    """Validate that Gemini's reasoning output adheres strictly to the pipeline's findings.

    Rules:
    1. verdict_class must match evidence.decision exactly ("anomalous" vs "normal").
    2. If evidence has a defect_type (from Stage 3), output.verdict_defect_type must match
       it (case-insensitive substring or normalized match).
    3. If evidence is "normal", output.verdict_defect_type must be None or an equivalent empty/normal string.

    Args:
        output: Structured ReasoningOutput from Gemini.
        evidence: EvidencePackage representing ground truth pipeline telemetry.

    Returns:
        True if reasoning output is consistent with pipeline evidence, False otherwise.
    """
    if output is None or evidence is None:
        logger.warning("Consistency check failed: None output or evidence provided.")
        return False

    # 1. Check verdict_class match
    if output.verdict_class.strip().lower() != evidence.decision.strip().lower():
        logger.warning(
            f"Consistency mismatch on verdict_class: reasoning='{output.verdict_class}' "
            f"vs evidence='{evidence.decision}'."
        )
        return False

    # 2. Check defect_type match when anomalous
    if evidence.decision == "anomalous":
        if evidence.defect_type:
            if not output.verdict_defect_type:
                logger.warning(
                    f"Consistency mismatch: evidence specifies defect '{evidence.defect_type}', "
                    f"but reasoning output has None."
                )
                return False

            ev_norm = evidence.defect_type.lower().replace("_", " ").strip()
            out_norm = output.verdict_defect_type.lower().replace("_", " ").strip()

            # Flexible substring / equality match
            if ev_norm not in out_norm and out_norm not in ev_norm:
                logger.warning(
                    f"Consistency mismatch on defect_type: reasoning='{output.verdict_defect_type}' "
                    f"vs evidence='{evidence.defect_type}'."
                )
                return False

    # 3. Check when normal
    elif evidence.decision == "normal":
        if output.verdict_defect_type:
            norm_val = output.verdict_defect_type.lower().strip()
            if norm_val not in ("", "none", "null", "normal", "good", "nominal"):
                logger.warning(
                    f"Consistency mismatch: evidence is normal, but reasoning reported defect '{output.verdict_defect_type}'."
                )
                return False

    return True
