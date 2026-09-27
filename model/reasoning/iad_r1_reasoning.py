"""IAD-R1 multimodal diagnostic reasoning entrypoint via Gemini API & Template Fallback."""

import logging
from typing import Any, Dict, Optional, Union

from PIL import Image

from model.reasoning.consistency import check_consistency
from model.reasoning.evidence import EvidencePackage
from model.reasoning.gemini_client import get_gemini_client
from model.reasoning.schema import ReasoningOutput
from model.reasoning.template_fallback import (
    generate_template_output,
    generate_template_reasoning,
)

logger = logging.getLogger(__name__)


def generate_reasoning(
    evidence: EvidencePackage,
    overlay_image: Optional[Image.Image] = None,
    config: Optional[Dict[str, Any]] = None,
    api_key: Optional[str] = None,
    force_fallback: bool = False,
) -> Dict[str, Any]:
    """Execute diagnostic reasoning generation with automated consistency validation and fallback.

    Flow:
    1. If force_fallback is True, immediately route to deterministic template generation.
    2. Format structured textual telemetry from evidence.
    3. Invoke Gemini client with overlay image and telemetry.
    4. Run check_consistency().
    5. If consistency fails, retry once with an explicit correction instruction.
    6. If it still fails, or on any API/network exception, fall back to template_fallback.

    Args:
        evidence: EvidencePackage containing telemetry from all pipeline stages.
        overlay_image: Optional PIL Image with anomaly heatmap blended on original input.
        config: Configuration dictionary (read from reasoning config block).
        api_key: Optional Gemini API key override (otherwise read from GEMINI_API_KEY env).
        force_fallback: If True, bypass Gemini API calls entirely and execute template fallback.

    Returns:
        Dict[str, Any] containing:
            - 'text': Natural language diagnostic explanation paragraph.
            - 'source': "gemini" or "template_fallback".
            - 'consistency_flag': Boolean indicating whether output passed consistency checks.
            - 'raw': ReasoningOutput Pydantic instance or None.
    """
    cfg = config or {}
    should_force = force_fallback or cfg.get("force_fallback", False)

    if should_force:
        logger.info("Executing forced template fallback reasoning.")
        template_text = generate_template_reasoning(evidence)
        template_raw = generate_template_output(evidence)
        return {
            "text": template_text,
            "source": "template_fallback",
            "consistency_flag": True,
            "raw": template_raw,
        }

    evidence_text = evidence.to_prompt_text()
    gemini_client = get_gemini_client(api_key=api_key)
    max_retries = int(cfg.get("max_retries", 1))

    # Primary attempt
    try:
        raw_output = gemini_client.generate(
            evidence_text=evidence_text,
            overlay_image=overlay_image,
            config=cfg,
        )

        is_consistent = check_consistency(raw_output, evidence)

        # Retry once if consistency failed
        if not is_consistent and max_retries > 0:
            logger.warning("Primary Gemini response failed consistency check. Executing single retry with correction...")
            correction = (
                f"CORRECTION REQUIRED: Your previous response was inconsistent with verified telemetry. "
                f"The correct verdict_class MUST be '{evidence.decision}'. "
            )
            if evidence.decision == "anomalous" and evidence.defect_type:
                correction += f"The verified defect_type is '{evidence.defect_type}'. Align your response strictly."

            raw_output = gemini_client.generate(
                evidence_text=evidence_text,
                overlay_image=overlay_image,
                config=cfg,
                system_instruction_addon=correction,
            )
            is_consistent = check_consistency(raw_output, evidence)

        if is_consistent:
            return {
                "text": raw_output.to_natural_language(),
                "source": "gemini",
                "consistency_flag": True,
                "raw": raw_output,
            }
        else:
            logger.warning("Gemini output remained inconsistent after retry. Reverting to template fallback.")
            template_text = generate_template_reasoning(evidence)
            return {
                "text": template_text,
                "source": "template_fallback",
                "consistency_flag": False,
                "raw": raw_output,
            }

    except Exception as e:
        logger.warning(
            f"Gemini reasoning generation encountered an exception ({type(e).__name__}: {e}). "
            f"Gracefully falling back to deterministic template generator."
        )
        template_text = generate_template_reasoning(evidence)
        template_raw = generate_template_output(evidence)
        return {
            "text": template_text,
            "source": "template_fallback",
            "consistency_flag": True,
            "raw": template_raw,
        }


# Backwards compatibility alias for the initial stub signature
def generate_anomaly_reasoning(*args, **kwargs) -> Dict[str, Any]:
    """Legacy alias redirecting to generate_reasoning."""
    raise NotImplementedError(
        "generate_anomaly_reasoning is deprecated. Use generate_reasoning(evidence, overlay_image, config) instead."
    )
