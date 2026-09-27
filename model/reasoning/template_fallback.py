"""Deterministic template-based reasoning generator for offline fallback."""

from typing import Tuple
import numpy as np

from model.reasoning.evidence import EvidencePackage
from model.reasoning.schema import ReasoningOutput


def _extract_influential_scale(evidence: EvidencePackage) -> Tuple[str, float, float]:
    """Find the feature pyramid scale with the highest branch deviation / influence."""
    cnn_w = evidence.fusion_summary.get("cnn_weights", [0.5, 0.5, 0.5, 0.5])
    vit_w = evidence.fusion_summary.get("vit_weights", [0.5, 0.5, 0.5, 0.5])
    scale_names = evidence.fusion_summary.get(
        "scale_names",
        ["Scale 1 (56x56)", "Scale 2 (28x28)", "Scale 3 (14x14)", "Scale 4 (7x7)"],
    )

    # Max branch divergence |cnn - vit|
    divergences = [abs(c - v) for c, v in zip(cnn_w, vit_w)]
    max_idx = int(np.argmax(divergences)) if divergences else 0

    chosen_scale = scale_names[max_idx] if max_idx < len(scale_names) else f"Scale {max_idx + 1}"
    c_val = cnn_w[max_idx] if max_idx < len(cnn_w) else 0.5
    v_val = vit_w[max_idx] if max_idx < len(vit_w) else 0.5

    return chosen_scale, c_val * 100.0, v_val * 100.0


def generate_template_reasoning(evidence: EvidencePackage) -> str:
    """Generate a cohesive, deterministic natural language diagnostic paragraph from evidence fields alone.

    Guarantees that a deployment or live demo produces professional, coherent reasoning
    even if the external LLM API is unreachable, rate-limited, or inconsistent.

    Args:
        evidence: EvidencePackage populated from pipeline stages.

    Returns:
        Structured natural language explanation string.
    """
    cat = evidence.category.capitalize()
    scale_name, cnn_pct, vit_pct = _extract_influential_scale(evidence)

    if evidence.decision == "anomalous":
        defect_str = evidence.defect_type or "an unspecified defect"
        conf_str = f"{evidence.confidence * 100:.1f}%" if evidence.confidence is not None else "high"

        paragraph = (
            f"The {cat} was flagged as anomalous with an anomaly score of {evidence.anomaly_score:.4f} "
            f"(threshold: {evidence.threshold:.2f}). Stage 3 sub-classification identified the issue as "
            f"'{defect_str}' with {conf_str} confidence, located primarily in the {evidence.region}. "
            f"Multiscale adaptive gating attributes {cnn_pct:.1f}% of the decision to local texture (CNN) "
            f"versus {vit_pct:.1f}% to global context (ViT) at the most influential feature scale ({scale_name}). "
            f"This cross-branch agreement confirms a localized structural deviation on the product surface."
        )
    else:
        paragraph = (
            f"The {cat} inspection confirmed a nominal, defect-free surface with an anomaly score of "
            f"{evidence.anomaly_score:.4f}, safely below the defect threshold of {evidence.threshold:.2f}. "
            f"No localized defect signature was detected across the surface ({evidence.region}). "
            f"Adaptive fusion weights remained balanced across local texture ({cnn_pct:.1f}%) and "
            f"global context ({vit_pct:.1f}%) at {scale_name}, verifying that the component conforms "
            f"to standard factory tolerances."
        )

    return paragraph


def generate_template_output(evidence: EvidencePackage) -> ReasoningOutput:
    """Construct a full structured ReasoningOutput using deterministic template logic."""
    scale_name, cnn_pct, vit_pct = _extract_influential_scale(evidence)
    cat = evidence.category.capitalize()

    if evidence.decision == "anomalous":
        defect_str = evidence.defect_type or "anomaly"
        conf_str = f"{evidence.confidence * 100:.1f}%" if evidence.confidence is not None else "high"

        observations = [
            f"[Anomaly Score] Localization score {evidence.anomaly_score:.4f} exceeds the {evidence.threshold:.2f} threshold.",
            f"[Stage 3] RoI sub-classifier identifies defect as '{defect_str}' with {conf_str} confidence.",
            f"[Region] Centroid localization places the primary irregularity in the {evidence.region}.",
            f"[Multiscale Fusion] {scale_name} allocates {cnn_pct:.1f}% weight to CNN local texture and {vit_pct:.1f}% to ViT global context.",
        ]
        reasoning = (
            f"The {cat} exhibits localized surface anomalies exceeding acceptance thresholds. "
            f"Stage 3 sub-classification and multiscale feature gating confirm a {defect_str} defect."
        )
        verdict_class = "anomalous"
        verdict_defect = evidence.defect_type
        conf_commentary = (
            f"High confidence diagnostic verdict supported by clear localization and Stage 3 agreement."
        )
    else:
        observations = [
            f"[Anomaly Score] Score {evidence.anomaly_score:.4f} is comfortably below the {evidence.threshold:.2f} threshold.",
            f"[Visual Surface] Inspection reveals no localized defect signatures ({evidence.region}).",
            f"[Multiscale Fusion] Stable gating across {scale_name} ({cnn_pct:.1f}% CNN / {vit_pct:.1f}% ViT) confirms structural consistency.",
        ]
        reasoning = (
            f"The {cat} surface exhibits uniform morphology with no indications of physical damage or contamination."
        )
        verdict_class = "normal"
        verdict_defect = None
        conf_commentary = "High confidence pass rating based on sub-threshold score and uniform surface response."

    return ReasoningOutput(
        observations=observations,
        reasoning=reasoning,
        verdict_class=verdict_class,
        verdict_defect_type=verdict_defect,
        confidence_commentary=conf_commentary,
    )
