"""Phase 7A: Deterministic plain-language renderer and factual/hallucination validator."""
from __future__ import annotations

import re
from typing import Any, Dict, List


FORBIDDEN_DEFECT_LABELS = (
    "crack", "scratch", "dent", "hole", "contamination", "broken", "rust", "stain",
    "corrosion", "chip", "tear", "burn", "manufacturing fault", "tool wear",
)
FORBIDDEN_CAUSAL_PHRASES = (
    "caused by", "due to manufacturing", "attention proved", "proves that",
    "repair", "replace part", "severity: high", "severity: critical", "passed inspection", "failed inspection",
)
FORBIDDEN_MODEL_CONFUSION = ("p0 bank", "patchcore", "p0 threshold")


def render_deterministic_explanation(rec: Dict[str, Any]) -> str:
    """Render a grounded, uncertainty-preserving plain-language explanation from evidence record."""
    reg = rec["strongest_region_orig_coords"]
    br = rec["scale2_branch_evidence"]
    gt = rec["gate_weights_summary"]
    iv = rec["intervention_effects"]
    reg_desc = (
        f"diffuse high-score region covering {reg['area_frac_above_85pct']*100:.1f}% of pixels"
        if reg["is_diffuse"]
        else f"box [{reg['bbox_xyxy'][0]}, {reg['bbox_xyxy'][1]}, {reg['bbox_xyxy'][2]}, {reg['bbox_xyxy'][3]}] (peak at ({reg['peak_xy'][0]}, {reg['peak_xy'][1]}))"
    )
    return (
        f"Model {rec['model_id']} on {rec['product']} ({rec['source_id']}) produced raw anomaly score "
        f"{rec['anomaly_score']:.4f} (no frozen operating threshold applied). "
        f"The strongest response is located at {reg_desc} in original image coordinates. "
        f"At scale 2, peak normalized branch distances are CNN={br['d_cnn_s2_peak']:.4f} and Swin={br['d_swin_s2_peak']:.4f}; "
        f"the scale-2 gate assigned mean CNN weight {gt['alpha_in_predicted_region_mean']:.4f} inside the predicted region "
        f"versus {gt['alpha_rest_of_image_mean']:.4f} elsewhere (1.0=CNN, 0.0=Swin). "
        f"Replacing the adaptive gate with its training-normal mean changed the image score by "
        f"{iv['score_delta_mean_minus_model']:+.4f} ({iv['direction_mean']}), while shuffling gate maps across sources "
        f"changed the score by {iv['score_delta_shuffled_minus_model']:+.4f} ({iv['direction_shuffled']}). "
        f"True defect type, physical root cause, and ground-truth localization accuracy are unavailable without a ground-truth mask."
    )


def _collect_allowed_numbers(obj: Any, out: List[float]) -> None:
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        out.append(float(obj))
    elif isinstance(obj, dict):
        for v in obj.values():
            _collect_allowed_numbers(v, out)
    elif isinstance(obj, list):
        for v in obj:
            _collect_allowed_numbers(v, out)


def validate_explanation_against_evidence(text: str, rec: Dict[str, Any]) -> List[str]:
    """Return list of factual/hallucination violations (empty list = valid)."""
    errors: List[str] = []
    low = text.lower()

    for lbl in FORBIDDEN_DEFECT_LABELS:
        if re.search(rf"\b{re.escape(lbl)}\b", low):
            errors.append(f"Invented defect label: '{lbl}'")
    for cp in FORBIDDEN_CAUSAL_PHRASES:
        if cp in low:
            errors.append(f"Unsupported causal/severity claim: '{cp}'")
    for mc in FORBIDDEN_MODEL_CONFUSION:
        if mc in low:
            errors.append(f"Model confusion with P0: '{mc}'")

    # Check direction consistency for mean-gate intervention
    iv = rec["intervention_effects"]
    d_mean = float(iv["score_delta_mean_minus_model"])
    if "mean" in low and "increased" in low and d_mean < -1e-3 and "decreased" not in low:
        errors.append(f"Reversed mean-gate intervention direction (delta={d_mean:+.4f}, text claimed increased)")
    if "mean" in low and "decreased" in low and d_mean > 1e-3 and "increased" not in low:
        errors.append(f"Reversed mean-gate intervention direction (delta={d_mean:+.4f}, text claimed decreased)")

    # Check numeric grounding (ignore standard constants 0.0, 1.0, 2, 100.0)
    allowed: List[float] = [0.0, 1.0, 2.0, 100.0]
    _collect_allowed_numbers(rec, allowed)
    # Also allow percentage forms (x * 100)
    allowed.extend([v * 100.0 for v in list(allowed)])
    for m in re.finditer(r"(?<![A-Za-z0-9_/:.-])[+-]?\d+(?:\.\d+)?(?![A-Za-z0-9_/:]|(?:\.[A-Za-z0-9]))", text):
        val = float(m.group(0))
        if not any(abs(val - a) <= max(0.01, 0.005 * abs(a)) for a in allowed):
            errors.append(f"Ungrounded number in explanation: {m.group(0)}")

    return errors
