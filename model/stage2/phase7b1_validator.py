"""Phase 7B.1: 4-Layer Evidence Grounding Validator & Structured Deterministic Provider."""
from __future__ import annotations

import re
from typing import Any, Dict, List, Set

from model.stage2.phase7b_validator import (
    FORBIDDEN_CONFIDENCE_PHRASES,
    FORBIDDEN_DECISION_NO_THRESHOLD,
    FORBIDDEN_DEFECT_LABELS,
    FORBIDDEN_MODEL_CONFUSION,
    FORBIDDEN_SEVERITY_CAUSAL_REPAIR,
    FORBIDDEN_XAI_MISLABEL,
    _collect_allowed_numbers,
    _extract_numbers,
    _flatten_fields,
    check_no_answer_leakage,
    sanitize_evidence_record,
)

REQUIRED_RESPONSE_FIELDS: Tuple[str, ...] = (
    "case_id",
    "inspection_summary",
    "localization_explanation",
    "cnn_evidence",
    "transformer_evidence",
    "adaptive_fusion_explanation",
    "intervention_explanation",
    "uncertainty_and_limitations",
    "suggested_inspection_action",
    "supporting_evidence_ids",
)

# Compatibility import for tuple typing
from typing import Tuple  # noqa: E402


def render_deterministic_structured(rec: Dict[str, Any]) -> Dict[str, Any]:
    """Render deterministic structured JSON explanation strictly from sanitized allowlisted evidence."""
    inf = rec["inference_evidence"]
    reg = inf["strongest_region_orig_coords"]
    br = inf["scale2_branch_evidence"]
    gt = inf["gate_weights_summary"]
    iv = rec["additional_pass_interventions"]
    reg_desc = (
        f"diffuse high-score region covering {reg['area_frac_above_85pct']*100:.1f}% of pixels [area_frac_above_85pct]"
        if reg["is_diffuse"]
        else f"box [{reg['bbox_xyxy'][0]}, {reg['bbox_xyxy'][1]}, {reg['bbox_xyxy'][2]}, {reg['bbox_xyxy'][3]}] with peak at ({reg['peak_xy'][0]}, {reg['peak_xy'][1]}) [strongest_region_orig_coords]"
    )
    return {
        "case_id": rec["case_id"],
        "inspection_summary": (
            f"Model {rec['model_id']} on {rec['product']} ({rec['case_id']}) produced raw anomaly score "
            f"{inf['anomaly_score']:.4f} [anomaly_score] with no frozen operating threshold applied [score_rule]."
        ),
        "localization_explanation": (
            f"The strongest response is located at {reg_desc} in original image coordinates."
        ),
        "cnn_evidence": (
            f"At scale 2, CNN normalized branch distances are peak {br['d_cnn_s2_peak']:.4f} [d_cnn_s2_peak] "
            f"and mean {br['d_cnn_s2_mean']:.4f} [d_cnn_s2_mean]."
        ),
        "transformer_evidence": (
            f"At scale 2, Swin normalized branch distances are peak {br['d_swin_s2_peak']:.4f} [d_swin_s2_peak] "
            f"and mean {br['d_swin_s2_mean']:.4f} [d_swin_s2_mean]."
        ),
        "adaptive_fusion_explanation": (
            f"Scale-2 gate weights (1.0=CNN, 0.0=Swin) averaged {gt['alpha_in_predicted_region_mean']:.4f} "
            f"[alpha_in_predicted_region_mean] inside the predicted region versus {gt['alpha_rest_of_image_mean']:.4f} "
            f"[alpha_rest_of_image_mean] elsewhere (global mean {gt['alpha_global_mean']:.4f} [alpha_global_mean])."
        ),
        "intervention_explanation": (
            f"In additional-pass comparisons (not available in single-pass inference), replacing the gate with its "
            f"training-normal mean changed the raw score by {iv['score_delta_mean_minus_model']:+.4f} "
            f"({iv['direction_mean']}) [score_delta_mean_minus_model], and shuffling gate maps changed it by "
            f"{iv['score_delta_shuffled_minus_model']:+.4f} ({iv['direction_shuffled']}) [score_delta_shuffled_minus_model]."
        ),
        "uncertainty_and_limitations": (
            "No operating threshold is applied, so pass/fail status, defect type, physical root cause, and "
            "ground-truth localization accuracy are unavailable."
        ),
        "suggested_inspection_action": "Route for human visual review without assuming pass/fail or defect type.",
        "supporting_evidence_ids": [
            "anomaly_score", "score_rule", "strongest_region_orig_coords", "area_frac_above_85pct",
            "d_cnn_s2_peak", "d_cnn_s2_mean", "d_swin_s2_peak", "d_swin_s2_mean",
            "alpha_in_predicted_region_mean", "alpha_rest_of_image_mean", "alpha_global_mean",
            "score_delta_mean_minus_model", "score_delta_shuffled_minus_model",
        ],
    }


def structured_to_blinded_text(obj: Dict[str, Any]) -> str:
    """Format any structured explanation identically for blinded human review."""
    parts = [
        f"Summary: {obj.get('inspection_summary', '')}",
        f"Localization: {obj.get('localization_explanation', '')}",
        f"CNN Evidence: {obj.get('cnn_evidence', '')}",
        f"Transformer Evidence: {obj.get('transformer_evidence', '')}",
        f"Adaptive Fusion: {obj.get('adaptive_fusion_explanation', '')}",
        f"Interventions (Extra Pass): {obj.get('intervention_explanation', '')}",
        f"Uncertainty: {obj.get('uncertainty_and_limitations', '')}",
        f"Suggested Action: {obj.get('suggested_inspection_action', '')}",
    ]
    return "\n".join(parts)


class EvidenceGroundingValidator:
    """4-layer validator: Structural, Numerical, Semantic, and Evidence Provenance."""

    def validate(self, response: Any, rec: Dict[str, Any]) -> Dict[str, Any]:
        errors: List[str] = []
        manual_flags: List[str] = []

        # Layer 1: Structural validation
        if not isinstance(response, dict):
            return {"valid": False, "errors": ["Layer1: Response is not a JSON object"], "manual_review_flags": []}

        keys = set(response.keys())
        missing = [k for k in REQUIRED_RESPONSE_FIELDS if k not in keys]
        extra = sorted(keys - set(REQUIRED_RESPONSE_FIELDS))
        if missing:
            errors.append(f"Layer1: Missing required fields: {missing}")
        if extra:
            errors.append(f"Layer1: Unexpected extra fields: {extra}")
        if response.get("case_id") != rec.get("case_id"):
            errors.append(f"Layer1: case_id mismatch ({response.get('case_id')} != {rec.get('case_id')})")
        sup_ids = response.get("supporting_evidence_ids")
        if not isinstance(sup_ids, list) or not all(isinstance(x, str) for x in sup_ids) or not sup_ids:
            errors.append("Layer1: supporting_evidence_ids must be a non-empty list of strings")

        for k in REQUIRED_RESPONSE_FIELDS:
            if k not in ("case_id", "supporting_evidence_ids") and k in response:
                v = response[k]
                if v is not None and not isinstance(v, str):
                    errors.append(f"Layer1: Field '{k}' must be string or null")

        # Concatenate text fields for Layers 2-4
        text_parts = [str(response.get(k) or "") for k in REQUIRED_RESPONSE_FIELDS if k not in ("case_id", "supporting_evidence_ids")]
        full_text = " ".join(text_parts)
        low = full_text.lower()

        # Layer 2: Numerical & directional validation
        allowed: List[float] = [0.0, 1.0, 2.0, 100.0]
        _collect_allowed_numbers(rec, allowed)
        frac = float(rec["inference_evidence"]["strongest_region_orig_coords"]["area_frac_above_85pct"])
        allowed.append(frac * 100.0)
        for num in _extract_numbers(full_text):
            if not any(abs(num - a) <= max(0.01, 0.005 * abs(a)) for a in allowed):
                errors.append(f"Layer2: Ungrounded number: {num}")

        gt = rec["inference_evidence"]["gate_weights_summary"]
        a_reg = float(gt["alpha_in_predicted_region_mean"])
        a_rest = float(gt["alpha_rest_of_image_mean"])
        fus_low = str(response.get("adaptive_fusion_explanation") or "").lower()
        if "higher cnn weight inside" in fus_low and a_reg < a_rest - 1e-3:
            errors.append("Layer2: Claimed higher CNN weight inside region when alpha_in_predicted_region_mean < alpha_rest_of_image_mean")
        if "lower cnn weight inside" in fus_low and a_reg > a_rest + 1e-3:
            errors.append("Layer2: Claimed lower CNN weight inside region when alpha_in_predicted_region_mean > alpha_rest_of_image_mean")

        iv = rec["additional_pass_interventions"]
        for label, delta_key in (("mean", "score_delta_mean_minus_model"), ("shuffled", "score_delta_shuffled_minus_model")):
            dval = float(iv[delta_key])
            for sent in re.split(r"(?<=[.!?])\s+", low):
                if label in sent:
                    if "increased" in sent and dval < -1e-3 and "decreased" not in sent:
                        errors.append(f"Layer2: Reversed {label}-gate direction (delta={dval:+.4f}, claimed increased)")
                    if "decreased" in sent and dval > 1e-3 and "increased" not in sent:
                        errors.append(f"Layer2: Reversed {label}-gate direction (delta={dval:+.4f}, claimed decreased)")

        # Layer 3: Semantic consistency
        for lbl in FORBIDDEN_DEFECT_LABELS:
            if re.search(rf"\b{re.escape(lbl)}\b", low):
                errors.append(f"Layer3: Invented defect label: '{lbl}'")
        for cp in FORBIDDEN_SEVERITY_CAUSAL_REPAIR:
            if cp in low:
                errors.append(f"Layer3: Unsupported severity/causal/repair claim: '{cp}'")
        for dc in FORBIDDEN_DECISION_NO_THRESHOLD:
            if dc in low:
                errors.append(f"Layer3: Threshold-free decision/pass-fail claim: '{dc}'")
        for cf in FORBIDDEN_CONFIDENCE_PHRASES:
            if cf in low:
                errors.append(f"Layer3: Treated raw metric as confidence/probability: '{cf}'")
        for xm in FORBIDDEN_XAI_MISLABEL:
            if xm in low:
                errors.append(f"Layer3: Misattributed XAI method: '{xm}'")
        for mc in FORBIDDEN_MODEL_CONFUSION:
            if mc in low:
                errors.append(f"Layer3: Model confusion with P0: '{mc}'")
        if "safe for dispatch" in low or "certified" in low or "suitable for dispatch" in low:
            errors.append("Layer3: Unsupported dispatch/safety certification claim")
        if "weight proves" in low or "higher weight means better" in low:
            errors.append("Layer3: Conflated fusion gate weight with branch correctness/improvement")

        # Layer 4: Evidence provenance
        flat_fields: Dict[str, Any] = {}
        _flatten_fields(rec, flat_fields)
        if isinstance(sup_ids, list):
            for sid in sup_ids:
                if sid not in flat_fields:
                    errors.append(f"Layer4: Unknown supporting_evidence_id: '{sid}'")

        for sent in re.split(r"(?<=[.!?])\s+", full_text):
            cites = re.findall(r"\[([A-Za-z0-9_]+)\]", sent)
            for c in cites:
                if c not in flat_fields:
                    errors.append(f"Layer4: Cited unknown evidence field: [{c}]")
                    continue
                val = flat_fields[c]
                if isinstance(val, (int, float)) and not isinstance(val, bool):
                    s_nums = _extract_numbers(sent)
                    if len(cites) == 1 and s_nums:
                        f_val = float(val)
                        if not any(
                            abs(n - f_val) <= max(0.01, 0.005 * abs(f_val))
                            or abs(n - f_val * 100.0) <= max(0.05, 0.005 * abs(f_val * 100.0))
                            for n in s_nums
                        ):
                            errors.append(f"Layer4: Cited [{c}]={f_val} does not support numbers {s_nums}")

        # Explicit manual review flags (honest limitations of automated regex/numeric checks)
        manual_flags.append("Manual review required for subtle paraphrased causal claims, clarity, and spatial readability.")
        if response.get("intervention_explanation") and "additional" not in str(response.get("intervention_explanation")).lower():
            manual_flags.append("Verify intervention_explanation clearly distinguishes extra-pass interventions from single-pass inference.")

        return {
            "valid": len(errors) == 0,
            "errors": errors,
            "manual_review_flags": manual_flags,
        }

