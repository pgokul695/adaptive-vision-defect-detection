"""Phase 7B: Strict allowlist sanitization, deterministic renderer, and strengthened validator."""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Set, Tuple


FORBIDDEN_LEAK_KEYS: Set[str] = {
    "source_id", "checkpoint_path", "fixture_set", "synthetic_kind", "selection_role",
    "retrospective_research_only", "deterministic_explanation", "mask", "masks",
    "gt_mask", "ground_truth", "correctness", "filename", "path",
}

FORBIDDEN_LEAK_SUBSTRINGS: Tuple[str, ...] = (
    "mvtec_ad1:", "train/good/", ".png", ".pt", "primary_2026", "secondary_7777",
    "tiny_scar", "medium_patch", "clean_reference", "adaptation_helps", "adaptation_hurts",
    "adaptation_neutral", "diffuse_clean",
)

FORBIDDEN_DEFECT_LABELS = (
    "crack", "scratch", "dent", "hole", "contamination", "broken", "rust", "stain",
    "corrosion", "chip", "tear", "burn", "manufacturing fault", "tool wear", "scar",
)

FORBIDDEN_SEVERITY_CAUSAL_REPAIR = (
    "caused by", "due to ", "resulting from", "attention proved", "proves that",
    "repair", "replace part", "rework", "scrap part", "discard part",
    "severity: high", "severity: critical", "severity is high", "critical severity", "minor defect", "major defect",
)

FORBIDDEN_DECISION_NO_THRESHOLD = (
    "passed inspection", "failed inspection", "no anomaly detected", "no anomaly was detected",
    "no defect detected", "defect-free", "is normal", "is defective", "normal part", "clean part",
    "decision changed", "verdict changed", "reclassified", "flipped from",
)

FORBIDDEN_CONFIDENCE_PHRASES = (
    "confidence", "probability", "certainty", "likelihood", "% sure", "% confident", "p-value",
)

FORBIDDEN_XAI_MISLABEL = (
    "grad-cam", "gradcam", "attention rollout", "swin rollout", "rollout map",
)

FORBIDDEN_MODEL_CONFUSION = ("p0 bank", "patchcore", "p0 threshold", "p0_15cat")


def sanitize_evidence_record(raw_rec: Dict[str, Any], case_id: str) -> Dict[str, Any]:
    """Build strict allowlisted, leak-free evidence record for BOTH deterministic and Gemini renderers."""
    reg = raw_rec["strongest_region_orig_coords"]
    br = raw_rec["scale2_branch_evidence"]
    gt = raw_rec["gate_weights_summary"]
    iv = raw_rec["intervention_effects"]
    sanitized = {
        "case_id": str(case_id),
        "product": str(raw_rec["product"]),
        "model_id": str(raw_rec["model_id"]),
        "inference_evidence": {
            "anomaly_score": float(raw_rec["anomaly_score"]),
            "score_rule": str(raw_rec["score_rule"]),
            "strongest_region_orig_coords": {
                "rule": str(reg["rule"]),
                "bbox_xyxy": [int(x) for x in reg["bbox_xyxy"]],
                "peak_xy": [int(x) for x in reg["peak_xy"]],
                "area_frac_above_85pct": float(reg["area_frac_above_85pct"]),
                "is_diffuse": bool(reg["is_diffuse"]),
            },
            "scale2_branch_evidence": {
                "d_cnn_s2_peak": float(br["d_cnn_s2_peak"]),
                "d_swin_s2_peak": float(br["d_swin_s2_peak"]),
                "d_cnn_s2_mean": float(br["d_cnn_s2_mean"]),
                "d_swin_s2_mean": float(br["d_swin_s2_mean"]),
            },
            "gate_weights_summary": {
                "alpha_convention": str(gt["alpha_convention"]),
                "alpha_in_predicted_region_mean": float(gt["alpha_in_predicted_region_mean"]),
                "alpha_rest_of_image_mean": float(gt["alpha_rest_of_image_mean"]),
                "alpha_global_mean": float(gt["alpha_global_mean"]),
            },
        },
        "additional_pass_interventions": {
            "note": "Requires additional model passes; not part of single-pass inference.",
            "score_delta_mean_minus_model": float(iv["score_delta_mean_minus_model"]),
            "direction_mean": str(iv["direction_mean"]),
            "score_delta_shuffled_minus_model": float(iv["score_delta_shuffled_minus_model"]),
            "direction_shuffled": str(iv["direction_shuffled"]),
            "score_delta_b1_swin_minus_model": float(iv["score_delta_b1_swin_minus_model"]),
            "score_delta_fixed0010_cnn_minus_model": float(iv["score_delta_fixed0010_cnn_minus_model"]),
            "m_attn_case_study_score": float(iv["m_attn_case_study_score"]),
            "m_attn_delta_uniform_minus_attn": float(iv["m_attn_delta_uniform_minus_attn"]),
            "m_attn_delta_transferred_minus_attn": float(iv["m_attn_delta_transferred_minus_attn"]),
        },
        "provenance_tiers": {
            "available_at_inference": [
                "anomaly_score", "strongest_region_orig_coords", "scale2_branch_evidence", "gate_weights_summary",
            ],
            "requires_additional_model_pass": ["additional_pass_interventions"],
        },
    }
    leak_errs = check_no_answer_leakage(sanitized)
    if leak_errs:
        raise ValueError(f"Sanitized record failed leakage audit: {leak_errs}")
    return sanitized


def check_no_answer_leakage(obj: Any, path: str = "") -> List[str]:
    """Recursively verify zero unapproved/leaking keys or values exist anywhere in nested JSON."""
    errs: List[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            kp = f"{path}.{k}" if path else str(k)
            if str(k).lower() in FORBIDDEN_LEAK_KEYS:
                errs.append(f"Forbidden key: {kp}")
            errs.extend(check_no_answer_leakage(v, kp))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            errs.extend(check_no_answer_leakage(v, f"{path}[{i}]"))
    elif isinstance(obj, str):
        low = obj.lower()
        for sub in FORBIDDEN_LEAK_SUBSTRINGS:
            if sub in low:
                errs.append(f"Forbidden substring '{sub}' at {path}: {obj}")
    return errs


def render_deterministic_explanation(rec: Dict[str, Any]) -> str:
    """Render grounded plain-language explanation strictly from sanitized allowlisted evidence."""
    inf = rec["inference_evidence"]
    reg = inf["strongest_region_orig_coords"]
    br = inf["scale2_branch_evidence"]
    gt = inf["gate_weights_summary"]
    iv = rec["additional_pass_interventions"]
    reg_desc = (
        f"diffuse high-score region covering {reg['area_frac_above_85pct']*100:.1f}% of pixels"
        if reg["is_diffuse"]
        else f"box [{reg['bbox_xyxy'][0]}, {reg['bbox_xyxy'][1]}, {reg['bbox_xyxy'][2]}, {reg['bbox_xyxy'][3]}] (peak at ({reg['peak_xy'][0]}, {reg['peak_xy'][1]}))"
    )
    return (
        f"Model {rec['model_id']} on {rec['product']} ({rec['case_id']}) produced raw anomaly score "
        f"{inf['anomaly_score']:.4f} [anomaly_score] with no frozen operating threshold applied [score_rule]. "
        f"The strongest response is located at {reg_desc} in original image coordinates [strongest_region_orig_coords]. "
        f"At scale 2, peak normalized branch distances are CNN={br['d_cnn_s2_peak']:.4f} [d_cnn_s2_peak] and "
        f"Swin={br['d_swin_s2_peak']:.4f} [d_swin_s2_peak]; the scale-2 gate assigned mean CNN weight "
        f"{gt['alpha_in_predicted_region_mean']:.4f} [alpha_in_predicted_region_mean] inside the predicted region versus "
        f"{gt['alpha_rest_of_image_mean']:.4f} [alpha_rest_of_image_mean] elsewhere (1.0=CNN, 0.0=Swin). "
        f"In additional-pass intervention checks, replacing the adaptive gate with its training-normal mean changed the "
        f"raw image score by {iv['score_delta_mean_minus_model']:+.4f} ({iv['direction_mean']}) [score_delta_mean_minus_model], "
        f"and shuffling gate maps across sources changed the raw score by {iv['score_delta_shuffled_minus_model']:+.4f} "
        f"({iv['direction_shuffled']}) [score_delta_shuffled_minus_model]. "
        f"Pass/fail status, defect type, physical root cause, and ground-truth localization accuracy are unavailable."
    )


def _flatten_fields(obj: Any, out: Dict[str, Any]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            out[str(k)] = v
            _flatten_fields(v, out)
    elif isinstance(obj, list):
        for v in obj:
            _flatten_fields(v, out)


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


def _extract_numbers(text: str) -> List[float]:
    return [
        float(m.group(0))
        for m in re.finditer(r"(?<![A-Za-z0-9_/:.-])[+-]?\d+(?:\.\d+)?(?![A-Za-z0-9_/:]|(?:\.[A-Za-z0-9]))", text)
    ]


def validate_explanation_against_evidence(text: str, rec: Dict[str, Any]) -> List[str]:
    """Validate explanation against strict allowlisted evidence across all 8 Phase 7B failure modes."""
    errors: List[str] = []
    low = text.lower()

    # 1. Defect labels, severity/causal/repair, no-threshold decision claims, confidence, XAI mislabeling
    for lbl in FORBIDDEN_DEFECT_LABELS:
        if re.search(rf"\b{re.escape(lbl)}\b", low):
            errors.append(f"Invented defect label: '{lbl}'")
    for cp in FORBIDDEN_SEVERITY_CAUSAL_REPAIR:
        if cp in low:
            errors.append(f"Unsupported severity/causal/repair claim: '{cp}'")
    for dc in FORBIDDEN_DECISION_NO_THRESHOLD:
        if dc in low:
            errors.append(f"Threshold-free decision/pass-fail claim: '{dc}'")
    for cf in FORBIDDEN_CONFIDENCE_PHRASES:
        if cf in low:
            errors.append(f"Treated raw score/weight as confidence/probability: '{cf}'")
    for xm in FORBIDDEN_XAI_MISLABEL:
        if xm in low:
            errors.append(f"Misattributed XAI method (not Grad-CAM/rollout): '{xm}'")

    # 2. P0 vs CNN-Swin model confusion (both directions)
    for mc in FORBIDDEN_MODEL_CONFUSION:
        if mc in low:
            errors.append(f"Model confusion with P0: '{mc}'")
    if str(rec.get("model_id", "")).startswith("P0") and any(k in low for k in ("cnn-swin", "swin", "alpha_2", "adaptive gate")):
        errors.append("Described CNN-Swin fusion for a P0 inspection")

    # 3. Units check (coordinates are original pixels, not mm/inches/normalized [0,1])
    if any(u in low for u in (" mm", "millimeter", "inch", "normalized [0, 1]", "448x448 coordinates")):
        errors.append("Invalid spatial unit or coordinate system claim")

    # 4. Score direction checks for mean and shuffled interventions
    iv = rec["additional_pass_interventions"]
    for label, delta_key in (("mean", "score_delta_mean_minus_model"), ("shuffled", "score_delta_shuffled_minus_model")):
        dval = float(iv[delta_key])
        for sent in re.split(r"(?<=[.!?])\s+", low):
            if label in sent:
                if "increased" in sent and dval < -1e-3 and "decreased" not in sent:
                    errors.append(f"Reversed {label}-gate intervention direction (delta={dval:+.4f}, claimed increased)")
                if "decreased" in sent and dval > 1e-3 and "increased" not in sent:
                    errors.append(f"Reversed {label}-gate intervention direction (delta={dval:+.4f}, claimed decreased)")

    # 5. Numeric grounding
    allowed: List[float] = [0.0, 1.0, 2.0, 100.0]
    _collect_allowed_numbers(rec, allowed)
    frac = float(rec["inference_evidence"]["strongest_region_orig_coords"]["area_frac_above_85pct"])
    allowed.append(frac * 100.0)
    for num in _extract_numbers(text):
        if not any(abs(num - a) <= max(0.01, 0.005 * abs(a)) for a in allowed):
            errors.append(f"Ungrounded number in explanation: {num}")

    # 6. Citation grounding: cited [field] must exist AND support numbers in its clause/sentence
    flat_fields: Dict[str, Any] = {}
    _flatten_fields(rec, flat_fields)
    for sent in re.split(r"(?<=[.!?])\s+", text):
        cites = re.findall(r"\[([A-Za-z0-9_]+)\]", sent)
        for c in cites:
            if c not in flat_fields:
                errors.append(f"Cited unknown/unapproved evidence field: [{c}]")
                continue
            val = flat_fields[c]
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                s_nums = _extract_numbers(sent)
                # If sentence has only 1 citation and numbers, that number must match the cited field (or 100x for frac)
                if len(cites) == 1 and s_nums:
                    f_val = float(val)
                    if not any(abs(n - f_val) <= max(0.01, 0.005 * abs(f_val)) or abs(n - f_val * 100.0) <= max(0.05, 0.005 * abs(f_val * 100.0)) for n in s_nums):
                        errors.append(f"Cited field [{c}]={f_val} does not support numbers {s_nums} in sentence: '{sent}'")

    return errors

