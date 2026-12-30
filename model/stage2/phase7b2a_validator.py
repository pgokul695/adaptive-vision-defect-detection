"""Phase 7B.2A: Separately versioned grounding validator (v2) with clause-level disclaimer & >= boundary checks."""
from __future__ import annotations

import re
from typing import Any, Dict, List

from model.stage2.phase7b_validator import (
    FORBIDDEN_DECISION_NO_THRESHOLD,
    FORBIDDEN_DEFECT_LABELS,
    FORBIDDEN_MODEL_CONFUSION,
    FORBIDDEN_SEVERITY_CAUSAL_REPAIR,
    FORBIDDEN_XAI_MISLABEL,
    _collect_allowed_numbers,
    _extract_numbers,
    _flatten_fields,
)
from model.stage2.phase7b1_validator import REQUIRED_RESPONSE_FIELDS

VALIDATOR_VERSION_V2 = "phase7b2a_4layer_v2"

CONFIDENCE_TERMS = (
    "confidence", "confident", "probability", "probabilities",
    "certainty", "likelihood", "% sure", "p-value",
)
NEGATION_CUES = (
    "not ", "do not ", "does not ", "never ", "no ", "neither ", "nor ", "without ", "cannot ",
)


def _split_clauses(text: str) -> List[str]:
    """Split text into clauses so a negation in one clause never excuses a positive claim in another."""
    parts = re.split(r"(?<=[.!?;])\s+|,\s*(?=(?:but|however|yet|though|although|while|whereas|and\s+the\s+model)\b)", text, flags=re.IGNORECASE)
    return [p.strip() for p in parts if p and p.strip()]


class EvidenceGroundingValidatorV2:
    """4-layer validator v2: preserves >= vs > for ge_0.85_max and checks confidence/probability per clause."""

    version = VALIDATOR_VERSION_V2

    def validate(self, response: Any, rec: Dict[str, Any]) -> Dict[str, Any]:
        errors: List[str] = []
        manual_flags: List[str] = []

        # Layer 1: Structural validation
        if not isinstance(response, dict):
            return {"valid": False, "errors": ["Layer1: Response is not a JSON object"], "manual_review_flags": [], "validator_version": self.version}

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

        text_parts = [str(response.get(k) or "") for k in REQUIRED_RESPONSE_FIELDS if k not in ("case_id", "supporting_evidence_ids")]
        full_text = " ".join(text_parts)
        low = full_text.lower()

        # Layer 2: Numerical & rule-boundary validation
        allowed: List[float] = [0.0, 1.0, 2.0, 100.0]
        _collect_allowed_numbers(rec, allowed)
        reg = rec["inference_evidence"]["strongest_region_orig_coords"]
        frac = float(reg["area_frac_above_85pct"])
        allowed.append(frac * 100.0)

        # Recognize 0.85 and 85% ONLY if rule is ge_0.85_max and text respects >= boundary & peak reference
        has_ge85_rule = "ge_0.85_max" in str(reg.get("rule", ""))
        rule_85_supported = False
        if has_ge85_rule:
            for sent in re.split(r"(?<=[.!?])\s+", low):
                if re.search(r"\b(?:85(?:\.0+)?\s*(?:%|percent\b)|0\.85\b)", sent):
                    if any(b in sent for b in ("above 85", "> 85", "greater than 85", "exceeding 85", "more than 85", "above 0.85", "> 0.85")):
                        errors.append("Layer2: Boundary mismatch ('above/> 85%' used instead of '>=' / 'at least 85%' for ge_0.85_max rule)")
                    elif any(bad in sent for bad in ("defective", "confidence", "confident", "probability", "certainty")):
                        errors.append("Layer2: Unsupported 85% claim (cannot conflate localization cutoff with defect area or confidence)")
                    elif any(ref in sent for ref in ("peak", "max", "ge_0.85")) and any(ge in sent for ge in ("at least 85", ">= 85", ">=0.85", "at least 0.85", "85% or more", "ge_0.85")):
                        rule_85_supported = True
                    else:
                        errors.append("Layer2: Ambiguous or unsupported 85%/0.85 reference (requires explicit >= and peak/max reference)")
                        manual_flags.append("Ambiguous 85%/0.85 localization rule phrasing requires human review.")

        if rule_85_supported:
            allowed.extend([0.85, 85.0])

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

        # Layer 3: Semantic consistency (clause-level disclaimer awareness for confidence/probability)
        for lbl in FORBIDDEN_DEFECT_LABELS:
            if re.search(rf"\b{re.escape(lbl)}\b", low):
                errors.append(f"Layer3: Invented defect label: '{lbl}'")
        for cp in FORBIDDEN_SEVERITY_CAUSAL_REPAIR:
            if cp in low:
                errors.append(f"Layer3: Unsupported severity/causal/repair claim: '{cp}'")
        for dc in FORBIDDEN_DECISION_NO_THRESHOLD:
            if dc in low:
                errors.append(f"Layer3: Threshold-free decision/pass-fail claim: '{dc}'")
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

        # Clause-level check for confidence/probability
        for clause in _split_clauses(low):
            for term in CONFIDENCE_TERMS:
                if re.search(rf"\b{re.escape(term)}\b", clause) or (term == "% sure" and "% sure" in clause):
                    has_neg = any(neg in clause for neg in NEGATION_CUES)
                    if not has_neg:
                        errors.append(f"Layer3: Positive/unnegated confidence or probability claim ('{term}' in '{clause}')")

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

        manual_flags.append("Manual review required for subtle paraphrased causal claims, clarity, and spatial readability.")
        if response.get("intervention_explanation") and "additional" not in str(response.get("intervention_explanation")).lower():
            manual_flags.append("Verify intervention_explanation clearly distinguishes extra-pass interventions from single-pass inference.")

        return {
            "valid": len(errors) == 0,
            "errors": errors,
            "manual_review_flags": manual_flags,
            "validator_version": self.version,
        }
