"""Validation tests for Phase 7A deterministic explanations and hallucination checks."""
from __future__ import annotations

import json
from pathlib import Path

from model.stage2.phase7a_validator import render_deterministic_explanation, validate_explanation_against_evidence


def _sample_record() -> dict:
    return {
        "source_id": "mvtec_ad1:screw:train/good/286.png",
        "product": "screw",
        "model_id": "D_RELIABILITY_BALANCED",
        "anomaly_score": 7.5,
        "strongest_region_orig_coords": {
            "bbox_xyxy": [100, 120, 160, 180],
            "peak_xy": [130, 150],
            "area_frac_above_85pct": 0.03,
            "is_diffuse": False,
        },
        "scale2_branch_evidence": {"d_cnn_s2_peak": 5.8, "d_swin_s2_peak": 6.1},
        "gate_weights_summary": {"alpha_in_predicted_region_mean": 0.78, "alpha_rest_of_image_mean": 0.65},
        "intervention_effects": {
            "score_delta_mean_minus_model": -0.40,
            "direction_mean": "decreased",
            "score_delta_shuffled_minus_model": -0.25,
            "direction_shuffled": "decreased",
        },
    }


def test_valid_deterministic_explanation_passes() -> None:
    rec = _sample_record()
    txt = render_deterministic_explanation(rec)
    assert validate_explanation_against_evidence(txt, rec) == []


def test_deliberately_incorrect_explanations_fail() -> None:
    rec = _sample_record()
    assert any("Ungrounded number" in e for e in validate_explanation_against_evidence("Score was 42.12.", rec))
    assert any("Reversed" in e for e in validate_explanation_against_evidence("Replacing with mean gate increased the score.", rec))
    assert any("Invented defect label" in e for e in validate_explanation_against_evidence("Detected a scratch on screw.", rec))
    assert any("Unsupported causal" in e for e in validate_explanation_against_evidence("Anomaly caused by tool wear.", rec))
    assert any("Model confusion" in e for e in validate_explanation_against_evidence("The P0 bank flagged this region.", rec))
