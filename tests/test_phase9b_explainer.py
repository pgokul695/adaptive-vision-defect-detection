"""Unit and edge-case tests for Phase 9B S0_58 explainer and validator."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from model.explainability.s0_58_explainer import (
    TOPK,
    build_s0_58_explanation,
    validate_s0_58_explanation,
)
from model.stage5.s0_58_adapter import ELIGIBLE_14, ROOT


def test_constant_map_and_tie_disclosure() -> None:
    m = np.full((448, 448), 3.25, dtype=np.float32)
    pkg = build_s0_58_explanation("bottle", 3.25, 4.0, m, (900, 900), "deadbeef" * 8)
    assert pkg["evidence"]["decision"] == "normal"
    assert pkg["evidence"]["topk_support"]["tie_ambiguity_disclosed"] is True
    assert pkg["evidence"]["topk_support"]["ties_at_kth_cutoff"] == 448 * 448
    assert validate_s0_58_explanation(pkg) == []


def test_repeated_topk_and_nonsquare_coordinates() -> None:
    m = np.zeros((448, 448), dtype=np.float32)
    m[100:150, 200:260] = 5.0  # 3000 pixels > 2008, so kth value=5.0 has 3000 ties
    sc = float(np.sort(m.ravel())[-TOPK:].mean())
    pkg = build_s0_58_explanation("cable", sc, 4.0, m, (600, 1000), "cafebabe" * 8)
    assert pkg["evidence"]["decision"] == "anomaly"
    assert pkg["evidence"]["topk_support"]["tie_ambiguity_disclosed"] is True
    py, px = pkg["evidence"]["peak_and_display_region"]["peak_orig_yx"]
    assert 0 <= py < 600 and 0 <= px < 1000
    assert validate_s0_58_explanation(pkg) == []


def test_display_rounding_near_tie_and_contradictory_prose_caught() -> None:
    m = np.full((448, 448), 4.0, dtype=np.float32)
    m[10, 10] = 4.0 + 1e-4
    sc = float(np.sort(m.ravel())[-TOPK:].mean())
    tau = sc - 1e-8  # strict > yet identical at 4 decimals
    pkg = build_s0_58_explanation("grid", sc, tau, m, (448, 448), "01234567" * 8)
    assert validate_s0_58_explanation(pkg) == []

    # Mutate to contradictory prose & forbidden word
    bad = json.loads(json.dumps(pkg))
    bad["inspector_text"] = "Did not flag an anomaly; defect-free with 99% confidence."
    errs = validate_s0_58_explanation(bad)
    assert any("Contradictory" in e for e in errs)
    assert any("Forbidden" in e for e in errs)


def test_14_phase9a1_calibration_ties_strict_gt_normal() -> None:
    t8 = json.loads((ROOT / "docs/phase8t/calibration_thresholds.json").read_text(encoding="utf-8"))["thresholds"]["S0_58"]
    v8 = json.loads((ROOT / "docs/phase8v/calibration_thresholds.json").read_text(encoding="utf-8"))["thresholds"]
    for cat in ELIGIBLE_14:
        tau = float(t8[cat]["tau"] if cat in t8 else v8[cat]["tau"])
        m = np.full((448, 448), tau, dtype=np.float32)
        pkg = build_s0_58_explanation(cat, tau, tau, m, (512, 512), "abcd" * 16)
        assert pkg["evidence"]["decision"] == "normal"
        assert validate_s0_58_explanation(pkg) == []

