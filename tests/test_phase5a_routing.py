"""Tests for Phase 5A end-to-end AD1 automatic routing replay."""
from __future__ import annotations

import json
from pathlib import Path
import pandas as pd

from model.stage5.phase5a_replay import evaluate_routed_sample

ROOT_DIR = Path(__file__).resolve().parent.parent


def test_phase5a_id_joins_and_oof_isolation():
    join_rep = json.loads((ROOT_DIR / "docs/phase5a/join_reconciliation.json").read_text(encoding="utf-8"))
    assert join_rep["leakage_checks"]["r_closed_id_overlap"] == 0
    assert join_rep["leakage_checks"]["p0_bank_id_overlap"] == 0
    assert join_rep["leakage_checks"]["phase4a_oof_fold_and_id_verified"] is True
    assert join_rep["known_routing_baseline_verified"] == {
        "detected_and_correctly_typed": 595,
        "detected_but_mistyped": 291,
        "missed": 342,
        "false_alarms_eligible_14": 42,
        "false_alarms_all_15": 45,
    }


def test_forced_wrong_route_uses_predicted_bank_and_fails_strict_joint():
    called = []

    def fake_wrong_scorer(sid: str, pred_cat: str) -> float:
        called.append((sid, pred_cat))
        return 50.0  # above bottle threshold (45.0), below cable threshold (63.0)

    res = evaluate_routed_sample(
        sample_id="mvtec_ad1:cable:test/missing_cable/006.png",
        true_cat="cable",
        pred_cat="bottle",
        status="anomalous",
        true_defect="missing_cable",
        p0_archived_scores={"mvtec_ad1:cable:test/missing_cable/006.png": 74.4},
        percat_thresholds={"cable": 63.0, "bottle": 45.0},
        oof_preds={"mvtec_ad1:cable:test/missing_cable/006.png": "missing_cable"},
        wrong_route_scorer=fake_wrong_scorer,
    )
    assert called == [("mvtec_ad1:cable:test/missing_cable/006.png", "bottle")]
    assert res["routed_correct"] == 0
    assert res["p0_threshold_used"] == 45.0
    assert res["det_pred"] == 1
    assert res["pred_defect_type"] == "UNSUPPORTED_WRONG_ROUTE"
    assert res["type_supported"] == 0
    assert res["defect_outcome"] == "incorrect_product_route"
    assert res["strict_joint_success"] == 0


def test_phase5a_outcome_arithmetic():
    summary = json.loads((ROOT_DIR / "docs/phase5a/phase5a_summary.json").read_text(encoding="utf-8"))
    outcomes = summary["defective_1228_outcomes"]
    assert sum(outcomes.values()) == 1228
    assert outcomes["correct_route_detected_and_correct_type"] == 594
    assert outcomes["incorrect_product_route"] == 1
    paired = pd.read_csv(ROOT_DIR / "docs/phase5a/paired_outcomes_1228.csv").iloc[0]
    assert int(paired["both_correct"]) == 594
    assert int(paired["only_known_correct"]) == 1
    assert int(paired["only_auto_correct"]) == 0
    assert int(paired["both_wrong"]) == 633

