import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from model.stage2.phase8i_audit import split_conformal_predict_by_pval, split_conformal_threshold


ROOT = Path(__file__).resolve().parents[1]


def test_split_conformal_order_stat_ties_and_insufficient_n():
    cal = np.array([1.0, 2.0, 2.0, 3.0, 5.0] * 4)  # n=20 -> k=20
    q = np.array([2.0, 5.0, 5.0001])
    th, k = split_conformal_threshold(cal, alpha=0.05)
    assert k == 20
    assert th == 5.0
    assert np.array_equal((q > th).astype(int), split_conformal_predict_by_pval(cal, q, 0.05))

    # Insufficient n=18 -> k=19 > 18 -> +inf
    th_inf, k_inf = split_conformal_threshold(cal[:18], alpha=0.05)
    assert math.isinf(th_inf) and k_inf == 19


def test_phase8i_deliverables_and_counts():
    docs = ROOT / "docs/phase8i"
    required = [
        "phase8i_protocol.yaml",
        "phase8i_protocol_lock.json",
        "phase8h_reconciliation.md",
        "normal_score_provenance.csv",
        "calibration_resolution_audit.csv",
        "calibration_threshold_lock.json",
        "calibration_comparison.csv",
        "operating_point_transitions.csv",
        "normal_distribution_shift.csv",
        "normal_sample_requirements.md",
        "adaptive_transfer_diagnosis.csv",
        "research_decision_matrix.csv",
        "phase8j_protocol_draft.yaml",
        "phase8i_report.md",
        "reproduction.md",
        "figures/g3_normal_ecdf_shift.png",
    ]
    for name in required:
        assert (docs / name).is_file(), f"Missing Phase 8I deliverable: {name}"

    comp = pd.read_csv(docs / "calibration_comparison.csv")
    assert len(comp) == 8  # 4 arms x 2 calibration methods
    assert all((comp["tp"] + comp["fn"]) == 437)
    assert all((comp["fp"] + comp["tn"]) == 162)

    res = pd.read_csv(docs / "calibration_resolution_audit.csv")
    assert all(res["c2_available"] == False)

