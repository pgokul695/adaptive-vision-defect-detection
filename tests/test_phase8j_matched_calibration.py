import json
from pathlib import Path

import numpy as np
import pandas as pd

from model.stage2.phase8j_run import split_conformal_c1, split_conformal_pval_preds


ROOT = Path(__file__).resolve().parents[1]


def test_phase8j_c1_rank57_at_n59_and_ties():
    cal = np.arange(1.0, 60.0)  # n=59
    th, k = split_conformal_c1(cal, alpha=0.05)
    assert k == 57 and th == 57.0  # 3rd-highest of 59
    q = np.array([56.9, 57.0, 57.0001])
    assert np.array_equal((q > th).astype(int), np.array([0, 0, 1]))
    assert np.array_equal((q > th).astype(int), split_conformal_pval_preds(cal, q, 0.05))


def test_phase8j_deliverables_and_disjoint_splits():
    docs = ROOT / "docs/phase8j"
    required = [
        "phase8j_protocol.yaml",
        "phase8j_protocol_lock.json",
        "archived_c0_c1_transitions.csv",
        "thirty_two_combinations.csv",
        "nominal_source_inventory.json",
        "resource_profile.json",
        "rebuilt_bank_metadata.json",
        "calibration_thresholds.json",
        "per_product_results.csv",
        "aggregate_results.csv",
        "paired_transitions.csv",
        "phase8j_report.md",
        "reproduction.md",
    ]
    for name in required:
        assert (docs / name).is_file(), f"Missing Phase 8J deliverable: {name}"

    inv = json.loads((docs / "nominal_source_inventory.json").read_text())
    for cat, d in inv.items():
        assert d["expanded_calib_n"] == 59
        assert len(set(d["expanded_calib_ids"]) & set(d["rebuilt_fit_ids"])) == 0

    agg = pd.read_csv(docs / "aggregate_results.csv")
    assert len(agg) == 4
    assert all((agg["tp"] + agg["fn"]) == 437)
    assert all((agg["fp"] + agg["tn"]) == 162)

