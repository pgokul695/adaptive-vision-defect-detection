import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def test_phase8g_deliverables_and_counts():
    docs = ROOT / "docs/phase8g"
    required = [
        "phase8g_protocol.yaml",
        "phase8g_protocol_lock.json",
        "phase8f_reconciliation.md",
        "phase8f_dp_oracle.json",
        "resource_profile.json",
        "bank_coverage_audit.json",
        "calibration_thresholds.json",
        "per_product_results.csv",
        "aggregate_results.csv",
        "paired_comparisons.csv",
        "phase8g_report.md",
        "phase8h_protocol_draft.yaml",
        "reproduction.md",
    ]
    for name in required:
        assert (docs / name).is_file(), f"Missing Phase 8G deliverable: {name}"

    dp = json.loads((docs / "phase8f_dp_oracle.json").read_text())
    assert dp["dp_vs_bruteforce_verified"] is True
    assert dp["max_sm_thresh_diff"] == 0.0

    agg = pd.read_csv(docs / "aggregate_results.csv")
    assert len(agg) == 4
    assert all((agg["pooled_tp"] + agg["pooled_fn"]) == 437)
    assert all((agg["pooled_fp"] + agg["pooled_tn"]) == 162)

    prod = pd.read_csv(docs / "per_product_results.csv")
    assert len(prod) == 20  # 5 categories x 4 arms

