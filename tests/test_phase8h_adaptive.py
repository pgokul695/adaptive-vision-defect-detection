import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def test_phase8h_deliverables_and_counts():
    docs = ROOT / "docs/phase8h"
    required = [
        "phase8h_protocol.yaml",
        "phase8h_protocol_lock.json",
        "phase8g_reconciliation.md",
        "phase8g_dp_oracle.json",
        "resource_profile.json",
        "synthetic_mask_audit.json",
        "training_and_dev_provenance.json",
        "calibration_thresholds.json",
        "per_product_results.csv",
        "aggregate_results.csv",
        "paired_comparisons.csv",
        "failure_examples.md",
        "phase8h_report.md",
        "reproduction.md",
    ]
    for name in required:
        assert (docs / name).is_file(), f"Missing Phase 8H deliverable: {name}"

    dp = json.loads((docs / "phase8g_dp_oracle.json").read_text())
    assert dp["g0_g3_parity_verified"] is True

    agg = pd.read_csv(docs / "aggregate_results.csv")
    assert len(agg) == 9
    assert all((agg["pooled_tp"] + agg["pooled_fn"]) == 437)
    assert all((agg["pooled_fp"] + agg["pooled_tn"]) == 162)

    prod = pd.read_csv(docs / "per_product_results.csv")
    assert len(prod) == 45  # 5 categories x 9 arms

