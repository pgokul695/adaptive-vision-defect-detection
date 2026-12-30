import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def test_phase8d_deliverables_parity_and_totals():
    docs = ROOT / "docs/phase8d"
    required = [
        "phase8d_protocol.yaml",
        "phase8d_protocol_lock.json",
        "phase8c_reconciliation.md",
        "resource_profile.json",
        "normalization_provenance.json",
        "calibration_thresholds.json",
        "reproduction_checks.json",
        "factorial_summary.csv",
        "factorial_per_product_results.csv",
        "paired_effects.csv",
        "tail_saturation_analysis.csv",
        "scale_magnitude_audit.csv",
        "phase8d_report.md",
        "reproduction.md",
    ]
    for name in required:
        assert (docs / name).is_file(), f"Missing Phase 8D deliverable: {name}"

    repro = json.loads((docs / "reproduction_checks.json").read_text())
    assert len(repro) == 20
    for r in repro:
        assert r["max_score_diff"] <= 1e-5
        if "max_map_diff" in r:
            assert r["max_map_diff"] <= 1e-5
        if "threshold_diff" in r:
            assert r["threshold_diff"] <= 1e-5

    summary = pd.read_csv(docs / "factorial_summary.csv")
    assert len(summary) == 12
    assert all((summary["pooled_tp"] + summary["pooled_fn"]) == 437)
    assert all((summary["pooled_fp"] + summary["pooled_tn"]) == 162)

    prod = pd.read_csv(docs / "factorial_per_product_results.csv")
    assert len(prod) == 60  # 5 categories x 12 configs

