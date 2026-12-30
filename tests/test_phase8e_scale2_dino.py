import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def test_phase8e_deliverables_and_alignment():
    docs = ROOT / "docs/phase8e"
    required = [
        "phase8e_protocol.yaml",
        "phase8e_protocol_lock.json",
        "backbone_provenance_and_alignment.json",
        "resource_profile.json",
        "bank_and_norm_inventory.json",
        "calibration_thresholds.json",
        "matched_results_summary.csv",
        "per_product_results.csv",
        "paired_comparisons.csv",
        "dino_tail_saturation.csv",
        "complementarity_and_transitions.json",
        "phase8e_report.md",
        "reproduction.md",
    ]
    for name in required:
        assert (docs / name).is_file(), f"Missing Phase 8E deliverable: {name}"

    prov = json.loads((docs / "backbone_provenance_and_alignment.json").read_text())
    assert prov["alignment_test"]["passed"] is True
    assert prov["cls_excluded"] is True

    cal = json.loads((docs / "calibration_thresholds.json").read_text())
    assert cal["max_sm_vs_phase8d_n2_g0_s1_thresh_diff"] <= 1e-6

    summary = pd.read_csv(docs / "matched_results_summary.csv")
    assert len(summary) == 4
    assert all((summary["pooled_tp"] + summary["pooled_fn"]) == 437)
    assert all((summary["pooled_fp"] + summary["pooled_tn"]) == 162)

