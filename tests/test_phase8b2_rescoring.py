import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def test_phase8b2_deliverables_and_invariance():
    docs = ROOT / "docs/phase8b2"
    required = [
        "phase8b2_protocol.yaml",
        "phase8b2_protocol_lock.json",
        "prediction_and_geometry_inventory.csv",
        "numerical_parity_and_memory.json",
        "historical_vs_corrected_448_vs_native.csv",
        "corrected_eight_arm_results.csv",
        "corrected_per_product_results.csv",
        "corrected_size_stratified_results.csv",
        "corrected_paired_differences.csv",
        "corrected_gate_diagnosis.csv",
        "image_metric_invariance.json",
        "affected_claims_and_figures.md",
        "resource_profile.json",
        "phase8b2_report.md",
        "reproduction.md",
    ]
    for name in required:
        assert (docs / name).is_file(), f"Missing deliverable: {name}"

    parity = json.loads((docs / "numerical_parity_and_memory.json").read_text())
    assert parity["all_passed"] is True
    for fx in parity["fixtures"]:
        assert fx["ap_diff"] <= 1e-10
        assert fx["auroc_diff"] <= 1e-10
        assert fx["aupro_diff"] <= 1e-4

    inv = json.loads((docs / "image_metric_invariance.json").read_text())
    assert inv["total_model_image_outcomes_checked"] == 4792
    assert inv["max_image_score_diff"] == 0.0
    assert inv["decision_mismatches"] == 0
    assert inv["image_metrics_strictly_invariant"] is True

    eight = pd.read_csv(docs / "corrected_eight_arm_results.csv")
    assert len(eight) == 8
    assert all((eight["pooled_tp"] + eight["pooled_fn"]) == 437)
    assert all((eight["pooled_fp"] + eight["pooled_tn"]) == 162)

    hist = pd.read_csv(docs / "historical_vs_corrected_448_vs_native.csv")
    assert len(hist) == 40

