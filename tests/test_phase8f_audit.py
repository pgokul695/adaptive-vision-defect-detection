import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def test_phase8f_deliverables_and_parity():
    docs = ROOT / "docs/phase8f"
    required = [
        "phase8f_protocol.yaml",
        "phase8f_protocol_lock.json",
        "provenance_and_parity_audit.json",
        "operating_point_feasibility.csv",
        "calibration_stability.csv",
        "fixed_weight_diagnostics.csv",
        "branch_complementarity.csv",
        "conditional_oracle_headroom.csv",
        "paired_operating_point_effects.csv",
        "adaptive_signal_inventory.csv",
        "next_experiment_decision_matrix.csv",
        "phase8g_protocol_draft.yaml",
        "phase8f_report.md",
        "reproduction.md",
        "figures/low_fpr_roc_comparison.png",
        "figures/frozen_recall_vs_fpr.png",
        "figures/fixed_weight_tradeoff.png",
        "figures/product_complementarity.png",
        "figures/normal_vs_anomalous_scores.png",
    ]
    for name in required:
        assert (docs / name).is_file(), f"Missing Phase 8F deliverable: {name}"

    prov = json.loads((docs / "provenance_and_parity_audit.json").read_text())
    assert prov["all_sm_parity_exact"] is True

    sweep = pd.read_csv(docs / "fixed_weight_diagnostics.csv")
    assert len(sweep) == 60  # 5 cats x 12 alphas

    feas = pd.read_csv(docs / "operating_point_feasibility.csv")
    pf = feas[feas["estimand"] == "pooled_frozen"]
    assert len(pf) == 4
    assert all((pf["tp"] + pf["fn"]) == 437)
    assert all((pf["fp"] + pf["tn"]) == 162)

