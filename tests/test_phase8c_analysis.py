import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def test_phase8c_deliverables_and_prior_locks():
    docs = ROOT / "docs/phase8c"
    required = [
        "phase8c_protocol.yaml",
        "phase8c_protocol_lock.json",
        "phase8b2_reconciliation.md",
        "current_fusion_mathematics.md",
        "literature_comparison.csv",
        "literature_review.md",
        "score_aggregation_diagnostics.csv",
        "continuous_branch_complementarity.csv",
        "branch_norm_tail_stats.csv",
        "branch_normalization_audit.md",
        "backbone_candidate_inventory.csv",
        "research_gap_analysis.md",
        "next_experiment_decision_matrix.csv",
        "phase8d_protocol_draft.yaml",
        "phase8c_report.md",
        "reproduction.md",
    ]
    for name in required:
        assert (docs / name).is_file(), f"Missing Phase 8C deliverable: {name}"

    agg = pd.read_csv(docs / "score_aggregation_diagnostics.csv")
    assert len(agg) == 5 * 8 * 5  # 5 cats x 8 arms x 5 rules

    comp = pd.read_csv(docs / "continuous_branch_complementarity.csv")
    overall = comp[comp["slice"] == "ALL_OVERALL"].iloc[0]
    assert int(overall["n_defects"]) == 437
    assert abs(float(overall["frac_both_poor_lt_0_25"]) - 0.2540) < 0.01

    # Verify prior Phase 8B / 8B.1 / 8B.2 locks exist untouched
    for lock_rel in [
        "docs/phase8b/phase8b_protocol_lock.json",
        "docs/phase8b/calibration_lock.json",
        "docs/phase8b1/phase8b1_protocol_lock.json",
        "docs/phase8b2/phase8b2_protocol_lock.json",
    ]:
        assert (ROOT / lock_rel).is_file(), f"Missing prior lock: {lock_rel}"

