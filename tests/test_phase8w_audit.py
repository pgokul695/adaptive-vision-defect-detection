"""Unit tests for Phase 8W AD1 consolidation and toothbrush feasibility."""

from __future__ import annotations

from model.stage2.phase8w_audit import audit_toothbrush_feasibility, compute_classification_metrics


def test_compute_classification_metrics_from_counts() -> None:
    m = compute_classification_metrics(tp=779, fn=12, fp=9, tn=284)
    assert m["n_total"] == 1084
    assert m["pooled_recall"] == round(779 / 791, 6)
    assert m["pooled_fpr"] == round(9 / 293, 6)
    assert m["pooled_precision"] == round(779 / (779 + 9), 6)
    assert m["pooled_specificity"] == round(284 / 293, 6)
    assert m["pooled_accuracy"] == round((779 + 284) / 1084, 6)


def test_toothbrush_feasibility_flags_s3_b9_capacity_blocker() -> None:
    tb = audit_toothbrush_feasibility()
    assert tb["exact_s0_58_feasible"] is False
    assert tb["blocked_scales"] == ["s3_b9"]
    assert tb["scales"]["s3_b9"]["unique_before_exclusion"] == 4900
    assert tb["scales"]["s3_b9"]["unique_after_1_query_exclusion"] == 4704
    assert tb["scales"]["s3_b9"]["sampler_actual_size_min_16384"] == 4900
    assert tb["reproduces_rank_58_of_59"] is False

