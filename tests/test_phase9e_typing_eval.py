"""Unit tests for Phase 9E defect-typing outcome partitioning."""

from __future__ import annotations

from model.stage2.phase9e_typing_eval import classify_defect_outcome


def test_classify_defect_outcome_mutually_exclusive_rules() -> None:
    # Wrong product NEVER gets typing credit even if defect name happens to match across categories
    assert (
        classify_defect_outcome(
            true_category="cable",
            true_class="combined",
            predicted_product="metal_nut",
            alarm=1,
            oof_pred_type="combined",
        )
        == "wrong_or_unsupported_route"
    )
    assert (
        classify_defect_outcome(
            true_category="cable",
            true_class="bent_wire",
            predicted_product=None,
            alarm=None,
            oof_pred_type="bent_wire",
        )
        == "wrong_or_unsupported_route"
    )
    assert (
        classify_defect_outcome(
            true_category="screw",
            true_class="scratch_head",
            predicted_product="screw",
            alarm=0,
            oof_pred_type="scratch_head",
        )
        == "correct_route_missed_alarm"
    )
    assert (
        classify_defect_outcome(
            true_category="bottle",
            true_class="broken_large",
            predicted_product="bottle",
            alarm=1,
            oof_pred_type="",
        )
        == "correct_route_alarm_unavailable_type"
    )
    assert (
        classify_defect_outcome(
            true_category="bottle",
            true_class="broken_large",
            predicted_product="bottle",
            alarm=1,
            oof_pred_type="contamination",
        )
        == "correct_route_alarm_wrong_type"
    )
    assert (
        classify_defect_outcome(
            true_category="bottle",
            true_class="broken_large",
            predicted_product="bottle",
            alarm=1,
            oof_pred_type="broken_large",
        )
        == "correct_route_alarm_correct_type"
    )

