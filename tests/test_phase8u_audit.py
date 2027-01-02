"""Unit tests for Phase 8U planning and CPU-only audit."""

from __future__ import annotations

from pathlib import Path

from model.stage2.phase8u_audit import close_phase8t, inventory_15_categories, wilson_ci95


def test_wilson_ci95_bounds() -> None:
    lo, hi = wilson_ci95(394, 437)
    assert 0.86 < lo < 0.9016 < hi < 0.93


def test_close_phase8t_and_15_inventory() -> None:
    c = close_phase8t()
    assert c["calibration_thresholds_lock_ok"] is True
    assert c["metrics_by_arm"]["S0_58"]["tp"] == 394
    assert c["metrics_by_arm"]["S0_58"]["fp"] == 7
    assert set(c["individual_products_meeting_90_5"]["S0_58"]) == {"cable", "grid", "capsule"}

    inv = inventory_15_categories(Path("."))
    assert len(inv["rows"]) == 15
    blocked = [r["category"] for r in inv["rows"] if not r["supports_exact_s0_58"]]
    assert blocked == ["toothbrush"]

