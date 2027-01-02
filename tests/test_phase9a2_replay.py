"""Unit tests for Phase 9A.2 replay preparation and parity checks."""

from __future__ import annotations

from pathlib import Path

from model.stage2.phase9a2_replay import cmd_prepare_and_reconcile


def test_prepare_and_reconcile_1683_inventory() -> None:
    res = cmd_prepare_and_reconcile(Path("."))
    assert res["total_test_sources"] == 1683
    assert len(res["cal_rec"]) == 14

