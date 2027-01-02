"""Unit & regression tests for Phase 8Q.1 T1 vs T2 saturation audit."""

from __future__ import annotations

import ast
from pathlib import Path

import torch

from model.stage2.phase8q1_audit import forward_with_temperature
from model.stage2.phase8q_run import ResolutionSpatialGate


def test_temperature_preserves_preference_at_05_and_ties() -> None:
    gate = ResolutionSpatialGate().eval()
    x = torch.randn(2, 8, 32, 32)
    a1 = forward_with_temperature(gate, x, temperature=1.0)
    a2 = forward_with_temperature(gate, x, temperature=2.0)
    assert torch.equal(a1 > 0.5, a2 > 0.5)
    assert torch.equal(a1 < 0.5, a2 < 0.5)
    assert torch.equal(a1 == 0.5, a2 == 0.5)
    # T2 must strictly soften non-0.5 probabilities toward 0.5
    non_tie = a1 != 0.5
    assert (torch.abs(a2[non_tie] - 0.5) < torch.abs(a1[non_tie] - 0.5)).all()


def test_phase8q1_audit_no_test_final_access() -> None:
    src = Path("model/stage2/phase8q1_audit.py").read_text(encoding="utf-8")
    body = src.split('"""', 2)[2]
    assert "test_final" not in body
    assert "g3_j3_maps.npz" not in body
    assert "c_overlap_896_maps.npz" not in body
    assert "eval_test_final" not in body

