"""Unit & regression tests for Phase 8Q.2 frozen T=2 real-defect evaluation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from model.stage2.phase8q1_audit import forward_with_temperature
from model.stage2.phase8q_run import ResolutionSpatialGate, build_8ch_gate_input, fuse_maps


def test_q6_t2_endpoint_and_shuffle_invariance() -> None:
    ma = torch.rand(2, 896, 896)
    mc = torch.rand(2, 896, 896)
    assert torch.allclose(fuse_maps(ma, mc, torch.zeros(2, 224, 224)), ma)
    assert torch.allclose(fuse_maps(ma, mc, torch.ones(2, 224, 224)), mc)

    gate = ResolutionSpatialGate().eval()
    x8 = build_8ch_gate_input(torch.rand(2, 224, 224), torch.rand(2, 224, 224))
    a_t2 = forward_with_temperature(gate, x8, 2.0)
    assert a_t2.shape == (2, 224, 224)
    assert (a_t2 > 0.0).all() and (a_t2 < 1.0).all()


def test_phase8q2_excludes_t1_and_q5_from_test_eval() -> None:
    src = Path("model/stage2/phase8q2_eval.py").read_text(encoding="utf-8")
    assert "Q5_ADAPTIVE_IMAGE" not in src
    assert "temperature=1.0" not in src

