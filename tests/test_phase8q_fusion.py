"""Unit & regression tests for Phase 8Q multi-resolution fusion, gates, and interventions."""

from __future__ import annotations

import numpy as np
import torch

from model.stage2.phase8q_run import (
    ResolutionImageGate,
    ResolutionSpatialGate,
    build_8ch_gate_input,
    fuse_maps,
    spatial_permute_deterministic,
)


def test_endpoint_and_alignment_parity() -> None:
    ma = torch.rand(2, 896, 896)
    mc = torch.rand(2, 896, 896)
    assert torch.allclose(fuse_maps(ma, mc, torch.zeros(2, 224, 224)), ma)
    assert torch.allclose(fuse_maps(ma, mc, torch.ones(2, 224, 224)), mc)


def test_gate_gradients_and_param_count() -> None:
    sg = ResolutionSpatialGate()
    ig = ResolutionImageGate()
    n_sg = sum(p.numel() for p in sg.parameters() if p.requires_grad)
    n_ig = sum(p.numel() for p in ig.parameters() if p.requires_grad)
    assert n_sg < 100_000 and n_ig < 100_000
    assert abs(n_sg - n_ig) < 200

    ma = torch.rand(2, 224, 224, requires_grad=True)
    mc = torch.rand(2, 224, 224, requires_grad=True)
    x8 = build_8ch_gate_input(ma, mc)
    assert x8.shape == (2, 8, 224, 224)
    out_s = sg(x8)
    out_i = ig(x8)
    assert out_s.shape == (2, 224, 224)
    assert out_i.shape == (2, 1, 1)
    assert (out_s >= 0.0).all() and (out_s <= 1.0).all()
    (out_s.mean() + out_i.mean()).backward()
    assert ma.grad is not None and mc.grad is not None


def test_spatial_permutation_preserves_distribution() -> None:
    g = np.linspace(0.1, 0.9, 224 * 224, dtype=np.float32).reshape(224, 224)
    p1 = spatial_permute_deterministic(g, "mvtec_ad1:screw:test/scratch_head/000.png")
    p2 = spatial_permute_deterministic(g, "mvtec_ad1:screw:test/scratch_head/000.png")
    assert np.array_equal(p1, p2)
    assert not np.array_equal(p1, g)
    assert np.allclose(np.sort(p1.ravel()), np.sort(g.ravel()))

