"""Unit, endpoint, gradient, pairing, and intervention tests for Phase 6G scale-2 adaptive fusion."""
from __future__ import annotations

import numpy as np
import torch

from model.stage2.phase6g_models import Scale2AdaptiveHead, build_source_disjoint_derangement


def test_endpoint_parity_and_paired_index_minimization() -> None:
    torch.manual_seed(0)
    head = Scale2AdaptiveHead(mode="adaptive", c_cnn=8, c_swin=6, hidden=8)
    hs, ws, p, m = 2, 2, 4, 5
    dc = torch.tensor([
        [0.1, 5.0, 2.0, 3.0, 4.0],
        [4.0, 0.2, 1.0, 2.0, 3.0],
        [3.0, 2.0, 0.3, 1.0, 4.0],
        [2.0, 3.0, 4.0, 0.4, 1.0],
    ], dtype=torch.float32)
    dv = torch.tensor([
        [5.0, 0.2, 1.5, 3.0, 2.0],
        [0.5, 4.0, 2.0, 1.0, 3.0],
        [2.0, 3.0, 4.0, 0.1, 1.0],
        [3.0, 2.0, 1.0, 5.0, 0.2],
    ], dtype=torch.float32)

    # alpha=0 reproduces Swin-only min over paired index; alpha=1 reproduces CNN-only min
    m0, idx0 = head.fuse_scale2(dc, dv, torch.zeros(p), hs, ws)
    m1, idx1 = head.fuse_scale2(dc, dv, torch.ones(p), hs, ws)
    assert torch.allclose(m0.view(p), dv.min(dim=1).values, atol=1e-6)
    assert torch.allclose(m1.view(p), dc.min(dim=1).values, atol=1e-6)
    assert torch.equal(idx0.view(p), dv.argmin(dim=1))
    assert torch.equal(idx1.view(p), dc.argmin(dim=1))

    # Paired minimization at alpha=0.5 must be strictly >= independent branch weighted average
    m_half, _ = head.fuse_scale2(dc, dv, torch.full((p,), 0.5), hs, ws)
    indep = 0.5 * dv.min(dim=1).values + 0.5 * dc.min(dim=1).values
    assert torch.all(m_half.view(p) > indep + 1e-3)


def test_gradient_finite_difference_adaptive_and_static() -> None:
    torch.manual_seed(42)
    for mode in ("static", "adaptive"):
        head = Scale2AdaptiveHead(mode=mode, c_cnn=8, c_swin=6, hidden=8)
        qc = torch.randn(4, 8)
        qv = torch.randn(4, 6)
        dc = torch.tensor([[0.5, 2.0, 3.0], [1.2, 0.3, 2.5], [2.2, 1.5, 0.4], [0.8, 1.9, 2.1]], dtype=torch.float32)
        dv = torch.tensor([[1.8, 0.6, 2.1], [0.4, 2.1, 1.5], [1.1, 2.0, 0.9], [2.5, 0.7, 1.3]], dtype=torch.float32)

        alpha = head.compute_alpha(qc, qv, dc.min(dim=1).values, dv.min(dim=1).values)
        m2, _ = head.fuse_scale2(dc, dv, alpha, 2, 2)
        loss = (m2 ** 2).sum()
        loss.backward()

        param = head.static_logit if mode == "static" else head.gate.mlp[0].weight
        assert param.grad is not None and torch.isfinite(param.grad).all()
        assert param.grad.abs().max().item() > 1e-6

        # Finite-difference check on one scalar entry
        eps = 1e-4
        idx: tuple[int, ...] = () if mode == "static" else (0, 0)
        analytic = float(param.grad[idx].item())
        with torch.no_grad():
            orig = float(param[idx].item())
            param[idx] = orig + eps
            lp = float((head.fuse_scale2(dc, dv, head.compute_alpha(qc, qv, dc.min(dim=1).values, dv.min(dim=1).values), 2, 2)[0] ** 2).sum().item())
            param[idx] = orig - eps
            lm = float((head.fuse_scale2(dc, dv, head.compute_alpha(qc, qv, dc.min(dim=1).values, dv.min(dim=1).values), 2, 2)[0] ** 2).sum().item())
            param[idx] = orig
        fd = (lp - lm) / (2.0 * eps)
        assert abs(analytic - fd) < 1e-3, f"mode={mode} analytic={analytic} fd={fd}"


def test_source_disjoint_derangement_and_mean_intervention() -> None:
    # 3 variants per source ID (simulating clean, tiny_scar, medium_patch)
    sids = ["s0", "s0", "s0", "s1", "s1", "s1", "s2", "s2", "s2"]
    perm = build_source_disjoint_derangement(sids, seed=607)
    assert len(perm) == len(sids)
    assert sorted(perm.tolist()) == list(range(len(sids)))
    for i, j in enumerate(perm):
        assert sids[int(j)] != sids[i]

    # Mean intervention changes output relative to non-constant alpha
    head = Scale2AdaptiveHead(mode="adaptive", c_cnn=4, c_swin=4, hidden=4)
    dc = torch.tensor([[0.1, 3.0], [3.0, 0.2]], dtype=torch.float32)
    dv = torch.tensor([[3.0, 0.2], [0.1, 3.0]], dtype=torch.float32)
    a_var = torch.tensor([0.9, 0.1], dtype=torch.float32)
    a_mean = torch.full((2,), 0.5, dtype=torch.float32)
    m_var, _ = head.fuse_scale2(dc, dv, a_var, 1, 2)
    m_mean, _ = head.fuse_scale2(dc, dv, a_mean, 1, 2)
    assert not torch.allclose(m_var, m_mean)
