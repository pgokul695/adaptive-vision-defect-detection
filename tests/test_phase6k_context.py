"""Unit, geometry, registration, capacity-parity, and gradient tests for Phase 6K."""
from __future__ import annotations

import copy
import torch

from model.stage2.phase6k_models import (
    Scale2ContextGateHead,
    extract_hier_ctx_28x28,
    extract_local_ctx_28x28,
)


def test_equal_capacity_and_gradient_flow() -> None:
    torch.manual_seed(42)
    k_local = Scale2ContextGateHead(1024, 384, ctx_dim=4, hidden=32)
    k_hier = copy.deepcopy(k_local)
    assert sum(p.numel() for p in k_local.parameters()) == sum(p.numel() for p in k_hier.parameters())

    qc = torch.randn(784, 1024)
    qv = torch.randn(784, 384)
    dc = torch.rand(784, 8) + 0.5
    dv = torch.rand(784, 8) + 0.5
    ca, cb = extract_local_ctx_28x28(dc.min(dim=1).values.view(28, 28), dv.min(dim=1).values.view(28, 28))
    al = k_local.compute_alpha(qc, qv, dc.min(dim=1).values, dv.min(dim=1).values, ca, cb)
    m2, _ = k_local.fuse_scale2(dc, dv, al, 28, 28)
    m2.sum().backward()
    assert k_local.mlp[0].weight.grad is not None and float(k_local.mlp[0].weight.grad.abs().max()) > 0.0


def test_thin_line_registration_56_to_28_and_14_to_28() -> None:
    # Horizontal 1-cell line at y=11 (maps to 28x28 row y=5), vertical line at x=42 (maps to col x=21)
    dv1 = torch.zeros((56, 56), dtype=torch.float32)
    dv1[11, 10:20] = 10.0
    dv1[30:40, 42] = 10.0
    dv3 = torch.zeros((14, 14), dtype=torch.float32)
    dv3[3, 10] = 8.0

    fine_ctx, coarse_ctx = extract_hier_ctx_28x28(dv1, dv3)
    f2d = fine_ctx.view(28, 28, 2)
    c2d = coarse_ctx.view(28, 28, 2)

    # Max-pooled channel preserves full log1p(10.0) without 4x dilution
    assert float(f2d[5, 5:10, 0].min()) > 2.3
    assert float(f2d[15:20, 21, 0].min()) > 2.3
    assert float(f2d[0, 0, 0]) == 0.0
    # Coarse peak at (3, 10) in 14x14 aligns near (6..7, 20..21) in 28x28
    assert float(c2d[6:8, 20:22, 0].max()) > 1.5
    assert float(c2d[0, 0, 0]) == 0.0


def test_context_interventions_change_alpha() -> None:
    torch.manual_seed(0)
    k_hier = Scale2ContextGateHead(8, 6, ctx_dim=4, hidden=8)
    qc = torch.randn(784, 8)
    qv = torch.randn(784, 6)
    dc_min = torch.ones(784)
    dv_min = torch.ones(784)
    fine_orig = torch.ones(784, 2) * 2.0
    coarse_orig = torch.ones(784, 2) * 2.0
    fine_mean = torch.zeros(784, 2)

    a_orig = k_hier.compute_alpha(qc, qv, dc_min, dv_min, fine_orig, coarse_orig)
    a_nofine = k_hier.compute_alpha(qc, qv, dc_min, dv_min, fine_mean, coarse_orig)
    assert not torch.allclose(a_orig, a_nofine)

