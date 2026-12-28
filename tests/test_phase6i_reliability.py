"""Unit tests for Phase 6I training-only reliability target and auxiliary loss."""
from __future__ import annotations

import torch

from model.stage2.phase6i_reliability import compute_reliability_target_28x28, reliability_aux_loss


def test_reliability_target_cases() -> None:
    d_cln = torch.ones((28, 28), dtype=torch.float32)
    mask = torch.zeros((448, 448), dtype=torch.float32)
    mask[64:128, 64:128] = 1.0  # covers cells [4:8, 4:8]

    # 1. CNN-better case
    d_cnn = d_cln.clone(); d_cnn[4:8, 4:8] = 5.0
    d_swin = d_cln.clone(); d_swin[4:8, 4:8] = 1.5
    p_c, w_c = compute_reliability_target_28x28(d_cnn, d_swin, d_cln, d_cln, 0.5, 0.5, mask)
    p_c2d = p_c.view(28, 28); w_c2d = w_c.view(28, 28)
    assert float(p_c2d[4:8, 4:8].mean()) > 0.9
    assert float(w_c2d[4:8, 4:8].mean()) > 0.5
    assert float(w_c2d[0:4, 0:4].max()) == 0.0  # normal background has zero reliability weight

    # 2. Swin-better case
    p_s, w_s = compute_reliability_target_28x28(d_swin, d_cnn, d_cln, d_cln, 0.5, 0.5, mask)
    assert float(p_s.view(28, 28)[4:8, 4:8].mean()) < 0.1
    assert float(w_s.view(28, 28)[4:8, 4:8].mean()) > 0.5

    # 3. Tied case -> p* == 0.5 and weight == 0
    p_t, w_t = compute_reliability_target_28x28(d_cnn, d_cnn, d_cln, d_cln, 0.5, 0.5, mask)
    assert torch.allclose(p_t.view(28, 28)[4:8, 4:8], torch.full((4, 4), 0.5))
    assert float(w_t.max()) == 0.0

    # 4. Neither-useful case -> weight == 0
    d_low = d_cln.clone(); d_low[4:8, 4:8] = 1.1
    _, w_n = compute_reliability_target_28x28(d_low, d_cln, d_cln, d_cln, 0.5, 0.5, mask)
    assert float(w_n.max()) == 0.0

    # 5. Tiny fractional mask (2x2 pixels inside 16x16 cell) preserves >0 weight
    tiny_mask = torch.zeros((448, 448), dtype=torch.float32)
    tiny_mask[64:66, 64:66] = 1.0
    d_cnn_t = d_cln.clone(); d_cnn_t[4, 4] = 5.0
    _, w_tiny = compute_reliability_target_28x28(d_cnn_t, d_cln, d_cln, d_cln, 0.5, 0.5, tiny_mask)
    assert float(w_tiny.view(28, 28)[4, 4]) > 0.2

    # 6. Loss gradient flows cleanly
    alpha = torch.full((784,), 0.5, requires_grad=True)
    loss = reliability_aux_loss(alpha, p_c, w_c)
    loss.backward()
    assert alpha.grad is not None and float(alpha.grad.abs().max()) > 0.0

