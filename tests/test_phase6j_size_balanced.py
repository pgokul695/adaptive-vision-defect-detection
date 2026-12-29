"""Unit tests for Phase 6J thin-mask survival and size-balanced CutPaste stream."""
from __future__ import annotations

import random
import torch

from model.stage2.phase6i_reliability import compute_reliability_target_28x28, reliability_aux_loss
from model.stage2.synthetic import generate_cutpaste


def test_thin_mask_fixtures_survive_reliability_loss() -> None:
    d_cln = torch.ones((28, 28), dtype=torch.float32)
    d_cnn = d_cln.clone()
    d_swin = d_cln.clone()

    # 1x10 thin horizontal scar inside cell (8, 8)
    m_1x10 = torch.zeros((448, 448), dtype=torch.float32)
    m_1x10[128, 128:138] = 1.0
    d_cnn[8, 8] = 4.5
    p_star, rw = compute_reliability_target_28x28(d_cnn, d_swin, d_cln, d_cln, 0.5, 0.5, m_1x10)
    assert float(rw.view(28, 28)[8, 8]) > 0.2
    assert float(p_star.view(28, 28)[8, 8]) > 0.9

    # 2x2 tiny speck inside cell (10, 10)
    m_2x2 = torch.zeros((448, 448), dtype=torch.float32)
    m_2x2[160:162, 160:162] = 1.0
    d_swin2 = d_cln.clone()
    d_swin2[10, 10] = 4.5
    p_s, rw_s = compute_reliability_target_28x28(d_cln, d_swin2, d_cln, d_cln, 0.5, 0.5, m_2x2)
    assert float(rw_s.view(28, 28)[10, 10]) > 0.2
    assert float(p_s.view(28, 28)[10, 10]) < 0.1

    alpha = torch.full((784,), 0.5, requires_grad=True)
    loss = reliability_aux_loss(alpha, p_s, rw_s)
    loss.backward()
    assert alpha.grad is not None and float(alpha.grad.abs().max()) > 0.0


def test_size_balanced_cutpaste_bands() -> None:
    img = torch.rand(3, 448, 448)
    rng = random.Random(42)
    small_areas, orig_areas = [], []
    for i in range(40):
        band = (0.0015, 0.01) if (i % 2 == 0) else (0.03, 0.18)
        _, m = generate_cutpaste(img, rng, patch_ratio_range=band)
        area_frac = float(m.sum().item()) / (448.0 * 448.0)
        if i % 2 == 0:
            small_areas.append(area_frac)
        else:
            orig_areas.append(area_frac)
    assert max(small_areas) < 0.015
    assert min(orig_areas) > 0.025

