"""Unit tests for Phase 6E nested 2x2 bank expansion, A subseteq B, and raw 1-NN monotonicity."""
from __future__ import annotations

import numpy as np
import torch


def expand_2x2_nested_indices(sel448_even: np.ndarray, h448: int, w448: int) -> np.ndarray:
    """Given (img_i, 2y, 2x) indices on h448 x w448, return all 4 cells of each 2x2 block."""
    p448 = h448 * w448
    img_i = sel448_even // p448
    rem = sel448_even % p448
    y0 = rem // w448
    x0 = rem % w448
    assert np.all((y0 % 2 == 0) & (x0 % 2 == 0))
    c00 = img_i * p448 + y0 * w448 + x0
    c01 = img_i * p448 + y0 * w448 + (x0 + 1)
    c10 = img_i * p448 + (y0 + 1) * w448 + x0
    c11 = img_i * p448 + (y0 + 1) * w448 + (x0 + 1)
    out = np.concatenate([c00, c01, c10, c11], axis=0)
    assert len(np.unique(out)) == len(out) == 4 * len(sel448_even)
    return out


def test_nested_2x2_uniqueness_and_raw_1nn_monotonicity():
    h448, w448 = 14, 14
    p448 = h448 * w448
    # 4 anchors from 2 images
    anchors = np.array([0, 2 * w448 + 4, p448 + 6 * w448 + 8, p448 + 12 * w448 + 12], dtype=np.int64)
    expanded = expand_2x2_nested_indices(anchors, h448, w448)
    assert set(anchors.tolist()).issubset(set(expanded.tolist()))

    rng = torch.Generator().manual_seed(0)
    feat_all = torch.randn((2 * p448, 16), generator=rng)
    q = torch.randn((20, 16), generator=rng)
    bank_a = feat_all[torch.from_numpy(anchors)]
    bank_b = feat_all[torch.from_numpy(expanded)]
    d_a = torch.cdist(q, bank_a, p=2.0).min(dim=1).values ** 2
    d_b = torch.cdist(q, bank_b, p=2.0).min(dim=1).values ** 2
    assert torch.all(d_b <= d_a + 1e-5)

