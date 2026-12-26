"""Unit tests for Phase 4C 112x112 summed-area window selection, tie-breaking, and boundaries."""
from __future__ import annotations

import numpy as np

from model.stage4.phase4c_window import anomaly_guided_window_112, center_window_112


def test_constant_map_yields_exact_center():
    assert center_window_112(224, 112) == (56, 168, 56, 168)
    for c in (0.0, 1.0, 42.5):
        m = np.full((224, 224), c, dtype=np.float32)
        assert anomaly_guided_window_112(m, 112) == (56, 168, 56, 168)


def test_matches_bruteforce_on_random_and_boundary_maps():
    rng = np.random.default_rng(123)
    m = rng.uniform(0.0, 10.0, size=(32, 32)).astype(np.float32)
    win = 16
    best_sum = -1.0
    best_yx = (0, 0)
    for y0 in range(32 - win + 1):
        for x0 in range(32 - win + 1):
            s = float(m[y0 : y0 + win, x0 : x0 + win].sum())
            if s > best_sum + 1e-9:
                best_sum = s
                best_yx = (y0, x0)
    y1, y2, x1, x2 = anomaly_guided_window_112(m, win_size=win)
    assert (y1, x1) == best_yx and (y2 - y1) == win and (x2 - x1) == win

    # Bottom-right corner peak
    m_br = np.zeros((224, 224), dtype=np.float32)
    m_br[210:224, 210:224] = 5.0
    assert anomaly_guided_window_112(m_br, 112) == (112, 224, 112, 224)


def test_tie_breaking_center_then_row_major():
    # Two symmetric peaks at top-left (0,0) and bottom-right (223,223): equal distance to center (56,56) -> row-major picks (0,0)
    m = np.zeros((224, 224), dtype=np.float32)
    m[0, 0] = 10.0
    m[223, 223] = 10.0
    assert anomaly_guided_window_112(m, 112) == (0, 112, 0, 112)
