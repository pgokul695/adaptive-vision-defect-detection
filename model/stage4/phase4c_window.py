"""Phase 4C 112x112 fixed center (F) and summed-area anomaly-guided (G) crop selectors."""
from __future__ import annotations

from typing import Tuple
import numpy as np


def center_window_112(grid_size: int = 224, win_size: int = 112) -> Tuple[int, int, int, int]:
    y0 = (grid_size - win_size) // 2
    x0 = (grid_size - win_size) // 2
    return (y0, y0 + win_size, x0, x0 + win_size)


def anomaly_guided_window_112(
    amap_2d: np.ndarray,
    win_size: int = 112,
) -> Tuple[int, int, int, int]:
    """Select valid win_size x win_size window maximizing sum of continuous anomaly map.

    Uses exact FP64 summed-area table. Ties are broken by minimum squared Euclidean
    distance to the center window top-left, then row-major (y0, x0).
    A constant map always yields the center window.
    """
    h, w = amap_2d.shape
    if h < win_size or w < win_size:
        raise ValueError(f"Map shape {amap_2d.shape} smaller than window {win_size}")

    arr = np.asarray(amap_2d, dtype=np.float64)
    sat = np.zeros((h + 1, w + 1), dtype=np.float64)
    sat[1:, 1:] = np.cumsum(np.cumsum(arr, axis=0), axis=1)

    max_y0 = h - win_size
    max_x0 = w - win_size
    # Vectorized window sums for all (max_y0+1) x (max_x0+1) valid top-left positions
    win_sums = (
        sat[win_size:, win_size:]
        - sat[:-win_size, win_size:]
        - sat[win_size:, :-win_size]
        + sat[:-win_size, :-win_size]
    )

    max_sum = float(win_sums.max())
    tol = 1e-9 * max(1.0, abs(max_sum))
    tied_ys, tied_xs = np.where(win_sums >= max_sum - tol)

    cy0 = max_y0 / 2.0
    cx0 = max_x0 / 2.0
    best_key = None
    best_yx = (int(cy0), int(cx0))
    for y0, x0 in zip(tied_ys.tolist(), tied_xs.tolist()):
        dist2 = (y0 - cy0) ** 2 + (x0 - cx0) ** 2
        key = (dist2, y0, x0)
        if best_key is None or key < best_key:
            best_key = key
            best_yx = (y0, x0)

    y0, x0 = best_yx
    return (y0, y0 + win_size, x0, x0 + win_size)
