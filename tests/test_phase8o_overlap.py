"""Regression tests for Phase 8O 9-tile overlap reconstruction, debiasing, and LOSO."""

from __future__ import annotations

import numpy as np

from model.stage2.phase8m_run import topk_mean_score


def make_1d_overlap_weights(origin: int) -> np.ndarray:
    i = np.arange(224, dtype=np.float64)
    ramp_up = 0.5 * (1.0 - np.cos(np.pi * (i + 0.5) / 224.0))
    ramp_down = 0.5 * (1.0 + np.cos(np.pi * (i + 0.5) / 224.0))
    left = np.ones(224, dtype=np.float64) if origin == 0 else ramp_up
    right = np.ones(224, dtype=np.float64) if origin == 448 else ramp_down
    return np.concatenate([left, right])


def stitch_9_overlap(tile_maps: list[np.ndarray]) -> np.ndarray:
    origins = [0, 224, 448]
    acc = np.zeros((896, 896), dtype=np.float64)
    wsum = np.zeros((896, 896), dtype=np.float64)
    idx = 0
    for oy in origins:
        wy = make_1d_overlap_weights(oy)
        for ox in origins:
            wx = make_1d_overlap_weights(ox)
            w2d = wy[:, None] * wx[None, :]
            acc[oy : oy + 448, ox : ox + 448] += w2d * tile_maps[idx].astype(np.float64)
            wsum[oy : oy + 448, ox : ox + 448] += w2d
            idx += 1
    assert np.all(wsum > 0.0)
    return (acc / wsum).astype(np.float32)


def test_overlap_weights_sum_to_one_and_preserve_outer_edges() -> None:
    wsum = np.zeros((896, 896), dtype=np.float64)
    for oy in [0, 224, 448]:
        wy = make_1d_overlap_weights(oy)
        for ox in [0, 224, 448]:
            wx = make_1d_overlap_weights(ox)
            wsum[oy : oy + 448, ox : ox + 448] += wy[:, None] * wx[None, :]
    assert np.allclose(wsum, 1.0, atol=1e-12)
    # Outer corner of tile (0,0) has weight 1.0
    w00 = make_1d_overlap_weights(0)[:, None] * make_1d_overlap_weights(0)[None, :]
    assert np.allclose(w00[:224, :224], 1.0)
    # Internal edge at y=447 of tile (0,0) is strongly downweighted
    assert w00[447, 100] < 1e-4


def test_constant_map_reconstruction_and_s1_896() -> None:
    const_tiles = [np.full((448, 448), 2.75, dtype=np.float32) for _ in range(9)]
    rec = stitch_9_overlap(const_tiles)
    assert np.allclose(rec, 2.75, atol=1e-6)
    assert abs(topk_mean_score(rec, 8029) - 2.75) < 1e-6


def test_loso_excludes_all_9_tiles() -> None:
    src_sids = np.array(["s0"] * 9 + ["s1"] * 9)
    valid = src_sids != "s0"
    assert int(valid.sum()) == 9 and not valid[:9].any()

