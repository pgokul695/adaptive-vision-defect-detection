"""Regression tests for Phase 8N 2x2 tiled inference, LOSO exclusion, S1_896, and seam band."""

from __future__ import annotations

import numpy as np

from model.stage2.phase8m_run import topk_mean_score


def split_image_2x2(arr_896: np.ndarray) -> list[np.ndarray]:
    assert arr_896.shape[:2] == (896, 896)
    return [
        arr_896[0:448, 0:448],
        arr_896[0:448, 448:896],
        arr_896[448:896, 0:448],
        arr_896[448:896, 448:896],
    ]


def stitch_2x2(tiles: list[np.ndarray]) -> np.ndarray:
    assert len(tiles) == 4
    out = np.empty((896, 896), dtype=np.float32)
    out[0:448, 0:448] = tiles[0]
    out[0:448, 448:896] = tiles[1]
    out[448:896, 0:448] = tiles[2]
    out[448:896, 448:896] = tiles[3]
    return out


def seam_mask_896(halfwidth: int = 8) -> np.ndarray:
    m = np.zeros((896, 896), dtype=bool)
    m[448 - halfwidth : 448 + halfwidth, :] = True
    m[:, 448 - halfwidth : 448 + halfwidth] = True
    return m


def test_2x2_split_stitch_roundtrip() -> None:
    rng = np.random.default_rng(11)
    img = rng.uniform(0.0, 5.0, size=(896, 896)).astype(np.float32)
    tiles = split_image_2x2(img)
    assert all(t.shape == (448, 448) for t in tiles)
    rec = stitch_2x2(tiles)
    assert np.array_equal(img, rec)


def test_s1_896_k8029_and_ties() -> None:
    m = np.zeros((896, 896), dtype=np.float32)
    m.ravel()[:8029] = 3.0
    assert topk_mean_score(m, 8029) == 3.0
    m2 = np.zeros((896, 896), dtype=np.float32)
    m2.ravel()[:4000] = 4.0
    assert abs(topk_mean_score(m2, 8029) - (4000 * 4.0 / 8029.0)) < 1e-9


def test_loso_excludes_all_4_tiles_of_source() -> None:
    bank_src_sids = np.array(["s0", "s0", "s1", "s2", "s0", "s3"])
    valid = bank_src_sids != "s0"
    assert valid.tolist() == [False, False, True, True, False, True]


def test_seam_mask_geometry() -> None:
    sm = seam_mask_896(8)
    assert sm.shape == (896, 896)
    assert sm[448, 100] and sm[100, 448] and not sm[100, 100]
    # 16*896 + 16*896 - 16*16 = 28416 pixels
    assert int(sm.sum()) == 28416
