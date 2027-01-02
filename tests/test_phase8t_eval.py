"""Unit tests for Phase 8T rank-58 calibration audit."""

from __future__ import annotations

import numpy as np

from model.stage2.phase8t_eval import rank_threshold_from_59


def test_rank_threshold_from_59_ranks_57_and_58() -> None:
    arr = np.arange(1, 60, dtype=np.float64)
    r57 = rank_threshold_from_59(arr, 57)
    r58 = rank_threshold_from_59(arr, 58)
    assert r57["tau"] == 57.0 and r57["calib_self_fp"] == 2
    assert r58["tau"] == 58.0 and r58["calib_self_fp"] == 1
    assert r58["tau"] >= r57["tau"]

