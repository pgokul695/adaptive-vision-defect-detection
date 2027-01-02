"""Unit tests for Phase 8S multi-resolution detection audit."""

from __future__ import annotations

import numpy as np

from model.stage2.phase8s_eval import c1_threshold_from_59


def test_c1_threshold_from_59_strict_gt_and_ties() -> None:
    arr = np.arange(1, 60, dtype=np.float64)
    res = c1_threshold_from_59(arr)
    assert res["tau"] == 57.0
    assert res["k"] == 57
    assert res["n_calib"] == 59
    assert res["calib_self_fp"] == 2
    assert res["calib_eq_tau"] == 1

    # Explicit tie at 57th order statistic
    tied = arr.copy()
    tied[57] = 57.0  # 58th element equals 57th
    res_tie = c1_threshold_from_59(tied)
    assert res_tie["tau"] == 57.0
    assert res_tie["calib_self_fp"] == 1
    assert res_tie["calib_eq_tau"] == 2

