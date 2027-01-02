"""Unit tests for Phase 8X toothbrush small-sample evaluation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from model.stage2.phase8x_run import build_toothbrush_split, max_threshold_from_29


def test_build_toothbrush_split_counts_and_disjointness() -> None:
    p1 = json.loads(Path("model/data/manifests/v1/p1_one_class_mvtec_ad1.json").read_text(encoding="utf-8"))
    sp = build_toothbrush_split(p1["samples"])
    assert len(sp["val_sids"]) == 6
    assert len(sp["exp_sids"]) == 29
    assert len(sp["fit_sids"]) == 25
    assert not (set(sp["exp_sids"]) & set(sp["fit_sids"]))
    assert not (set(sp["exp_sids"]) & set(sp["val_sids"]))
    assert not (set(sp["fit_sids"]) & set(sp["val_sids"]))


def test_max_threshold_from_29_strict_gt() -> None:
    arr = np.arange(1, 30, dtype=np.float64)
    res = max_threshold_from_29(arr)
    assert res["tau"] == 29.0
    assert res["calib_self_fp"] == 0
    assert res["calib_eq_tau"] == 1

