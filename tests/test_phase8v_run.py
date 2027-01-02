"""Unit tests for Phase 8V frozen S0_58 transfer."""

from __future__ import annotations

import json
from pathlib import Path

from model.stage2.phase8v_run import REMAINING_9, build_category_split


def test_build_category_split_disjoint_and_patch_count() -> None:
    p1 = json.loads(Path("model/data/manifests/v1/p1_one_class_mvtec_ad1.json").read_text(encoding="utf-8"))
    for cat in REMAINING_9:
        sp = build_category_split(p1["samples"], cat)
        assert len(sp["exp_sids"]) == 59
        assert len(sp["fit_sids"]) >= 129
        assert not (set(sp["exp_sids"]) & set(sp["fit_sids"]))
        assert not (set(sp["exp_sids"]) & set(sp["val_sids"]))
        assert not (set(sp["fit_sids"]) & set(sp["val_sids"]))

