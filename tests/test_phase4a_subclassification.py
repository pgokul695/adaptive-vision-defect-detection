"""Unit & integrity tests for Phase 4A subclassification manifest, crops, and OOF accounting."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from model.stage4.phase4a_run import bbox_from_mask, pred_bbox_from_map

ROOT_DIR = Path(__file__).resolve().parent.parent


def test_phase4a_manifest_group_disjointness_and_coverage():
    m = json.loads((ROOT_DIR / "docs/phase4a/phase4a_cv_manifest.json").read_text(encoding="utf-8"))
    assert m["n_eligible_categories"] == 14
    assert m["n_eligible_images"] == 1228
    assert m["n_eligible_classes"] == 72
    by_cat = {}
    for s in m["samples"]:
        by_cat.setdefault(s["category"], []).append(s)
    for cat, recs in by_cat.items():
        for f in range(5):
            tr_g = {r["source_image_id"] for r in recs if r["fold"] != f}
            va_g = {r["source_image_id"] for r in recs if r["fold"] == f}
            assert tr_g.isdisjoint(va_g), f"Group leakage in {cat} fold {f}"


def test_crop_geometry_and_no_gt_access_in_pred_crop():
    mask = np.zeros((224, 224), dtype=np.uint8)
    mask[5:15, 210:222] = 1
    y1, y2, x1, x2 = bbox_from_mask(mask, margin=16, size=224)
    assert y1 == 0 and y2 == 31 and x1 == 194 and x2 == 224

    empty = np.zeros((224, 224), dtype=np.float32)
    assert pred_bbox_from_map(empty, margin=16, size=224) == (0, 224, 0, 224)

    amap = np.zeros((224, 224), dtype=np.float32)
    amap[100:110, 100:110] = 10.0
    assert pred_bbox_from_map(amap, margin=16, size=224) == (84, 126, 84, 126)


def test_oof_completeness_and_end_to_end_denominators():
    oof = list(csv.DictReader((ROOT_DIR / "docs/phase4a/oof_predictions.csv").open()))
    assert len(oof) == 1228
    assert len({r["sample_id"] for r in oof}) == 1228
    errs = list(csv.DictReader((ROOT_DIR / "docs/phase4a/phase4a_error_breakdown.csv").open()))
    for r in errs:
        tot = int(r["missed_detection"]) + int(r["detected_misclassified"]) + int(r["detected_and_correct"])
        assert tot == int(r["eligible_defects"]) == 1228

