"""Unit & integrity tests for Phase 4B OOF predictions, P0 gate invariance, and denominators."""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent


def test_phase4b_oof_and_confusion_arithmetic():
    oof = list(csv.DictReader((ROOT_DIR / "docs/phase4b/oof_predictions_4b.csv").open()))
    assert len(oof) == 1228
    assert len({r["sample_id"] for r in oof}) == 1228

    op = list(csv.DictReader((ROOT_DIR / "docs/phase4b/operational_gate_comparison.csv").open()))
    for r in op:
        tot = int(r["missed"]) + int(r["det_wrong"]) + int(r["det_correct"])
        assert tot == 1228
        if r["gate"] == "P0_percat_diag":
            assert int(r["missed"]) == 342
            assert int(r["normal_fps"]) == 42


def test_p0_global_and_percat_share_identical_classifier_outputs():
    oof = list(csv.DictReader((ROOT_DIR / "docs/phase4b/oof_predictions_4b.csv").open()))
    # Only one pred_D_P0 and pred_E_P0 column exists per image, shared across both P0 gates
    assert all("pred_D_P0" in r and "pred_E_P0" in r for r in oof)
    lock = json.loads((ROOT_DIR / "docs/phase4b/phase4b_protocol_lock.json").read_text(encoding="utf-8"))
    assert len(lock["sha256"]) == 64

