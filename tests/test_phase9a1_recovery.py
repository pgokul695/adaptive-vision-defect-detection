"""Regression tests for Phase 9A.1 carpet boundary, exclusion, FP32, and cache isolation."""

from __future__ import annotations

import json
from pathlib import Path

from model.stage5.s0_58_adapter import ROOT, S058Adapter


def test_dev5_fit_and_calib_exclusion() -> None:
    inv = json.loads((ROOT / "docs/phase8j/nominal_source_inventory.json").read_text(encoding="utf-8"))
    for cat in ("screw", "cable", "grid", "capsule", "wood"):
        fit = set(inv[cat]["rebuilt_fit_ids"])
        cal = set(inv[cat]["expanded_calib_ids"])
        assert len(cal) == 59
        assert not (fit & cal)


def test_carpet_boundary_single_image_parity() -> None:
    ad = S058Adapter(root=ROOT, max_resident_products=1)
    p1 = json.loads((ROOT / "model/data/manifests/v1/p1_one_class_mvtec_ad1.json").read_text(encoding="utf-8"))
    by_sid = {str(s["sample_id"]): s for s in p1["samples"]}
    img_bytes = (ROOT / "mvtec_anomaly_detection" / by_sid["mvtec_ad1:carpet:train/good/052.png"]["image_path"]).read_bytes()
    out = ad.predict("carpet", img_bytes)
    assert out["decision"] == "normal"
    assert abs(out["score"] - ad.thresholds["carpet"]) == 0.0

