"""Unit tests for Phase 3F.2A AD2 split guards, eval lock gate, and non-square geometry/AUPRO."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pytest
from PIL import Image

from model.data.transforms import PairedTransform, invert_map_to_original
from model.stage2.aupro_reference import compute_reference_aupro
from model.stage2.phase3f2_prepare import assert_ad2_normal_only_manifest, verify_ad2_eval_lock

ROOT_DIR = Path(__file__).resolve().parent.parent


def test_ad2_normal_manifest_no_calib_or_test_leakage():
    m = json.loads((ROOT_DIR / "docs/phase3f2a/ad2_normal_manifest.json").read_text(encoding="utf-8"))
    assert_ad2_normal_only_manifest(m)

    bad = json.loads(json.dumps(m))
    bad["samples"][0]["image_path"] = "can/test_public/good/000.png"
    with pytest.raises(RuntimeError, match="Forbidden sample"):
        assert_ad2_normal_only_manifest(bad)


def test_eval_gate_refuses_without_authorized_lock(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        verify_ad2_eval_lock(tmp_path / "missing_lock.json")
    bad_lock = tmp_path / "lock.json"
    bad_lock.write_text(json.dumps({"status": "draft"}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="not authorized"):
        verify_ad2_eval_lock(bad_lock)


def test_nonsquare_geometry_thin_defect_and_aupro_0_05():
    # Non-square 400x100 image (4:1 aspect like sheet_metal 4224x1056) with thin defect & disconnected region
    img = Image.fromarray(np.zeros((100, 400, 3), dtype=np.uint8))
    mask = np.zeros((100, 400), dtype=np.uint8)
    mask[20:22, 50:150] = 1   # thin defect
    mask[70:80, 300:320] = 1  # second disconnected region
    tf = PairedTransform(profile="test", image_size=224)
    img_t, mask_t, meta = tf(img, Image.fromarray(mask * 255))
    assert img_t.shape == (3, 224, 224) and mask_t.shape == (1, 224, 224)

    # Reconstruct 224x224 map back to original 100x400 resolution
    pred_224 = mask_t.squeeze(0).numpy().astype(np.float32) * 0.9 + 0.05
    pred_orig = invert_map_to_original(pred_224, meta, is_mask=False)
    assert pred_orig.shape == (100, 400)

    res = compute_reference_aupro(pred_orig[None, ...], mask[None, ...], max_fpr=0.05)
    assert res["num_regions"] == 2
    assert res["aupro"] > 0.90

