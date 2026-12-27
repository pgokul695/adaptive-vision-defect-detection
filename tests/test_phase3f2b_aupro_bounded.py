"""Unit tests for Phase 3F.2B bounded-memory exact AUPRO evaluator."""
from __future__ import annotations

from pathlib import Path
import numpy as np

from model.stage2.aupro_bounded import compute_bounded_aupro
from model.stage2.aupro_reference import compute_reference_aupro


def test_bounded_aupro_matches_reference_exact_with_ties_and_clean_images():
    rng = np.random.default_rng(99)
    gt = np.zeros((5, 24, 24), dtype=np.uint8)
    gt[0, 2:4, 2:10] = 1     # thin region (16 px)
    gt[0, 12:18, 12:18] = 1  # large region (36 px)
    gt[1, 5:8, 5:9] = 1      # another image region (12 px)
    # images 2, 3, 4 are clean normals

    # Quantize to create many cross-chunk ties
    pred = np.round(rng.uniform(0.0, 1.0, size=(5, 24, 24)), 2).astype(np.float32)

    for max_fpr in (0.05, 0.30):
        ref = compute_reference_aupro(pred, gt, max_fpr=max_fpr)["aupro"]
        bnd = compute_bounded_aupro((pred, gt), max_fpr=max_fpr, num_bins=16)["aupro"]
        assert np.isclose(ref, bnd, atol=1e-12)


def test_bounded_aupro_temp_cleanup():
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        gt = np.zeros((2, 16, 16), dtype=np.uint8); gt[0, 4:8, 4:8] = 1
        pred = np.random.rand(2, 16, 16).astype(np.float32)
        res = compute_bounded_aupro((pred, gt), max_fpr=0.05, temp_root=td_p)
        assert 0.0 <= res["aupro"] <= 1.0
        assert list(td_p.iterdir()) == []  # temp subdir cleaned up


def test_final_eval_lock_valid_and_blocks_tampered(tmp_path: Path):
    import json
    from model.stage2.phase3f2_prepare import verify_ad2_eval_lock
    lock_path = Path(__file__).resolve().parent.parent / "docs/phase3f2b/phase3f2_final_eval_lock.json"
    if lock_path.is_file():
        lock = verify_ad2_eval_lock(lock_path)
        assert len(lock["bank_hashes"]) == 8 and len(lock["checkpoint_hashes"]) == 6
    tampered = tmp_path / "bad_lock.json"
    tampered.write_text(json.dumps({"status": "authorized_final_eval", "protocol_sha256": ""}), encoding="utf-8")
    import pytest
    with pytest.raises(RuntimeError):
        verify_ad2_eval_lock(tampered)

