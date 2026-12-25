"""Unit tests for Phase 3F.1 PatchCore-inspired frozen ResNet-50 1-NN detector."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest
import torch

from model.stage2.patch_nn import PatchNNDetector, build_category_bank, load_category_bank, save_category_bank


def test_chunked_1nn_matches_bruteforce_and_unchunked():
    torch.manual_seed(0)
    q = torch.randn(3, 16, 64, dtype=torch.float32)
    b = torch.randn(105, 64, dtype=torch.float32)

    # Brute-force reference
    bf = torch.zeros(3, 16, dtype=torch.float32)
    for i in range(3):
        for p in range(16):
            bf[i, p] = torch.sqrt(((b - q[i, p]) ** 2).sum(dim=1)).min()

    unchunked = PatchNNDetector.chunked_exact_1nn(q, b, bank_chunk_size=1000)
    chunked = PatchNNDetector.chunked_exact_1nn(q, b, bank_chunk_size=17)
    assert torch.allclose(unchunked, bf, atol=1e-5)
    assert torch.allclose(chunked, bf, atol=1e-5)


def test_heatmap_alignment_and_scoring_rules():
    det = PatchNNDetector(pretrained=False)
    x = torch.randn(2, 3, 224, 224)
    bank = torch.randn(50, 1536, dtype=torch.float32)
    out = det.predict_with_bank(x, bank, bank_chunk_size=20)
    assert out["anomaly_map"].shape == (2, 1, 224, 224)
    assert out["anomaly_score"].shape == (2,)
    assert out["diag_top1pct_score"].shape == (2,)
    assert torch.allclose(out["anomaly_score"], out["anomaly_map"].amax(dim=(1, 2, 3)))
    assert torch.all(out["diag_top1pct_score"] <= out["anomaly_score"] + 1e-6)


def test_split_leakage_and_category_isolation_rejected(tmp_path: Path):
    det = PatchNNDetector(pretrained=False)
    bad_split = [{"sample_id": "a", "category": "bottle", "category_id": 0, "experimental_split": "calib_nominal", "status": "normal", "image_path": "x.png"}]
    with pytest.raises(RuntimeError, match="Split leakage"):
        build_category_bank(det, "bottle", 0, bad_split, tmp_path, torch.device("cpu"))

    bad_cat = [{"sample_id": "a", "category": "cable", "category_id": 1, "experimental_split": "train_nominal", "status": "normal", "image_path": "x.png"}]
    with pytest.raises(RuntimeError, match="Category isolation"):
        build_category_bank(det, "bottle", 0, bad_cat, tmp_path, torch.device("cpu"))


def test_deterministic_sampling_and_save_load_parity(tmp_path: Path):
    from PIL import Image
    for idx in range(3):
        p = tmp_path / f"img_{idx}.png"
        Image.fromarray(np.full((64, 64, 3), idx * 40, dtype=np.uint8)).save(p)

    samples = [
        {"sample_id": f"id_{i}", "category": "bottle", "category_id": 0, "experimental_split": "train_nominal", "status": "normal", "image_path": f"img_{i}.png"}
        for i in [2, 0, 1]  # deliberately unsorted
    ]
    det = PatchNNDetector(pretrained=False)
    b1 = build_category_bank(det, "bottle", 0, samples, tmp_path, torch.device("cpu"), sample_fraction=0.10)
    b2 = build_category_bank(det, "bottle", 0, list(reversed(samples)), tmp_path, torch.device("cpu"), sample_fraction=0.10)

    assert b1["bank_sha256"] == b2["bank_sha256"]
    assert np.array_equal(b1["selected_indices"], b2["selected_indices"])
    assert b1["source_sample_ids"] == ["id_0", "id_1", "id_2"]

    bank_path = tmp_path / "bottle_bank.pt"
    save_category_bank(b1, bank_path)
    loaded = load_category_bank(bank_path)
    assert torch.equal(loaded["bank_tensor"], b1["bank_tensor"])
    assert loaded["bank_sha256"] == b1["bank_sha256"]

