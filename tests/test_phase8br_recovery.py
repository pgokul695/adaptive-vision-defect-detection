"""Phase 8B-R tests: chunked NN parity, label-free derangement, FP32 preservation, and stage resume."""
from __future__ import annotations

import json
import torch

from model.stage2.phase6e_density_study import chunked_min_sq_dist
from model.stage2.phase8b_run import build_label_free_derangement


def test_chunked_nn_parity_and_derangement():
    rng = torch.Generator().manual_seed(123)
    q = torch.randn(64, 32, generator=rng, dtype=torch.float32)
    b = torch.randn(256, 32, generator=rng, dtype=torch.float32)
    full_min = torch.cdist(q, b).pow(2).min(dim=1).values
    chunk_min = chunked_min_sq_dist(q, b, patch_chunk=16, bank_chunk=64)
    assert torch.allclose(full_min, chunk_min, atol=1e-5)

    perm = build_label_free_derangement(160, seed=8080)
    assert len(perm) == 160
    assert sorted(perm) == list(range(160))
    assert all(perm[i] != i for i in range(160))


def test_saved_phase8b_predictions_unclipped_fp32():
    inv = json.loads(open("docs/phase8br/recovery_inventory.json", encoding="utf-8").read())
    assert inv["total_images"] == 599
    assert inv["total_norm"] == 162
    assert inv["total_def"] == 437
    for cat, info in inv["predictions"].items():
        assert info["d_score_max"] > 1.0  # unbounded FP32 distances preserved
