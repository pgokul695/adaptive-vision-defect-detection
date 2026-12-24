"""Phase 3A unit and integration tests for multi-category Stage 2 infrastructure."""

from pathlib import Path
import numpy as np
import pytest
import torch

from model.data.samplers import ManifestDataset
from model.data.split_manager import SplitManager
from model.explainability import compute_attention_rollout, compute_fusion_importance, compute_gradcam
from model.pipeline import Stage2Model
from model.stage2 import (
    ARCHITECTURE_REGISTRY,
    CategoryEmbeddingModule,
    UnknownCategoryError,
    build_stage2_variant,
)
from model.stage2.calibration import Stage2Calibrator
from model.stage2.losses import Stage2Loss
from model.stage2.synthetic import ReproducibleSyntheticDataset

ROOT_DIR = Path(__file__).resolve().parent.parent
P1_MANIFEST = ROOT_DIR / "model/data/manifests/v1/p1_one_class_mvtec_ad1.json"


def test_architecture_registry_has_all_9_variants():
    expected = {
        "A0_CNN_ONLY", "A1_SWIN_ONLY", "A2_STATIC_CONCAT", "A3_FIXED_FUSION",
        "A4_ADAPTIVE_FUSION", "A5_CATEGORY_GATE", "A6_FILM", "A7_CATEGORY_ADAPTER", "A8_CATEGORY_HEAD",
    }
    assert set(ARCHITECTURE_REGISTRY.keys()) == expected


def test_category_embedding_non_contiguous_and_unknown_rejection():
    emb = CategoryEmbeddingModule({"bottle": 0, "carpet": 105, "sku_x": 1024}, embedding_dim=16, unknown_policy="reject")
    ids = torch.tensor([1024, 0, 105], dtype=torch.long)
    out = emb(ids)
    assert out.shape == (3, 16)
    with pytest.raises(UnknownCategoryError):
        _ = emb(torch.tensor([999], dtype=torch.long))


def test_mixed_category_forward_backward_and_frozen_backbones():
    cat_map = {"bottle": 0, "carpet": 3, "transistor": 12}
    imgs = torch.randn(3, 3, 224, 224)
    masks = torch.zeros(3, 1, 224, 224)
    masks[:, :, 50:100, 50:100] = 1.0
    cids = torch.tensor([0, 3, 12], dtype=torch.long)
    loss_fn = Stage2Loss(mode="focal_dice")

    for arch in ARCHITECTURE_REGISTRY:
        m = build_stage2_variant(arch, category_id_map=cat_map, emb_dim=16, pretrained_backbones=False)
        m.set_training_mode("F")
        m.train()
        if m.cnn_backbone is not None:
            assert not m.cnn_backbone.training
            assert all(not p.requires_grad for p in m.cnn_backbone.parameters())
        if m.vit_backbone is not None:
            assert not m.vit_backbone.training
            assert all(not p.requires_grad for p in m.vit_backbone.parameters())

        out = m(imgs, category_ids=cids)
        assert out["anomaly_map"].shape == (3, 1, 224, 224)
        assert out["anomaly_score"].shape == (3,)
        for g in out["gate_weights"]:
            assert float(g.min()) >= 0.0 and float(g.max()) <= 1.0
        loss, _ = loss_fn(out["anomaly_map"], masks)
        loss.backward()


def test_a4_preserves_legacy_stage2_numerics():
    legacy = Stage2Model(
        fusion_module=None,
        localization_head=None,
        config={"model": {"fusion": {"fusion_dim": 256, "gate_hidden_dim": 128}}, "dataset": {"image_size": 224}},
    )
    a4 = build_stage2_variant("A4_ADAPTIVE_FUSION", pretrained_backbones=False)
    # Copy weights from legacy to a4
    leg_sd = legacy.state_dict()
    a4_sd = a4.state_dict()
    mapped = {}
    for k, v in leg_sd.items():
        nk = k[len("fusion."):] if k.startswith("fusion.") else k
        if nk in a4_sd and a4_sd[nk].shape == v.shape:
            mapped[nk] = v
    missing, unexpected = a4.load_state_dict(mapped, strict=False)
    assert len(missing) == 0 and len(unexpected) == 0

    legacy.eval()
    a4.eval()
    x = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        o1 = legacy(x)
        o2 = a4(x)
    assert torch.allclose(o1["anomaly_map"], o2["anomaly_map"], atol=1e-5)
    assert torch.allclose(o1["anomaly_score"], o2["anomaly_score"], atol=1e-5)


def test_all_loss_modes_and_stability():
    p = torch.full((2, 1, 32, 32), 0.5)
    y_norm = torch.zeros((2, 1, 32, 32))
    y_small = torch.zeros((2, 1, 32, 32))
    y_small[0, 0, 10:12, 10:12] = 1.0
    for mode in Stage2Loss.MODES:
        lf = Stage2Loss(mode=mode)
        l1, _ = lf(p, y_norm)
        l2, _ = lf(p, y_small)
        assert torch.isfinite(l1) and torch.isfinite(l2)


@pytest.mark.skipif(not P1_MANIFEST.is_file(), reason="P1 manifest not built")
def test_reproducible_synthetic_and_calibration_isolation():
    m = SplitManager.load_manifest(P1_MANIFEST)
    ds = ManifestDataset(m, ROOT_DIR / "mvtec_anomaly_detection", split="val_nominal", categories=["bottle"], image_size=224)
    s1 = ReproducibleSyntheticDataset(ds, strategy="mixed", anomaly_prob=0.5, seed=77, deterministic_per_index=True)
    s2 = ReproducibleSyntheticDataset(ds, strategy="mixed", anomaly_prob=0.5, seed=77, deterministic_per_index=True)
    i1, i2 = s1[0], s2[0]
    assert torch.allclose(i1["image"], i2["image"])
    assert torch.allclose(i1["mask"], i2["mask"])

    # Calibration rejects non-P1 manifest
    bad_m = dict(m)
    bad_m["protocol"] = "P0_LEGACY"
    mod = build_stage2_variant("A4_ADAPTIVE_FUSION", pretrained_backbones=False)
    with pytest.raises(Exception):
        Stage2Calibrator.calibrate(mod, bad_m, ROOT_DIR / "mvtec_anomaly_detection", torch.device("cpu"))


def test_explainability_compatibility_on_universal_variants():
    x = torch.randn(1, 3, 224, 224)
    m_a4 = build_stage2_variant("A4_ADAPTIVE_FUSION", pretrained_backbones=False)
    m_a4.set_training_mode("F")
    gc = compute_gradcam(m_a4, x)
    assert gc["combined_cam"].shape == (1, 1, 224, 224)
    ar = compute_attention_rollout(m_a4, x, method="final_block")
    assert ar["attention_map"].shape == (1, 1, 224, 224)
    fi = compute_fusion_importance(m_a4, x)
    assert len(fi["cnn_weights"]) == 4

    # A0_CNN_ONLY has no vit_backbone -> must not fabricate attention maps
    m_a0 = build_stage2_variant("A0_CNN_ONLY", pretrained_backbones=False)
    with pytest.raises(AttributeError):
        compute_attention_rollout(m_a0, x)

