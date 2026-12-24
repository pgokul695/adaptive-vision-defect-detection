"""Phase 1 unit and integration tests for unified dataset infrastructure and leakage prevention."""

import copy
from pathlib import Path
import numpy as np
import pytest
import torch
from PIL import Image

from model.data.adapters import MVTecAD1Adapter, MVTecAD2Adapter
from model.data.datasets import get_pretraining_pools
from model.data.leakage import LeakageAuditor, LeakageError
from model.data.registry import MVTEC_AD1_CATEGORIES, CategoryRegistry
from model.data.samplers import ManifestDataset, make_dataloader
from model.data.split_manager import SplitManager
from model.data.transforms import PairedTransform, TransformProfile, invert_map_to_original
from model.data.validation import validate_dataset_inventory

ROOT_DIR = Path(__file__).resolve().parent.parent
MVTEC_AD1_ROOT = ROOT_DIR / "mvtec_anomaly_detection"


def _make_img(path: Path, size=(64, 64), mode="RGB", color=(120, 130, 140)):
    path.parent.mkdir(parents=True, exist_ok=True)
    if mode == "L":
        img = Image.new("L", size, color=128)
    else:
        img = Image.new("RGB", size, color=color)
    img.save(path)


def _make_mask(path: Path, size=(64, 64), box=(16, 16, 40, 40)):
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.zeros((size[1], size[0]), dtype=np.uint8)
    arr[box[1]:box[3], box[0]:box[2]] = 255
    Image.fromarray(arr, mode="L").save(path)


def test_stable_category_ids():
    reg1 = CategoryRegistry()
    reg2 = CategoryRegistry()
    for i, cat in enumerate(MVTEC_AD1_CATEGORIES):
        assert reg1.get_id("mvtec_ad1", cat) == i
        assert reg2.get_id("mvtec_ad1", cat) == i
    assert reg1.get_id("sku", "custom_widget_a") == reg2.get_id("sku", "custom_widget_a")


@pytest.mark.skipif(not MVTEC_AD1_ROOT.is_dir(), reason="MVTec AD1 not present")
def test_mvtec_ad1_all_15_categories_and_deterministic_manifest():
    adapter = MVTecAD1Adapter(MVTEC_AD1_ROOT)
    cats = adapter.discover_categories()
    assert len(cats) == 15
    assert set(cats) == set(MVTEC_AD1_CATEGORIES)

    # Scan bottle + cable for fast manifest determinism test
    recs1, corrupt1 = adapter.scan_inventory(categories=["bottle", "cable"], compute_hashes=True)
    recs2, corrupt2 = adapter.scan_inventory(categories=["bottle", "cable"], compute_hashes=True)
    assert len(corrupt1) == 0 and len(corrupt2) == 0

    m1 = SplitManager.build_p1_manifest(recs1, seed=42)
    m2 = SplitManager.build_p1_manifest(recs2, seed=42)
    assert m1["manifest_hash"] == m2["manifest_hash"]
    assert m1["split_counts"]["test_final"] > 0

    # Multi-category DataLoader smoke test (batch_size=1 and batch_size=4)
    ds = ManifestDataset(m1, dataset_root=MVTEC_AD1_ROOT, split="train_nominal", image_size=224)
    dl1 = make_dataloader(ds, batch_size=1, sampling="deterministic")
    b1 = next(iter(dl1))
    assert b1["image"].shape == (1, 3, 224, 224)
    assert b1["mask"].shape == (1, 1, 224, 224)
    assert torch.all(b1["mask"] == 0)

    dl4 = make_dataloader(ds, batch_size=4, sampling="category_balanced")
    b4 = next(iter(dl4))
    assert b4["image"].shape == (4, 3, 224, 224)
    assert b4["category_id"].shape == (4,)


@pytest.mark.skipif(not MVTEC_AD1_ROOT.is_dir(), reason="MVTec AD1 not present")
def test_val_pool_deterministic_after_phase1_fix():
    _, val_pool = get_pretraining_pools("bottle", config={"training": {"seed": 42, "val_holdout_ratio": 0.1}, "dataset": {"image_size": 224}})
    s1 = val_pool[0]["image"]
    s2 = val_pool[0]["image"]
    assert torch.allclose(s1, s2)


def test_mvtec_ad2_adapter_with_fixture(tmp_path: Path):
    ad2 = tmp_path / "mvtec_ad_2"
    cat = ad2 / "can"
    for i in range(6):
        _make_img(cat / "train" / "good" / f"{i:03d}.png", color=(100 + i, 100, 100))
    for i in range(2):
        _make_img(cat / "validation" / "good" / f"val_{i:03d}.png", color=(110 + i, 110, 110))
    _make_img(cat / "test_public" / "good" / "pub_g_0.png", color=(120, 120, 120))
    _make_img(cat / "test_public" / "bad" / "lighting_a" / "pub_b_0.png", color=(200, 50, 50))
    _make_mask(cat / "test_public" / "ground_truth" / "bad" / "lighting_a" / "pub_b_0_mask.png")
    _make_img(cat / "test_private" / "priv_0.png", color=(90, 90, 90))

    adapter = MVTecAD2Adapter(ad2)
    assert adapter.discover_categories() == ["can"]
    recs, corrupt = adapter.scan_inventory(compute_hashes=True)
    assert len(corrupt) == 0

    priv = [r for r in recs if r.official_split == "test_private"]
    assert len(priv) == 1
    assert priv[0].status == "unknown"
    assert priv[0].has_mask is False
    assert priv[0].mask_path is None

    pub_bad = [r for r in recs if r.official_split == "test_public" and r.status == "anomalous"]
    assert pub_bad[0].condition == "lighting_a"
    assert pub_bad[0].has_mask is True

    m = SplitManager.build_p1_manifest(recs, seed=42)
    assert m["split_counts"]["val_nominal"] == 2
    out_export = adapter.export_private_predictions([{"sample_id": priv[0].sample_id, "score": 0.2}], tmp_path / "export.json")
    assert out_export.is_file()


def test_validation_missing_mask_and_duplicates(tmp_path: Path):
    root = tmp_path / "mvtec"
    cat = root / "bottle"
    # Two exact duplicate train images (different names, same bytes)
    _make_img(cat / "train" / "good" / "000.png", color=(50, 50, 50))
    _make_img(cat / "train" / "good" / "001.png", color=(50, 50, 50))
    _make_img(cat / "train" / "good" / "002.png", mode="L")  # Grayscale
    # Test anomaly missing mask
    _make_img(cat / "test" / "crack" / "000.png", color=(200, 10, 10))

    adapter = MVTecAD1Adapter(root)
    recs, corrupt = adapter.scan_inventory(compute_hashes=True)
    assert len(corrupt) == 0
    rep = validate_dataset_inventory(recs, root_dir=root, require_masks_for_anomalies=True)
    assert rep.passed is False
    assert len(rep.missing_masks) == 1
    assert len(rep.exact_duplicates) == 1


def test_transforms_deterministic_and_synchronized():
    img = Image.new("L", (100, 80), color=128)
    mask = Image.new("L", (100, 80), color=0)
    mask_arr = np.zeros((80, 100), dtype=np.uint8)
    mask_arr[20:40, 30:50] = 255
    mask = Image.fromarray(mask_arr, mode="L")

    for prof in (TransformProfile.VAL, TransformProfile.CALIBRATION, TransformProfile.TEST, TransformProfile.INFERENCE):
        t = PairedTransform(profile=prof, image_size=224)
        i1, m1, meta1 = t(img, mask)
        i2, m2, _ = t(img, mask)
        assert torch.allclose(i1, i2)
        assert torch.allclose(m1, m2)
        assert set(torch.unique(m1).tolist()).issubset({0.0, 1.0})
        inv = invert_map_to_original(m1.squeeze().numpy(), meta1, is_mask=True)
        assert inv.shape == (80, 100)


def test_leakage_auditor_rejects_contaminated_manifests(tmp_path: Path):
    root = tmp_path / "mvtec"
    for c_idx, cat_name in enumerate(("bottle", "cable", "capsule")):
        cat = root / cat_name
        for i in range(6):
            _make_img(cat / "train" / "good" / f"{i:03d}.png", color=(i * 20, c_idx * 40 + 10, 10))
        _make_img(cat / "test" / "good" / "000.png", color=(15, c_idx * 40 + 15, 15))
        for i in range(5):
            _make_img(cat / "test" / "crack" / f"{i:03d}.png", color=(200, i * 20, c_idx * 40 + 10))
            _make_mask(cat / "ground_truth" / "crack" / f"{i:03d}_mask.png")

    adapter = MVTecAD1Adapter(root)
    recs, _ = adapter.scan_inventory(compute_hashes=True)

    # 1. Clean P1 manifest passes
    m_p1 = SplitManager.build_p1_manifest(recs, seed=42)
    assert LeakageAuditor.audit_manifest(m_p1).passed is True

    # 2. Contaminate P1 train_nominal with test_final sample (train/test + content hash overlap)
    bad_train = copy.deepcopy(m_p1)
    test_sample = copy.deepcopy([s for s in bad_train["samples"] if s["experimental_split"] == "test_final"][0])
    test_sample["experimental_split"] = "train_nominal"
    bad_train["samples"].append(test_sample)
    with pytest.raises(LeakageError):
        LeakageAuditor.assert_clean(bad_train, expected_protocol="P1_ONE_CLASS")

    # 3. Contaminate P1 calib_nominal with test_final sample
    bad_calib = copy.deepcopy(m_p1)
    calib_bad = copy.deepcopy([s for s in bad_calib["samples"] if s["experimental_split"] == "test_final"][0])
    calib_bad["experimental_split"] = "calib_nominal"
    bad_calib["samples"].append(calib_bad)
    with pytest.raises(LeakageError):
        LeakageAuditor.assert_clean(bad_calib, expected_protocol="P1_ONE_CLASS")

    # 4. P2 few-shot budget enforcement
    m_p2 = SplitManager.build_p2_manifest(recs, budget_per_defect=2, seed=42)
    assert LeakageAuditor.audit_manifest(m_p2).passed is True
    assert m_p2["split_counts"]["adapt_anomaly"] == 6  # 2 per category * 3 categories

    # 5. P4 category leakage rejection
    m_p4 = SplitManager.build_p4_manifest(recs, seen_categories=["bottle"], dev_categories=["cable"], eval_categories=["capsule"], few_shot_k=2)
    assert LeakageAuditor.audit_manifest(m_p4).passed is True
    bad_p4 = copy.deepcopy(m_p4)
    leak_cat = copy.deepcopy([s for s in bad_p4["samples"] if s["experimental_split"] == "seen_train"][0])
    leak_cat["experimental_split"] = "eval_query"
    bad_p4["samples"].append(leak_cat)
    with pytest.raises(LeakageError):
        LeakageAuditor.assert_clean(bad_p4, expected_protocol="P4_CROSS_CATEGORY")

