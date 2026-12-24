"""Phase 2 unit and integration tests for Stage 1 CategoryClassifier & Open-Set Router."""

from pathlib import Path
import joblib
import numpy as np
import pytest
import torch
from PIL import Image

from model.category_classifier.cache import EmbeddingCache
from model.category_classifier.classifier import CategoryClassifier
from model.category_classifier.features import Stage1FeatureExtractor
from model.category_classifier.router import Stage1Router
from model.data.split_manager import SplitManager

ROOT_DIR = Path(__file__).resolve().parent.parent
CLOSED_ART = ROOT_DIR / "runs/phase2/artifacts/closed_set_router.joblib"
OPEN_ART = ROOT_DIR / "runs/phase2/artifacts/open_set_router.joblib"
BOTTLE_IMG = ROOT_DIR / "mvtec_anomaly_detection/bottle/test/broken_large/000.png"
ZIPPER_IMG = ROOT_DIR / "mvtec_anomaly_detection/zipper/test/good/000.png"


@pytest.mark.skipif(not CLOSED_ART.is_file() or not OPEN_ART.is_file(), reason="Phase 2 artifacts not built")
def test_category_classifier_load_single_batch_deterministic():
    clf = CategoryClassifier.load(CLOSED_ART, device="cpu", load_backbone=True, pretrained_backbone=True)
    meta = clf.get_metadata()
    assert meta["num_categories"] == 15
    assert "bottle" in meta["category_id_map"]

    img = Image.open(BOTTLE_IMG).convert("RGB")
    p1 = clf.predict(img)
    p2 = clf.predict(img)
    assert p1.is_known is True
    assert p1.category_name == "bottle"
    assert p1.category_id == 0
    assert p1.classification_score == p2.classification_score

    batch_res = clf.predict_batch([img, img])
    assert len(batch_res) == 2
    assert batch_res[0].category_name == "bottle"


@pytest.mark.skipif(not OPEN_ART.is_file(), reason="Open-set artifact not built")
def test_open_set_unknown_rejection_and_router():
    clf = CategoryClassifier.load(OPEN_ART, device="cpu", load_backbone=True, pretrained_backbone=True)
    router = Stage1Router(classifier=clf)

    # Known bottle image -> accepted
    img_known = Image.open(BOTTLE_IMG).convert("RGB")
    dec_known = router.route(image=img_known)
    assert dec_known.accepted is True
    assert dec_known.routed_category == "bottle"

    # Held-out unknown zipper image -> rejected (never falls back to bottle)
    if ZIPPER_IMG.is_file():
        img_unk = Image.open(ZIPPER_IMG).convert("RGB")
        dec_unk = router.route(image=img_unk)
        assert dec_unk.accepted is False
        assert dec_unk.routed_category is None
        assert dec_unk.prediction["status"] == "unknown"


@pytest.mark.skipif(not CLOSED_ART.is_file(), reason="Closed-set artifact not built")
def test_non_contiguous_category_ids_and_precomputed_features():
    art = joblib.load(CLOSED_ART)
    # Remap to non-contiguous IDs (e.g. 100, 105, ...)
    art["category_id_map"] = {c: 100 + i * 5 for i, c in enumerate(art["class_names"])}
    clf = CategoryClassifier(artifact=art, extractor=None, device="cpu")
    feats = np.random.RandomState(42).randn(2, 1024).astype(np.float32)
    preds = clf.predict_from_features(feats)
    assert len(preds) == 2
    assert preds[0].category_id in art["category_id_map"].values()


def test_embedding_cache_invalidation(tmp_path: Path):
    cache = EmbeddingCache(tmp_path / "cache")
    assert cache.is_valid("mobilenetv3_small", "final_gap", "train", "abc", "cfg1", "prep1", ["s1"]) is False


@pytest.mark.skipif(not torch.cuda.is_available() or not CLOSED_ART.is_file(), reason="CUDA or artifact unavailable")
def test_cuda_inference_matches_cpu():
    img = Image.open(BOTTLE_IMG).convert("RGB")
    clf_cpu = CategoryClassifier.load(CLOSED_ART, device="cpu")
    clf_gpu = CategoryClassifier.load(CLOSED_ART, device="cuda")
    p_cpu = clf_cpu.predict(img)
    p_gpu = clf_gpu.predict(img)
    assert p_cpu.category_name == p_gpu.category_name
    assert abs(p_cpu.classification_score - p_gpu.classification_score) < 1e-3


def test_r_open_known_unknown_isolation():
    m_open = SplitManager.load_manifest(ROOT_DIR / "model/data/manifests/v1/r_open_stage1_mvtec_ad1.json")
    known = set(m_open["known_categories"])
    dev_u = set(m_open["dev_unknown_categories"])
    eval_u = set(m_open["eval_unknown_categories"])
    assert len(known & dev_u) == 0
    assert len(known & eval_u) == 0
    assert len(dev_u & eval_u) == 0

