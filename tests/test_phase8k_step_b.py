"""Synthetic preflight tests for Phase 8K Step B (run before any VisA test access)."""

from __future__ import annotations

import ast
import io
import json
import tarfile
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from model.stage2.aupro_bounded import compute_bounded_aupro
from model.stage2.phase8b2_bounded_metrics import compute_exact_bounded_pixel_ap_auroc
from model.stage2.phase8k_fit_step_a import shuffle_alpha_deterministic
from model.stage2.phase8k_score_step_b import binarize_raw_mask, verify_prediction_seal
from model.stage2.phase8k_stage_test import stage_test_images


def test_step_b_predict_isolation_from_labels_and_tar() -> None:
    src = Path("model/stage2/phase8k_predict_step_b.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    imported = {
        alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names
    } | {
        node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module
    }
    assert "tarfile" not in imported
    body = src.split('"""', 2)[2]
    assert "VisA_20220922.tar" not in body
    assert "1cls.csv" not in body
    assert "private_test_key" not in body


def test_stage_test_images_excludes_masks_and_train(tmp_path: Path) -> None:
    csv_path = tmp_path / "1cls.csv"
    csv_path.write_text(
        "object,split,label,image,mask\n"
        "pcb1,train,normal,pcb1/Data/Images/Normal/0000.JPG,\n"
        "pcb1,test,normal,pcb1/Data/Images/Normal/0001.JPG,\n"
        "pcb1,test,anomaly,pcb1/Data/Images/Anomaly/0002.JPG,pcb1/Data/Masks/Anomaly/0002.png\n",
        encoding="utf-8",
    )
    tar_path = tmp_path / "visa.tar"
    with tarfile.open(tar_path, "w") as tf:
        for name, data in [
            ("VisA_20220922/pcb1/Data/Images/Normal/0000.JPG", b"train_img"),
            ("VisA_20220922/pcb1/Data/Images/Normal/0001.JPG", b"test_norm"),
            ("VisA_20220922/pcb1/Data/Images/Anomaly/0002.JPG", b"test_anom"),
            ("VisA_20220922/pcb1/Data/Masks/Anomaly/0002.png", b"FORBIDDEN_MASK"),
        ]:
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))

    staged_dir = tmp_path / "staged"
    priv_dir = tmp_path / "private"
    res = stage_test_images(tar_path, csv_path, staged_dir, priv_dir)
    assert res["staged_count"] == 2
    assert res["masks_extracted"] == 0

    pub = json.loads((staged_dir / "staged_test_manifest.json").read_text(encoding="utf-8"))
    assert len(pub["records"]) == 2
    for rec in pub["records"]:
        assert "label" not in rec
        assert "mask_relpath" not in rec
        assert "original_sample_id" not in rec
        assert rec["opaque_id"].startswith("visa_test_")
    staged_bytes = [p.read_bytes() for p in (staged_dir / "pcb1").iterdir()]
    assert b"FORBIDDEN_MASK" not in staged_bytes
    assert b"train_img" not in staged_bytes


def test_mask_binarization_native_geometry_constant_and_ties(tmp_path: Path) -> None:
    raw = np.array([[0, 1, 127, 255], [0, 0, 2, 0]], dtype=np.uint8)
    b = binarize_raw_mask(raw)
    assert np.array_equal(b, np.array([[0, 1, 1, 1], [0, 0, 1, 0]], dtype=np.uint8))

    # Non-square native geometry (40, 60) with ties and constant normal map
    rng = np.random.default_rng(7)
    m1 = rng.uniform(0.0, 1.0, size=(40, 60)).astype(np.float32)
    m1[0, :5] = 0.75  # ties
    gt1 = np.zeros((40, 60), dtype=np.uint8)
    gt1[5:10, 10:15] = 1
    m2 = np.full((40, 60), 0.25, dtype=np.float32)  # constant scores
    gt2 = np.zeros((40, 60), dtype=np.uint8)

    ap, auroc = compute_exact_bounded_pixel_ap_auroc([(m1, gt1), (m2, gt2)], scratch_root=tmp_path / "sc1")
    y_all = np.concatenate([gt1.ravel(), gt2.ravel()])
    s_all = np.concatenate([m1.ravel(), m2.ravel()])
    assert abs(ap - float(average_precision_score(y_all, s_all))) < 1e-5
    assert abs(auroc - float(roc_auc_score(y_all, s_all))) < 1e-5

    (tmp_path / "sc2").mkdir(parents=True, exist_ok=True)
    aupro = compute_bounded_aupro([(m1, gt1), (m2, gt2)], max_fpr=0.05, temp_root=tmp_path / "sc2")
    assert 0.0 <= aupro["aupro"] <= 1.0


def test_shuffled_gate_deterministic_across_renaming_order_and_restart() -> None:
    arr = np.linspace(0.0, 1.0, 112 * 112, dtype=np.float32).reshape(112, 112)
    # Invariant to file path / batch order / restart when sample_id is fixed
    a_run1 = shuffle_alpha_deterministic(arr, "visa_test_0042")
    a_run2 = shuffle_alpha_deterministic(arr, "visa_test_0042")
    assert np.array_equal(a_run1, a_run2)


def test_verify_prediction_seal_rejects_tampering_or_missing(tmp_path: Path) -> None:
    (tmp_path / "docs/phase8k").mkdir(parents=True)
    ckpt = tmp_path / "head.pt"
    ckpt.write_bytes(b"head")
    (tmp_path / "docs/phase8k/step_a_thresholds_lock.json").write_text(
        json.dumps({"head_ckpt_path": str(ckpt)}), encoding="utf-8"
    )
    seal_p = tmp_path / "docs/phase8k/step_b_prediction_seal.json"
    seal_p.write_text(
        json.dumps({"unique_ids_per_arm": 2161, "total_arm_image_outcomes": 8644}), encoding="utf-8"
    )
    with pytest.raises(RuntimeError, match="Invalid seal counts"):
        verify_prediction_seal(tmp_path, seal_p)
