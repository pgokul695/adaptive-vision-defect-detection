"""Unit & isolation tests for Phase 8K Step A (run before VisA acquisition)."""

from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path

import numpy as np
import pytest

from model.stage2.phase8k_acquire import (
    assign_calib_split,
    extract_allowlisted_train_normals,
    parse_1cls_csv,
)
from model.stage2.phase8k_fit_step_a import (
    shuffle_alpha_deterministic,
    split_conformal_c1,
    split_conformal_pval_preds,
)


def test_isolation_extracts_only_train_normals(tmp_path: Path) -> None:
    csv_path = tmp_path / "1cls.csv"
    rows = ["object,split,label,image,mask"]
    for i in range(65):
        rows.append(f"pcb1,train,normal,pcb1/Data/Images/Normal/{i:04d}.JPG,")
    rows.append("pcb1,test,normal,pcb1/Data/Images/Normal/test_0001.JPG,")
    rows.append("pcb1,test,anomaly,pcb1/Data/Images/Anomaly/anom_0001.JPG,pcb1/Data/Masks/Anomaly/anom_0001.png")
    csv_path.write_text("\n".join(rows) + "\n", encoding="utf-8")

    parsed = parse_1cls_csv(csv_path)
    assert parsed["per_category"]["pcb1"]["train_normal"] == 65
    assert parsed["per_category"]["pcb1"]["test_normal"] == 1
    assert parsed["per_category"]["pcb1"]["test_anomaly"] == 1
    assert parsed["per_category"]["pcb1"]["min_tp_90pct"] == 1
    assert parsed["per_category"]["pcb1"]["max_fp_5pct"] == 0

    tar_path = tmp_path / "synthetic_visa.tar"
    with tarfile.open(tar_path, "w") as tf:
        for i in range(65):
            data = f"train_norm_{i}".encode()
            ti = tarfile.TarInfo(f"VisA_20220922/pcb1/Data/Images/Normal/{i:04d}.JPG")
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
        for name in [
            "VisA_20220922/pcb1/Data/Images/Normal/test_0001.JPG",
            "VisA_20220922/pcb1/Data/Images/Anomaly/anom_0001.JPG",
            "VisA_20220922/pcb1/Data/Masks/Anomaly/anom_0001.png",
        ]:
            data = b"FORBIDDEN_TEST_BYTES"
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))

    manifest = assign_calib_split(parsed["train_normals"], calib_per_cat=59)
    calib_ids = {r["sample_id"] for r in manifest if r["split_role"] == "calib_nominal"}
    fit_ids = {r["sample_id"] for r in manifest if r["split_role"] == "rebuilt_fit"}
    assert len(calib_ids) == 59
    assert len(fit_ids) == 6
    assert calib_ids.isdisjoint(fit_ids)

    out_dir = tmp_path / "train_normals"
    extracted = extract_allowlisted_train_normals(tar_path, manifest, out_dir)
    assert len(extracted) == 65
    extracted_files = {p.name for p in (out_dir / "pcb1").iterdir()}
    assert "test_0001.JPG" not in extracted_files
    assert "anom_0001.JPG" not in extracted_files
    assert "anom_0001.png" not in extracted_files


def test_c1_strict_gt_matches_pval_with_ties() -> None:
    base = np.linspace(0.0, 8.0, 59)
    # Inject ties at and around index 56 (k=57, 1-indexed)
    base[55] = 7.5
    base[56] = 7.5
    base[57] = 7.5
    base[58] = 9.0
    tau, k = split_conformal_c1(base, alpha=0.05)
    assert k == 57
    assert tau == 7.5
    queries = np.array([7.4, 7.5, 7.500001, 9.9, 10.5])
    p_preds = split_conformal_pval_preds(base, queries, alpha=0.05)
    strict_preds = (queries > tau).astype(np.int32)
    assert np.array_equal(p_preds, strict_preds)
    # 7.5 is tied at rank 57, so p = (1 + 4) / 60 = 5/60 > 0.05 -> NOT rejected (0)
    assert strict_preds[1] == 0
    assert strict_preds[2] == 1


def test_shuffled_alpha_deterministic() -> None:
    arr = np.arange(112 * 112, dtype=np.float32).reshape(112, 112)
    a1 = shuffle_alpha_deterministic(arr, "visa:pcb1:pcb1/Data/Images/Normal/0001.JPG")
    a2 = shuffle_alpha_deterministic(arr, "visa:pcb1:pcb1/Data/Images/Normal/0001.JPG")
    b1 = shuffle_alpha_deterministic(arr, "visa:pcb1:pcb1/Data/Images/Normal/0002.JPG")
    assert np.array_equal(a1, a2)
    assert not np.array_equal(a1, b1)
    assert not np.array_equal(a1, arr)


def test_fit_module_isolated_from_tar_and_csv() -> None:
    import ast
    fit_src = Path("model/stage2/phase8k_fit_step_a.py").read_text(encoding="utf-8")
    tree = ast.parse(fit_src)
    imported = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    } | {
        node.module
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module
    }
    assert "tarfile" not in imported
    assert "phase8k_acquire" not in " ".join(imported)
    assert "VisA_20220922.tar" not in fit_src.split('"""', 2)[2]
    assert "1cls.csv" not in fit_src.split('"""', 2)[2]
