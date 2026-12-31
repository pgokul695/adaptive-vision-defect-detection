"""Unit & regression tests for Phase 8K Step A.1 FP32 bank recovery."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from model.stage2.phase8k_fit_step_a import (
    shuffle_alpha_deterministic,
    split_conformal_c1,
    split_conformal_pval_preds,
)
from model.stage2.phase8k_recover_fp32_banks import verify_fp32_bank_against_fp16


def test_step_a1_recovery_isolated_from_tar_and_csv() -> None:
    src = Path("model/stage2/phase8k_recover_fp32_banks.py").read_text(encoding="utf-8")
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


def test_fp16_boundary_regression_and_strict_ties() -> None:
    scores = np.linspace(1.0, 5.0, 59, dtype=np.float64)
    scores[56] = 5.1599130630
    scores[57] = 5.8821172714
    scores[58] = 6.1000000000
    tau, k = split_conformal_c1(scores, alpha=0.05)
    assert k == 57
    assert tau == 5.1599130630
    # At exact tau, strict > rejects only rank 58 and 59 (2 exceedances)
    assert int((scores > tau).sum()) == 2
    assert np.array_equal((scores > tau).astype(np.int32), split_conformal_pval_preds(scores, scores, alpha=0.05))
    # Tiny +1.57e-5 FP16 shift at rank 57 flips decision from 0 to 1 (3 exceedances)
    shifted = scores.copy()
    shifted[56] += 1.5735626221e-5
    assert int((shifted > tau).sum()) == 3


def test_fp32_save_load_and_wrong_bank_rejection(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    scales = ["s0_cnn", "s0_b3", "s1_b6", "s2_b11", "s3_b9"]
    fp32_data, fp16_data = {}, {}
    for s in scales:
        arr = rng.normal(0.0, 1.0, size=(16, 8)).astype(np.float32)
        src = np.arange(16, dtype=np.int32)
        fp32_data[f"{s}_bank"] = arr
        fp32_data[f"{s}_src"] = src
        fp16_data[f"{s}_bank"] = arr.astype(np.float16)
        fp16_data[f"{s}_src"] = src

    p32 = tmp_path / "banks_fp32.npz"
    p16 = tmp_path / "banks.npz"
    np.savez_compressed(p32, **fp32_data)
    np.savez_compressed(p16, **fp16_data)
    verify_fp32_bank_against_fp16(p32, p16)

    # Wrong bank (modified FP16 values) must fail
    bad_p16 = tmp_path / "bad_banks.npz"
    bad_data = dict(fp16_data)
    bad_data["s0_cnn_bank"] = bad_data["s0_cnn_bank"] + np.float16(0.5)
    np.savez_compressed(bad_p16, **bad_data)
    with pytest.raises(ValueError, match="FP16 round-trip mismatch"):
        verify_fp32_bank_against_fp16(p32, bad_p16)


def test_shuffled_gate_replay_determinism() -> None:
    arr = np.linspace(0.0, 1.0, 112 * 112, dtype=np.float32).reshape(112, 112)
    sid = "visa:pcb1:pcb1/Data/Images/Normal/0224.JPG"
    assert np.array_equal(shuffle_alpha_deterministic(arr, sid), shuffle_alpha_deterministic(arr, sid))

