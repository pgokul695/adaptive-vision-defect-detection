"""Unit tests for Phase 8P paired two-output pipeline audit."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np

from model.stage2.phase8p_audit import detection_weighted_utility, oracle_better_ap


def test_detection_weighted_utility_and_oracle() -> None:
    aps = np.array([0.8, 0.4, 0.9], dtype=np.float64)
    det = np.array([1, 0, 1], dtype=np.int32)
    u = detection_weighted_utility(aps, det)
    assert np.allclose(u, [0.8, 0.0, 0.9])

    aps_a = np.array([0.5, 0.8, 0.2], dtype=np.float64)
    aps_c = np.array([0.7, 0.6, 0.9], dtype=np.float64)
    ora = oracle_better_ap(aps_a, aps_c)
    assert np.allclose(ora, [0.7, 0.8, 0.9])


def test_phase8p_audit_cpu_only_no_torch_inference() -> None:
    src = Path("model/stage2/phase8p_audit.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    imported = {
        alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names
    } | {
        node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module
    }
    assert "torch" not in imported
    assert "CNNBackbone" not in src
    assert "MultiBlockDINOv2" not in src

