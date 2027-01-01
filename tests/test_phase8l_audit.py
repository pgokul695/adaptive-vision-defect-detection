"""Unit tests for Phase 8L post-hoc audit."""

from __future__ import annotations

import ast
from pathlib import Path

from model.stage2.phase8l_audit import size_tier


def test_size_tiers() -> None:
    assert size_tier(0.001) == "tiny_le_0.5pct"
    assert size_tier(0.005) == "tiny_le_0.5pct"
    assert size_tier(0.01) == "small_0.5_to_2pct"
    assert size_tier(0.05) == "medium_2_to_10pct"
    assert size_tier(0.15) == "large_gt_10pct"


def test_phase8l_audit_no_model_inference_imports() -> None:
    src = Path("model/stage2/phase8l_audit.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    imported = {
        alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names
    } | {
        node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module
    }
    assert "torch" not in imported
    assert "CNNBackbone" not in src
    assert "MultiBlockDINOv2" not in src

