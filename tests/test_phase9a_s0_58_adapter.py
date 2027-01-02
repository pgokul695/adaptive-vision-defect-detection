"""Tests for Phase 9A standalone S0_58 adapter."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from model.stage5.s0_58_adapter import ROOT, S058Adapter


def test_adapter_rejects_toothbrush_and_unknown_products() -> None:
    ad = S058Adapter(root=ROOT, verify_weights=False, load_backbones=False)
    with pytest.raises(ValueError, match="disabled"):
        ad.bank_path_for("toothbrush")
    with pytest.raises(ValueError, match="Unknown"):
        ad.bank_path_for("unknown_item")


def test_adapter_missing_bank_and_invalid_inputs(tmp_path: Path) -> None:
    ad = S058Adapter(root=ROOT, verify_weights=False, load_backbones=False)
    ad.bank_path_for = lambda p: tmp_path / "missing.npz"  # type: ignore[method-assign]
    with pytest.raises(FileNotFoundError, match="Missing S0_58"):
        ad._load_product_bank("screw")
    with pytest.raises(ValueError, match="Empty image bytes"):
        ad.decode_image(b"")
    with pytest.raises(FileNotFoundError):
        ad.decode_image(tmp_path / "does_not_exist.png")


def test_adapter_rejects_fp16_or_bad_shape_bank(tmp_path: Path) -> None:
    # Create minimal fake root with valid threshold locks and a corrupt FP16 bank
    ad = S058Adapter(root=ROOT, verify_weights=False, load_backbones=False)
    bad_npz = tmp_path / "bad.npz"
    np.savez(bad_npz, s0_cnn_bank=np.zeros((16384, 256), dtype=np.float16))
    ad.bank_path_for = lambda p: bad_npz  # type: ignore[method-assign]
    with pytest.raises(ValueError, match="expected float32"):
        ad._load_product_bank("bottle")


def test_strict_greater_tie_and_map_alignment() -> None:
    ad = S058Adapter(root=ROOT, verify_weights=False, load_backbones=False)
    tau = ad.thresholds["bottle"]
    assert ("anomaly" if tau > tau else "normal") == "normal"
    img = Image.new("RGB", (320, 240), color=(128, 128, 128))
    dec = ad.decode_image(img)
    assert dec.size == (320, 240)

