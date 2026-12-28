"""Unit tests for Phase 6H variance decomposition and geometry helpers."""
from __future__ import annotations

import numpy as np

from model.stage2.phase6h_analyze import decompose_gate_variance, upsample_alpha_to_native


def test_variance_decomposition_sums_and_extremes() -> None:
    # Pure between-product variation
    a = np.zeros((4, 4, 4), dtype=np.float32)
    a[2:] = 1.0
    res = decompose_gate_variance(a, ["c1", "c1", "c2", "c2"], ["s1", "s2", "s3", "s4"])
    assert abs(res["frac_between_product"] - 1.0) < 1e-4
    assert res["within_image_spatial_var"] == 0.0


def test_upsample_alpha_geometry() -> None:
    a28 = np.random.default_rng(0).random((28, 28), dtype=np.float32)
    out = upsample_alpha_to_native(a28, (700, 900))
    assert out.shape == (700, 900)
    assert out.dtype == np.float32
    assert float(out.min()) >= 0.0 and float(out.max()) <= 1.0

