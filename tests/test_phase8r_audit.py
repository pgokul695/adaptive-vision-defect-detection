"""Unit tests for Phase 8R CPU-only audit."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score

from model.stage2.phase8r_audit import exact_ap_fast, generate_derangement


def test_exact_ap_fast_matches_sklearn_with_ties() -> None:
    rng = np.random.default_rng(123)
    for _ in range(5):
        y = (rng.random(5000) > 0.96).astype(np.uint8)
        s = rng.random(5000).astype(np.float32)
        s[:200] = 0.42  # force exact ties
        assert abs(exact_ap_fast(y, s) - float(average_precision_score(y, s))) < 1e-12


def test_generate_derangement_strict_and_distribution_preserving() -> None:
    for n in [10, 79, 160]:
        perm = generate_derangement(n, seed=80042)
        assert perm.shape == (n,)
        assert np.all(perm != np.arange(n))
        assert np.array_equal(np.sort(perm), np.arange(n))

