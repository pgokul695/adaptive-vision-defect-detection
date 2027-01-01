"""Regression tests for Phase 8M top-k aggregation, ties, isolation, and invariance."""

from __future__ import annotations

import numpy as np
import pytest

from model.stage2.phase8j_run import split_conformal_c1, split_conformal_pval_preds


def topk_mean_score(m448: np.ndarray, k: int) -> float:
    arr = np.asarray(m448, dtype=np.float64)
    if not np.isfinite(arr).all():
        raise ValueError("Nonfinite anomaly map")
    return float(np.sort(arr.ravel())[-k:].mean())


def test_topk_k_values_and_monotonicity() -> None:
    rng = np.random.default_rng(42)
    m = rng.uniform(0.0, 10.0, size=(448, 448)).astype(np.float32)
    s1 = topk_mean_score(m, 2008)
    s2 = topk_mean_score(m, 502)
    s3 = topk_mean_score(m, 251)
    s4 = topk_mean_score(m, 1)
    assert s4 >= s3 >= s2 >= s1
    assert abs(s4 - float(m.max())) < 1e-6


def test_topk_ties_and_nonfinite_rejection() -> None:
    m = np.zeros((448, 448), dtype=np.float32)
    m[0, :300] = 5.0
    assert topk_mean_score(m, 251) == 5.0
    assert abs(topk_mean_score(m, 502) - (300 * 5.0 / 502.0)) < 1e-9

    m_bad = m.copy()
    m_bad[10, 10] = np.nan
    with pytest.raises(ValueError, match="Nonfinite"):
        topk_mean_score(m_bad, 2008)


def test_c1_threshold_isolation_and_ties() -> None:
    cal = np.linspace(1.0, 4.0, 59, dtype=np.float64)
    cal[56] = 4.5
    cal[57] = 4.5
    cal[58] = 6.0
    tau, k = split_conformal_c1(cal, alpha=0.05)
    assert k == 57 and tau == 4.5
    q = np.array([4.49, 4.5, 4.5001, 6.0, 7.0])
    p_preds = split_conformal_pval_preds(cal, q, alpha=0.05)
    strict = (q > tau).astype(np.int32)
    assert np.array_equal(p_preds, strict)
    assert strict.tolist() == [0, 0, 1, 1, 1]
