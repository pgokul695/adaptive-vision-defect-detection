"""Unit tests for Phase 9G margin computation and inner-OOF cutoff selection."""

from __future__ import annotations

import numpy as np

from model.stage4.phase9g_selective_typing import decision_margin_from_scores, select_inner_oof_cutoff


def test_decision_margin_and_inner_cutoff_selection() -> None:
    # Binary 1D decision_function -> 2 * abs(s)
    m_bin = decision_margin_from_scores(np.array([-1.5, 0.25]))
    assert np.allclose(m_bin, [3.0, 0.5])

    # Multiclass 2D decision_function -> top1 - top2
    m_multi = decision_margin_from_scores(np.array([[2.0, 0.5, -1.0], [0.1, 0.2, 0.3]]))
    assert np.allclose(m_multi, [1.5, 0.1])

    # Smallest cutoff achieving >= 0.90 precision
    margins = np.array([0.1, 0.5, 1.0, 1.5, 2.0])
    correct = np.array([0, 0, 1, 1, 1])
    c = select_inner_oof_cutoff(margins, correct, target_precision=0.90)
    assert c == 1.0

    # If no cutoff qualifies -> +inf (abstain all)
    c_inf = select_inner_oof_cutoff(np.array([0.1, 0.2]), np.array([0, 0]), target_precision=0.90)
    assert np.isinf(c_inf)

