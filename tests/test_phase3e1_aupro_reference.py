"""Tests for versioned exact all-distinct-score AUPRO reference evaluator (Phase 3E.1)."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.ndimage import label as scipy_label

from model.metrics import pixel_level_aupro
from model.stage2.aupro_reference import compute_reference_aupro


def _bruteforce_aupro(pred_maps: np.ndarray, gt_masks: np.ndarray, max_fpr: float = 0.30) -> float:
    gt_bin = (gt_masks > 0.5).astype(np.uint8)
    comps = []
    total_r = 0
    for i in range(len(gt_bin)):
        lbl, nf = scipy_label(gt_bin[i])
        areas = np.bincount(lbl.ravel(), minlength=nf + 1)[1:].astype(np.float64) if nf > 0 else None
        comps.append((lbl, nf, areas))
        total_r += nf
    num_neg = int((gt_bin == 0).sum())
    ths = np.unique(pred_maps)[::-1]
    fprs, pros = [0.0], [0.0]
    for th in ths:
        bp = pred_maps >= th
        fprs.append(float((bp & (gt_bin == 0)).sum() / num_neg))
        rsum = 0.0
        for i, (lbl, nf, areas) in enumerate(comps):
            if nf > 0:
                act = lbl[bp[i]]
                if act.size > 0:
                    cnts = np.bincount(act, minlength=nf + 1)[1:].astype(np.float64)
                    rsum += (cnts / areas).sum()
        pros.append(float(rsum / total_r))
    f = np.asarray(fprs, dtype=np.float64)
    p = np.asarray(pros, dtype=np.float64)
    k = int(np.searchsorted(f, max_fpr, side="right"))
    if f[k - 1] < max_fpr and k < len(f):
        t = (max_fpr - f[k - 1]) / (f[k] - f[k - 1])
        p_end = p[k - 1] + t * (p[k] - p[k - 1])
        f_sub = np.concatenate([f[:k], [max_fpr]])
        p_sub = np.concatenate([p[:k], [p_end]])
    else:
        f_sub, p_sub = f[:k], p[:k]
    trapz_fn = getattr(np, "trapezoid", getattr(np, "trapz", None))
    return float(trapz_fn(p_sub, f_sub) / max_fpr)


def test_matches_bruteforce_unequal_disconnected_clean_images():
    rng = np.random.default_rng(7)
    gt = np.zeros((4, 12, 12), dtype=np.uint8)
    gt[0, 1:3, 1:3] = 1        # small region (4 px)
    gt[0, 6:10, 6:10] = 1      # large disconnected region (16 px)
    gt[1, 2:5, 3:7] = 1        # another image region (12 px)
    # images 2 and 3 are clean normals
    pred = rng.uniform(0.0, 1.0, size=(4, 12, 12)).astype(np.float32)
    for max_fpr in (0.30, 0.05):
        ref = compute_reference_aupro(pred, gt, max_fpr=max_fpr)["aupro"]
        bf = _bruteforce_aupro(pred, gt, max_fpr=max_fpr)
        assert np.isclose(ref, bf, atol=1e-12)


def test_perfect_reversed_and_constant_tied_scores():
    gt = np.zeros((2, 10, 10), dtype=np.uint8)
    gt[0, 2:5, 2:5] = 1
    # Perfect ranking
    pred_perf = gt.astype(np.float32) * 0.9 + 0.05
    assert np.isclose(compute_reference_aupro(pred_perf, gt, max_fpr=0.30)["aupro"], 1.0, atol=1e-12)
    # Reversed ranking
    pred_rev = (1.0 - gt.astype(np.float32)) * 0.9
    assert np.isclose(compute_reference_aupro(pred_rev, gt, max_fpr=0.30)["aupro"], 0.0, atol=1e-12)
    # Constant / all-tied scores -> diagonal from (0,0) to (1,1), area at 0.30 = 0.5 * 0.30 = 0.15
    pred_const = np.full((2, 10, 10), 0.42, dtype=np.float32)
    assert np.isclose(compute_reference_aupro(pred_const, gt, max_fpr=0.30)["aupro"], 0.15, atol=1e-12)


def test_monotone_transform_invariance_and_invalid_inputs():
    rng = np.random.default_rng(11)
    gt = np.zeros((2, 10, 10), dtype=np.uint8)
    gt[0, 1:4, 1:4] = 1
    pred = rng.uniform(0.0, 1.0, size=(2, 10, 10))
    pred_monotone = np.exp(pred * 3.0) - 1.0  # strictly increasing, preserves ties
    a1 = compute_reference_aupro(pred, gt, max_fpr=0.30)["aupro"]
    a2 = compute_reference_aupro(pred_monotone, gt, max_fpr=0.30)["aupro"]
    assert np.isclose(a1, a2, atol=1e-12)

    bad = pred.copy()
    bad[0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        compute_reference_aupro(bad, gt)


def test_reproduces_low_score_grid_failure_of_100_step_linear():
    """Reproduce why 100-step linear AUPRO fails when background pixels cluster near 0."""
    gt = np.zeros((2, 20, 20), dtype=np.uint8)
    gt[0, 5:10, 5:10] = 1  # 25 defect pixels; 775 negative pixels
    pred = np.full((2, 20, 20), 1e-5, dtype=np.float32)
    # 50% of defect pixels have score 0.005 (below th[1]=0.0101!), 1 negative pixel has 0.99
    pred[0, 5:10, 5:8] = 0.005
    pred[1, 0, 0] = 0.99
    old_100 = pixel_level_aupro(pred, gt, max_step=100, max_fpr=0.30)
    ref_exact = compute_reference_aupro(pred, gt, max_fpr=0.30)["aupro"]
    assert ref_exact > 0.55 and old_100 < ref_exact - 0.10

