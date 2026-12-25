"""Versioned exact all-distinct-score AUPRO reference evaluator (Phase 3E.1)."""
from __future__ import annotations

from typing import Any, Dict, Tuple
import numpy as np
from scipy.ndimage import label as scipy_label

AUPRO_REF_VERSION = "1.0.0"


def compute_reference_aupro(
    pred_maps: np.ndarray,
    gt_masks: np.ndarray,
    max_fpr: float = 0.30,
    connectivity: int = 4,
) -> Dict[str, Any]:
    """Compute exact all-distinct-score AUPRO@max_fpr with equal per-region weighting.

    Conventions:
    - Never normalizes scores per image.
    - Rejects NaN/Inf scores and shape mismatches explicitly.
    - Identifies connected defect components per image independently (4- or 8-connectivity).
    - Every defect region r receives equal total weight 1 / R; each positive pixel in r
      contributes 1 / (R * area(r)) to PRO.
    - All valid negative pixels (including clean normal images) contribute 1 / N_neg to FPR.
    - Sorts scores descending, groups equal scores together, starts at (0, 0), preserves
      vertical segments, linearly interpolates at max_fpr, integrates, and divides by max_fpr.
    """
    preds = np.asarray(pred_maps, dtype=np.float64)
    gts = np.asarray(gt_masks)
    if preds.ndim != 3 or gts.shape != preds.shape:
        raise ValueError(f"Expected matching [N, H, W] arrays, got preds={preds.shape}, gts={gts.shape}")
    if not np.all(np.isfinite(preds)):
        raise ValueError("pred_maps contains NaN or Inf values.")
    if not (0.0 < max_fpr <= 1.0):
        raise ValueError(f"max_fpr must be in (0, 1], got {max_fpr}")
    if connectivity not in (4, 8):
        raise ValueError(f"connectivity must be 4 or 8, got {connectivity}")

    structure = None if connectivity == 4 else np.ones((3, 3), dtype=np.int32)
    gt_bin = (gts > 0.5).astype(np.uint8)

    n_imgs, h, w = gt_bin.shape
    global_labeled = np.zeros((n_imgs, h, w), dtype=np.int32)
    region_areas_list = [0.0]  # 1-indexed; index 0 unused
    num_regions = 0

    for i in range(n_imgs):
        labeled, nf = scipy_label(gt_bin[i], structure=structure)
        if nf > 0:
            areas = np.bincount(labeled.ravel(), minlength=nf + 1)[1:].astype(np.float64)
            mask_pos = labeled > 0
            global_labeled[i][mask_pos] = labeled[mask_pos] + num_regions
            region_areas_list.extend(areas.tolist())
            num_regions += int(nf)

    num_neg = int((gt_bin == 0).sum())
    if num_regions == 0 or num_neg == 0:
        return {
            "aupro": float("nan"),
            "num_regions": int(num_regions),
            "num_neg_pixels": int(num_neg),
            "max_fpr": float(max_fpr),
            "connectivity": int(connectivity),
            "version": AUPRO_REF_VERSION,
            "undefined_reason": "no_defect_regions" if num_regions == 0 else "no_negative_pixels",
        }

    region_areas = np.asarray(region_areas_list, dtype=np.float64)
    flat_scores = preds.ravel()
    flat_regs = global_labeled.ravel()

    order = np.argsort(-flat_scores, kind="mergesort")
    s_sorted = flat_scores[order]
    r_sorted = flat_regs[order]

    # Group equal scores
    change_idx = np.flatnonzero(s_sorted[:-1] != s_sorted[1:])
    group_ends = np.append(change_idx, len(s_sorted) - 1)

    is_neg = (r_sorted == 0).astype(np.float64)
    cum_fp = np.cumsum(is_neg)

    weights = np.zeros_like(s_sorted, dtype=np.float64)
    pos_idx = r_sorted > 0
    weights[pos_idx] = 1.0 / (float(num_regions) * region_areas[r_sorted[pos_idx]])
    cum_pro = np.cumsum(weights)

    fprs_grp = cum_fp[group_ends] / float(num_neg)
    pros_grp = cum_pro[group_ends]

    # Prepend origin (0.0, 0.0)
    fprs = np.concatenate([[0.0], fprs_grp])
    pros = np.concatenate([[0.0], pros_grp])

    # Cut & linearly interpolate at exact max_fpr
    k = int(np.searchsorted(fprs, max_fpr, side="right"))
    if k == 0:
        f_sub = np.array([0.0, max_fpr], dtype=np.float64)
        p_sub = np.array([0.0, 0.0], dtype=np.float64)
    elif k >= len(fprs):
        f_sub = fprs
        p_sub = pros
    else:
        f_prev, p_prev = fprs[k - 1], pros[k - 1]
        f_next, p_next = fprs[k], pros[k]
        if f_prev == max_fpr:
            f_sub = fprs[:k]
            p_sub = pros[:k]
        else:
            t = (max_fpr - f_prev) / max(1e-15, f_next - f_prev)
            p_interp = p_prev + t * (p_next - p_prev)
            f_sub = np.concatenate([fprs[:k], [max_fpr]])
            p_sub = np.concatenate([pros[:k], [p_interp]])

    trapz_fn = getattr(np, "trapezoid", getattr(np, "trapz", None))
    aupro = float(np.clip(trapz_fn(p_sub, f_sub) / float(max_fpr), 0.0, 1.0))
    return {
        "aupro": aupro,
        "num_regions": int(num_regions),
        "num_neg_pixels": int(num_neg),
        "num_unique_scores": int(len(group_ends)),
        "max_fpr": float(max_fpr),
        "connectivity": int(connectivity),
        "version": AUPRO_REF_VERSION,
    }

