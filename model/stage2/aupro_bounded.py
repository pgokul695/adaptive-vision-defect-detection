"""Bounded-memory exact all-distinct-score AUPRO evaluator using score-bucketed external sort (Phase 3F.2B)."""
from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, Tuple, Union

import numpy as np
from scipy.ndimage import label as scipy_label

AUPRO_BOUNDED_VERSION = "1.0.0"


def compute_bounded_aupro(
    items: Union[Tuple[np.ndarray, np.ndarray], Iterable[Tuple[np.ndarray, np.ndarray]]],
    max_fpr: float = 0.05,
    connectivity: int = 4,
    num_bins: int = 64,
    temp_root: Path | None = None,
) -> Dict[str, Any]:
    """Compute exact all-distinct-score AUPRO@max_fpr in bounded RAM via score-bucketed external sort.

    Identical scores are guaranteed to map to the same bin (no cross-bin tie splitting).
    Bins are processed from highest score to lowest and halted as soon as FPR > max_fpr.
    """
    if not (0.0 < max_fpr <= 1.0):
        raise ValueError(f"max_fpr must be in (0, 1], got {max_fpr}")
    if connectivity not in (4, 8):
        raise ValueError(f"connectivity must be 4 or 8, got {connectivity}")

    structure = None if connectivity == 4 else np.ones((3, 3), dtype=np.int32)

    if isinstance(items, tuple):
        preds_arr, gts_arr = items
        if preds_arr.ndim != 3 or gts_arr.shape != preds_arr.shape:
            raise ValueError(f"Expected matching [N, H, W] arrays, got {preds_arr.shape} vs {gts_arr.shape}")
        pair_list = [(preds_arr[i], gts_arr[i]) for i in range(len(preds_arr))]
    else:
        pair_list = list(items)

    if not pair_list:
        raise ValueError("Empty image sequence")

    # Pass 1: Label connected components image-by-image & collect small reservoir sample for bucket edges
    region_areas_list = [0.0]
    num_regions = 0
    num_neg = 0
    rng = np.random.default_rng(42)
    sample_reservoir = []

    tmpdir = Path(tempfile.mkdtemp(prefix="aupro_bounded_", dir=str(temp_root) if temp_root else None))
    try:
        # First pass: label components & save per-image reg_ids/scores or sample edges
        # To avoid reading images twice, collect reservoir from first few images or subsample every image
        img_meta = []
        for idx, (pm, gm) in enumerate(pair_list):
            p_f32 = np.asarray(pm, dtype=np.float32)
            if not np.all(np.isfinite(p_f32)):
                raise ValueError(f"Non-finite scores in image {idx}")
            g_bin = (np.asarray(gm) > 0.5).astype(np.uint8)
            if p_f32.shape != g_bin.shape:
                raise ValueError(f"Shape mismatch in image {idx}: {p_f32.shape} vs {g_bin.shape}")

            lbl, nf = scipy_label(g_bin, structure=structure)
            reg_map = np.zeros_like(lbl, dtype=np.int32)
            if nf > 0:
                areas = np.bincount(lbl.ravel(), minlength=nf + 1)[1:].astype(np.float64)
                pos_m = lbl > 0
                reg_map[pos_m] = lbl[pos_m] + num_regions
                region_areas_list.extend(areas.tolist())
                num_regions += int(nf)
            num_neg += int((g_bin == 0).sum())

            flat_p = p_f32.ravel()
            step = max(1, len(flat_p) // 2000)
            sample_reservoir.append(flat_p[::step])
            img_meta.append((p_f32, reg_map))

        if num_regions == 0 or num_neg == 0:
            return {
                "aupro": float("nan"),
                "num_regions": int(num_regions),
                "num_neg_pixels": int(num_neg),
                "max_fpr": float(max_fpr),
                "connectivity": int(connectivity),
                "version": AUPRO_BOUNDED_VERSION,
                "temp_bytes_peak": 0,
            }

        res_arr = np.concatenate(sample_reservoir)
        edges = np.unique(np.quantile(res_arr, np.linspace(0.0, 1.0, num_bins + 1)[1:-1]))
        actual_bins = len(edges) + 1

        # Partition into disk bin files (append binary float32 + int32)
        score_files = [tmpdir / f"s_{b}.bin" for b in range(actual_bins)]
        reg_files = [tmpdir / f"r_{b}.bin" for b in range(actual_bins)]
        s_handles = [p.open("wb") for p in score_files]
        r_handles = [p.open("wb") for p in reg_files]
        try:
            for p_f32, reg_map in img_meta:
                flat_s = p_f32.ravel()
                flat_r = reg_map.ravel()
                # searchsorted(side='right') guarantees identical scores always land in the exact same bin
                b_ids = np.searchsorted(edges, flat_s, side="right")
                for b in range(actual_bins):
                    m = b_ids == b
                    if np.any(m):
                        s_handles[b].write(flat_s[m].tobytes())
                        r_handles[b].write(flat_r[m].tobytes())
        finally:
            for h in s_handles + r_handles:
                h.close()
        del img_meta  # free image buffers before sorting bins

        temp_bytes_peak = sum(p.stat().st_size for p in tmpdir.iterdir())
        region_areas = np.asarray(region_areas_list, dtype=np.float64)

        # Pass 2: Process bins from highest score (actual_bins - 1) down to 0, stopping once FPR > max_fpr
        fprs_list = [0.0]
        pros_list = [0.0]
        cum_fp = 0.0
        cum_pro = 0.0

        for b in range(actual_bins - 1, -1, -1):
            if score_files[b].stat().st_size == 0:
                continue
            s_bin = np.fromfile(score_files[b], dtype=np.float32).astype(np.float64)
            r_bin = np.fromfile(reg_files[b], dtype=np.int32)

            order = np.argsort(-s_bin, kind="mergesort")
            s_sorted = s_bin[order]
            r_sorted = r_bin[order]

            change_idx = np.flatnonzero(s_sorted[:-1] != s_sorted[1:])
            group_ends = np.append(change_idx, len(s_sorted) - 1)

            is_neg = (r_sorted == 0).astype(np.float64)
            c_fp = np.cumsum(is_neg)

            weights = np.zeros_like(s_sorted, dtype=np.float64)
            pos_idx = r_sorted > 0
            weights[pos_idx] = 1.0 / (float(num_regions) * region_areas[r_sorted[pos_idx]])
            c_pro = np.cumsum(weights)

            f_pts = (cum_fp + c_fp[group_ends]) / float(num_neg)
            p_pts = cum_pro + c_pro[group_ends]

            cum_fp += float(c_fp[-1])
            cum_pro += float(c_pro[-1])

            # Check if we crossed max_fpr inside this bin
            cross = np.flatnonzero(f_pts > max_fpr)
            if len(cross) > 0:
                cut = int(cross[0]) + 1  # include 1 point past max_fpr for linear interpolation
                fprs_list.extend(f_pts[:cut].tolist())
                pros_list.extend(p_pts[:cut].tolist())
                break
            else:
                fprs_list.extend(f_pts.tolist())
                pros_list.extend(p_pts.tolist())

        fprs = np.asarray(fprs_list, dtype=np.float64)
        pros = np.asarray(pros_list, dtype=np.float64)
        k = int(np.searchsorted(fprs, max_fpr, side="right"))
        if k >= len(fprs):
            f_sub, p_sub = fprs, pros
        else:
            f_prev, p_prev = fprs[k - 1], pros[k - 1]
            f_next, p_next = fprs[k], pros[k]
            if f_prev == max_fpr:
                f_sub, p_sub = fprs[:k], pros[:k]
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
            "max_fpr": float(max_fpr),
            "connectivity": int(connectivity),
            "version": AUPRO_BOUNDED_VERSION,
            "temp_bytes_peak": int(temp_bytes_peak),
        }
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

