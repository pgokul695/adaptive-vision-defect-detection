"""Genuinely bounded-memory exact AUPRO & Pixel AP via external k-way merge sort (Phase 3F.2C-R)."""
from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple, Union

import numpy as np
from scipy.ndimage import label as scipy_label

AUPRO_BOUNDED_VERSION = "2.0.0"
RUN_CAP_PIXELS = 4_000_000    # ~32 MB per run buffer (~128 MB peak during argsort)
MERGE_CHUNK_PIXELS = 262_144  # ~2 MB per open run chunk
MAX_MERGE_FANIN = 16          # <= 16 open runs -> <= 32 MB merge buffers


def _write_sorted_run(s_buf: np.ndarray, r_buf: np.ndarray, out_s: Path, out_r: Path) -> int:
    order = np.argsort(-s_buf, kind="mergesort")
    s_buf[order].tofile(out_s)
    r_buf[order].tofile(out_r)
    return int(len(s_buf))


def _merge_runs_to_one(
    run_pairs: List[Tuple[Path, Path, int]],
    out_s: Path,
    out_r: Path,
) -> int:
    """Bounded-memory k-way merge of sorted runs into one sorted run on disk."""
    k = len(run_pairs)
    fs_list = [p[0].open("rb") for p in run_pairs]
    fr_list = [p[1].open("rb") for p in run_pairs]
    rem = [p[2] for p in run_pairs]
    buf_s = [np.empty(0, dtype=np.float32) for _ in range(k)]
    buf_r = [np.empty(0, dtype=np.int32) for _ in range(k)]
    pos = [0] * k
    total_written = 0

    def _refill(i: int) -> None:
        if pos[i] >= len(buf_s[i]) and rem[i] > 0:
            n = min(MERGE_CHUNK_PIXELS, rem[i])
            buf_s[i] = np.fromfile(fs_list[i], dtype=np.float32, count=n)
            buf_r[i] = np.fromfile(fr_list[i], dtype=np.int32, count=n)
            pos[i] = 0
            rem[i] -= n

    try:
        with out_s.open("wb") as osf, out_r.open("wb") as orf:
            while True:
                active = []
                for i in range(k):
                    _refill(i)
                    if pos[i] < len(buf_s[i]):
                        active.append(i)
                if not active:
                    break

                cur_max = max(float(buf_s[i][pos[i]]) for i in active)
                tails = [float(buf_s[i][-1]) for i in active]
                cutoff = max(tails)

                if cutoff == cur_max:
                    # Atomic tie group across active chunks: write all == cur_max
                    for i in active:
                        while True:
                            _refill(i)
                            if pos[i] >= len(buf_s[i]) or float(buf_s[i][pos[i]]) != cur_max:
                                break
                            end = pos[i]
                            arr = buf_s[i]
                            # Binary search for end of tie == cur_max in descending array
                            lo, hi = end, len(arr)
                            while lo < hi:
                                mid = (lo + hi) // 2
                                if float(arr[mid]) == cur_max:
                                    lo = mid + 1
                                else:
                                    hi = mid
                            cnt = lo - pos[i]
                            arr[pos[i]:lo].tofile(osf)
                            buf_r[i][pos[i]:lo].tofile(orf)
                            pos[i] = lo
                            total_written += cnt
                else:
                    # Emit all elements strictly > cutoff (guaranteed < cur_max, no split ties)
                    s_parts, r_parts = [], []
                    for i in active:
                        arr = buf_s[i][pos[i]:]
                        # Find first element <= cutoff in descending arr
                        lo, hi = 0, len(arr)
                        while lo < hi:
                            mid = (lo + hi) // 2
                            if float(arr[mid]) > cutoff:
                                lo = mid + 1
                            else:
                                hi = mid
                        if lo > 0:
                            s_parts.append(arr[:lo])
                            r_parts.append(buf_r[i][pos[i] : pos[i] + lo])
                            pos[i] += lo
                    if s_parts:
                        cs = np.concatenate(s_parts)
                        cr = np.concatenate(r_parts)
                        order = np.argsort(-cs, kind="mergesort")
                        cs[order].tofile(osf)
                        cr[order].tofile(orf)
                        total_written += len(cs)
    finally:
        for f in fs_list + fr_list:
            f.close()
    return total_written


def compute_bounded_aupro(
    items: Union[Tuple[np.ndarray, np.ndarray], Iterable[Tuple[np.ndarray, np.ndarray]]],
    max_fpr: float = 0.05,
    connectivity: int = 4,
    num_bins: int = 64,  # kept in signature for backward compatibility; unused by exact external merge
    temp_root: Path | None = None,
    compute_ap: bool = False,
) -> Dict[str, Any]:
    """Compute exact all-distinct-score AUPRO@max_fpr and Pixel AP in strictly O(1) RAM."""
    if not (0.0 < max_fpr <= 1.0):
        raise ValueError(f"max_fpr must be in (0, 1], got {max_fpr}")
    if connectivity not in (4, 8):
        raise ValueError(f"connectivity must be 4 or 8, got {connectivity}")

    structure = None if connectivity == 4 else np.ones((3, 3), dtype=np.int32)
    if isinstance(items, tuple):
        preds_arr, gts_arr = items
        if preds_arr.ndim != 3 or gts_arr.shape != preds_arr.shape:
            raise ValueError(f"Expected matching [N, H, W] arrays, got {preds_arr.shape} vs {gts_arr.shape}")
        pair_iter = ((preds_arr[i], gts_arr[i]) for i in range(len(preds_arr)))
    else:
        pair_iter = items

    region_areas_list = [0.0]
    num_regions = 0
    num_neg = 0
    total_pos_px = 0
    n_imgs = 0

    tmpdir = Path(tempfile.mkdtemp(prefix="aupro_ext_", dir=str(temp_root) if temp_root else None))
    try:
        # Pass 1: Stream images into sorted runs of <= RUN_CAP_PIXELS
        run_files: List[Tuple[Path, Path, int]] = []
        s_chunks: List[np.ndarray] = []
        r_chunks: List[np.ndarray] = []
        buf_count = 0

        def _flush_run() -> None:
            nonlocal s_chunks, r_chunks, buf_count
            if buf_count == 0:
                return
            cs = np.concatenate(s_chunks)
            cr = np.concatenate(r_chunks)
            s_chunks, r_chunks, buf_count = [], [], 0
            idx = len(run_files)
            sp = tmpdir / f"run_{idx}_s.bin"
            rp = tmpdir / f"run_{idx}_r.bin"
            n_w = _write_sorted_run(cs, cr, sp, rp)
            run_files.append((sp, rp, n_w))

        for idx, (pm, gm) in enumerate(pair_iter):
            n_imgs += 1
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
                total_pos_px += int(pos_m.sum())
            num_neg += int((g_bin == 0).sum())

            flat_s = p_f32.ravel()
            flat_r = reg_map.ravel()
            off = 0
            while off < len(flat_s):
                take = min(RUN_CAP_PIXELS - buf_count, len(flat_s) - off)
                s_chunks.append(flat_s[off : off + take].copy())
                r_chunks.append(flat_r[off : off + take].copy())
                buf_count += take
                off += take
                if buf_count >= RUN_CAP_PIXELS:
                    _flush_run()

        _flush_run()
        if n_imgs == 0:
            raise ValueError("Empty image sequence")

        if num_regions == 0 or num_neg == 0:
            return {
                "aupro": float("nan"), "pixel_ap": float("nan"),
                "num_regions": int(num_regions), "num_neg_pixels": int(num_neg),
                "max_fpr": float(max_fpr), "connectivity": int(connectivity),
                "version": AUPRO_BOUNDED_VERSION, "temp_bytes_peak": 0,
            }

        temp_bytes_peak = sum(p.stat().st_size for p in tmpdir.iterdir())

        # Reduce fan-in if > MAX_MERGE_FANIN runs
        stage = 0
        while len(run_files) > MAX_MERGE_FANIN:
            next_runs = []
            for j in range(0, len(run_files), MAX_MERGE_FANIN):
                grp = run_files[j : j + MAX_MERGE_FANIN]
                if len(grp) == 1:
                    next_runs.append(grp[0])
                else:
                    sp = tmpdir / f"m{stage}_{j}_s.bin"
                    rp = tmpdir / f"m{stage}_{j}_r.bin"
                    nw = _merge_runs_to_one(grp, sp, rp)
                    next_runs.append((sp, rp, nw))
                    for old_s, old_r, _ in grp:
                        old_s.unlink(missing_ok=True)
                        old_r.unlink(missing_ok=True)
            run_files = next_runs
            stage += 1
            temp_bytes_peak = max(temp_bytes_peak, sum(p.stat().st_size for p in tmpdir.iterdir()))

        # Pass 2: Streaming k-way merge with atomic tie grouping
        region_areas = np.asarray(region_areas_list, dtype=np.float64)
        k = len(run_files)
        fs_list = [p[0].open("rb") for p in run_files]
        fr_list = [p[1].open("rb") for p in run_files]
        rem = [p[2] for p in run_files]
        buf_s = [np.empty(0, dtype=np.float32) for _ in range(k)]
        buf_r = [np.empty(0, dtype=np.int32) for _ in range(k)]
        pos = [0] * k

        def _refill(i: int) -> None:
            if pos[i] >= len(buf_s[i]) and rem[i] > 0:
                n = min(MERGE_CHUNK_PIXELS, rem[i])
                buf_s[i] = np.fromfile(fs_list[i], dtype=np.float32, count=n)
                buf_r[i] = np.fromfile(fr_list[i], dtype=np.int32, count=n)
                pos[i] = 0
                rem[i] -= n

        fprs_list = [0.0]
        pros_list = [0.0]
        cum_fp = cum_tp = cum_pro = ap_acc = 0.0
        need_pro = True

        try:
            while need_pro or compute_ap:
                active = []
                for i in range(k):
                    _refill(i)
                    if pos[i] < len(buf_s[i]):
                        active.append(i)
                if not active:
                    break

                cur_max = max(float(buf_s[i][pos[i]]) for i in active)
                cutoff = max(float(buf_s[i][-1]) for i in active)

                if cutoff == cur_max:
                    # Single atomic tie group == cur_max across all active runs
                    fp_g = tp_g = pro_g = 0.0
                    for i in active:
                        while True:
                            _refill(i)
                            if pos[i] >= len(buf_s[i]) or float(buf_s[i][pos[i]]) != cur_max:
                                break
                            arr = buf_s[i]
                            lo, hi = pos[i], len(arr)
                            while lo < hi:
                                mid = (lo + hi) // 2
                                if float(arr[mid]) == cur_max:
                                    lo = mid + 1
                                else:
                                    hi = mid
                            r_sl = buf_r[i][pos[i]:lo]
                            pos[i] = lo
                            fp_c = float((r_sl == 0).sum())
                            fp_g += fp_c
                            tp_g += float(len(r_sl) - fp_c)
                            if need_pro:
                                pr = r_sl[r_sl > 0]
                                if pr.size > 0:
                                    cnts = np.bincount(pr, minlength=num_regions + 1)[1:].astype(np.float64)
                                    pro_g += float((cnts / region_areas[1:]).sum() / float(num_regions))
                    cum_fp += fp_g
                    cum_tp += tp_g
                    cum_pro += pro_g
                    if compute_ap and tp_g > 0 and total_pos_px > 0:
                        ap_acc += (tp_g / float(total_pos_px)) * (cum_tp / (cum_tp + cum_fp))
                    if need_pro:
                        fpr_now = cum_fp / float(num_neg)
                        fprs_list.append(fpr_now)
                        pros_list.append(cum_pro)
                        if fpr_now > max_fpr:
                            need_pro = False
                else:
                    s_parts, r_parts = [], []
                    for i in active:
                        arr = buf_s[i][pos[i]:]
                        lo, hi = 0, len(arr)
                        while lo < hi:
                            mid = (lo + hi) // 2
                            if float(arr[mid]) > cutoff:
                                lo = mid + 1
                            else:
                                hi = mid
                        if lo > 0:
                            s_parts.append(arr[:lo])
                            r_parts.append(buf_r[i][pos[i] : pos[i] + lo])
                            pos[i] += lo
                    cs = np.concatenate(s_parts)
                    cr = np.concatenate(r_parts)
                    order = np.argsort(-cs, kind="mergesort")
                    s_sorted = cs[order]
                    r_sorted = cr[order]
                    del cs, cr, order

                    change_idx = np.flatnonzero(s_sorted[:-1] != s_sorted[1:])
                    group_ends = np.append(change_idx, len(s_sorted) - 1)
                    is_neg = (r_sorted == 0)
                    c_fp = np.cumsum(is_neg, dtype=np.float64)[group_ends]
                    c_tp = np.cumsum(~is_neg, dtype=np.float64)[group_ends]

                    if compute_ap and total_pos_px > 0:
                        prev_tp = np.concatenate([[0.0], c_tp[:-1]])
                        d_tp = c_tp - prev_tp
                        nz = d_tp > 0
                        if np.any(nz):
                            tot_tp_pts = cum_tp + c_tp[nz]
                            tot_fp_pts = cum_fp + c_fp[nz]
                            ap_acc += float(((d_tp[nz] / float(total_pos_px)) * (tot_tp_pts / (tot_tp_pts + tot_fp_pts))).sum())

                    if need_pro:
                        weights = np.zeros(len(s_sorted), dtype=np.float64)
                        pos_idx = r_sorted > 0
                        if np.any(pos_idx):
                            weights[pos_idx] = 1.0 / (float(num_regions) * region_areas[r_sorted[pos_idx]])
                        c_pro = np.cumsum(weights)[group_ends]
                        f_pts = (cum_fp + c_fp) / float(num_neg)
                        p_pts = cum_pro + c_pro
                        cum_pro += float(c_pro[-1])
                        cross = np.flatnonzero(f_pts > max_fpr)
                        if len(cross) > 0:
                            cut = int(cross[0]) + 1
                            fprs_list.extend(f_pts[:cut].tolist())
                            pros_list.extend(p_pts[:cut].tolist())
                            need_pro = False
                        else:
                            fprs_list.extend(f_pts.tolist())
                            pros_list.extend(p_pts.tolist())

                    cum_fp += float(c_fp[-1])
                    cum_tp += float(c_tp[-1])
        finally:
            for f in fs_list + fr_list:
                f.close()

        fprs = np.asarray(fprs_list, dtype=np.float64)
        pros = np.asarray(pros_list, dtype=np.float64)
        k_end = int(np.searchsorted(fprs, max_fpr, side="right"))
        if k_end >= len(fprs):
            f_sub, p_sub = fprs, pros
        else:
            f_prev, p_prev = fprs[k_end - 1], pros[k_end - 1]
            f_next, p_next = fprs[k_end], pros[k_end]
            if f_prev == max_fpr:
                f_sub, p_sub = fprs[:k_end], pros[:k_end]
            else:
                t = (max_fpr - f_prev) / max(1e-15, f_next - f_prev)
                p_interp = p_prev + t * (p_next - p_prev)
                f_sub = np.concatenate([fprs[:k_end], [max_fpr]])
                p_sub = np.concatenate([pros[:k_end], [p_interp]])

        trapz_fn = getattr(np, "trapezoid", getattr(np, "trapz", None))
        aupro = float(np.clip(trapz_fn(p_sub, f_sub) / float(max_fpr), 0.0, 1.0))
        return {
            "aupro": aupro,
            "pixel_ap": float(ap_acc) if compute_ap else float("nan"),
            "num_regions": int(num_regions),
            "num_neg_pixels": int(num_neg),
            "max_fpr": float(max_fpr),
            "connectivity": int(connectivity),
            "version": AUPRO_BOUNDED_VERSION,
            "temp_bytes_peak": int(temp_bytes_peak),
        }
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
