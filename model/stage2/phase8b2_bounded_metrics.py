"""Phase 8B.2 strictly memory-bounded external-sort exact Pixel AP and Pixel AUROC.

Fixes both:
1. Interleaving across runs when safe_floor < cur_max (sorts concatenated <= k*MERGE_CHUNK_PIXELS slice).
2. Constant / massive-tie runs when safe_floor == cur_max (emits all == cur_max elements per active run in O(1) vectorized slices instead of 1 element at a time).
"""
from __future__ import annotations

import os
from pathlib import Path
import tempfile
from typing import Iterable, Tuple

import numpy as np


RUN_CAP_PIXELS = 2_000_000
MERGE_CHUNK_PIXELS = 262_144


def _flush_sorted_run(
    s_buf: np.ndarray, y_buf: np.ndarray, run_idx: int, tmp_dir: Path
) -> Tuple[Path, Path, int]:
    order = np.argsort(-s_buf, kind="mergesort")
    s_sorted = s_buf[order]
    y_sorted = y_buf[order]
    ps = tmp_dir / f"run_{run_idx}_s.bin"
    py = tmp_dir / f"run_{run_idx}_y.bin"
    s_sorted.tofile(ps)
    y_sorted.tofile(py)
    return ps, py, int(len(s_buf))


def _merge_runs_fixed_buffer(
    run_pairs: list[Tuple[Path, Path, int]], out_s: Path, out_y: Path
) -> int:
    """Strictly bounded-memory k-way merge (at most k * MERGE_CHUNK_PIXELS in RAM)."""
    k = len(run_pairs)
    fs_list = [p[0].open("rb") for p in run_pairs]
    fy_list = [p[1].open("rb") for p in run_pairs]
    rem = [p[2] for p in run_pairs]
    buf_s = [np.empty(0, dtype=np.float32) for _ in range(k)]
    buf_y = [np.empty(0, dtype=np.uint8) for _ in range(k)]
    pos = [0] * k
    total_written = 0

    def _refill(i: int) -> None:
        if pos[i] >= len(buf_s[i]) and rem[i] > 0:
            n = min(MERGE_CHUNK_PIXELS, rem[i])
            buf_s[i] = np.fromfile(fs_list[i], dtype=np.float32, count=n)
            buf_y[i] = np.fromfile(fy_list[i], dtype=np.uint8, count=n)
            pos[i] = 0
            rem[i] -= n

    try:
        with out_s.open("wb") as osf, out_y.open("wb") as oyf:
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
                safe_floor = max(tails)

                # If safe_floor < cur_max, emit all elements >= safe_floor across active buffers.
                # If safe_floor == cur_max, emit all elements == cur_max across active buffers
                # (vectorized, avoiding O(N) Python loop on constant/huge-tie arrays).
                cutoff = safe_floor if safe_floor < cur_max else cur_max
                s_parts = []
                y_parts = []
                for i in active:
                    p = pos[i]
                    arr = buf_s[i]
                    end = int(np.searchsorted(-arr[p:], -cutoff, side="right")) + p
                    if end > p:
                        s_parts.append(arr[p:end])
                        y_parts.append(buf_y[i][p:end])
                        pos[i] = end
                if s_parts:
                    cat_s = np.concatenate(s_parts) if len(s_parts) > 1 else s_parts[0]
                    cat_y = np.concatenate(y_parts) if len(y_parts) > 1 else y_parts[0]
                    if len(s_parts) > 1 and safe_floor < cur_max:
                        order = np.argsort(-cat_s, kind="mergesort")
                        cat_s = cat_s[order]
                        cat_y = cat_y[order]
                    cat_s.tofile(osf)
                    cat_y.tofile(oyf)
                    total_written += int(len(cat_s))
    finally:
        for f in fs_list + fy_list:
            f.close()
    for ps, py, _ in run_pairs:
        ps.unlink(missing_ok=True)
        py.unlink(missing_ok=True)
    return total_written


def compute_exact_bounded_pixel_ap_auroc(
    image_pairs: Iterable[Tuple[np.ndarray, np.ndarray]],
    scratch_root: Path,
) -> Tuple[float, float]:
    """Exact Pixel AP (stepwise) and Pixel AUROC using disk-backed bounded external sort."""
    scratch_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(scratch_root)) as td:
        tmp_dir = Path(td)
        run_pairs: list[Tuple[Path, Path, int]] = []
        cur_s: list[np.ndarray] = []
        cur_y: list[np.ndarray] = []
        cur_count = 0
        total_n = 0
        total_pos = 0

        for amap, mask in image_pairs:
            s_flat = np.asarray(amap, dtype=np.float32).ravel()
            y_flat = (np.asarray(mask) > 0).astype(np.uint8).ravel()
            if s_flat.size != y_flat.size:
                raise ValueError(f"Map/mask pixel mismatch: {s_flat.size} vs {y_flat.size}")
            total_n += int(s_flat.size)
            total_pos += int(y_flat.sum())
            cur_s.append(s_flat)
            cur_y.append(y_flat)
            cur_count += int(s_flat.size)
            if cur_count >= RUN_CAP_PIXELS:
                run_pairs.append(
                    _flush_sorted_run(np.concatenate(cur_s), np.concatenate(cur_y), len(run_pairs), tmp_dir)
                )
                cur_s.clear()
                cur_y.clear()
                cur_count = 0

        if cur_count > 0:
            run_pairs.append(
                _flush_sorted_run(np.concatenate(cur_s), np.concatenate(cur_y), len(run_pairs), tmp_dir)
            )
            cur_s.clear()
            cur_y.clear()

        if total_pos == 0 or total_pos == total_n:
            return (1.0 if total_pos == total_n else 0.0), 0.5

        total_neg = total_n - total_pos
        final_s = tmp_dir / "final_s.bin"
        final_y = tmp_dir / "final_y.bin"

        if len(run_pairs) == 1:
            os.replace(run_pairs[0][0], final_s)
            os.replace(run_pairs[0][1], final_y)
        else:
            # Multi-pass if k is very large (> 32 runs), keeping active RAM <= 32 * MERGE_CHUNK_PIXELS
            stage = 0
            while len(run_pairs) > 16:
                next_runs = []
                for idx in range(0, len(run_pairs), 16):
                    grp = run_pairs[idx : idx + 16]
                    if len(grp) == 1:
                        next_runs.append(grp[0])
                    else:
                        ms = tmp_dir / f"m_{stage}_{idx}_s.bin"
                        my = tmp_dir / f"m_{stage}_{idx}_y.bin"
                        cnt = _merge_runs_fixed_buffer(grp, ms, my)
                        next_runs.append((ms, my, cnt))
                run_pairs = next_runs
                stage += 1
            _merge_runs_fixed_buffer(run_pairs, final_s, final_y)

        ap_sum = 0.0
        auroc_sum = 0.0
        tp_cum = 0
        fp_cum = 0
        prev_tpr = 0.0
        prev_fpr = 0.0

        pending_val: float | None = None
        pending_tp = 0
        pending_fp = 0

        def _flush_pending() -> None:
            nonlocal pending_val, pending_tp, pending_fp, ap_sum, auroc_sum, tp_cum, fp_cum, prev_tpr, prev_fpr
            if pending_val is None:
                return
            tp_end = tp_cum + pending_tp
            fp_end = fp_cum + pending_fp
            if pending_tp > 0:
                ap_sum += float((tp_end / (tp_end + fp_end)) * pending_tp)
            tpr_end = tp_end / total_pos
            fpr_end = fp_end / total_neg
            auroc_sum += 0.5 * (tpr_end + prev_tpr) * (fpr_end - prev_fpr)
            tp_cum, fp_cum = tp_end, fp_end
            prev_tpr, prev_fpr = float(tpr_end), float(fpr_end)
            pending_val = None
            pending_tp = 0
            pending_fp = 0

        with final_s.open("rb") as fs, final_y.open("rb") as fy:
            rem = total_n
            while rem > 0:
                n_read = min(MERGE_CHUNK_PIXELS, rem)
                s_blk = np.fromfile(fs, dtype=np.float32, count=n_read)
                y_blk = np.fromfile(fy, dtype=np.uint8, count=n_read)
                rem -= n_read

                if pending_val is not None:
                    if float(s_blk[0]) == pending_val:
                        end_tie = int(np.searchsorted(-s_blk, -pending_val, side="right"))
                        tp_t = int(y_blk[:end_tie].sum())
                        pending_tp += tp_t
                        pending_fp += end_tie - tp_t
                        s_blk = s_blk[end_tie:]
                        y_blk = y_blk[end_tie:]
                        if len(s_blk) == 0:
                            continue
                    _flush_pending()

                if rem > 0:
                    last_val = float(s_blk[-1])
                    split_idx = int(np.searchsorted(-s_blk, -last_val, side="left"))
                    tp_tail = int(y_blk[split_idx:].sum())
                    pending_val = last_val
                    pending_tp = tp_tail
                    pending_fp = (len(y_blk) - split_idx) - tp_tail
                    proc_s, proc_y = s_blk[:split_idx], y_blk[:split_idx]
                else:
                    proc_s, proc_y = s_blk, y_blk

                if len(proc_s) > 0:
                    distinct = np.flatnonzero(np.diff(proc_s) != 0)
                    last_idx = np.append(distinct, len(proc_s) - 1)
                    tp_arr = tp_cum + np.cumsum(proc_y, dtype=np.int64)[last_idx]
                    fp_arr = fp_cum + (last_idx + 1) - (tp_arr - tp_cum)
                    d_tp = np.diff(np.concatenate([[tp_cum], tp_arr]))
                    prec = tp_arr / (tp_arr + fp_arr)
                    ap_sum += float(np.sum(prec * d_tp))

                    tprs = np.concatenate([[prev_tpr], tp_arr / total_pos])
                    fprs = np.concatenate([[prev_fpr], fp_arr / total_neg])
                    auroc_sum += float(np.sum(0.5 * (tprs[1:] + tprs[:-1]) * (fprs[1:] - fprs[:-1])))

                    tp_cum = int(tp_arr[-1])
                    fp_cum = int(fp_arr[-1])
                    prev_tpr = float(tprs[-1])
                    prev_fpr = float(fprs[-1])

        _flush_pending()
        return float(ap_sum / total_pos), float(auroc_sum)
