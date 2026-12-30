"""Phase 8B-R: Bounded-memory exact Pixel AP and Pixel AUROC via disk-backed external merge sort."""
from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Iterable, Tuple

import numpy as np

RUN_CAP_PIXELS = 2_000_000    # ~10 MB per run buffer
MERGE_CHUNK_PIXELS = 262_144  # ~1.3 MB per open run chunk
MAX_MERGE_FANIN = 16


def _write_sorted_run(s_buf: np.ndarray, y_buf: np.ndarray, out_s: Path, out_y: Path) -> int:
    order = np.argsort(-s_buf, kind="mergesort")
    s_buf[order].tofile(out_s)
    y_buf[order].tofile(out_y)
    return int(len(s_buf))


def _merge_runs_to_one(run_pairs: list[Tuple[Path, Path, int]], out_s: Path, out_y: Path) -> int:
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
                if safe_floor < cur_max:
                    s_parts = []
                    y_parts = []
                    for i in active:
                        p = pos[i]
                        arr = buf_s[i]
                        end = int(np.searchsorted(-arr[p:], -safe_floor, side="right")) + p
                        if end > p:
                            s_parts.append(arr[p:end])
                            y_parts.append(buf_y[i][p:end])
                            pos[i] = end
                    if s_parts:
                        cat_s = np.concatenate(s_parts) if len(s_parts) > 1 else s_parts[0]
                        cat_y = np.concatenate(y_parts) if len(y_parts) > 1 else y_parts[0]
                        if len(s_parts) > 1:
                            order = np.argsort(-cat_s, kind="mergesort")
                            cat_s = cat_s[order]
                            cat_y = cat_y[order]
                        cat_s.tofile(osf)
                        cat_y.tofile(oyf)
                        total_written += int(len(cat_s))
                    continue
                best_i = max(active, key=lambda idx: float(buf_s[idx][pos[idx]]))
                p = pos[best_i]
                buf_s[best_i][p : p + 1].tofile(osf)
                buf_y[best_i][p : p + 1].tofile(oyf)
                total_written += 1
                pos[best_i] = p + 1
    finally:
        for f in fs_list + fy_list:
            f.close()
    for ps, py, _ in run_pairs:
        ps.unlink(missing_ok=True)
        py.unlink(missing_ok=True)
    return total_written


def compute_bounded_pixel_ap_auroc(
    image_mask_iter: Iterable[Tuple[np.ndarray, np.ndarray]],
    scratch_dir: Path,
) -> Tuple[float, float]:
    """Stream (score_map_2d, binary_mask_2d) pairs and compute exact tie-aware Pixel AP and Pixel AUROC."""
    scratch_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix="pix_metrics_", dir=str(scratch_dir)))
    runs: list[Tuple[Path, Path, int]] = []
    run_idx = 0
    s_chunks: list[np.ndarray] = []
    y_chunks: list[np.ndarray] = []
    buf_count = 0
    total_pos = 0
    total_neg = 0

    try:
        for sc_2d, mk_2d in image_mask_iter:
            s_flat = np.asarray(sc_2d, dtype=np.float32).ravel()
            y_flat = (np.asarray(mk_2d) > 0).astype(np.uint8).ravel()
            pos_c = int(y_flat.sum())
            total_pos += pos_c
            total_neg += len(y_flat) - pos_c
            s_chunks.append(s_flat)
            y_chunks.append(y_flat)
            buf_count += len(s_flat)
            if buf_count >= RUN_CAP_PIXELS:
                s_buf = np.concatenate(s_chunks)
                y_buf = np.concatenate(y_chunks)
                s_chunks.clear(); y_chunks.clear(); buf_count = 0
                ps = tmp_dir / f"run_{run_idx}_s.bin"
                py = tmp_dir / f"run_{run_idx}_y.bin"
                cnt = _write_sorted_run(s_buf, y_buf, ps, py)
                runs.append((ps, py, cnt))
                run_idx += 1

        if buf_count > 0:
            s_buf = np.concatenate(s_chunks)
            y_buf = np.concatenate(y_chunks)
            s_chunks.clear(); y_chunks.clear()
            ps = tmp_dir / f"run_{run_idx}_s.bin"
            py = tmp_dir / f"run_{run_idx}_y.bin"
            cnt = _write_sorted_run(s_buf, y_buf, ps, py)
            runs.append((ps, py, cnt))
            run_idx += 1

        if total_pos == 0 or total_neg == 0:
            return 0.0, 0.5

        while len(runs) > 1:
            next_runs = []
            for i in range(0, len(runs), MAX_MERGE_FANIN):
                grp = runs[i : i + MAX_MERGE_FANIN]
                if len(grp) == 1:
                    next_runs.append(grp[0])
                else:
                    os_p = tmp_dir / f"merge_{run_idx}_s.bin"
                    oy_p = tmp_dir / f"merge_{run_idx}_y.bin"
                    cnt = _merge_runs_to_one(grp, os_p, oy_p)
                    next_runs.append((os_p, oy_p, cnt))
                    run_idx += 1
            runs = next_runs

        final_s, final_y, total_n = runs[0]
        tp_cum = 0
        fp_cum = 0
        ap_sum = 0.0
        auc_sum = 0.0
        prev_tpr = 0.0
        prev_fpr = 0.0

        carry_s = np.empty(0, dtype=np.float32)
        carry_y = np.empty(0, dtype=np.uint8)

        with final_s.open("rb") as fs, final_y.open("rb") as fy:
            rem = total_n
            while rem > 0 or len(carry_s) > 0:
                if rem > 0:
                    n_read = min(MERGE_CHUNK_PIXELS, rem)
                    s_blk = np.concatenate([carry_s, np.fromfile(fs, dtype=np.float32, count=n_read)])
                    y_blk = np.concatenate([carry_y, np.fromfile(fy, dtype=np.uint8, count=n_read)])
                    rem -= n_read
                else:
                    s_blk, y_blk = carry_s, carry_y

                if rem > 0:
                    # Hold back trailing tie group to guarantee tie grouping across chunk boundary
                    last_val = s_blk[-1]
                    split_idx = int(np.searchsorted(-s_blk, -last_val, side="left"))
                    if split_idx == 0:
                        carry_s, carry_y = s_blk, y_blk
                        continue
                    proc_s, proc_y = s_blk[:split_idx], y_blk[:split_idx]
                    carry_s, carry_y = s_blk[split_idx:], y_blk[split_idx:]
                else:
                    proc_s, proc_y = s_blk, y_blk
                    carry_s = np.empty(0, dtype=np.float32)
                    carry_y = np.empty(0, dtype=np.uint8)

                distinct = np.flatnonzero(np.diff(proc_s) != 0)
                last_idx = np.append(distinct, len(proc_s) - 1)
                tp_arr = tp_cum + np.cumsum(proc_y, dtype=np.int64)[last_idx]
                fp_arr = fp_cum + (last_idx + 1) - (tp_arr - tp_cum)
                d_tp = np.diff(np.concatenate([[tp_cum], tp_arr]))
                prec = tp_arr / (tp_arr + fp_arr)
                ap_sum += float(np.sum(prec * d_tp))

                tprs = np.concatenate([[prev_tpr], tp_arr / total_pos])
                fprs = np.concatenate([[prev_fpr], fp_arr / total_neg])
                auc_sum += float(np.sum(0.5 * (tprs[1:] + tprs[:-1]) * (fprs[1:] - fprs[:-1])))

                tp_cum = int(tp_arr[-1])
                fp_cum = int(fp_arr[-1])
                prev_tpr = float(tprs[-1])
                prev_fpr = float(fprs[-1])

        return float(ap_sum / total_pos), float(auc_sum)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
