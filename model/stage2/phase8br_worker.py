"""Phase 8B-R isolated worker: runs Stage C (per-cat scalars) or Stage DE (per cat+arm bounded metrics) in fresh process."""
from __future__ import annotations

import argparse
import json
import resource
import time
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score

from model.stage2.aupro_bounded import compute_bounded_aupro
from model.stage2.phase8br_bounded_metrics import compute_bounded_pixel_ap_auroc

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
AD1_DIR = ROOT_DIR / "mvtec_anomaly_detection"
DOCS_DIR = ROOT_DIR / "docs/phase8b"
PRED_DIR = ROOT_DIR / "runs/phase8b/predictions"
OUT_DIR = ROOT_DIR / "runs/phase8br/stage_outputs"
SCRATCH_DIR = ROOT_DIR / "runs/phase8br/scratch"
ALL_ARMS = [
    "B0_CNN_ONLY_NN", "B1_SWIN_ONLY_NN", "FIXED_0010_NN", "STATIC_BALANCED",
    "D_RELIABILITY_BALANCED", "D_MEAN_S2", "D_SHUFFLED_S2_LABEL_FREE", "P0_PATCH_NN",
]


def _recall_at_fpr(y_true: np.ndarray, scores: np.ndarray, max_fpr: float) -> tuple[float, float]:
    neg, pos = scores[y_true == 0], scores[y_true == 1]
    n_neg = len(neg)
    max_fa = int(np.floor(max_fpr * n_neg))
    best_rec, best_fpr = 0.0, 0.0
    for th in np.sort(np.unique(scores))[::-1]:
        fa = int((neg >= th).sum())
        if fa <= max_fa:
            rec = float((pos >= th).mean())
            if rec >= best_rec:
                best_rec, best_fpr = rec, fa / n_neg
    return best_rec, best_fpr


def _fpr_at_recall(y_true: np.ndarray, scores: np.ndarray, min_rec: float = 0.90) -> float:
    neg, pos = scores[y_true == 0], scores[y_true == 1]
    best_fpr = 1.0
    for th in np.sort(np.unique(scores))[::-1]:
        if float((pos >= th).mean()) >= min_rec:
            best_fpr = min(best_fpr, float((neg >= th).mean()))
    return best_fpr


def run_stage_c(cat: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_p = OUT_DIR / f"stage_c_{cat}.json"
    if out_p.is_file():
        return
    t0 = time.perf_counter()
    p1 = json.loads((ROOT_DIR / "model/data/manifests/v1/p1_one_class_mvtec_ad1.json").read_text())
    manifest_by_sid = {str(s["sample_id"]): s for s in p1["samples"]}
    calib_lock = json.loads((DOCS_DIR / "calibration_lock.json").read_text())
    calib_scores = json.loads((DOCS_DIR / "calibration_scores.json").read_text())
    p0_calib = json.loads((ROOT_DIR / "docs/phase3f1/calibration_lock.json").read_text())
    p0_th = float(p0_calib["global_image_threshold"])
    p0_npz = np.load(ROOT_DIR / "runs/phase3f1/p0_patch_nn_test_final.npz", allow_pickle=True)
    p0_idx = {str(sid): i for i, sid in enumerate(p0_npz["sample_id"].tolist())}

    npz = np.load(PRED_DIR / f"{cat}_predictions.npz", allow_pickle=True)
    sids = [str(x) for x in npz["sample_id"].tolist()]
    y = npz["is_anomalous"].astype(np.int32)
    dtypes = [str(x) for x in npz["defect_type"].tolist()]
    n = len(sids)

    al28, dc28, dv28 = npz["d_alpha_28x28"], npz["d_cnn_s2_28x28"], npz["d_swin_s2_28x28"]
    per_img_rows, branch_rows, iv_rows = [], [], []
    for i, sid in enumerate(sids):
        rec_m = manifest_by_sid[sid]
        oh, ow = int(rec_m["height"]), int(rec_m["width"])
        if rec_m["has_mask"] and rec_m.get("mask_path"):
            m_nat = (np.array(Image.open(AD1_DIR / rec_m["mask_path"]).convert("L")) > 0).astype(np.uint8)
            frac = float(m_nat.mean())
            m448 = cv2.resize(m_nat.astype(np.float32), (448, 448), interpolation=cv2.INTER_NEAREST) > 0.5
            m28 = cv2.resize(m_nat.astype(np.float32), (28, 28), interpolation=cv2.INTER_AREA) > 0.0
            sbin = "tiny" if frac <= 0.005 else ("small" if frac <= 0.02 else "medium_large")
        else:
            m448 = np.zeros((448, 448), dtype=bool)
            m28 = np.zeros((28, 28), dtype=bool)
            sbin = "normal"

        row_img = {"category": cat, "sample_id": sid, "is_anomalous": int(y[i]), "defect_type": dtypes[i], "size_bin": sbin}
        for arm in ALL_ARMS:
            sc = float(p0_npz["anomaly_score"][p0_idx[sid]]) if arm == "P0_PATCH_NN" else float(npz[f"score_{arm}"][i])
            th = p0_th if arm == "P0_PATCH_NN" else float(calib_lock["thresholds"][cat][arm])
            row_img[f"score_{arm}"] = sc
            row_img[f"pred_{arm}"] = int(sc >= th)
            if y[i] == 1:
                if arm == "P0_PATCH_NN":
                    m_use = cv2.resize(p0_npz["anomaly_map"][p0_idx[sid]].astype(np.float32), (448, 448), interpolation=cv2.INTER_LINEAR)
                else:
                    m_use = npz[f"map448_{arm}"][i]
                ap_i, _ = compute_bounded_pixel_ap_auroc([(m_use, m448)], SCRATCH_DIR) if m448.sum() > 0 else (0.0, 0.5)
                row_img[f"pix_ap_{arm}"] = ap_i
                py, px = np.unravel_index(int(np.argmax(m_use)), m_use.shape)
                row_img[f"peak_in_gt_{arm}"] = int(m448[py, px])
            else:
                row_img[f"pix_ap_{arm}"] = None
                row_img[f"peak_in_gt_{arm}"] = None
        per_img_rows.append(row_img)

        if y[i] == 1 and m28.any():
            al_i = al28[i]
            dc_in, dv_in = float(dc28[i][m28].mean()), float(dv28[i][m28].mean())
            pref = "CNN" if dc_in > dv_in + 1e-4 else ("Swin" if dv_in > dc_in + 1e-4 else "Tie")
            chose = "CNN" if float(al_i[m28].mean()) >= 0.5 else "Swin"
            branch_rows.append({
                "category": cat, "sample_id": sid, "size_bin": sbin,
                "alpha_in_mask": float(al_i[m28].mean()),
                "alpha_out_mask": float(al_i[~m28].mean()) if (~m28).any() else float(al_i.mean()),
                "alpha_var": float(np.var(al_i)),
                "alpha_sat": float(((al_i >= 0.95) | (al_i <= 0.05)).mean()),
                "dc2_in_mask": dc_in, "dv2_in_mask": dv_in,
                "preferred_branch": pref, "chosen_branch": chose,
                "agree": int(pref == chose) if pref != "Tie" else None,
            })
            iv_rows.append({
                "category": cat, "sample_id": sid, "size_bin": sbin,
                "delta_mean_score": float(npz["score_D_RELIABILITY_BALANCED"][i] - npz["score_D_MEAN_S2"][i]),
                "delta_shuf_score": float(npz["score_D_RELIABILITY_BALANCED"][i] - npz["score_D_SHUFFLED_S2_LABEL_FREE"][i]),
            })

    arm_scalars = {}
    for arm in ALL_ARMS:
        sc_arr = np.array([r[f"score_{arm}"] for r in per_img_rows], dtype=np.float64)
        pred = np.array([r[f"pred_{arm}"] for r in per_img_rows], dtype=np.int32)
        tp, tn = int(((pred == 1) & (y == 1)).sum()), int(((pred == 0) & (y == 0)).sum())
        fp, fn = int(((pred == 1) & (y == 0)).sum()), int(((pred == 0) & (y == 1)).sum())
        r1, _ = _recall_at_fpr(y, sc_arr, 0.01)
        r5, f5 = _recall_at_fpr(y, sc_arr, 0.05)
        r10, _ = _recall_at_fpr(y, sc_arr, 0.10)
        f90 = _fpr_at_recall(y, sc_arr, 0.90)
        cal_m = float(np.mean(calib_scores[cat][arm])) if arm != "P0_PATCH_NN" else None
        arm_scalars[arm] = {
            "n_total": n, "n_norm": int((y == 0).sum()), "n_def": int((y == 1).sum()),
            "threshold": p0_th if arm == "P0_PATCH_NN" else float(calib_lock["thresholds"][cat][arm]),
            "tp": tp, "tn": tn, "fp": fp, "fn": fn,
            "recall": tp / max(1, tp + fn), "fpr": fp / max(1, fp + tn),
            "specificity": 1.0 - fp / max(1, fp + tn),
            "precision": tp / max(1, tp + fp),
            "f1": 2 * tp / max(1, 2 * tp + fp + fn),
            "balanced_acc": 0.5 * (tp / max(1, tp + fn) + 1.0 - fp / max(1, fp + tn)),
            "image_auroc": float(roc_auc_score(y, sc_arr)),
            "image_ap": float(average_precision_score(y, sc_arr)),
            "recall_at_1pct_fpr": r1, "recall_at_5pct_fpr": r5, "retro_fpr_5pct": f5,
            "recall_at_10pct_fpr": r10, "fpr_at_90pct_recall": f90,
            "calib_norm_mean": cal_m, "test_norm_mean": float(sc_arr[y == 0].mean()),
        }

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    out_p.write_text(json.dumps({
        "category": cat, "elapsed_s": round(time.perf_counter() - t0, 2), "peak_rss_mb": round(rss, 2),
        "per_img_rows": per_img_rows, "branch_rows": branch_rows, "iv_rows": iv_rows, "arm_scalars": arm_scalars,
    }), encoding="utf-8")


def run_stage_de(cat: str, arm: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_p = OUT_DIR / f"stage_de_{cat}_{arm}.json"
    if out_p.is_file():
        return
    t0 = time.perf_counter()
    p1 = json.loads((ROOT_DIR / "model/data/manifests/v1/p1_one_class_mvtec_ad1.json").read_text())
    manifest_by_sid = {str(s["sample_id"]): s for s in p1["samples"]}

    with np.load(PRED_DIR / f"{cat}_predictions.npz", allow_pickle=True) as npz:
        sids = [str(x) for x in npz["sample_id"].tolist()]
    if arm == "P0_PATCH_NN":
        p0_npz = np.load(ROOT_DIR / "runs/phase3f1/p0_patch_nn_test_final.npz", allow_pickle=True)
        p0_idx = {str(sid): i for i, sid in enumerate(p0_npz["sample_id"].tolist())}
        def _gen():
            for sid in sids:
                rec_m = manifest_by_sid[sid]
                if rec_m["has_mask"] and rec_m.get("mask_path"):
                    m_nat = (np.array(Image.open(AD1_DIR / rec_m["mask_path"]).convert("L")) > 0).astype(np.uint8)
                    m448 = (cv2.resize(m_nat.astype(np.float32), (448, 448), interpolation=cv2.INTER_NEAREST) > 0.5).astype(np.uint8)
                else:
                    m448 = np.zeros((448, 448), dtype=np.uint8)
                yield cv2.resize(p0_npz["anomaly_map"][p0_idx[sid]].astype(np.float32), (448, 448), interpolation=cv2.INTER_LINEAR), m448
    else:
        with np.load(PRED_DIR / f"{cat}_predictions.npz", allow_pickle=True) as npz:
            maps = npz[f"map448_{arm}"]
        def _gen():
            for i, sid in enumerate(sids):
                rec_m = manifest_by_sid[sid]
                if rec_m["has_mask"] and rec_m.get("mask_path"):
                    m_nat = (np.array(Image.open(AD1_DIR / rec_m["mask_path"]).convert("L")) > 0).astype(np.uint8)
                    m448 = (cv2.resize(m_nat.astype(np.float32), (448, 448), interpolation=cv2.INTER_NEAREST) > 0.5).astype(np.uint8)
                else:
                    m448 = np.zeros((448, 448), dtype=np.uint8)
                yield maps[i], m448

    pooled_ap, pooled_auroc = compute_bounded_pixel_ap_auroc(_gen(), SCRATCH_DIR)
    aupro_05 = compute_bounded_aupro(_gen(), max_fpr=0.05, temp_root=SCRATCH_DIR)["aupro"]
    aupro_30 = compute_bounded_aupro(_gen(), max_fpr=0.30, temp_root=SCRATCH_DIR)["aupro"]
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    out_p.write_text(json.dumps({
        "category": cat, "arm": arm,
        "pooled_pixel_ap": pooled_ap, "pooled_pixel_auroc": pooled_auroc,
        "aupro_0_05": aupro_05, "aupro_0_30": aupro_30,
        "elapsed_s": round(time.perf_counter() - t0, 2), "peak_rss_mb": round(rss, 2),
    }), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["stage_c", "stage_de"], required=True)
    ap.add_argument("--cat", required=True)
    ap.add_argument("--arm", default="")
    args = ap.parse_args()
    if args.mode == "stage_c":
        run_stage_c(args.cat)
    else:
        run_stage_de(args.cat, args.arm)


if __name__ == "__main__":
    main()

