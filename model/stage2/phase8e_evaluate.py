"""Phase 8E: Calibrate and evaluate S-T, S-M, V-T, V-M under N2/S1 and native localization."""
from __future__ import annotations

import json
import math
from pathlib import Path
import resource
import time
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score

from model.stage2.aupro_bounded import compute_bounded_aupro
from model.stage2.phase8b2_bounded_metrics import compute_exact_bounded_pixel_ap_auroc

ROOT = Path(__file__).resolve().parents[2]
AD1_DIR = ROOT / "mvtec_anomaly_detection"
PRED_DIR = ROOT / "runs/phase8b/predictions"
CACHE_8D = ROOT / "runs/phase8d/cache"
CACHE_8E = ROOT / "runs/phase8e/cache"
SCRATCH_8E = ROOT / "runs/phase8e/scratch"
DOCS_8E = ROOT / "docs/phase8e"
DOCS_8D = ROOT / "docs/phase8d"

CATS = ["screw", "cable", "grid", "capsule", "wood"]
ARMS = ["S-T", "S-M", "V-T", "V-M"]


def _n2_transform(d_arr: np.ndarray, sorted_ref: np.ndarray, n2_scale: float) -> Tuple[np.ndarray, float]:
    flat = d_arr.ravel()
    n_tot = len(sorted_ref)
    idx_ge = np.searchsorted(sorted_ref, flat, side="left")
    cnt_ge = n_tot - idx_ge
    sat_frac = float((cnt_ge == 0).mean())
    p_val = (1.0 + cnt_ge) / (n_tot + 1.0)
    ev = (-np.log(p_val) / n2_scale).reshape(d_arr.shape).astype(np.float32)
    return ev, sat_frac


def _s1_score(m448: np.ndarray) -> float:
    return float(np.sort(m448.ravel())[-2008:].mean())


def _retro_recall_5pct(y_true: np.ndarray, scores: np.ndarray) -> float:
    neg, pos = scores[y_true == 0], scores[y_true == 1]
    max_fa = int(math.floor(0.05 * len(neg)))
    best = 0.0
    for th in np.sort(np.unique(scores))[::-1]:
        if int((neg >= th).sum()) <= max_fa:
            best = max(best, float((pos >= th).mean()))
    return best


def _bootstrap_ci(a: np.ndarray, b: np.ndarray, cats: np.ndarray, n_boot: int = 2000, seed: int = 2026) -> tuple[float, float, float]:
    rng = np.random.Generator(np.random.PCG64(seed))
    diff = a - b
    cat_idx = {c: np.flatnonzero(cats == c) for c in CATS}
    obs = float(np.mean([diff[cat_idx[c]].mean() for c in CATS]))
    boots = np.empty(n_boot, dtype=np.float64)
    for k in range(n_boot):
        boots[k] = float(np.mean([diff[cat_idx[c][rng.integers(0, len(cat_idx[c]), size=len(cat_idx[c]))]].mean() for c in CATS]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return obs, float(lo), float(hi)


def main() -> None:
    t0 = time.perf_counter()
    DOCS_8E.mkdir(parents=True, exist_ok=True)
    SCRATCH_8E.mkdir(parents=True, exist_ok=True)

    p1 = json.loads((ROOT / "model/data/manifests/v1/p1_one_class_mvtec_ad1.json").read_text())
    manifest_by_sid = {str(s["sample_id"]): s for s in p1["samples"]}
    calib_lock_8b = json.loads((ROOT / "docs/phase8b/calibration_lock.json").read_text())
    calib_th_8d = json.loads((DOCS_8D / "calibration_thresholds.json").read_text())
    d_global_mean = float(calib_lock_8b["d_global_mean_full_precision"])

    # 1. Calibrate S-T, S-M, V-T, V-M on calib_nominal
    calib_thresholds: Dict[str, Dict[str, float]] = {c: {} for c in CATS}
    sm_calib_diffs = []
    for cat in CATS:
        c8d = np.load(CACHE_8D / cat / "calib_and_norm.npz", allow_pickle=True)
        n8d = json.loads((CACHE_8D / cat / "norm_stats.json").read_text())
        c8e = np.load(CACHE_8E / cat / "dino_bank_and_splits.npz", allow_pickle=True)

        m013_c = c8d["m013_cal"]
        dc_n, _ = _n2_transform(c8d["dc2_cal"], c8d["sorted_cnn_tr"], float(n8d["cnn"]["n2_train_mean_scale"]))
        dv_n, _ = _n2_transform(c8d["dv2_cal"], c8d["sorted_swin_tr"], float(n8d["swin"]["n2_train_mean_scale"]))
        dd_n, _ = _n2_transform(c8e["dv2_cal"], c8e["sorted_dino_tr"], float(c8e["n2_scale"][0]))

        s2_by_arm = {
            "S-T": dv_n,
            "S-M": d_global_mean * dc_n + (1.0 - d_global_mean) * dv_n,
            "V-T": dd_n,
            "V-M": d_global_mean * dc_n + (1.0 - d_global_mean) * dd_n,
        }
        for arm in ARMS:
            s2 = s2_by_arm[arm]
            sc_vals = [
                _s1_score(m013_c[i] + 0.25 * cv2.resize(s2[i], (448, 448), interpolation=cv2.INTER_LINEAR))
                for i in range(len(m013_c))
            ]
            th = float(np.quantile(sc_vals, 0.95, method="linear"))
            calib_thresholds[cat][arm] = th
            if arm == "S-M":
                sm_calib_diffs.append(abs(th - float(calib_th_8d[cat]["N2_G0_S1"])))

    (DOCS_8E / "calibration_thresholds.json").write_text(json.dumps({
        "max_sm_vs_phase8d_n2_g0_s1_thresh_diff": max(sm_calib_diffs),
        "thresholds": calib_thresholds,
    }, indent=2), encoding="utf-8")

    # 2. Evaluate test_final (599 images)
    per_prod_rows = []
    per_img_records = []
    sat_rows = []

    for cat in CATS:
        c8d = np.load(CACHE_8D / cat / "calib_and_norm.npz", allow_pickle=True)
        n8d = json.loads((CACHE_8D / cat / "norm_stats.json").read_text())
        c8e = np.load(CACHE_8E / cat / "dino_bank_and_splits.npz", allow_pickle=True)

        with np.load(PRED_DIR / f"{cat}_predictions.npz", allow_pickle=True) as npz:
            sids = [str(x) for x in npz["sample_id"].tolist()]
            y = npz["is_anomalous"].astype(np.int32)
            b1_arch = npz["map448_B1_SWIN_ONLY_NN"]
            dc2_t = npz["d_cnn_s2_28x28"]
            dv2_t = npz["d_swin_s2_28x28"]

        n = len(sids)
        m013_t = np.stack([
            b1_arch[i] - 0.25 * cv2.resize(dv2_t[i], (448, 448), interpolation=cv2.INTER_LINEAR)
            for i in range(n)
        ], axis=0)
        dd2_t = c8e["dv2_test"]

        nat_masks: List[np.ndarray] = []
        sbins: List[str] = []
        orig_dims: List[Tuple[int, int]] = []
        for sid in sids:
            rec = manifest_by_sid[sid]
            oh, ow = int(rec["height"]), int(rec["width"])
            orig_dims.append((oh, ow))
            if rec["has_mask"] and rec.get("mask_path"):
                m_nat = (np.array(Image.open(AD1_DIR / rec["mask_path"]).convert("L")) > 0).astype(np.uint8)
                frac = float(m_nat.mean())
                sbin = "tiny" if frac <= 0.005 else ("small" if frac <= 0.02 else "medium_large")
            else:
                m_nat = np.zeros((oh, ow), dtype=np.uint8)
                sbin = "normal"
            nat_masks.append(m_nat)
            sbins.append(sbin)

        dc_n, _ = _n2_transform(dc2_t, c8d["sorted_cnn_tr"], float(n8d["cnn"]["n2_train_mean_scale"]))
        dv_n, _ = _n2_transform(dv2_t, c8d["sorted_swin_tr"], float(n8d["swin"]["n2_train_mean_scale"]))
        dd_n, sat_d_all = _n2_transform(dd2_t, c8e["sorted_dino_tr"], float(c8e["n2_scale"][0]))
        _, sat_d_norm = _n2_transform(dd2_t[y == 0], c8e["sorted_dino_tr"], float(c8e["n2_scale"][0]))
        _, sat_d_def = _n2_transform(dd2_t[y == 1], c8e["sorted_dino_tr"], float(c8e["n2_scale"][0]))
        sat_rows.append({"category": cat, "dino_sat_norm": round(sat_d_norm, 6), "dino_sat_def": round(sat_d_def, 6), "dino_sat_all": round(sat_d_all, 6)})

        s2_by_arm = {
            "S-T": dv_n,
            "S-M": d_global_mean * dc_n + (1.0 - d_global_mean) * dv_n,
            "V-T": dd_n,
            "V-M": d_global_mean * dc_n + (1.0 - d_global_mean) * dd_n,
        }
        cat_img = {sids[i]: {"category": cat, "sample_id": sids[i], "is_anomalous": int(y[i]), "size_bin": sbins[i]} for i in range(n)}

        # Isolated scale-2 branch-only localization diagnostics (CNN_S2, SWIN_S2, DINO_S2)
        for bname, b_28 in [("CNN_S2", dc_n), ("SWIN_S2", dv_n), ("DINO_S2", dd_n)]:
            for i in range(n):
                if y[i] == 1 and nat_masks[i].any():
                    oh, ow = orig_dims[i]
                    m_nat_i = cv2.resize(b_28[i], (ow, oh), interpolation=cv2.INTER_LINEAR)
                    ap_i, _ = compute_exact_bounded_pixel_ap_auroc([(m_nat_i, nat_masks[i])], SCRATCH_8E)
                    cat_img[sids[i]][f"branch_ap_{bname}"] = ap_i

        for arm in ARMS:
            s2 = s2_by_arm[arm]
            maps_448 = np.stack([
                m013_t[i] + 0.25 * cv2.resize(s2[i], (448, 448), interpolation=cv2.INTER_LINEAR)
                for i in range(n)
            ], axis=0)
            sc_vals = np.array([_s1_score(maps_448[i]) for i in range(n)], dtype=np.float64)
            th = calib_thresholds[cat][arm]
            pred = (sc_vals >= th).astype(np.int32)
            tp = int(((pred == 1) & (y == 1)).sum())
            fn = int(((pred == 0) & (y == 1)).sum())
            fp = int(((pred == 1) & (y == 0)).sum())
            tn = int(((pred == 0) & (y == 0)).sum())

            def _nat_gen():
                for i in range(n):
                    oh, ow = orig_dims[i]
                    yield cv2.resize(maps_448[i], (ow, oh), interpolation=cv2.INTER_LINEAR), nat_masks[i]

            pooled_ap, pooled_auc = compute_exact_bounded_pixel_ap_auroc(_nat_gen(), SCRATCH_8E)
            aupro_05 = compute_bounded_aupro(_nat_gen(), max_fpr=0.05, temp_root=SCRATCH_8E)["aupro"]
            for i in range(n):
                cat_img[sids[i]][f"pred_{arm}"] = int(pred[i])
                cat_img[sids[i]][f"score_{arm}"] = float(sc_vals[i])
                if y[i] == 1 and nat_masks[i].any():
                    oh, ow = orig_dims[i]
                    m_nat_i = cv2.resize(maps_448[i], (ow, oh), interpolation=cv2.INTER_LINEAR)
                    ap_i, _ = compute_exact_bounded_pixel_ap_auroc([(m_nat_i, nat_masks[i])], SCRATCH_8E)
                    cat_img[sids[i]][f"pix_ap_{arm}"] = ap_i

            def_aps = [cat_img[sids[i]][f"pix_ap_{arm}"] for i in range(n) if y[i] == 1]
            tiny_aps = [cat_img[sids[i]][f"pix_ap_{arm}"] for i in range(n) if sbins[i] == "tiny"]
            per_prod_rows.append({
                "category": cat, "arm": arm,
                "threshold": th, "n_def": int((y == 1).sum()), "n_norm": int((y == 0).sum()),
                "tp": tp, "fn": fn, "fp": fp, "tn": tn,
                "recall": tp / max(1, tp + fn), "fpr": fp / max(1, fp + tn),
                "image_auroc": float(roc_auc_score(y, sc_vals)),
                "image_ap": float(average_precision_score(y, sc_vals)),
                "retro_recall_5pct_fpr": _retro_recall_5pct(y, sc_vals),
                "native_pooled_pixel_ap": pooled_ap,
                "native_pooled_pixel_auroc": pooled_auc,
                "native_per_image_pixel_ap": float(np.mean(def_aps)),
                "native_tiny_pixel_ap": float(np.mean(tiny_aps)) if tiny_aps else None,
                "native_aupro_0_05": aupro_05,
            })
        per_img_records.extend(cat_img.values())
        print(f"EVAL COMPLETE {cat} (elapsed={(time.perf_counter()-t0)/60.0:.2f}m)", flush=True)

    df_prod = pd.DataFrame(per_prod_rows)
    df_prod.to_csv(DOCS_8E / "per_product_results.csv", index=False)
    pd.DataFrame(sat_rows).to_csv(DOCS_8E / "dino_tail_saturation.csv", index=False)

    # 3. 4-arm macro/pooled summary
    sum_rows = []
    for arm in ARMS:
        sub = df_prod[df_prod["arm"] == arm]
        tp, fn, fp, tn = int(sub["tp"].sum()), int(sub["fn"].sum()), int(sub["fp"].sum()), int(sub["tn"].sum())
        sum_rows.append({
            "arm": arm,
            "pooled_tp": tp, "pooled_fn": fn, "pooled_fp": fp, "pooled_tn": tn,
            "pooled_recall": tp / (tp + fn), "pooled_fpr": fp / (fp + tn),
            "macro_image_auroc": float(sub["image_auroc"].mean()),
            "macro_image_ap": float(sub["image_ap"].mean()),
            "macro_retro_recall_5pct_fpr": float(sub["retro_recall_5pct_fpr"].mean()),
            "macro_native_pooled_pixel_ap": float(sub["native_pooled_pixel_ap"].mean()),
            "macro_native_per_image_pixel_ap": float(sub["native_per_image_pixel_ap"].mean()),
            "macro_native_tiny_pixel_ap": float(sub["native_tiny_pixel_ap"].mean()),
            "macro_native_aupro_0_05": float(sub["native_aupro_0_05"].mean()),
        })
    pd.DataFrame(sum_rows).to_csv(DOCS_8E / "matched_results_summary.csv", index=False)

    # 4. Paired comparisons + V-M vs S-M confusion transitions + Branch complementarity
    df_img = pd.DataFrame(per_img_records)
    df_def = df_img[df_img["is_anomalous"] == 1].copy()
    df_norm = df_img[df_img["is_anomalous"] == 0].copy()
    cats_def = df_def["category"].to_numpy()

    paired_rows = []
    for label, a_arm, b_arm in [("PRIMARY: V-M - S-M", "V-M", "S-M"), ("V-T - S-T", "V-T", "S-T"), ("V-M - V-T", "V-M", "V-T")]:
        obs_ap, lo_ap, hi_ap = _bootstrap_ci(df_def[f"pix_ap_{a_arm}"].to_numpy(), df_def[f"pix_ap_{b_arm}"].to_numpy(), cats_def)
        sa = df_prod[df_prod["arm"] == a_arm].set_index("category")
        sb = df_prod[df_prod["arm"] == b_arm].set_index("category")
        paired_rows.append({
            "comparison": label,
            "macro_native_per_image_ap_diff": round(obs_ap, 6),
            "per_image_ap_ci95_low": round(lo_ap, 6),
            "per_image_ap_ci95_high": round(hi_ap, 6),
            "macro_native_pooled_ap_diff": round(float((sa["native_pooled_pixel_ap"] - sb["native_pooled_pixel_ap"]).mean()), 6),
            "macro_native_aupro_0_05_diff": round(float((sa["native_aupro_0_05"] - sb["native_aupro_0_05"]).mean()), 6),
            "macro_image_auroc_diff": round(float((sa["image_auroc"] - sb["image_auroc"]).mean()), 6),
            "pooled_recall_diff": round(float((sa["tp"].sum() - sb["tp"].sum()) / 437.0), 6),
            "pooled_fpr_diff": round(float((sa["fp"].sum() - sb["fp"].sum()) / 162.0), 6),
        })
    pd.DataFrame(paired_rows).to_csv(DOCS_8E / "paired_comparisons.csv", index=False)

    # V-M vs S-M transitions + CNN vs DINO vs Swin scale-2 branch complementarity
    vm_d, sm_d = df_def["pred_V-M"].to_numpy(), df_def["pred_S-M"].to_numpy()
    vm_n, sm_n = df_norm["pred_V-M"].to_numpy(), df_norm["pred_S-M"].to_numpy()
    ap_c = df_def["branch_ap_CNN_S2"].to_numpy()
    ap_s = df_def["branch_ap_SWIN_S2"].to_numpy()
    ap_d = df_def["branch_ap_DINO_S2"].to_numpy()
    ap_vm = df_def["pix_ap_V-M"].to_numpy()
    ap_sm = df_def["pix_ap_S-M"].to_numpy()

    comp = {
        "vm_vs_sm_transitions": {
            "defects_recovered_by_vm": int(((vm_d == 1) & (sm_d == 0)).sum()),
            "defects_missed_by_vm_only": int(((vm_d == 0) & (sm_d == 1)).sum()),
            "fp_removed_by_vm": int(((vm_n == 0) & (sm_n == 1)).sum()),
            "fp_introduced_by_vm": int(((vm_n == 1) & (sm_n == 0)).sum()),
        },
        "cnn_vs_dino_scale2_branch": {
            "n_defects": int(len(df_def)),
            "mean_cnn_s2_ap": round(float(ap_c.mean()), 6),
            "mean_swin_s2_ap": round(float(ap_s.mean()), 6),
            "mean_dino_s2_ap": round(float(ap_d.mean()), 6),
            "frac_cnn_gt_dino_0_05": round(float((ap_c > ap_d + 0.05).mean()), 4),
            "frac_dino_gt_cnn_0_05": round(float((ap_d > ap_c + 0.05).mean()), 4),
            "frac_both_poor_lt_0_25_cnn_dino": round(float((np.maximum(ap_c, ap_d) < 0.25).mean()), 4),
            "frac_both_poor_lt_0_25_cnn_swin": round(float((np.maximum(ap_c, ap_s) < 0.25).mean()), 4),
            "frac_vm_beats_both_s2_branches": round(float((ap_vm > np.maximum(ap_c, ap_d)).mean()), 4),
            "frac_sm_beats_both_s2_branches": round(float((ap_sm > np.maximum(ap_c, ap_s)).mean()), 4),
        },
    }
    (DOCS_8E / "complementarity_and_transitions.json").write_text(json.dumps(comp, indent=2), encoding="utf-8")
    print(f"PHASE 8E EVALUATION COMPLETE in {(time.perf_counter()-t0)/60.0:.2f}m, peak_rss={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024.0:.1f}MB")


if __name__ == "__main__":
    main()

