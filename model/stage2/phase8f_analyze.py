"""Phase 8F: CPU-only offline operating-point feasibility, fixed-weight sweep, headroom, calibration, and bootstrap audit."""
from __future__ import annotations

import json
import math
from pathlib import Path
import resource
import time
from typing import Any, Dict, List, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[2]
AD1_DIR = ROOT / "mvtec_anomaly_detection"
PRED_DIR = ROOT / "runs/phase8b/predictions"
CACHE_8D = ROOT / "runs/phase8d/cache"
CACHE_8E = ROOT / "runs/phase8e/cache"
DOCS_8F = ROOT / "docs/phase8f"
FIG_DIR = DOCS_8F / "figures"

CATS = ["screw", "cable", "grid", "capsule", "wood"]
ALPHAS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]


def _wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return max(0.0, center - half), min(1.0, center + half)


def _exact_stepwise_ap(scores: np.ndarray, mask: np.ndarray) -> float:
    s = scores.ravel()
    y = (mask > 0).astype(np.uint8).ravel()
    npos = int(y.sum())
    if npos == 0:
        return 0.0
    order = np.argsort(-s, kind="mergesort")
    s_s = s[order]
    y_s = y[order]
    distinct = np.flatnonzero(np.diff(s_s) != 0)
    last_idx = np.append(distinct, len(s_s) - 1)
    tp = np.cumsum(y_s, dtype=np.int64)[last_idx]
    fp = (last_idx + 1) - tp
    d_tp = np.diff(np.concatenate([[0], tp]))
    prec = tp / (tp + fp)
    return float(np.sum(prec * d_tp) / npos)


def _n2_transform(d_arr: np.ndarray, sorted_ref: np.ndarray, n2_scale: float) -> np.ndarray:
    flat = d_arr.ravel()
    n_tot = len(sorted_ref)
    idx_ge = np.searchsorted(sorted_ref, flat, side="left")
    p_val = (1.0 + (n_tot - idx_ge)) / (n_tot + 1.0)
    return (-np.log(p_val) / n2_scale).reshape(d_arr.shape).astype(np.float32)


def _s1_score(m448: np.ndarray) -> float:
    return float(np.sort(m448.ravel())[-2008:].mean())


def _retro_metrics(y: np.ndarray, sc: np.ndarray) -> Dict[str, Any]:
    neg, pos = sc[y == 0], sc[y == 1]
    n_neg = len(neg)
    ths = np.sort(np.unique(sc))[::-1]
    rec_at = {}
    for target_fpr in (0.01, 0.02, 0.05, 0.10):
        max_fa = int(math.floor(target_fpr * n_neg))
        best = 0.0
        for th in ths:
            if int((neg >= th).sum()) <= max_fa:
                best = max(best, float((pos >= th).mean()))
        rec_at[target_fpr] = best
    min_fpr_90 = 1.0
    for th in ths:
        if float((pos >= th).mean()) >= 0.90:
            min_fpr_90 = min(min_fpr_90, float((neg >= th).mean()))
    fpr_c, tpr_c, _ = roc_curve(y, sc)
    # Normalized partial AUROC over [0, 0.05]
    mask = fpr_c <= 0.05
    f_p = fpr_c[mask]
    t_p = tpr_c[mask]
    if f_p[-1] < 0.05:
        t_interp = float(np.interp(0.05, fpr_c, tpr_c))
        f_p = np.append(f_p, 0.05)
        t_p = np.append(t_p, t_interp)
    pauroc_05 = float(np.trapz(t_p, f_p) / 0.05)
    return {
        "rec_1pct": rec_at[0.01], "rec_2pct": rec_at[0.02],
        "rec_5pct": rec_at[0.05], "rec_10pct": rec_at[0.10],
        "pauroc_05_norm": pauroc_05, "min_fpr_at_90_rec": min_fpr_90,
        "n_unique_scores": len(ths), "n_ties": int(len(sc) - len(ths)),
    }


def main() -> None:
    t0 = time.perf_counter()
    DOCS_8F.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    p1 = json.loads((ROOT / "model/data/manifests/v1/p1_one_class_mvtec_ad1.json").read_text())
    manifest_by_sid = {str(s["sample_id"]): s for s in p1["samples"]}
    calib_lock_8b = json.loads((ROOT / "docs/phase8b/calibration_lock.json").read_text())
    d_gm = float(calib_lock_8b["d_global_mean_full_precision"])
    alpha_list = ALPHAS + [d_gm]

    # Load all cached splits & reconstruct CNN/Swin/DINO N2 scale-2 maps + m013
    cat_data: Dict[str, Dict[str, Any]] = {}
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
        m013_t = np.stack([b1_arch[i] - 0.25 * cv2.resize(dv2_t[i], (448, 448), interpolation=cv2.INTER_LINEAR) for i in range(n)], axis=0)
        nat_masks, sbins, orig_dims = [], [], []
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

        cat_data[cat] = {
            "sids": sids, "y": y, "sbins": np.array(sbins), "nat_masks": nat_masks, "orig_dims": orig_dims,
            "m013_t": m013_t,
            "dc_t_n2": _n2_transform(dc2_t, c8d["sorted_cnn_tr"], float(n8d["cnn"]["n2_train_mean_scale"])),
            "dv_t_n2": _n2_transform(dv2_t, c8d["sorted_swin_tr"], float(n8d["swin"]["n2_train_mean_scale"])),
            "dd_t_n2": _n2_transform(c8e["dv2_test"], c8e["sorted_dino_tr"], float(c8e["n2_scale"][0])),
            "m013_c": c8d["m013_cal"],
            "dc_c_n2": _n2_transform(c8d["dc2_cal"], c8d["sorted_cnn_tr"], float(n8d["cnn"]["n2_train_mean_scale"])),
            "dv_c_n2": _n2_transform(c8d["dv2_cal"], c8d["sorted_swin_tr"], float(n8d["swin"]["n2_train_mean_scale"])),
            "dd_c_n2": _n2_transform(c8e["dv2_cal"], c8e["sorted_dino_tr"], float(c8e["n2_scale"][0])),
        }

    # 1. Fixed-weight sweep M2(alpha) = alpha*CNN_N2 + (1-alpha)*DINO_N2 + S-T/S-M
    sweep_rows = []
    cal_stab_rows = []
    arm_scores_test: Dict[str, Dict[str, np.ndarray]] = {c: {} for c in CATS}
    arm_scores_cal: Dict[str, Dict[str, np.ndarray]] = {c: {} for c in CATS}
    arm_thresh: Dict[str, Dict[str, float]] = {c: {} for c in CATS}
    def_ap_by_alpha: Dict[str, Dict[float, np.ndarray]] = {c: {} for c in CATS}
    def_ap_st_sm: Dict[str, Dict[str, np.ndarray]] = {c: {} for c in CATS}

    for cat in CATS:
        d = cat_data[cat]
        y, n = d["y"], len(d["y"])
        n_cal = len(d["m013_c"])
        # Compute S-T and S-M scores/APs
        for arm, s2_c, s2_t in [
            ("S-T", d["dv_c_n2"], d["dv_t_n2"]),
            ("S-M", d["dm"] if "dm" in d else d_gm * d["dc_c_n2"] + (1 - d_gm) * d["dv_c_n2"], d_gm * d["dc_t_n2"] + (1 - d_gm) * d["dv_t_n2"]),
        ]:
            sc_c = np.array([_s1_score(d["m013_c"][i] + 0.25 * cv2.resize(s2_c[i], (448, 448), interpolation=cv2.INTER_LINEAR)) for i in range(n_cal)])
            sc_t = np.array([_s1_score(d["m013_t"][i] + 0.25 * cv2.resize(s2_t[i], (448, 448), interpolation=cv2.INTER_LINEAR)) for i in range(n)])
            arm_scores_cal[cat][arm] = sc_c
            arm_scores_test[cat][arm] = sc_t
            arm_thresh[cat][arm] = float(np.quantile(sc_c, 0.95, method="linear"))
            aps = []
            for i in range(n):
                if y[i] == 1:
                    oh, ow = d["orig_dims"][i]
                    m_nat = cv2.resize(d["m013_t"][i] + 0.25 * cv2.resize(s2_t[i], (448, 448), interpolation=cv2.INTER_LINEAR), (ow, oh), interpolation=cv2.INTER_LINEAR)
                    aps.append(_exact_stepwise_ap(m_nat, d["nat_masks"][i]))
            def_ap_st_sm[cat][arm] = np.array(aps)

        # Calibration stability for S-T, S-M, V-T, V-M
        rng_b = np.random.Generator(np.random.PCG64(2026))
        for al in alpha_list:
            lbl = f"alpha_{al:.1f}" if al in ALPHAS else "alpha_hist_0.7209"
            s2_c = al * d["dc_c_n2"] + (1.0 - al) * d["dd_c_n2"]
            s2_t = al * d["dc_t_n2"] + (1.0 - al) * d["dd_t_n2"]
            sc_c = np.array([_s1_score(d["m013_c"][i] + 0.25 * cv2.resize(s2_c[i], (448, 448), interpolation=cv2.INTER_LINEAR)) for i in range(n_cal)])
            sc_t = np.array([_s1_score(d["m013_t"][i] + 0.25 * cv2.resize(s2_t[i], (448, 448), interpolation=cv2.INTER_LINEAR)) for i in range(n)])
            th = float(np.quantile(sc_c, 0.95, method="linear"))

            if al == 0.0:
                arm_scores_cal[cat]["V-T"] = sc_c
                arm_scores_test[cat]["V-T"] = sc_t
                arm_thresh[cat]["V-T"] = th
            elif al == d_gm:
                arm_scores_cal[cat]["V-M"] = sc_c
                arm_scores_test[cat]["V-M"] = sc_t
                arm_thresh[cat]["V-M"] = th

            aps = []
            for i in range(n):
                if y[i] == 1:
                    oh, ow = d["orig_dims"][i]
                    m_nat = cv2.resize(d["m013_t"][i] + 0.25 * cv2.resize(s2_t[i], (448, 448), interpolation=cv2.INTER_LINEAR), (ow, oh), interpolation=cv2.INTER_LINEAR)
                    aps.append(_exact_stepwise_ap(m_nat, d["nat_masks"][i]))
            aps_arr = np.array(aps)
            def_ap_by_alpha[cat][al] = aps_arr
            if al == 0.0:
                def_ap_st_sm[cat]["V-T"] = aps_arr
            elif al == d_gm:
                def_ap_st_sm[cat]["V-M"] = aps_arr

            rm = _retro_metrics(y, sc_t)
            pred = (sc_t >= th).astype(np.int32)
            tiny_mask = d["sbins"][y == 1] == "tiny"
            sweep_rows.append({
                "category": cat, "alpha": al, "label": lbl,
                "threshold": th, "tp": int(((pred == 1) & (y == 1)).sum()), "fp": int(((pred == 1) & (y == 0)).sum()),
                "n_def": int((y == 1).sum()), "n_norm": int((y == 0).sum()),
                "image_auroc": float(roc_auc_score(y, sc_t)),
                "retro_recall_5pct": rm["rec_5pct"],
                "clean_mean": float(sc_t[y == 0].mean()), "clean_p95": float(np.percentile(sc_t[y == 0], 95)),
                "def_mean": float(sc_t[y == 1].mean()), "def_p95": float(np.percentile(sc_t[y == 1], 95)),
                "per_img_ap_all": float(aps_arr.mean()),
                "per_img_ap_tiny": float(aps_arr[tiny_mask].mean()) if tiny_mask.any() else None,
                "per_img_ap_non_tiny": float(aps_arr[~tiny_mask].mean()) if (~tiny_mask).any() else None,
            })

        # Calibration stability on the 4 main arms
        for arm in ["S-T", "S-M", "V-T", "V-M"]:
            sc_c = arm_scores_cal[cat][arm]
            sc_t = arm_scores_test[cat][arm]
            th = arm_thresh[cat][arm]
            loo = [float(np.quantile(np.delete(sc_c, j), 0.95, method="linear")) for j in range(n_cal)]
            boots = [float(np.quantile(sc_c[rng_b.integers(0, n_cal, size=n_cal)], 0.95, method="linear")) for _ in range(1000)]
            cal_stab_rows.append({
                "category": cat, "arm": arm, "n_calib": n_cal,
                "order_stat_k": math.ceil((n_cal + 1) * 0.95),
                "finite_sample_res": round(1.0 / (n_cal + 1), 4),
                "threshold": round(th, 4),
                "calib_norm_mean": round(float(sc_c.mean()), 4),
                "test_norm_mean": round(float(sc_t[y == 0].mean()), 4),
                "norm_mean_shift": round(float(sc_t[y == 0].mean() - sc_c.mean()), 4),
                "loo_min": round(min(loo), 4), "loo_max": round(max(loo), 4),
                "boot_sd": round(float(np.std(boots)), 4),
                "boot_iqr": round(float(np.percentile(boots, 75) - np.percentile(boots, 25)), 4),
            })

    df_sweep = pd.DataFrame(sweep_rows)
    df_sweep.to_csv(DOCS_8F / "fixed_weight_diagnostics.csv", index=False)
    pd.DataFrame(cal_stab_rows).to_csv(DOCS_8F / "calibration_stability.csv", index=False)

    # 2. Operating-point feasibility audit (Section 3)
    feas_rows = []
    for arm in ["S-T", "S-M", "V-T", "V-M"]:
        # Per-product frozen & retro
        tp_sum = fp_sum = tn_sum = fn_sum = 0
        sep_retro_tp = sep_retro_fp = 0
        rec_list, fpr_list, r1_list, r2_list, r5_list, r10_list, pau_list, mfpr90_list = [], [], [], [], [], [], [], []
        y_all = np.concatenate([cat_data[c]["y"] for c in CATS])
        sc_all = np.concatenate([arm_scores_test[c][arm] for c in CATS])
        for c in CATS:
            y, sc, th = cat_data[c]["y"], arm_scores_test[c][arm], arm_thresh[c][arm]
            pred = (sc >= th).astype(np.int32)
            tp, fn = int(((pred == 1) & (y == 1)).sum()), int(((pred == 0) & (y == 1)).sum())
            fp, tn = int(((pred == 1) & (y == 0)).sum()), int(((pred == 0) & (y == 0)).sum())
            tp_sum += tp; fn_sum += fn; fp_sum += fp; tn_sum += tn
            rm = _retro_metrics(y, sc)
            rec_list.append(tp / (tp + fn)); fpr_list.append(fp / (fp + tn))
            r1_list.append(rm["rec_1pct"]); r2_list.append(rm["rec_2pct"]); r5_list.append(rm["rec_5pct"]); r10_list.append(rm["rec_10pct"])
            pau_list.append(rm["pauroc_05_norm"]); mfpr90_list.append(rm["min_fpr_at_90_rec"])
            # Separate per-cat <=5% FPR threshold counts
            max_fa = int(math.floor(0.05 * (y == 0).sum()))
            best_th = None
            best_tp = -1
            for t_u in np.sort(np.unique(sc))[::-1]:
                if int(((sc >= t_u) & (y == 0)).sum()) <= max_fa:
                    tpc = int(((sc >= t_u) & (y == 1)).sum())
                    if tpc > best_tp:
                        best_tp, best_th = tpc, t_u
            sep_retro_tp += best_tp
            sep_retro_fp += int(((sc >= best_th) & (y == 0)).sum())

            r_lo, r_hi = _wilson_ci(tp, tp + fn)
            f_lo, f_hi = _wilson_ci(fp, fp + tn)
            feas_rows.append({
                "estimand": f"per_product_{c}", "arm": arm,
                "tp": tp, "fn": fn, "fp": fp, "tn": tn,
                "recall": round(tp / (tp + fn), 4), "recall_ci95": f"[{r_lo:.3f},{r_hi:.3f}]",
                "fpr": round(fp / (fp + tn), 4), "fpr_ci95": f"[{f_lo:.3f},{f_hi:.3f}]",
                "precision": round(tp / max(1, tp + fp), 4),
                "f1": round(2 * tp / max(1, 2 * tp + fp + fn), 4),
                "retro_rec_5pct": round(rm["rec_5pct"], 4), "pauroc_05_norm": round(rm["pauroc_05_norm"], 4),
                "min_fpr_90_rec": round(rm["min_fpr_at_90_rec"], 4),
                "tp_gap_to_90pct": max(0, math.ceil(0.9 * (tp + fn)) - tp),
                "fp_excess_above_5pct": max(0, fp - math.floor(0.05 * (fp + tn))),
            })

        # Pooled frozen
        r_lo, r_hi = _wilson_ci(tp_sum, 437)
        f_lo, f_hi = _wilson_ci(fp_sum, 162)
        rm_pool = _retro_metrics(y_all, sc_all)
        feas_rows.append({
            "estimand": "pooled_frozen", "arm": arm,
            "tp": tp_sum, "fn": fn_sum, "fp": fp_sum, "tn": tn_sum,
            "recall": round(tp_sum / 437, 4), "recall_ci95": f"[{r_lo:.3f},{r_hi:.3f}]",
            "fpr": round(fp_sum / 162, 4), "fpr_ci95": f"[{f_lo:.3f},{f_hi:.3f}]",
            "precision": round(tp_sum / max(1, tp_sum + fp_sum), 4),
            "f1": round(2 * tp_sum / max(1, 2 * tp_sum + fp_sum + fn_sum), 4),
            "retro_rec_5pct": round(rm_pool["rec_5pct"], 4), "pauroc_05_norm": round(rm_pool["pauroc_05_norm"], 4),
            "min_fpr_90_rec": round(rm_pool["min_fpr_at_90_rec"], 4),
            "tp_gap_to_90pct": max(0, 394 - tp_sum), "fp_excess_above_5pct": max(0, fp_sum - 8),
        })
        feas_rows.append({
            "estimand": "macro_mean_frozen_and_retro", "arm": arm,
            "tp": tp_sum, "fn": fn_sum, "fp": fp_sum, "tn": tn_sum,
            "recall": round(float(np.mean(rec_list)), 4), "recall_ci95": "macro",
            "fpr": round(float(np.mean(fpr_list)), 4), "fpr_ci95": "macro",
            "precision": None, "f1": None,
            "retro_rec_5pct": round(float(np.mean(r5_list)), 4), "pauroc_05_norm": round(float(np.mean(pau_list)), 4),
            "min_fpr_90_rec": round(float(np.mean(mfpr90_list)), 4),
            "tp_gap_to_90pct": max(0, 394 - sep_retro_tp), "fp_excess_above_5pct": max(0, sep_retro_fp - 8),
        })
        feas_rows.append({
            "estimand": "per_product_retro_5pct_aggregate", "arm": arm,
            "tp": sep_retro_tp, "fn": 437 - sep_retro_tp, "fp": sep_retro_fp, "tn": 162 - sep_retro_fp,
            "recall": round(sep_retro_tp / 437, 4), "recall_ci95": "retro",
            "fpr": round(sep_retro_fp / 162, 4), "fpr_ci95": "retro",
            "precision": round(sep_retro_tp / max(1, sep_retro_tp + sep_retro_fp), 4),
            "f1": round(2 * sep_retro_tp / max(1, 2 * sep_retro_tp + sep_retro_fp + (437 - sep_retro_tp)), 4),
            "retro_rec_5pct": round(sep_retro_tp / 437, 4), "pauroc_05_norm": None, "min_fpr_90_rec": None,
            "tp_gap_to_90pct": max(0, 394 - sep_retro_tp), "fp_excess_above_5pct": max(0, sep_retro_fp - 8),
        })

    pd.DataFrame(feas_rows).to_csv(DOCS_8F / "operating_point_feasibility.csv", index=False)

    # 3. Oracle headroom & Branch complementarity (Section 5)
    headroom_rows = []
    comp_8e = json.loads((ROOT / "docs/phase8e/complementarity_and_transitions.json").read_text())
    pd.DataFrame([comp_8e["cnn_vs_dino_scale2_branch"]]).to_csv(DOCS_8F / "branch_complementarity.csv", index=False)

    # Full 4-scale CNN-at-S2 (alpha=1.0) vs DINO-at-S2 (alpha=0.0, V-T) + oracle alpha choices
    all_cnn = np.concatenate([def_ap_by_alpha[c][1.0] for c in CATS])
    all_dino = np.concatenate([def_ap_by_alpha[c][0.0] for c in CATS])
    all_vm = np.concatenate([def_ap_by_alpha[c][d_gm] for c in CATS])
    all_cats_def = np.concatenate([np.full(len(def_ap_by_alpha[c][0.0]), c) for c in CATS])
    all_tiny = np.concatenate([cat_data[c]["sbins"][cat_data[c]["y"] == 1] == "tiny" for c in CATS])

    mat_alpha = np.vstack([np.concatenate([def_ap_by_alpha[c][a] for c in CATS]) for a in ALPHAS])  # (11, 437)
    oracle_img = mat_alpha.max(axis=0)
    best_global_idx = int(np.argmax(mat_alpha.mean(axis=1)))
    best_global_alpha = ALPHAS[best_global_idx]
    best_global = mat_alpha[best_global_idx]
    per_prod_oracle = np.zeros(437, dtype=np.float64)
    for c in CATS:
        m_c = all_cats_def == c
        best_c_idx = int(np.argmax(mat_alpha[:, m_c].mean(axis=1)))
        per_prod_oracle[m_c] = mat_alpha[best_c_idx, m_c]

    for lbl, sl in [("ALL_437", np.ones(437, dtype=bool)), ("TINY_188", all_tiny), ("NON_TINY_249", ~all_tiny)]:
        headroom_rows.append({
            "slice": lbl, "n": int(sl.sum()),
            "pooled_ap_vt_alpha0": round(float(all_dino[sl].mean()), 6),
            "pooled_ap_cnn_alpha1": round(float(all_cnn[sl].mean()), 6),
            "pooled_ap_vm_hist": round(float(all_vm[sl].mean()), 6),
            "best_global_alpha": best_global_alpha,
            "pooled_ap_best_global_alpha": round(float(best_global[sl].mean()), 6),
            "pooled_ap_per_prod_const_oracle": round(float(per_prod_oracle[sl].mean()), 6),
            "pooled_ap_per_img_alpha_oracle": round(float(oracle_img[sl].mean()), 6),
            "within_prod_headroom_over_prod_const": round(float((oracle_img[sl] - per_prod_oracle[sl]).mean()), 6),
            "both_poor_lt_0_25_4scale": round(float((np.maximum(all_cnn[sl], all_dino[sl]) < 0.25).mean()), 4),
        })
    pd.DataFrame(headroom_rows).to_csv(DOCS_8F / "conditional_oracle_headroom.csv", index=False)

    # 4. Paired bootstrap effects (Section 8)
    rng = np.random.Generator(np.random.PCG64(2026))
    paired_rows = []
    for label, a_arm, b_arm in [("V-M - S-M", "V-M", "S-M"), ("V-T - S-T", "V-T", "S-T"), ("V-M - V-T", "V-M", "V-T")]:
        ap_a = np.concatenate([def_ap_st_sm[c][a_arm] for c in CATS])
        ap_b = np.concatenate([def_ap_st_sm[c][b_arm] for c in CATS])
        # Bootstrap across 5 categories
        b_ap, b_tiny, b_auc, b_rec, b_fpr = [], [], [], [], []
        for _ in range(2000):
            c_ap, c_tiny, c_auc = [], [], []
            tp_a = tp_b = fp_a = fp_b = 0
            for c in CATS:
                d = cat_data[c]
                y = d["y"]
                idx_def = np.flatnonzero(y == 1)
                idx_norm = np.flatnonzero(y == 0)
                pk_d = rng.integers(0, len(idx_def), size=len(idx_def))
                pk_n = rng.integers(0, len(idx_norm), size=len(idx_norm))
                # AP
                m_c = all_cats_def == c
                ca, cb = ap_a[m_c], ap_b[m_c]
                c_ap.append(float((ca[pk_d] - cb[pk_d]).mean()))
                tb = d["sbins"][idx_def] == "tiny"
                if tb.any():
                    # tiny within sampled
                    c_tiny.append(float((ca[tb] - cb[tb]).mean()))
                # AUROC & Recall/FPR
                y_boot = np.concatenate([np.ones(len(idx_def)), np.zeros(len(idx_norm))])
                sa_boot = np.concatenate([arm_scores_test[c][a_arm][idx_def[pk_d]], arm_scores_test[c][a_arm][idx_norm[pk_n]]])
                sb_boot = np.concatenate([arm_scores_test[c][b_arm][idx_def[pk_d]], arm_scores_test[c][b_arm][idx_norm[pk_n]]])
                c_auc.append(float(roc_auc_score(y_boot, sa_boot) - roc_auc_score(y_boot, sb_boot)))
                tp_a += int((arm_scores_test[c][a_arm][idx_def[pk_d]] >= arm_thresh[c][a_arm]).sum())
                tp_b += int((arm_scores_test[c][b_arm][idx_def[pk_d]] >= arm_thresh[c][b_arm]).sum())
                fp_a += int((arm_scores_test[c][a_arm][idx_norm[pk_n]] >= arm_thresh[c][a_arm]).sum())
                fp_b += int((arm_scores_test[c][b_arm][idx_norm[pk_n]] >= arm_thresh[c][b_arm]).sum())
            b_ap.append(np.mean(c_ap)); b_tiny.append(np.mean(c_tiny)); b_auc.append(np.mean(c_auc))
            b_rec.append((tp_a - tp_b) / 437.0); b_fpr.append((fp_a - fp_b) / 162.0)

        paired_rows.append({
            "comparison": label,
            "macro_auroc_diff": round(float(np.mean(b_auc)), 4),
            "macro_auroc_ci95": f"[{np.percentile(b_auc, 2.5):.4f}, {np.percentile(b_auc, 97.5):.4f}]",
            "pooled_recall_diff": round(float(np.mean(b_rec)), 4),
            "pooled_recall_ci95": f"[{np.percentile(b_rec, 2.5):.4f}, {np.percentile(b_rec, 97.5):.4f}]",
            "pooled_fpr_diff": round(float(np.mean(b_fpr)), 4),
            "pooled_fpr_ci95": f"[{np.percentile(b_fpr, 2.5):.4f}, {np.percentile(b_fpr, 97.5):.4f}]",
            "macro_per_img_ap_diff": round(float(np.mean(b_ap)), 4),
            "macro_per_img_ap_ci95": f"[{np.percentile(b_ap, 2.5):.4f}, {np.percentile(b_ap, 97.5):.4f}]",
        })
    pd.DataFrame(paired_rows).to_csv(DOCS_8F / "paired_operating_point_effects.csv", index=False)

    # 5. Adaptive signal inventory (Section 7)
    sig_rows = [
        {"signal": "N2 tail evidence (CNN_N2, DINO_N2)", "available_in_archive": True, "leak_free": True, "note": "Direct scale-2 branch surprise on train_nominal"},
        {"signal": "Branch disagreement |CNN_N2 - DINO_N2|", "available_in_archive": True, "leak_free": True, "note": "28x28 spatial divergence"},
        {"signal": "Cross-scale consistency corr(m013, branch_s2)", "available_in_archive": True, "leak_free": True, "note": "Swin scales 0,1,3 vs scale-2 agreement"},
        {"signal": "Local map contrast (max - median in 28x28)", "available_in_archive": True, "leak_free": True, "note": "Peak sharpness vs diffuse background"},
        {"signal": "DINOv2 multi-layer intermediate tokens", "available_in_archive": False, "leak_free": True, "note": "Requires future extraction (final layer only cached)"},
    ]
    pd.DataFrame(sig_rows).to_csv(DOCS_8F / "adaptive_signal_inventory.csv", index=False)

    # 6. Five diagnostic figures
    # Fig 1: Low-FPR ROC
    plt.figure(figsize=(6, 4.5))
    y_all = np.concatenate([cat_data[c]["y"] for c in CATS])
    for arm in ["S-T", "S-M", "V-T", "V-M"]:
        sc_all = np.concatenate([arm_scores_test[c][arm] for c in CATS])
        fpr, tpr, _ = roc_curve(y_all, sc_all)
        plt.plot(fpr, tpr, label=arm, linewidth=2)
    plt.xlim(0, 0.20); plt.ylim(0, 1.0)
    plt.axvline(0.05, color="k", linestyle="--", alpha=0.5, label="5% FPR target")
    plt.axhline(0.90, color="r", linestyle="--", alpha=0.5, label="90% Recall target")
    plt.xlabel("Pooled FPR"); plt.ylabel("Pooled Recall"); plt.title("Pooled Low-FPR ROC (0-20% FPR)")
    plt.legend(); plt.tight_layout(); plt.savefig(FIG_DIR / "low_fpr_roc_comparison.png", dpi=150); plt.close()

    # Fig 2: Frozen Recall vs FPR
    plt.figure(figsize=(5.5, 4.5))
    df_f = pd.read_csv(DOCS_8F / "operating_point_feasibility.csv")
    df_pf = df_f[df_f["estimand"] == "pooled_frozen"]
    for _, r in df_pf.iterrows():
        plt.scatter(r["fpr"], r["recall"], s=90, label=r["arm"])
        plt.annotate(r["arm"], (r["fpr"] + 0.004, r["recall"] - 0.015))
    plt.axvline(0.05, color="k", linestyle="--", alpha=0.5); plt.axhline(0.90, color="r", linestyle="--", alpha=0.5)
    plt.xlim(0, 0.22); plt.ylim(0.65, 0.95)
    plt.xlabel("Frozen Pooled FPR"); plt.ylabel("Frozen Pooled Recall"); plt.title("Frozen Calibration Operating Points")
    plt.tight_layout(); plt.savefig(FIG_DIR / "frozen_recall_vs_fpr.png", dpi=150); plt.close()

    # Fig 3: Fixed-weight detection/localization tradeoff
    sw_macro = df_sweep.groupby("alpha", as_index=False)[["image_auroc", "per_img_ap_all", "per_img_ap_tiny"]].mean()
    fig, ax1 = plt.subplots(figsize=(6.5, 4.2))
    ax1.plot(sw_macro["alpha"], sw_macro["image_auroc"], "o-", color="tab:blue", label="Macro Image AUROC")
    ax1.set_xlabel("CNN weight alpha (1-alpha = DINOv2)"); ax1.set_ylabel("Macro Image AUROC", color="tab:blue")
    ax2 = ax1.twinx()
    ax2.plot(sw_macro["alpha"], sw_macro["per_img_ap_all"], "s--", color="tab:orange", label="Per-Img Native Pixel AP")
    ax2.set_ylabel("Per-Img Native Pixel AP", color="tab:orange")
    plt.title("Fixed-Weight CNN-DINOv2 Tradeoff (Post-Hoc Diagnostic)")
    fig.tight_layout(); plt.savefig(FIG_DIR / "fixed_weight_tradeoff.png", dpi=150); plt.close()

    # Fig 4: Product complementarity
    plt.figure(figsize=(6.5, 4.2))
    sub_0 = df_sweep[df_sweep["alpha"] == 0.0].set_index("category")["image_auroc"]
    sub_1 = df_sweep[df_sweep["alpha"] == 1.0].set_index("category")["image_auroc"]
    x = np.arange(len(CATS))
    plt.bar(x - 0.18, [sub_0[c] for c in CATS], width=0.35, label="alpha=0 (DINO S2)")
    plt.bar(x + 0.18, [sub_1[c] for c in CATS], width=0.35, label="alpha=1 (CNN S2)")
    plt.xticks(x, CATS); plt.ylim(0.7, 1.02); plt.ylabel("Image AUROC")
    plt.title("Per-Product Image AUROC: DINO vs CNN at Scale 2")
    plt.legend(); plt.tight_layout(); plt.savefig(FIG_DIR / "product_complementarity.png", dpi=150); plt.close()

    # Fig 5: Normal vs Anomalous score distributions (V-T vs V-M)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    for ax, arm in zip(axes, ["V-T", "V-M"]):
        sc_n = np.concatenate([arm_scores_test[c][arm][cat_data[c]["y"] == 0] for c in CATS])
        sc_d = np.concatenate([arm_scores_test[c][arm][cat_data[c]["y"] == 1] for c in CATS])
        ax.hist(sc_n, bins=30, alpha=0.6, density=True, label="Normal")
        ax.hist(sc_d, bins=30, alpha=0.6, density=True, label="Defective")
        ax.set_title(f"{arm} Score Distribution"); ax.set_xlabel("Top-1% Score"); ax.legend()
    fig.tight_layout(); plt.savefig(FIG_DIR / "normal_vs_anomalous_scores.png", dpi=150); plt.close()

    print(f"PHASE 8F COMPLETE in {(time.perf_counter()-t0)/60.0:.2f}m, peak_rss={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024.0:.1f}MB")


if __name__ == "__main__":
    main()

