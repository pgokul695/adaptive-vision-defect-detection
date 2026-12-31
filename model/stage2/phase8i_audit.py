"""Phase 8I: CPU-only normal-score provenance, split-conformal C0/C1/C2/C3, shift & adaptive transfer audit."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import resource
import time
from typing import Any, Dict, List

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import torch

from model.stage2.phase8h_train_and_eval import Scale0SpatialGate

ROOT = Path(__file__).resolve().parents[2]
AD1_DIR = ROOT / "mvtec_anomaly_detection"
CACHE_8E = ROOT / "runs/phase8e/cache"
CACHE_8G = ROOT / "runs/phase8g/cache"
CACHE_8H = ROOT / "runs/phase8h/cache"
PRED_8B = ROOT / "runs/phase8b/predictions"
DOCS_8I = ROOT / "docs/phase8i"
FIG_DIR = DOCS_8I / "figures"

CATS = ["screw", "cable", "grid", "capsule", "wood"]
ARMS = ["G3", "G2", "EQUAL_STATIC", "ADAPTIVE_SPATIAL"]


def _n2_apply(d_arr: np.ndarray, sorted_ref: np.ndarray, n2_scale: float) -> np.ndarray:
    flat = d_arr.ravel()
    n_tot = len(sorted_ref)
    idx_ge = np.searchsorted(sorted_ref, flat, side="left")
    return (-np.log((1.0 + (n_tot - idx_ge)) / (n_tot + 1.0)) / n2_scale).reshape(d_arr.shape).astype(np.float32)


def _s1_score(m448: np.ndarray) -> float:
    return float(np.sort(m448.ravel())[-2008:].mean())


def _assemble(s0: np.ndarray, s1: np.ndarray, s2: np.ndarray, s3: np.ndarray) -> np.ndarray:
    return np.stack([
        0.25 * (
            cv2.resize(s0[i], (448, 448), interpolation=cv2.INTER_LINEAR)
            + cv2.resize(s1[i], (448, 448), interpolation=cv2.INTER_LINEAR)
            + cv2.resize(s2[i], (448, 448), interpolation=cv2.INTER_LINEAR)
            + cv2.resize(s3[i], (448, 448), interpolation=cv2.INTER_LINEAR)
        )
        for i in range(len(s0))
    ], axis=0)


def split_conformal_threshold(cal_scores: np.ndarray, alpha: float = 0.05) -> tuple[float, int]:
    """Return (kth_ascending_score, k_1idx) for strict > rule; +inf if k > n."""
    n = len(cal_scores)
    k = math.ceil((n + 1) * (1.0 - alpha))
    if k > n:
        return float("inf"), k
    s_asc = np.sort(cal_scores)
    return float(s_asc[k - 1]), k


def split_conformal_predict_by_pval(cal_scores: np.ndarray, query_scores: np.ndarray, alpha: float = 0.05) -> np.ndarray:
    n = len(cal_scores)
    pvals = np.array([(1.0 + int((cal_scores >= q).sum())) / (n + 1.0) for q in query_scores], dtype=np.float64)
    return (pvals <= alpha).astype(np.int32)


def _wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return max(0.0, center - half), min(1.0, center + half)


def main() -> None:
    t0 = time.perf_counter()
    DOCS_8I.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Verify split-conformal equivalence on synthetic tie-containing fixture
    cal_fix = np.array([1.0, 2.0, 2.0, 3.0, 4.0] * 4)  # n=20 -> k=ceil(21*0.95)=20 -> th=4.0, strict >
    q_fix = np.array([1.5, 2.0, 4.0, 4.0001])
    th_fix, k_fix = split_conformal_threshold(cal_fix, 0.05)
    pred_th = (q_fix > th_fix).astype(np.int32)
    pred_pv = split_conformal_predict_by_pval(cal_fix, q_fix, 0.05)
    assert k_fix == 20 and np.array_equal(pred_th, pred_pv), f"Conformal tie mismatch: {pred_th} vs {pred_pv}"
    # n=18 -> k=ceil(19*0.95)=19 > 18 -> +inf
    th_inf, k_inf = split_conformal_threshold(cal_fix[:18], 0.05)
    assert math.isinf(th_inf) and k_inf == 19

    # Load Phase 8H gate checkpoint & manifests
    ckpt = torch.load(ROOT / "runs/phase8h/heads_seed42.pt", map_location="cpu", weights_only=True)
    gate = Scale0SpatialGate()
    gate.load_state_dict(ckpt["gate"])
    gate.eval()

    p1 = json.loads((ROOT / "model/data/manifests/v1/p1_one_class_mvtec_ad1.json").read_text())
    manifest_by_sid = {str(s["sample_id"]): s for s in p1["samples"]}
    cl_8h = json.loads((ROOT / "docs/phase8h/calibration_thresholds.json").read_text())

    # 2. Reconstruct calib_nominal & test_final scores + train_nominal clean scores
    prov_rows = []
    res_rows = []
    shift_rows = []
    thresh_lock: Dict[str, Dict[str, Dict[str, Any]]] = {c: {} for c in CATS}
    cal_scores_by_cat_arm: Dict[str, Dict[str, np.ndarray]] = {c: {} for c in CATS}
    test_scores_by_cat_arm: Dict[str, Dict[str, np.ndarray]] = {c: {} for c in CATS}
    test_y_by_cat: Dict[str, np.ndarray] = {}
    adaptive_diag_rows = []
    fa_rows = []

    for cat in CATS:
        c8e = np.load(CACHE_8E / cat / "dino_bank_and_splits.npz", allow_pickle=True)
        cal_8g = np.load(CACHE_8G / cat / "cal_n2_maps.npz", allow_pickle=True)
        test_8g = np.load(CACHE_8G / cat / "test_n2_maps.npz", allow_pickle=True)
        tr_8h = np.load(CACHE_8H / cat / "train_streams.npz", allow_pickle=True)
        with np.load(PRED_8B / f"{cat}_predictions.npz", allow_pickle=True) as z:
            sids = [str(x) for x in z["sample_id"].tolist()]
            y = z["is_anomalous"].astype(np.int32)
        test_y_by_cat[cat] = y

        n_tr_tot = int(len(tr_8h["is_dev"]))
        n_dev_nom = int(tr_8h["is_dev"].sum())
        n_cal = int(len(cal_8g["cnn_s0"]))
        n_test_norm = int((y == 0).sum())

        s2_c = _n2_apply(c8e["dv2_cal"], c8e["sorted_dino_tr"], float(c8e["n2_scale"][0]))
        s2_t = _n2_apply(c8e["dv2_test"], c8e["sorted_dino_tr"], float(c8e["n2_scale"][0]))

        with torch.no_grad():
            al_c = gate(
                torch.from_numpy(cal_8g["cnn_s0"]), torch.from_numpy(cal_8g["b3_s0"]),
                torch.from_numpy(cal_8g["b6_s1"]), torch.from_numpy(s2_c), torch.from_numpy(cal_8g["b9_s3"])
            ).numpy()
            al_t = gate(
                torch.from_numpy(test_8g["cnn_s0"]), torch.from_numpy(test_8g["b3_s0"]),
                torch.from_numpy(test_8g["b6_s1"]), torch.from_numpy(s2_t), torch.from_numpy(test_8g["b9_s3"])
            ).numpy()
            al_tr = gate(
                torch.from_numpy(tr_8h["clean_cnn_s0"]), torch.from_numpy(tr_8h["clean_b3_s0"]),
                torch.from_numpy(tr_8h["clean_b6_s1"]), torch.from_numpy(tr_8h["clean_b11_s2"]), torch.from_numpy(tr_8h["clean_b9_s3"])
            ).numpy()

        arm_alphas_c = {"G3": np.ones_like(al_c), "G2": np.zeros_like(al_c), "EQUAL_STATIC": np.full_like(al_c, 0.5), "ADAPTIVE_SPATIAL": al_c}
        arm_alphas_t = {"G3": np.ones_like(al_t), "G2": np.zeros_like(al_t), "EQUAL_STATIC": np.full_like(al_t, 0.5), "ADAPTIVE_SPATIAL": al_t}
        arm_alphas_tr = {"G3": np.ones_like(al_tr), "G2": np.zeros_like(al_tr), "EQUAL_STATIC": np.full_like(al_tr, 0.5), "ADAPTIVE_SPATIAL": al_tr}

        for arm in ARMS:
            # Train clean scores (LOO self-match excluded - NOT exchangeable with full bank!)
            m0_tr = arm_alphas_tr[arm] * tr_8h["clean_cnn_s0"] + (1.0 - arm_alphas_tr[arm]) * tr_8h["clean_b3_s0"]
            maps_tr = _assemble(m0_tr, tr_8h["clean_b6_s1"], tr_8h["clean_b11_s2"], tr_8h["clean_b9_s3"])
            sc_tr = np.array([_s1_score(maps_tr[i]) for i in range(len(maps_tr))], dtype=np.float64)

            # Calib nominal scores
            m0_c = arm_alphas_c[arm] * cal_8g["cnn_s0"] + (1.0 - arm_alphas_c[arm]) * cal_8g["b3_s0"]
            maps_c = _assemble(m0_c, cal_8g["b6_s1"], s2_c, cal_8g["b9_s3"])
            sc_c = np.array([_s1_score(maps_c[i]) for i in range(n_cal)], dtype=np.float64)
            cal_scores_by_cat_arm[cat][arm] = sc_c

            # Test scores
            m0_t = arm_alphas_t[arm] * test_8g["cnn_s0"] + (1.0 - arm_alphas_t[arm]) * test_8g["b3_s0"]
            maps_t = _assemble(m0_t, test_8g["b6_s1"], s2_t, test_8g["b9_s3"])
            sc_t = np.array([_s1_score(maps_t[i]) for i in range(len(maps_t))], dtype=np.float64)
            test_scores_by_cat_arm[cat][arm] = sc_t

            # Verify C0 reproduction
            th_c0 = float(np.quantile(sc_c, 0.95, method="linear"))
            assert abs(th_c0 - float(cl_8h[cat][arm])) <= 1e-6
            th_c1, k_c1 = split_conformal_threshold(sc_c, 0.05)
            # Verify exact p-value equivalence on test scores
            assert np.array_equal((sc_t > th_c1).astype(np.int32), split_conformal_predict_by_pval(sc_c, sc_t, 0.05))

            thresh_lock[cat][arm] = {"C0_threshold": th_c0, "C0_op": ">=", "C1_threshold": th_c1, "C1_op": ">", "C1_k": k_c1, "n_calib": n_cal}

            # Provenance & distribution stats
            med_c = float(np.median(sc_c)); mad_c = float(np.median(np.abs(sc_c - med_c)))
            sc_tn = sc_t[y == 0]
            med_tn = float(np.median(sc_tn)); mad_tn = float(np.median(np.abs(sc_tn - med_tn)))
            loo_c0 = [float(np.quantile(np.delete(sc_c, j), 0.95, method="linear")) for j in range(n_cal)]
            prov_rows.append({
                "category": cat, "arm": arm,
                "train_nominal_n": n_tr_tot, "dev_nominal_n": n_dev_nom,
                "calib_nominal_n": n_cal, "test_normal_n": n_test_norm,
                "train_loo_mean": round(float(sc_tr.mean()), 4),
                "calib_mean": round(float(sc_c.mean()), 4),
                "calib_median": round(med_c, 4), "calib_mad": round(mad_c, 4),
                "calib_p90": round(float(np.percentile(sc_c, 90)), 4),
                "calib_p95": round(float(np.percentile(sc_c, 95)), 4),
                "calib_p99": round(float(np.percentile(sc_c, 99)), 4),
                "calib_max": round(float(sc_c.max()), 4),
                "calib_ties": int(len(sc_c) - len(np.unique(sc_c))),
                "c0_thresh": round(th_c0, 4), "c0_loo_min": round(min(loo_c0), 4), "c0_loo_max": round(max(loo_c0), 4),
                "c1_k": k_c1, "c1_thresh": round(th_c1, 4),
                "c1_nominal_bound": round(1.0 - (k_c1 - 1) / (n_cal + 1), 4),
            })
            res_rows.append({
                "category": cat, "arm": arm, "n_calib": n_cal, "resolution_1_over_np1": round(1.0 / (n_cal + 1), 4),
                "c1_k": k_c1, "c1_equals_max_calib": bool(k_c1 == n_cal),
                "c2_required_n_single": 59, "c2_required_n_bonferroni_5cat": 91, "c2_available": False,
            })
            # Shift stats (retrospective)
            ranks_in_cal = np.array([float((sc_c < q).mean()) for q in sc_tn])
            shift_rows.append({
                "category": cat, "arm": arm,
                "calib_median": round(med_c, 4), "test_norm_median": round(med_tn, 4),
                "median_shift": round(med_tn - med_c, 4),
                "calib_mad": round(mad_c, 4), "test_norm_mad": round(mad_tn, 4),
                "calib_p95": round(float(np.percentile(sc_c, 95)), 4),
                "test_norm_p95": round(float(np.percentile(sc_tn, 95)), 4),
                "test_norm_gt_calib_max_count": int((sc_tn > sc_c.max()).sum()),
                "test_norm_ge_c0_count": int((sc_tn >= th_c0).sum()),
                "mean_rank_in_calib": round(float(ranks_in_cal.mean()), 4),
                "frac_above_calib_p90": round(float((sc_tn > np.percentile(sc_c, 90)).mean()), 4),
            })

            # False alarm spatial characterization for G3
            if arm == "G3":
                for i in range(len(maps_t)):
                    if y[i] == 0 and sc_t[i] >= th_c0:
                        m = maps_t[i]
                        py, px = np.unravel_index(int(np.argmax(m)), m.shape)
                        on_border = bool(py < 24 or py >= 424 or px < 24 or px >= 424)
                        fa_rows.append({
                            "category": cat, "sample_id": sids[i],
                            "score_s1": round(float(sc_t[i]), 4),
                            "exceeds_c1": bool(sc_t[i] > th_c1),
                            "peak_yx": f"({py},{px})", "on_border_24px": on_border,
                            "peak_to_s1_ratio": round(float(m.max() / max(1e-6, sc_t[i])), 4),
                            "s0_cnn_mean": round(float(test_8g["cnn_s0"][i].mean()), 4),
                            "s1_dino_mean": round(float(test_8g["b6_s1"][i].mean()), 4),
                            "s2_dino_mean": round(float(s2_t[i].mean()), 4),
                            "s3_dino_mean": round(float(test_8g["b9_s3"][i].mean()), 4),
                        })

        # Adaptive transfer diagnosis on test_final defects
        for i, sid in enumerate(sids):
            if y[i] == 1:
                rec = manifest_by_sid[sid]
                m_nat = (np.array(Image.open(AD1_DIR / rec["mask_path"]).convert("L")) > 0).astype(np.float32)
                m112 = cv2.resize(m_nat, (112, 112), interpolation=cv2.INTER_AREA) > 0.0
                sbin = "tiny" if float(m_nat.mean()) <= 0.005 else ("small" if float(m_nat.mean()) <= 0.02 else "medium_large")
                if m112.any():
                    a_in = float(al_t[i][m112].mean())
                    a_out = float(al_t[i][~m112].mean()) if (~m112).any() else float(al_t[i].mean())
                    c_in = float(test_8g["cnn_s0"][i][m112].mean())
                    d_in = float(test_8g["b3_s0"][i][m112].mean())
                    pref = "CNN" if c_in > d_in else "DINO"
                    chose = "CNN" if a_in >= 0.5 else "DINO"
                    adaptive_diag_rows.append({
                        "category": cat, "sample_id": sid, "size_bin": sbin,
                        "alpha_in_gt": a_in, "alpha_out_gt": a_out,
                        "cnn0_in_gt": c_in, "dino_b3_in_gt": d_in,
                        "preferred": pref, "chosen": chose, "correct_branch": int(pref == chose),
                    })

    # Lock thresholds BEFORE computing C0/C1 test comparison table
    (DOCS_8I / "calibration_threshold_lock.json").write_text(json.dumps({
        "thresholds": thresh_lock,
        "sha256_note": "Frozen from calib_nominal only prior to test comparison evaluation.",
    }, indent=2), encoding="utf-8")

    pd.DataFrame(prov_rows).to_csv(DOCS_8I / "normal_score_provenance.csv", index=False)
    pd.DataFrame(res_rows).to_csv(DOCS_8I / "calibration_resolution_audit.csv", index=False)
    pd.DataFrame(shift_rows).to_csv(DOCS_8I / "normal_distribution_shift.csv", index=False)
    pd.DataFrame(fa_rows).to_csv(DOCS_8I / "false_alarm_spatial_audit.csv", index=False)

    # 3. Calibration comparison (C0 vs C1) + Transitions + Sensitivity excluding wood/screw
    comp_rows = []
    trans_rows = []
    for arm in ARMS:
        for cal_m in ["C0", "C1"]:
            tp_s = fp_s = fn_s = tn_s = 0
            tp_nw = fp_nw = fn_nw = tn_nw = 0
            tp_ns = fp_ns = fn_ns = tn_ns = 0
            rec_l, fpr_l = [], []
            for cat in CATS:
                y = test_y_by_cat[cat]
                sc = test_scores_by_cat_arm[cat][arm]
                th = thresh_lock[cat][arm][f"{cal_m}_threshold"]
                pred = (sc >= th) if cal_m == "C0" else (sc > th)
                tp = int((pred & (y == 1)).sum()); fn = int((~pred & (y == 1)).sum())
                fp = int((pred & (y == 0)).sum()); tn = int((~pred & (y == 0)).sum())
                tp_s += tp; fn_s += fn; fp_s += fp; tn_s += tn
                rec_l.append(tp / (tp + fn)); fpr_l.append(fp / (fp + tn))
                if cat != "wood":
                    tp_nw += tp; fn_nw += fn; fp_nw += fp; tn_nw += tn
                if cat != "screw":
                    tp_ns += tp; fn_ns += fn; fp_ns += fp; tn_ns += tn
            r_lo, r_hi = _wilson_ci(tp_s, 437)
            f_lo, f_hi = _wilson_ci(fp_s, 162)
            comp_rows.append({
                "arm": arm, "calibration": cal_m,
                "tp": tp_s, "fn": fn_s, "fp": fp_s, "tn": tn_s,
                "pooled_recall": round(tp_s / 437, 4), "pooled_recall_ci95": f"[{r_lo:.3f},{r_hi:.3f}]",
                "pooled_fpr": round(fp_s / 162, 4), "pooled_fpr_ci95": f"[{f_lo:.3f},{f_hi:.3f}]",
                "precision": round(tp_s / max(1, tp_s + fp_s), 4),
                "specificity": round(tn_s / 162, 4),
                "macro_recall": round(float(np.mean(rec_l)), 4),
                "macro_fpr": round(float(np.mean(fpr_l)), 4),
                "meets_90_5": bool(tp_s >= 394 and fp_s <= 8),
                "no_wood_recall": round(tp_nw / (tp_nw + fn_nw), 4),
                "no_wood_fpr": round(fp_nw / (fp_nw + tn_nw), 4),
                "no_screw_recall": round(tp_ns / (tp_ns + fn_ns), 4),
                "no_screw_fpr": round(fp_ns / (fp_ns + tn_ns), 4),
            })

        # Transitions C1 vs C0 + 2000-rep bootstrap CI
        fa_rem = fa_add = tp_rec = tp_miss = 0
        for cat in CATS:
            y = test_y_by_cat[cat]
            sc = test_scores_by_cat_arm[cat][arm]
            p0 = sc >= thresh_lock[cat][arm]["C0_threshold"]
            p1_arr = sc > thresh_lock[cat][arm]["C1_threshold"]
            fa_rem += int((p0 & ~p1_arr & (y == 0)).sum())
            fa_add += int((~p0 & p1_arr & (y == 0)).sum())
            tp_rec += int((~p0 & p1_arr & (y == 1)).sum())
            tp_miss += int((p0 & ~p1_arr & (y == 1)).sum())
        rng_b = np.random.Generator(np.random.PCG64(2026))
        b_rec, b_fpr = [], []
        for _ in range(2000):
            d_tp = d_fp = 0
            for cat in CATS:
                y = test_y_by_cat[cat]
                sc = test_scores_by_cat_arm[cat][arm]
                p0 = sc >= thresh_lock[cat][arm]["C0_threshold"]
                p1_arr = sc > thresh_lock[cat][arm]["C1_threshold"]
                id_d = np.flatnonzero(y == 1); id_n = np.flatnonzero(y == 0)
                pk_d = rng_b.integers(0, len(id_d), size=len(id_d))
                pk_n = rng_b.integers(0, len(id_n), size=len(id_n))
                d_tp += int(p1_arr[id_d[pk_d]].sum()) - int(p0[id_d[pk_d]].sum())
                d_fp += int(p1_arr[id_n[pk_n]].sum()) - int(p0[id_n[pk_n]].sum())
            b_rec.append(d_tp / 437.0); b_fpr.append(d_fp / 162.0)
        trans_rows.append({
            "arm": arm, "comparison": "C1 - C0",
            "fa_removed": fa_rem, "fa_introduced": fa_add,
            "tp_recovered": tp_rec, "tp_missed": tp_miss,
            "pooled_recall_diff": round((tp_rec - tp_miss) / 437.0, 4),
            "recall_diff_ci95": f"[{np.percentile(b_rec, 2.5):.4f}, {np.percentile(b_rec, 97.5):.4f}]",
            "pooled_fpr_diff": round((fa_add - fa_rem) / 162.0, 4),
            "fpr_diff_ci95": f"[{np.percentile(b_fpr, 2.5):.4f}, {np.percentile(b_fpr, 97.5):.4f}]",
        })

    pd.DataFrame(comp_rows).to_csv(DOCS_8I / "calibration_comparison.csv", index=False)
    pd.DataFrame(trans_rows).to_csv(DOCS_8I / "operating_point_transitions.csv", index=False)

    # Adaptive transfer diagnosis summary
    df_ad = pd.DataFrame(adaptive_diag_rows)
    ad_sum = df_ad.groupby(["category", "size_bin"], as_index=False).agg(
        n_defects=("sample_id", "count"),
        alpha_in_gt=("alpha_in_gt", "mean"),
        alpha_out_gt=("alpha_out_gt", "mean"),
        cnn0_in_gt=("cnn0_in_gt", "mean"),
        dino_b3_in_gt=("dino_b3_in_gt", "mean"),
        branch_choice_acc=("correct_branch", "mean"),
    )
    ad_sum.to_csv(DOCS_8I / "adaptive_transfer_diagnosis.csv", index=False)

    # Plot ECDF for G3 calib vs test normals across all 5 categories
    fig, axes = plt.subplots(1, 5, figsize=(16, 3.2))
    for ax, cat in zip(axes, CATS):
        sc_c = np.sort(cal_scores_by_cat_arm[cat]["G3"])
        sc_t = np.sort(test_scores_by_cat_arm[cat]["G3"][test_y_by_cat[cat] == 0])
        ax.step(sc_c, np.linspace(0, 1, len(sc_c), endpoint=False) + 1/len(sc_c), where="post", label="Calib Norm")
        ax.step(sc_t, np.linspace(0, 1, len(sc_t), endpoint=False) + 1/len(sc_t), where="post", label="Test Norm")
        ax.axvline(thresh_lock[cat]["G3"]["C0_threshold"], color="r", linestyle="--", label="C0")
        ax.axvline(thresh_lock[cat]["G3"]["C1_threshold"], color="g", linestyle=":", label="C1")
        ax.set_title(f"{cat} (G3)"); ax.set_xlabel("Top-1% Score")
    axes[0].set_ylabel("ECDF"); axes[0].legend(fontsize=7)
    fig.tight_layout(); plt.savefig(FIG_DIR / "g3_normal_ecdf_shift.png", dpi=150); plt.close()

    print(f"PHASE 8I AUDIT COMPLETE in {(time.perf_counter()-t0):.2f}s, peak_rss={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024.0:.1f}MB")


if __name__ == "__main__":
    main()

