"""Phase 8B: CPU-only evaluation, bounded AUPRO, 2000-rep bootstrap, mechanistic analysis, gallery, and 10 figures."""
from __future__ import annotations

import hashlib
import json
import resource
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score

from model.stage2.aupro_bounded import compute_bounded_aupro
from model.stage2.phase7a_build import _direction, _strongest_region
from model.stage2.phase7b2c_hybrid import render_hybrid_local_prose

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
AD1_DIR = ROOT_DIR / "mvtec_anomaly_detection"
DOCS_DIR = ROOT_DIR / "docs/phase8b"
RUNS_DIR = ROOT_DIR / "runs/phase8b"
PRED_DIR = RUNS_DIR / "predictions"
FIG_DIR = DOCS_DIR / "figures"
GAL_DIR = RUNS_DIR / "explanation_records"
SCRATCH_DIR = RUNS_DIR / "tmp_scratch"

PILOT_CATS = ["screw", "cable", "grid", "capsule", "wood"]
OBJ_CATS = {"screw", "cable", "capsule"}
TEX_CATS = {"grid", "wood"}
ALL_ARMS = [
    "B0_CNN_ONLY_NN",
    "B1_SWIN_ONLY_NN",
    "FIXED_0010_NN",
    "STATIC_BALANCED",
    "D_RELIABILITY_BALANCED",
    "D_MEAN_S2",
    "D_SHUFFLED_S2_LABEL_FREE",
    "P0_PATCH_NN",
]


def _recall_at_fpr(y_true: np.ndarray, scores: np.ndarray, max_fpr: float) -> Tuple[float, float]:
    neg = scores[y_true == 0]
    pos = scores[y_true == 1]
    n_neg = len(neg)
    max_fa = int(np.floor(max_fpr * n_neg))
    uniq = np.sort(np.unique(scores))[::-1]
    best_rec, best_fpr = 0.0, 0.0
    for th in uniq:
        fa = int((neg >= th).sum())
        if fa <= max_fa:
            rec = float((pos >= th).mean())
            if rec >= best_rec:
                best_rec = rec
                best_fpr = fa / n_neg
    return best_rec, best_fpr


def _fpr_at_recall(y_true: np.ndarray, scores: np.ndarray, min_rec: float = 0.90) -> float:
    neg = scores[y_true == 0]
    pos = scores[y_true == 1]
    uniq = np.sort(np.unique(scores))[::-1]
    best_fpr = 1.0
    for th in uniq:
        if float((pos >= th).mean()) >= min_rec:
            best_fpr = min(best_fpr, float((neg >= th).mean()))
    return best_fpr


def _fast_exact_ap_auroc(y_true_flat: np.ndarray, y_score_flat: np.ndarray) -> Tuple[float, float]:
    """Exact tie-aware AP and AUROC in float32 without sklearn float64 overhead."""
    order = np.argsort(-y_score_flat, kind="mergesort")
    s_sorted = y_score_flat[order]
    y_sorted = y_true_flat[order].astype(np.int64)
    tp = np.cumsum(y_sorted, dtype=np.int64)
    fp = np.arange(1, len(y_sorted) + 1, dtype=np.int64) - tp
    total_pos = int(tp[-1])
    total_neg = int(fp[-1])
    # Tie boundaries
    distinct = np.flatnonzero(np.diff(s_sorted) != 0)
    last_idx = np.append(distinct, len(s_sorted) - 1)
    tp_u = tp[last_idx].astype(np.float64)
    fp_u = fp[last_idx].astype(np.float64)
    d_tp = np.diff(np.concatenate([[0.0], tp_u]))
    prec = tp_u / (tp_u + fp_u)
    ap = float(np.sum(prec * d_tp) / max(1, total_pos))
    tpr = np.concatenate([[0.0], tp_u / max(1, total_pos)])
    fpr = np.concatenate([[0.0], fp_u / max(1, total_neg)])
    auroc = float(np.trapz(tpr, fpr))
    return ap, auroc


def main() -> None:
    t0 = time.perf_counter()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    (GAL_DIR / "gallery_cards").mkdir(parents=True, exist_ok=True)
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)

    p1 = json.loads((ROOT_DIR / "model/data/manifests/v1/p1_one_class_mvtec_ad1.json").read_text(encoding="utf-8"))
    manifest_by_sid = {str(s["sample_id"]): s for s in p1["samples"]}

    calib_lock = json.loads((DOCS_DIR / "calibration_lock.json").read_text(encoding="utf-8"))
    calib_scores = json.loads((DOCS_DIR / "calibration_scores.json").read_text(encoding="utf-8"))
    p0_calib = json.loads((ROOT_DIR / "docs/phase3f1/calibration_lock.json").read_text(encoding="utf-8"))
    p0_th_global = float(p0_calib["global_image_threshold"])
    p0_npz = np.load(ROOT_DIR / "runs/phase3f1/p0_patch_nn_test_final.npz", allow_pickle=True)
    p0_idx_by_sid = {str(sid): i for i, sid in enumerate(p0_npz["sample_id"].tolist())}

    pred_inv = {}
    per_cat_rows: List[Dict[str, Any]] = []
    per_img_rows: List[Dict[str, Any]] = []
    size_rows: List[Dict[str, Any]] = []
    branch_rows: List[Dict[str, Any]] = []
    iv_rows: List[Dict[str, Any]] = []
    op_rows: List[Dict[str, Any]] = []
    gallery_records: List[Dict[str, Any]] = []

    for cat in PILOT_CATS:
        pred_path = PRED_DIR / f"{cat}_predictions.npz"
        pred_inv[cat] = {
            "path": str(pred_path),
            "sha256": hashlib.sha256(pred_path.read_bytes()).hexdigest(),
            "size_bytes": pred_path.stat().st_size,
        }
        npz = np.load(pred_path, allow_pickle=True)
        sids = [str(x) for x in npz["sample_id"].tolist()]
        y = npz["is_anomalous"].astype(np.int32)
        dtypes = [str(x) for x in npz["defect_type"].tolist()]
        n = len(sids)

        # Load native masks (one category at a time) and compute original-res area fraction
        masks_nat: List[np.ndarray] = []
        masks_448: List[np.ndarray] = []
        masks_28: List[np.ndarray] = []
        size_bins: List[str] = []
        for i, sid in enumerate(sids):
            rec_m = manifest_by_sid[sid]
            oh, ow = int(rec_m["height"]), int(rec_m["width"])
            if rec_m["has_mask"] and rec_m.get("mask_path"):
                m = (np.array(Image.open(AD1_DIR / rec_m["mask_path"]).convert("L")) > 0).astype(np.uint8)
            else:
                m = np.zeros((oh, ow), dtype=np.uint8)
            frac = float(m.mean())
            if y[i] == 0:
                size_bins.append("normal")
            elif frac <= 0.005:
                size_bins.append("tiny")
            elif frac <= 0.02:
                size_bins.append("small")
            else:
                size_bins.append("medium_large")
            masks_nat.append(m)
            masks_448.append(cv2.resize(m.astype(np.float32), (448, 448), interpolation=cv2.INTER_NEAREST) > 0.5)
            masks_28.append(cv2.resize(m.astype(np.float32), (28, 28), interpolation=cv2.INTER_AREA) > 0.0)

        m448_arr = np.stack(masks_448, axis=0)
        # P0 scores & maps aligned by sample_id
        p0_scores = np.array([float(p0_npz["anomaly_score"][p0_idx_by_sid[sid]]) for sid in sids], dtype=np.float64)
        p0_maps_224 = np.stack([p0_npz["anomaly_map"][p0_idx_by_sid[sid]] for sid in sids], axis=0).astype(np.float32)

        # Mechanistic gate & branch metrics for D_RELIABILITY_BALANCED
        al28 = npz["d_alpha_28x28"]
        dc28 = npz["d_cnn_s2_28x28"]
        dv28 = npz["d_swin_s2_28x28"]
        for i in range(n):
            row_img = {"category": cat, "sample_id": sids[i], "is_anomalous": int(y[i]), "defect_type": dtypes[i], "size_bin": size_bins[i]}
            for arm in ALL_ARMS:
                sc = p0_scores[i] if arm == "P0_PATCH_NN" else float(npz[f"score_{arm}"][i])
                th = p0_th_global if arm == "P0_PATCH_NN" else float(calib_lock["thresholds"][cat][arm])
                row_img[f"score_{arm}"] = sc
                row_img[f"pred_{arm}"] = int(sc >= th)
                if y[i] == 1:
                    if arm == "P0_PATCH_NN":
                        m_use = cv2.resize(p0_maps_224[i], (448, 448), interpolation=cv2.INTER_LINEAR)
                    else:
                        m_use = npz[f"map448_{arm}"][i]
                    ap_i, _ = _fast_exact_ap_auroc(m448_arr[i].ravel(), m_use.ravel())
                    row_img[f"pix_ap_{arm}"] = ap_i
                    py, px = np.unravel_index(int(np.argmax(m_use)), m_use.shape)
                    row_img[f"peak_in_gt_{arm}"] = int(m448_arr[i][py, px])
                else:
                    row_img[f"pix_ap_{arm}"] = np.nan
                    row_img[f"peak_in_gt_{arm}"] = np.nan
            per_img_rows.append(row_img)

            # Mechanistic branch preference on defective images
            if y[i] == 1 and masks_28[i].any():
                m28 = masks_28[i]
                al_i = al28[i]
                dc_in = float(dc28[i][m28].mean())
                dv_in = float(dv28[i][m28].mean())
                pref = "CNN" if dc_in > dv_in + 1e-4 else ("Swin" if dv_in > dc_in + 1e-4 else "Tie")
                chose = "CNN" if float(al_i[m28].mean()) >= 0.5 else "Swin"
                branch_rows.append({
                    "category": cat, "sample_id": sids[i], "size_bin": size_bins[i],
                    "alpha_in_mask": float(al_i[m28].mean()),
                    "alpha_out_mask": float(al_i[~m28].mean()) if (~m28).any() else float(al_i.mean()),
                    "alpha_var": float(np.var(al_i)),
                    "alpha_sat": float(((al_i >= 0.95) | (al_i <= 0.05)).mean()),
                    "dc2_in_mask": dc_in, "dv2_in_mask": dv_in,
                    "preferred_branch": pref, "chosen_branch": chose,
                    "agree": int(pref == chose) if pref != "Tie" else np.nan,
                })
                iv_rows.append({
                    "category": cat, "sample_id": sids[i], "size_bin": size_bins[i],
                    "delta_mean_score": float(npz["score_D_RELIABILITY_BALANCED"][i] - npz["score_D_MEAN_S2"][i]),
                    "delta_shuf_score": float(npz["score_D_RELIABILITY_BALANCED"][i] - npz["score_D_SHUFFLED_S2_LABEL_FREE"][i]),
                })

        # Per-category metrics across all 8 arms (including bounded exact AUPRO@0.05 and AUPRO@0.30)
        for arm in ALL_ARMS:
            sc_arr = p0_scores if arm == "P0_PATCH_NN" else npz[f"score_{arm}"].astype(np.float64)
            th = p0_th_global if arm == "P0_PATCH_NN" else float(calib_lock["thresholds"][cat][arm])
            pred = (sc_arr >= th).astype(np.int32)
            tp = int(((pred == 1) & (y == 1)).sum())
            tn = int(((pred == 0) & (y == 0)).sum())
            fp = int(((pred == 1) & (y == 0)).sum())
            fn = int(((pred == 0) & (y == 1)).sum())
            rec = tp / max(1, tp + fn)
            fpr = fp / max(1, fp + tn)
            spec = 1.0 - fpr
            prec = tp / max(1, tp + fp)
            f1 = 2 * tp / max(1, 2 * tp + fp + fn)
            bacc = 0.5 * (rec + spec)
            auroc = float(roc_auc_score(y, sc_arr))
            img_ap = float(average_precision_score(y, sc_arr))
            r_1, _ = _recall_at_fpr(y, sc_arr, 0.01)
            r_5, fpr_5 = _recall_at_fpr(y, sc_arr, 0.05)
            r_10, _ = _recall_at_fpr(y, sc_arr, 0.10)
            fpr_90 = _fpr_at_recall(y, sc_arr, 0.90)

            # Localization: pooled Pixel AP (including normal), Pixel AUROC, exact AUPRO@0.05 & 0.30
            if arm == "P0_PATCH_NN":
                maps_eval = np.stack([cv2.resize(p0_maps_224[i], (448, 448), interpolation=cv2.INTER_LINEAR) for i in range(n)], axis=0)
            else:
                maps_eval = npz[f"map448_{arm}"]
            pooled_pix_ap, pooled_pix_auroc = _fast_exact_ap_auroc(m448_arr.ravel(), maps_eval.ravel())
            aupro_05 = float(compute_bounded_aupro(maps_eval, m448_arr, fpr_limit=0.05, scratch_dir=SCRATCH_DIR))
            aupro_30 = float(compute_bounded_aupro(maps_eval, m448_arr, fpr_limit=0.30, scratch_dir=SCRATCH_DIR))

            df_cat_imgs = pd.DataFrame([r for r in per_img_rows if r["category"] == cat])
            per_img_ap = float(df_cat_imgs[df_cat_imgs["is_anomalous"] == 1][f"pix_ap_{arm}"].mean())
            peak_in_gt = float(df_cat_imgs[df_cat_imgs["is_anomalous"] == 1][f"peak_in_gt_{arm}"].mean())

            # Calibration shift (test normal mean - calib normal mean)
            cal_m = float(np.mean(calib_scores[cat][arm])) if arm != "P0_PATCH_NN" else float("nan")
            test_n_m = float(sc_arr[y == 0].mean())

            per_cat_rows.append({
                "category": cat, "arm": arm, "n_total": n, "n_norm": int((y == 0).sum()), "n_def": int((y == 1).sum()),
                "threshold": round(th, 6), "tp": tp, "tn": tn, "fp": fp, "fn": fn,
                "recall": round(rec, 6), "fpr": round(fpr, 6), "specificity": round(spec, 6),
                "precision": round(prec, 6), "f1": round(f1, 6), "balanced_acc": round(bacc, 6),
                "image_auroc": round(auroc, 6), "image_ap": round(img_ap, 6),
                "recall_at_1pct_fpr": round(r_1, 6), "recall_at_5pct_fpr": round(r_5, 6),
                "recall_at_10pct_fpr": round(r_10, 6), "fpr_at_90pct_recall": round(fpr_90, 6),
                "pooled_pixel_ap": round(pooled_pix_ap, 6), "per_image_pixel_ap": round(per_img_ap, 6),
                "pooled_pixel_auroc": round(pooled_pix_auroc, 6),
                "aupro_0_05": round(aupro_05, 6), "aupro_0_30": round(aupro_30, 6),
                "peak_in_gt_rate": round(peak_in_gt, 6),
                "calib_norm_mean": round(cal_m, 6) if not np.isnan(cal_m) else None,
                "test_norm_mean": round(test_n_m, 6),
            })
            op_rows.append({"category": cat, "arm": arm, "calib_threshold": round(th, 6), "frozen_recall": round(rec, 6), "frozen_fpr": round(fpr, 6), "retro_recall_5pct": round(r_5, 6), "retro_fpr_5pct": round(fpr_5, 6)})

        # Gallery sample: pick 1 deterministic representative per category (highest score defect)
        def_idxs = np.where(y == 1)[0]
        best_i = int(def_idxs[np.argmax(npz["score_D_RELIABILITY_BALANCED"][def_idxs])])
        m_nat = npz["map448_D_RELIABILITY_BALANCED"][best_i]
        reg = _strongest_region(m_nat)
        x1, y1, x2, y2 = reg["bbox_xyxy"]
        pm = np.zeros((448, 448), dtype=bool); pm[y1 : y2 + 1, x1 : x2 + 1] = True
        al448 = cv2.resize(al28[best_i], (448, 448), interpolation=cv2.INTER_LINEAR)
        sc_d = float(npz["score_D_RELIABILITY_BALANCED"][best_i])
        sc_m = float(npz["score_D_MEAN_S2"][best_i])
        sc_s = float(npz["score_D_SHUFFLED_S2_LABEL_FREE"][best_i])
        cid = f"real_{cat}_{best_i:03d}"
        rec_xai = {
            "case_id": cid, "product": cat, "model_id": "D_RELIABILITY_BALANCED",
            "inference_evidence": {
                "anomaly_score": round(sc_d, 6),
                "score_rule": "max_over_448x448_4scale_fused_map_no_threshold_pass_fail",
                "strongest_region_orig_coords": reg,
                "scale2_branch_evidence": {
                    "d_cnn_s2_peak": round(float(dc28[best_i].max()), 6), "d_swin_s2_peak": round(float(dv28[best_i].max()), 6),
                    "d_cnn_s2_mean": round(float(dc28[best_i].mean()), 6), "d_swin_s2_mean": round(float(dv28[best_i].mean()), 6),
                },
                "gate_weights_summary": {
                    "alpha_convention": "1.0=CNN_at_scale2, 0.0=Swin_at_scale2",
                    "alpha_in_predicted_region_mean": round(float(al448[pm].mean()), 6),
                    "alpha_rest_of_image_mean": round(float(al448[~pm].mean()) if (~pm).any() else float(al448.mean()), 6),
                    "alpha_global_mean": round(float(al28[best_i].mean()), 6),
                },
            },
            "additional_pass_interventions": {
                "score_delta_mean_minus_model": round(sc_m - sc_d, 6),
                "direction_mean": _direction(sc_m - sc_d),
                "score_delta_shuffled_minus_model": round(sc_s - sc_d, 6),
                "direction_shuffled": _direction(sc_s - sc_d),
            },
        }
        gallery_records.append(render_hybrid_local_prose(rec_xai))
        # Render card
        pil = Image.open(AD1_DIR / manifest_by_sid[sids[best_i]]["image_path"]).convert("RGB").resize((448, 448))
        fig, axes = plt.subplots(1, 4, figsize=(13, 3.3))
        axes[0].imshow(pil); axes[0].set_title(f"{cat} ({cid})\nscore={sc_d:.2f}"); axes[0].axis("off")
        axes[1].imshow(m_nat, cmap="inferno"); axes[1].set_title("D_REL Map"); axes[1].axis("off")
        axes[2].imshow(al28[best_i], cmap="viridis", vmin=0, vmax=1); axes[2].set_title("Gate alpha_2"); axes[2].axis("off")
        axes[3].imshow(pil); axes[3].contour(m448_arr[best_i], levels=[0.5], colors="lime", linewidths=1.2); axes[3].set_title("RETROSPECTIVE GT"); axes[3].axis("off")
        fig.tight_layout(); fig.savefig(GAL_DIR / "gallery_cards" / f"{cid}.png", dpi=130); plt.close(fig)

        del npz, masks_nat, masks_448, m448_arr, p0_maps_224
        print(f"[CAT DONE] {cat} ({time.perf_counter() - t0:.1f}s)", flush=True)

    (DOCS_DIR / "prediction_inventory.json").write_text(json.dumps(pred_inv, indent=2), encoding="utf-8")
    df_cat = pd.DataFrame(per_cat_rows)
    df_cat.to_csv(DOCS_DIR / "per_category_results.csv", index=False)
    pd.DataFrame(op_rows).to_csv(DOCS_DIR / "matched_operating_points.csv", index=False)
    pd.DataFrame(branch_rows).to_csv(DOCS_DIR / "branch_reliability_real_defects.csv", index=False)
    pd.DataFrame(iv_rows).to_csv(DOCS_DIR / "adaptive_intervention_effects.csv", index=False)
    (GAL_DIR / "gallery_explanations.json").write_text(json.dumps(gallery_records, indent=2), encoding="utf-8")

    # Model comparison summary (Macro, Pooled, Object, Texture)
    df_img = pd.DataFrame(per_img_rows)
    comp_rows = []
    for arm in ALL_ARMS:
        sub_c = df_cat[df_cat["arm"] == arm]
        tp_p, tn_p, fp_p, fn_p = int(sub_c["tp"].sum()), int(sub_c["tn"].sum()), int(sub_c["fp"].sum()), int(sub_c["fn"].sum())
        rec_p = tp_p / (tp_p + fn_p)
        fpr_p = fp_p / (fp_p + tn_p)
        obj_c = sub_c[sub_c["category"].isin(OBJ_CATS)]
        tex_c = sub_c[sub_c["category"].isin(TEX_CATS)]
        comp_rows.append({
            "arm": arm,
            "pooled_tp": tp_p, "pooled_fn": fn_p, "pooled_fp": fp_p, "pooled_tn": tn_p,
            "pooled_recall": round(rec_p, 6), "pooled_fpr": round(fpr_p, 6),
            "macro_recall": round(float(sub_c["recall"].mean()), 6),
            "macro_fpr": round(float(sub_c["fpr"].mean()), 6),
            "object_macro_recall": round(float(obj_c["recall"].mean()), 6),
            "texture_macro_recall": round(float(tex_c["recall"].mean()), 6),
            "macro_image_auroc": round(float(sub_c["image_auroc"].mean()), 6),
            "macro_image_ap": round(float(sub_c["image_ap"].mean()), 6),
            "macro_recall_at_5pct_fpr": round(float(sub_c["recall_at_5pct_fpr"].mean()), 6),
            "macro_pooled_pixel_ap": round(float(sub_c["pooled_pixel_ap"].mean()), 6),
            "macro_per_image_pixel_ap": round(float(sub_c["per_image_pixel_ap"].mean()), 6),
            "macro_aupro_0_05": round(float(sub_c["aupro_0_05"].mean()), 6),
            "macro_aupro_0_30": round(float(sub_c["aupro_0_30"].mean()), 6),
            "meets_90_5_pooled": bool(rec_p >= 0.90 and fpr_p <= 0.05),
            "meets_90_5_macro": bool(sub_c["recall"].mean() >= 0.90 and sub_c["fpr"].mean() <= 0.05),
        })
    df_comp = pd.DataFrame(comp_rows)
    df_comp.to_csv(DOCS_DIR / "model_comparison.csv", index=False)

    # Size-stratified results
    df_def = df_img[df_img["is_anomalous"] == 1]
    for sbin in ("tiny", "small", "medium_large"):
        s_sub = df_def[df_def["size_bin"] == sbin]
        for arm in ALL_ARMS:
            size_rows.append({
                "size_bin": sbin, "n_def": len(s_sub), "arm": arm,
                "frozen_recall": round(float(s_sub[f"pred_{arm}"].mean()), 6) if len(s_sub) else None,
                "per_image_pixel_ap": round(float(s_sub[f"pix_ap_{arm}"].mean()), 6) if len(s_sub) else None,
                "peak_in_gt_rate": round(float(s_sub[f"peak_in_gt_{arm}"].mean()), 6) if len(s_sub) else None,
            })
    pd.DataFrame(size_rows).to_csv(DOCS_DIR / "size_stratified_results.csv", index=False)

    # 2000-rep paired bootstrap (D_RELIABILITY_BALANCED vs comparators)
    rng = np.random.Generator(np.random.PCG64(202608))
    paired_rows = []
    boot_out = {}
    for comp in ("D_MEAN_S2", "D_SHUFFLED_S2_LABEL_FREE", "STATIC_BALANCED", "FIXED_0010_NN", "B1_SWIN_ONLY_NN", "B0_CNN_ONLY_NN"):
        for metric_prefix, sub_df in [("score_all", df_img), ("pix_ap_def", df_def)]:
            col1, col2 = f"{metric_prefix.split('_all')[0].split('_def')[0]}_{'D_RELIABILITY_BALANCED'}", f"{metric_prefix.split('_all')[0].split('_def')[0]}_{comp}"
            diffs_by_cat = {cat: (sub_df[sub_df["category"] == cat][col1] - sub_df[sub_df["category"] == cat][col2]).to_numpy() for cat in PILOT_CATS}
            macro_obs = float(np.mean([v.mean() for v in diffs_by_cat.values()]))
            boots = np.zeros(2000, dtype=np.float64)
            for cat, arr in diffs_by_cat.items():
                idx = rng.integers(0, len(arr), size=(2000, len(arr)))
                boots += arr[idx].mean(axis=1) / len(PILOT_CATS)
            lo, hi = np.percentile(boots, [2.5, 97.5])
            wins = sum(1 for v in diffs_by_cat.values() if v.mean() > 1e-6)
            losses = sum(1 for v in diffs_by_cat.values() if v.mean() < -1e-6)
            paired_rows.append({
                "comparator": comp, "metric": metric_prefix,
                "macro_diff": round(macro_obs, 6), "ci_low": round(float(lo), 6), "ci_high": round(float(hi), 6),
                "cat_wins": wins, "cat_losses": losses,
            })
            boot_out[f"{comp}_{metric_prefix}"] = {"macro_diff": macro_obs, "ci": [float(lo), float(hi)], "per_cat": {c: float(v.mean()) for c, v in diffs_by_cat.items()}}
    pd.DataFrame(paired_rows).to_csv(DOCS_DIR / "paired_model_differences.csv", index=False)
    (DOCS_DIR / "bootstrap_uncertainty.json").write_text(json.dumps(boot_out, indent=2), encoding="utf-8")

    # 10 Publication-quality figures
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(df_comp["arm"], df_comp["macro_image_auroc"], color="#1f77b4"); ax.set_ylim(0.5, 1.0); ax.set_title("Fig 1: Macro Image AUROC Across 5 AD1 Products"); plt.xticks(rotation=25, ha="right"); fig.tight_layout(); fig.savefig(FIG_DIR / "fig_01_model_comparison_auroc.png", dpi=140); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.scatter(df_comp["pooled_fpr"], df_comp["pooled_recall"], s=80)
    for _, r in df_comp.iterrows(): ax.annotate(r["arm"], (r["pooled_fpr"], r["pooled_recall"]), fontsize=7)
    ax.axhline(0.90, color="green", linestyle="--"); ax.axvline(0.05, color="red", linestyle="--"); ax.set_xlabel("Pooled Normal FPR"); ax.set_ylabel("Pooled Recall"); ax.set_title("Fig 2: Frozen-Threshold Recall vs FPR"); fig.tight_layout(); fig.savefig(FIG_DIR / "fig_02_recall_vs_fpr.png", dpi=140); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.2))
    df_p = pd.DataFrame(paired_rows); df_p_ap = df_p[df_p["metric"] == "pix_ap_def"]
    ax.barh(df_p_ap["comparator"], df_p_ap["macro_diff"], xerr=[df_p_ap["macro_diff"] - df_p_ap["ci_low"], df_p_ap["ci_high"] - df_p_ap["macro_diff"]], color="#2ca02c"); ax.axvline(0, color="black"); ax.set_title("Fig 3-4: Paired Per-Image Pixel AP Diffs (D_REL - Comparator)"); fig.tight_layout(); fig.savefig(FIG_DIR / "fig_03_04_paired_diffs.png", dpi=140); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    df_sz = pd.DataFrame(size_rows)
    piv_sz = df_sz.pivot(index="arm", columns="size_bin", values="per_image_pixel_ap")[["tiny", "small", "medium_large"]]
    piv_sz.plot(kind="bar", ax=ax); ax.set_title("Fig 5: Size-Stratified Per-Image Pixel AP (Real AD1 Defects)"); plt.xticks(rotation=25, ha="right"); fig.tight_layout(); fig.savefig(FIG_DIR / "fig_05_size_stratified.png", dpi=140); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.2))
    df_br = pd.DataFrame(branch_rows)
    df_br.groupby("size_bin")[["alpha_in_mask", "alpha_out_mask"]].mean().plot(kind="bar", ax=ax); ax.set_ylim(0, 1); ax.set_title("Fig 6: Real-Defect Scale-2 Gate Weight Inside vs Outside Mask"); fig.tight_layout(); fig.savefig(FIG_DIR / "fig_06_branch_selection.png", dpi=140); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.2))
    d_cat = df_cat[df_cat["arm"] == "D_RELIABILITY_BALANCED"]
    ax.bar(d_cat["category"], d_cat["fpr"], color="#ff7f0e"); ax.axhline(0.05, color="red", linestyle="--"); ax.set_title("Fig 7: Observed Normal FPR Under 0.95 Calib Threshold (D_REL)"); fig.tight_layout(); fig.savefig(FIG_DIR / "fig_07_calib_vs_fpr.png", dpi=140); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.bar(df_comp["arm"], df_comp["macro_aupro_0_05"], color="#9467bd"); ax.set_title("Fig 8: Exact Macro AUPRO@0.05 Across Real AD1 Products"); plt.xticks(rotation=25, ha="right"); fig.tight_layout(); fig.savefig(FIG_DIR / "fig_08_aupro_05.png", dpi=140); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.bar(df_comp["arm"], df_comp["macro_pooled_pixel_ap"], color="#17becf"); ax.set_title("Fig 9-10: Macro Pooled Pixel AP (With Clean) Across Arms"); plt.xticks(rotation=25, ha="right"); fig.tight_layout(); fig.savefig(FIG_DIR / "fig_09_10_pooled_ap.png", dpi=140); plt.close(fig)

    print(f"Phase 8B analysis complete in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()

