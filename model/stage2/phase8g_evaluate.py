"""Phase 8G: Calibrate and evaluate G0, G1, G2, G3 with native localization and 2,000-rep paired bootstrap."""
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
CACHE_8E = ROOT / "runs/phase8e/cache"
CACHE_8G = ROOT / "runs/phase8g/cache"
SCRATCH_8G = ROOT / "runs/phase8g/scratch"
DOCS_8G = ROOT / "docs/phase8g"

CATS = ["screw", "cable", "grid", "capsule", "wood"]
ARMS_NEW = ["G1", "G2", "G3"]


def _n2_apply(d_arr: np.ndarray, sorted_ref: np.ndarray, n2_scale: float) -> np.ndarray:
    flat = d_arr.ravel()
    n_tot = len(sorted_ref)
    idx_ge = np.searchsorted(sorted_ref, flat, side="left")
    return (-np.log((1.0 + (n_tot - idx_ge)) / (n_tot + 1.0)) / n2_scale).reshape(d_arr.shape).astype(np.float32)


def _s1_score(m448: np.ndarray) -> float:
    return float(np.sort(m448.ravel())[-2008:].mean())


def _retro_recall_5pct(y: np.ndarray, sc: np.ndarray) -> float:
    neg, pos = sc[y == 0], sc[y == 1]
    max_fa = int(math.floor(0.05 * len(neg)))
    best = 0.0
    for th in np.sort(np.unique(sc))[::-1]:
        if int((neg >= th).sum()) <= max_fa:
            best = max(best, float((pos >= th).mean()))
    return best


def _assemble_448(s0: np.ndarray, s1: np.ndarray, s2: np.ndarray, s3: np.ndarray) -> np.ndarray:
    n = len(s0)
    out = np.zeros((n, 448, 448), dtype=np.float32)
    for i in range(n):
        out[i] = 0.25 * (
            cv2.resize(s0[i], (448, 448), interpolation=cv2.INTER_LINEAR)
            + cv2.resize(s1[i], (448, 448), interpolation=cv2.INTER_LINEAR)
            + cv2.resize(s2[i], (448, 448), interpolation=cv2.INTER_LINEAR)
            + cv2.resize(s3[i], (448, 448), interpolation=cv2.INTER_LINEAR)
        )
    return out


def main() -> None:
    t0 = time.perf_counter()
    DOCS_8G.mkdir(parents=True, exist_ok=True)
    SCRATCH_8G.mkdir(parents=True, exist_ok=True)

    p1 = json.loads((ROOT / "model/data/manifests/v1/p1_one_class_mvtec_ad1.json").read_text())
    manifest_by_sid = {str(s["sample_id"]): s for s in p1["samples"]}

    # Load G0 (V-T) from Phase 8E
    df_8e_prod = pd.read_csv(ROOT / "docs/phase8e/per_product_results.csv")
    df_8e_g0 = df_8e_prod[df_8e_prod["arm"] == "V-T"].copy()
    df_8e_g0["arm"] = "G0"
    cal_8e = json.loads((ROOT / "docs/phase8e/calibration_thresholds.json").read_text())["thresholds"]

    # Calibrate G1, G2, G3 on calib_nominal
    calib_thresholds: Dict[str, Dict[str, float]] = {c: {"G0": float(cal_8e[c]["V-T"])} for c in CATS}
    for cat in CATS:
        c8e = np.load(CACHE_8E / cat / "dino_bank_and_splits.npz", allow_pickle=True)
        cal_8g = np.load(CACHE_8G / cat / "cal_n2_maps.npz", allow_pickle=True)
        s2_c = _n2_apply(c8e["dv2_cal"], c8e["sorted_dino_tr"], float(c8e["n2_scale"][0]))

        maps_by_arm = {
            "G1": _assemble_448(cal_8g["b11_s0"], cal_8g["b11_s1"], s2_c, cal_8g["b11_s3"]),
            "G2": _assemble_448(cal_8g["b3_s0"], cal_8g["b6_s1"], s2_c, cal_8g["b9_s3"]),
            "G3": _assemble_448(cal_8g["cnn_s0"], cal_8g["b6_s1"], s2_c, cal_8g["b9_s3"]),
        }
        for arm in ARMS_NEW:
            sc_c = [_s1_score(maps_by_arm[arm][i]) for i in range(len(s2_c))]
            calib_thresholds[cat][arm] = float(np.quantile(sc_c, 0.95, method="linear"))

    (DOCS_8G / "calibration_thresholds.json").write_text(json.dumps(calib_thresholds, indent=2), encoding="utf-8")

    # Evaluate test_final
    per_prod_rows = df_8e_g0.to_dict("records")
    per_img_records = []

    for cat in CATS:
        c8e = np.load(CACHE_8E / cat / "dino_bank_and_splits.npz", allow_pickle=True)
        test_8g = np.load(CACHE_8G / cat / "test_n2_maps.npz", allow_pickle=True)
        with np.load(PRED_DIR / f"{cat}_predictions.npz", allow_pickle=True) as npz:
            sids = [str(x) for x in npz["sample_id"].tolist()]
            y = npz["is_anomalous"].astype(np.int32)
            b1_arch = npz["map448_B1_SWIN_ONLY_NN"]
            dv2_arch = npz["d_swin_s2_28x28"]

        n = len(sids)
        s2_t = _n2_apply(c8e["dv2_test"], c8e["sorted_dino_tr"], float(c8e["n2_scale"][0]))
        m013_t = np.stack([b1_arch[i] - 0.25 * cv2.resize(dv2_arch[i], (448, 448), interpolation=cv2.INTER_LINEAR) for i in range(n)], axis=0)
        g0_maps = np.stack([m013_t[i] + 0.25 * cv2.resize(s2_t[i], (448, 448), interpolation=cv2.INTER_LINEAR) for i in range(n)], axis=0)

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

        maps_all = {
            "G0": g0_maps,
            "G1": _assemble_448(test_8g["b11_s0"], test_8g["b11_s1"], s2_t, test_8g["b11_s3"]),
            "G2": _assemble_448(test_8g["b3_s0"], test_8g["b6_s1"], s2_t, test_8g["b9_s3"]),
            "G3": _assemble_448(test_8g["cnn_s0"], test_8g["b6_s1"], s2_t, test_8g["b9_s3"]),
        }

        cat_img = {sids[i]: {"category": cat, "sample_id": sids[i], "is_anomalous": int(y[i]), "size_bin": sbins[i]} for i in range(n)}
        # Score G0 per-image AP & scores for paired bootstrap (reuse pooled/aupro from df_8e_g0)
        for arm in ["G0", "G1", "G2", "G3"]:
            m_arr = maps_all[arm]
            sc_vals = np.array([_s1_score(m_arr[i]) for i in range(n)], dtype=np.float64)
            th = calib_thresholds[cat][arm]
            pred = (sc_vals >= th).astype(np.int32)
            for i in range(n):
                cat_img[sids[i]][f"score_{arm}"] = float(sc_vals[i])
                cat_img[sids[i]][f"pred_{arm}"] = int(pred[i])
                if y[i] == 1 and nat_masks[i].any():
                    oh, ow = orig_dims[i]
                    m_nat_i = cv2.resize(m_arr[i], (ow, oh), interpolation=cv2.INTER_LINEAR)
                    ap_i, _ = compute_exact_bounded_pixel_ap_auroc([(m_nat_i, nat_masks[i])], SCRATCH_8G)
                    cat_img[sids[i]][f"pix_ap_{arm}"] = ap_i

            if arm != "G0":
                tp = int(((pred == 1) & (y == 1)).sum())
                fn = int(((pred == 0) & (y == 1)).sum())
                fp = int(((pred == 1) & (y == 0)).sum())
                tn = int(((pred == 0) & (y == 0)).sum())

                def _nat_gen():
                    for i in range(n):
                        oh, ow = orig_dims[i]
                        yield cv2.resize(m_arr[i], (ow, oh), interpolation=cv2.INTER_LINEAR), nat_masks[i]

                pooled_ap, pooled_auc = compute_exact_bounded_pixel_ap_auroc(_nat_gen(), SCRATCH_8G)
                aupro_05 = compute_bounded_aupro(_nat_gen(), max_fpr=0.05, temp_root=SCRATCH_8G)["aupro"]
                def_aps = [cat_img[sids[i]][f"pix_ap_{arm}"] for i in range(n) if y[i] == 1]
                tiny_aps = [cat_img[sids[i]][f"pix_ap_{arm}"] for i in range(n) if sbins[i] == "tiny"]
                per_prod_rows.append({
                    "category": cat, "arm": arm, "threshold": th,
                    "n_def": int((y == 1).sum()), "n_norm": int((y == 0).sum()),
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
    df_prod.to_csv(DOCS_8G / "per_product_results.csv", index=False)

    # Aggregate 4-arm summary
    sum_rows = []
    for arm in ["G0", "G1", "G2", "G3"]:
        sub = df_prod[df_prod["arm"] == arm]
        tp, fn, fp, tn = int(sub["tp"].sum()), int(sub["fn"].sum()), int(sub["fp"].sum()), int(sub["tn"].sum())
        sum_rows.append({
            "arm": arm,
            "pooled_tp": tp, "pooled_fn": fn, "pooled_fp": fp, "pooled_tn": tn,
            "pooled_recall": tp / (tp + fn), "pooled_fpr": fp / (fp + tn),
            "reaches_394_and_fp_le_8": bool(tp >= 394 and fp <= 8),
            "macro_image_auroc": float(sub["image_auroc"].mean()),
            "macro_image_ap": float(sub["image_ap"].mean()),
            "macro_retro_recall_5pct_fpr": float(sub["retro_recall_5pct_fpr"].mean()),
            "macro_native_pooled_pixel_ap": float(sub["native_pooled_pixel_ap"].mean()),
            "macro_native_per_image_pixel_ap": float(sub["native_per_image_pixel_ap"].mean()),
            "macro_native_tiny_pixel_ap": float(sub["native_tiny_pixel_ap"].mean()),
            "macro_native_aupro_0_05": float(sub["native_aupro_0_05"].mean()),
        })
    pd.DataFrame(sum_rows).to_csv(DOCS_8G / "aggregate_results.csv", index=False)

    # Paired comparisons & 2,000-rep bootstrap
    df_img = pd.DataFrame(per_img_records)
    rng = np.random.Generator(np.random.PCG64(2026))
    paired_rows = []
    for label, a_arm, b_arm in [("PRIMARY: G2 - G0", "G2", "G0"), ("G1 - G0", "G1", "G0"), ("G2 - G1", "G2", "G1"), ("G3 - G2", "G3", "G2")]:
        b_auc, b_ap, b_rec, b_fpr = [], [], [], []
        for _ in range(2000):
            c_auc, c_ap = [], []
            tp_a = tp_b = fp_a = fp_b = 0
            for c in CATS:
                sub = df_img[df_img["category"] == c]
                sub_d = sub[sub["is_anomalous"] == 1]
                sub_n = sub[sub["is_anomalous"] == 0]
                pk_d = rng.integers(0, len(sub_d), size=len(sub_d))
                pk_n = rng.integers(0, len(sub_n), size=len(sub_n))
                y_b = np.concatenate([np.ones(len(sub_d)), np.zeros(len(sub_n))])
                sa = np.concatenate([sub_d[f"score_{a_arm}"].to_numpy()[pk_d], sub_n[f"score_{a_arm}"].to_numpy()[pk_n]])
                sb = np.concatenate([sub_d[f"score_{b_arm}"].to_numpy()[pk_d], sub_n[f"score_{b_arm}"].to_numpy()[pk_n]])
                c_auc.append(float(roc_auc_score(y_b, sa) - roc_auc_score(y_b, sb)))
                c_ap.append(float((sub_d[f"pix_ap_{a_arm}"].to_numpy()[pk_d] - sub_d[f"pix_ap_{b_arm}"].to_numpy()[pk_d]).mean()))
                tp_a += int(sub_d[f"pred_{a_arm}"].to_numpy()[pk_d].sum())
                tp_b += int(sub_d[f"pred_{b_arm}"].to_numpy()[pk_d].sum())
                fp_a += int(sub_n[f"pred_{a_arm}"].to_numpy()[pk_n].sum())
                fp_b += int(sub_n[f"pred_{b_arm}"].to_numpy()[pk_n].sum())
            b_auc.append(np.mean(c_auc)); b_ap.append(np.mean(c_ap))
            b_rec.append((tp_a - tp_b) / 437.0); b_fpr.append((fp_a - fp_b) / 162.0)

        sa_p = df_prod[df_prod["arm"] == a_arm].set_index("category")
        sb_p = df_prod[df_prod["arm"] == b_arm].set_index("category")
        df_d = df_img[df_img["is_anomalous"] == 1]
        df_n = df_img[df_img["is_anomalous"] == 0]
        paired_rows.append({
            "comparison": label,
            "macro_retro_rec_5pct_diff": round(float((sa_p["retro_recall_5pct_fpr"] - sb_p["retro_recall_5pct_fpr"]).mean()), 4),
            "macro_auroc_diff": round(float((sa_p["image_auroc"] - sb_p["image_auroc"]).mean()), 4),
            "macro_auroc_ci95": f"[{np.percentile(b_auc, 2.5):.4f}, {np.percentile(b_auc, 97.5):.4f}]",
            "macro_per_img_ap_diff": round(float((sa_p["native_per_image_pixel_ap"] - sb_p["native_per_image_pixel_ap"]).mean()), 4),
            "macro_per_img_ap_ci95": f"[{np.percentile(b_ap, 2.5):.4f}, {np.percentile(b_ap, 97.5):.4f}]",
            "macro_tiny_ap_diff": round(float((sa_p["native_tiny_pixel_ap"] - sb_p["native_tiny_pixel_ap"]).mean()), 4),
            "macro_aupro_0_05_diff": round(float((sa_p["native_aupro_0_05"] - sb_p["native_aupro_0_05"]).mean()), 4),
            "pooled_recall_diff": round(float((sa_p["tp"].sum() - sb_p["tp"].sum()) / 437.0), 4),
            "pooled_recall_ci95": f"[{np.percentile(b_rec, 2.5):.4f}, {np.percentile(b_rec, 97.5):.4f}]",
            "pooled_fpr_diff": round(float((sa_p["fp"].sum() - sb_p["fp"].sum()) / 162.0), 4),
            "pooled_fpr_ci95": f"[{np.percentile(b_fpr, 2.5):.4f}, {np.percentile(b_fpr, 97.5):.4f}]",
            "defects_recovered": int(((df_d[f"pred_{a_arm}"] == 1) & (df_d[f"pred_{b_arm}"] == 0)).sum()),
            "new_misses": int(((df_d[f"pred_{a_arm}"] == 0) & (df_d[f"pred_{b_arm}"] == 1)).sum()),
            "fp_removed": int(((df_n[f"pred_{a_arm}"] == 0) & (df_n[f"pred_{b_arm}"] == 1)).sum()),
            "fp_introduced": int(((df_n[f"pred_{a_arm}"] == 1) & (df_n[f"pred_{b_arm}"] == 0)).sum()),
        })
    pd.DataFrame(paired_rows).to_csv(DOCS_8G / "paired_comparisons.csv", index=False)
    print(f"PHASE 8G EVALUATION COMPLETE in {(time.perf_counter()-t0)/60.0:.2f}m, peak_rss={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024.0:.1f}MB")


if __name__ == "__main__":
    main()

