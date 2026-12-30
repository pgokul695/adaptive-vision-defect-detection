"""Phase 8D: CPU-only calibration, N0/S0 reproduction check, and native-resolution factorial evaluation."""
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
CACHE_DIR = ROOT / "runs/phase8d/cache"
SCRATCH_DIR = ROOT / "runs/phase8d/scratch"
DOCS_8D = ROOT / "docs/phase8d"
OUT_8B2 = ROOT / "runs/phase8b2/stage_outputs"

CATS = ["screw", "cable", "grid", "capsule", "wood"]
NORMS = ["N0", "N1", "N2"]
GATES = ["G0", "G1"]
SCORERS = ["S0", "S1"]


def _transform_branch(
    d_arr: np.ndarray,
    norm_mode: str,
    stats_b: Dict[str, Any],
    sorted_ref: np.ndarray,
) -> Tuple[np.ndarray, float]:
    if norm_mode == "N0":
        return d_arr.astype(np.float32), 0.0
    if norm_mode == "N1":
        z = np.maximum(0.0, (d_arr - float(stats_b["median"])) / float(stats_b["mad_denom"]))
        return (z / float(stats_b["n1_train_mean_scale"])).astype(np.float32), 0.0
    if norm_mode == "N2":
        flat = d_arr.ravel()
        n_tot = len(sorted_ref)
        idx_ge = np.searchsorted(sorted_ref, flat, side="left")
        cnt_ge = n_tot - idx_ge
        sat_frac = float((cnt_ge == 0).mean())
        p_val = (1.0 + cnt_ge) / (n_tot + 1.0)
        ev = (-np.log(p_val) / float(stats_b["n2_train_mean_scale"])).reshape(d_arr.shape).astype(np.float32)
        return ev, sat_frac
    raise ValueError(norm_mode)


def _score_map(m448: np.ndarray, scorer: str) -> float:
    if scorer == "S0":
        return float(m448.max())
    flat = m448.ravel()
    return float(np.sort(flat)[-2008:].mean())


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
    DOCS_8D.mkdir(parents=True, exist_ok=True)
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)

    p1 = json.loads((ROOT / "model/data/manifests/v1/p1_one_class_mvtec_ad1.json").read_text())
    manifest_by_sid = {str(s["sample_id"]): s for s in p1["samples"]}
    calib_lock_8b = json.loads((ROOT / "docs/phase8b/calibration_lock.json").read_text())
    calib_scores_8b = json.loads((ROOT / "docs/phase8b/calibration_scores.json").read_text())
    d_global_mean = float(calib_lock_8b["d_global_mean_full_precision"])

    # 1. Reproduction check & Calibration of all 12 configs on calib_nominal
    calib_thresholds: Dict[str, Dict[str, float]] = {c: {} for c in CATS}
    repro_checks: List[Dict[str, Any]] = []

    for cat in CATS:
        cal_npz = np.load(CACHE_DIR / cat / "calib_and_norm.npz", allow_pickle=True)
        nstats = json.loads((CACHE_DIR / cat / "norm_stats.json").read_text())
        m013_c = cal_npz["m013_cal"]
        dc2_c = cal_npz["dc2_cal"]
        dv2_c = cal_npz["dv2_cal"]
        al_c = cal_npz["al_cal"]
        s_cnn = cal_npz["sorted_cnn_tr"]
        s_swin = cal_npz["sorted_swin_tr"]

        for nm in NORMS:
            dc_t, _ = _transform_branch(dc2_c, nm, nstats["cnn"], s_cnn)
            dv_t, _ = _transform_branch(dv2_c, nm, nstats["swin"], s_swin)
            for gt in GATES:
                al_use = np.full_like(al_c, d_global_mean) if gt == "G0" else al_c
                s2_28 = al_use * dc_t + (1.0 - al_use) * dv_t
                maps_cal = np.stack([
                    m013_c[i] + 0.25 * cv2.resize(s2_28[i], (448, 448), interpolation=cv2.INTER_LINEAR)
                    for i in range(len(m013_c))
                ], axis=0)
                for sc in SCORERS:
                    cfg = f"{nm}_{gt}_{sc}"
                    sc_vals = [_score_map(maps_cal[i], sc) for i in range(len(maps_cal))]
                    th = float(np.quantile(sc_vals, 0.95, method="linear"))
                    calib_thresholds[cat][cfg] = th
                    if cfg in ("N0_G0_S0", "N0_G1_S0"):
                        arm_name = "D_MEAN_S2" if gt == "G0" else "D_RELIABILITY_BALANCED"
                        ref_sc = np.array(calib_scores_8b[cat][arm_name], dtype=np.float64)
                        repro_checks.append({
                            "split": "calib_nominal",
                            "category": cat,
                            "config": cfg,
                            "max_score_diff": float(np.max(np.abs(np.array(sc_vals) - ref_sc))),
                            "threshold_diff": abs(th - float(calib_lock_8b["thresholds"][cat][arm_name])),
                        })

    (DOCS_8D / "calibration_thresholds.json").write_text(json.dumps(calib_thresholds, indent=2), encoding="utf-8")

    # 2. Evaluate test_final (599 images) across all 12 configs + 6 unique maps native localization
    per_prod_rows = []
    per_img_records = []
    tail_sat_rows = []
    scale_mag_rows = []

    for cat in CATS:
        cal_npz = np.load(CACHE_DIR / cat / "calib_and_norm.npz", allow_pickle=True)
        nstats = json.loads((CACHE_DIR / cat / "norm_stats.json").read_text())
        s_cnn = cal_npz["sorted_cnn_tr"]
        s_swin = cal_npz["sorted_swin_tr"]

        with np.load(PRED_DIR / f"{cat}_predictions.npz", allow_pickle=True) as npz:
            sids = [str(x) for x in npz["sample_id"].tolist()]
            y = npz["is_anomalous"].astype(np.int32)
            b1_arch = npz["map448_B1_SWIN_ONLY_NN"]
            dc2_t = npz["d_cnn_s2_28x28"]
            dv2_t = npz["d_swin_s2_28x28"]
            al_t = npz["d_alpha_28x28"]
            dm_arch = npz["map448_D_MEAN_S2"]
            dr_arch = npz["map448_D_RELIABILITY_BALANCED"]
            sc_dm_arch = npz["score_D_MEAN_S2"]
            sc_dr_arch = npz["score_D_RELIABILITY_BALANCED"]

        n = len(sids)
        m013_t = np.stack([
            b1_arch[i] - 0.25 * cv2.resize(dv2_t[i], (448, 448), interpolation=cv2.INTER_LINEAR)
            for i in range(n)
        ], axis=0)

        # Load native masks once per category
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

        # Tail saturation stats under N2
        sbins_arr = np.array(sbins)
        for grp_lbl, mask_g in [("normal", y == 0), ("all_defects", y == 1), ("tiny_defects", sbins_arr == "tiny")]:
            if not mask_g.any():
                continue
            _, sat_c = _transform_branch(dc2_t[mask_g], "N2", nstats["cnn"], s_cnn)
            _, sat_v = _transform_branch(dv2_t[mask_g], "N2", nstats["swin"], s_swin)
            tail_sat_rows.append({
                "category": cat,
                "population": grp_lbl,
                "n_images": int(mask_g.sum()),
                "cnn_sat_frac": round(sat_c, 6),
                "swin_sat_frac": round(sat_v, 6),
            })

        # Compute 6 unique maps
        cat_img_dict = {sids[i]: {"category": cat, "sample_id": sids[i], "is_anomalous": int(y[i]), "size_bin": sbins[i]} for i in range(n)}
        for nm in NORMS:
            dc_n, _ = _transform_branch(dc2_t, nm, nstats["cnn"], s_cnn)
            dv_n, _ = _transform_branch(dv2_t, nm, nstats["swin"], s_swin)
            for gt in GATES:
                al_use = np.full_like(al_t, d_global_mean) if gt == "G0" else al_t
                s2_28 = al_use * dc_n + (1.0 - al_use) * dv_n
                maps_448 = np.stack([
                    m013_t[i] + 0.25 * cv2.resize(s2_28[i], (448, 448), interpolation=cv2.INTER_LINEAR)
                    for i in range(n)
                ], axis=0)

                # Scale magnitude comparison on normal test images
                if (y == 0).any():
                    scale_mag_rows.append({
                        "category": cat, "norm": nm, "gate": gt,
                        "mean_m013_norm": round(float(m013_t[y == 0].mean()), 4),
                        "mean_025_s2_norm": round(float(0.25 * s2_28[y == 0].mean()), 4),
                        "s2_share_of_total_norm": round(float((0.25 * s2_28[y == 0].mean()) / max(1e-8, float(maps_448[y == 0].mean()))), 4),
                    })

                # Verify N0 reproduction vs archived test_final
                if nm == "N0":
                    arch_m = dm_arch if gt == "G0" else dr_arch
                    arch_s = sc_dm_arch if gt == "G0" else sc_dr_arch
                    rec_s = np.array([float(maps_448[i].max()) for i in range(n)])
                    repro_checks.append({
                        "split": "test_final",
                        "category": cat,
                        "config": f"N0_{gt}_S0",
                        "max_map_diff": float(np.max(np.abs(maps_448 - arch_m))),
                        "max_score_diff": float(np.max(np.abs(rec_s - arch_s))),
                    })

                # Native localization (reuse Phase 8B.2 for N0; run Phase 8B.2 exact bounded scorer for N1/N2)
                if nm == "N0":
                    arm_8b = "D_MEAN_S2" if gt == "G0" else "D_RELIABILITY_BALANCED"
                    b2_pair = json.loads((OUT_8B2 / f"pair_{cat}_{arm_8b}.json").read_text())
                    b2_sc = json.loads((OUT_8B2 / f"stage_c_native_{cat}.json").read_text())
                    pooled_ap = float(b2_pair["c_native_pooled_pixel_ap"])
                    pooled_auc = float(b2_pair["c_native_pooled_pixel_auroc"])
                    aupro_05 = float(b2_pair["c_native_aupro_0_05"])
                    for r_sc in b2_sc["per_img_rows"]:
                        if r_sc["is_anomalous"] == 1:
                            cat_img_dict[r_sc["sample_id"]][f"pix_ap_{nm}_{gt}"] = float(r_sc[f"pix_ap_nat_{arm_8b}"])
                else:
                    def _nat_gen():
                        for i in range(n):
                            oh, ow = orig_dims[i]
                            yield cv2.resize(maps_448[i], (ow, oh), interpolation=cv2.INTER_LINEAR), nat_masks[i]

                    pooled_ap, pooled_auc = compute_exact_bounded_pixel_ap_auroc(_nat_gen(), SCRATCH_DIR)
                    aupro_05 = compute_bounded_aupro(_nat_gen(), max_fpr=0.05, temp_root=SCRATCH_DIR)["aupro"]
                    for i in range(n):
                        if y[i] == 1 and nat_masks[i].any():
                            oh, ow = orig_dims[i]
                            m_nat_i = cv2.resize(maps_448[i], (ow, oh), interpolation=cv2.INTER_LINEAR)
                            ap_i, _ = compute_exact_bounded_pixel_ap_auroc([(m_nat_i, nat_masks[i])], SCRATCH_DIR)
                            cat_img_dict[sids[i]][f"pix_ap_{nm}_{gt}"] = ap_i

                def_aps = [cat_img_dict[sids[i]][f"pix_ap_{nm}_{gt}"] for i in range(n) if y[i] == 1]
                tiny_aps = [cat_img_dict[sids[i]][f"pix_ap_{nm}_{gt}"] for i in range(n) if sbins[i] == "tiny"]
                per_img_ap = float(np.mean(def_aps))
                tiny_ap = float(np.mean(tiny_aps)) if tiny_aps else None

                for sc in SCORERS:
                    cfg = f"{nm}_{gt}_{sc}"
                    sc_vals = np.array([_score_map(maps_448[i], sc) for i in range(n)], dtype=np.float64)
                    th = calib_thresholds[cat][cfg]
                    pred = (sc_vals >= th).astype(np.int32)
                    tp = int(((pred == 1) & (y == 1)).sum())
                    fn = int(((pred == 0) & (y == 1)).sum())
                    fp = int(((pred == 1) & (y == 0)).sum())
                    tn = int(((pred == 0) & (y == 0)).sum())
                    for i in range(n):
                        cat_img_dict[sids[i]][f"score_{cfg}"] = float(sc_vals[i])
                    per_prod_rows.append({
                        "category": cat,
                        "config": cfg,
                        "norm": nm,
                        "gate": gt,
                        "scorer": sc,
                        "threshold": th,
                        "n_def": int((y == 1).sum()),
                        "n_norm": int((y == 0).sum()),
                        "tp": tp, "fn": fn, "fp": fp, "tn": tn,
                        "recall": tp / max(1, tp + fn),
                        "fpr": fp / max(1, fp + tn),
                        "image_auroc": float(roc_auc_score(y, sc_vals)),
                        "image_ap": float(average_precision_score(y, sc_vals)),
                        "retro_recall_5pct_fpr": _retro_recall_5pct(y, sc_vals),
                        "native_pooled_pixel_ap": pooled_ap,
                        "native_pooled_pixel_auroc": pooled_auc,
                        "native_per_image_pixel_ap": per_img_ap,
                        "native_tiny_pixel_ap": tiny_ap,
                        "native_aupro_0_05": aupro_05,
                    })
        per_img_records.extend(cat_img_dict.values())
        print(f"EVAL COMPLETE {cat} (elapsed={(time.perf_counter()-t0)/60.0:.2f}m)", flush=True)

    (DOCS_8D / "reproduction_checks.json").write_text(json.dumps(repro_checks, indent=2), encoding="utf-8")
    df_prod = pd.DataFrame(per_prod_rows)
    df_prod.to_csv(DOCS_8D / "factorial_per_product_results.csv", index=False)
    pd.DataFrame(tail_sat_rows).to_csv(DOCS_8D / "tail_saturation_analysis.csv", index=False)
    pd.DataFrame(scale_mag_rows).to_csv(DOCS_8D / "scale_magnitude_audit.csv", index=False)

    # 3. Macro/Pooled 12-config summary
    macro_rows = []
    for cfg in [f"{n}_{g}_{s}" for n in NORMS for g in GATES for s in SCORERS]:
        sub = df_prod[df_prod["config"] == cfg]
        tp = int(sub["tp"].sum())
        fn = int(sub["fn"].sum())
        fp = int(sub["fp"].sum())
        tn = int(sub["tn"].sum())
        macro_rows.append({
            "config": cfg,
            "norm": sub["norm"].iloc[0],
            "gate": sub["gate"].iloc[0],
            "scorer": sub["scorer"].iloc[0],
            "pooled_tp": tp, "pooled_fn": fn, "pooled_fp": fp, "pooled_tn": tn,
            "pooled_recall": tp / (tp + fn),
            "pooled_fpr": fp / (fp + tn),
            "macro_recall": float(sub["recall"].mean()),
            "macro_fpr": float(sub["fpr"].mean()),
            "macro_image_auroc": float(sub["image_auroc"].mean()),
            "macro_image_ap": float(sub["image_ap"].mean()),
            "macro_retro_recall_5pct_fpr": float(sub["retro_recall_5pct_fpr"].mean()),
            "macro_native_pooled_pixel_ap": float(sub["native_pooled_pixel_ap"].mean()),
            "macro_native_per_image_pixel_ap": float(sub["native_per_image_pixel_ap"].mean()),
            "macro_native_tiny_pixel_ap": float(sub["native_tiny_pixel_ap"].mean()),
            "macro_native_aupro_0_05": float(sub["native_aupro_0_05"].mean()),
        })
    pd.DataFrame(macro_rows).to_csv(DOCS_8D / "factorial_summary.csv", index=False)

    # 4. Paired effects with 2,000 within-category bootstrap CIs
    df_img = pd.DataFrame(per_img_records)
    df_def = df_img[df_img["is_anomalous"] == 1].copy()
    cats_def = df_def["category"].to_numpy()

    comparisons = [
        ("PRIMARY: N2_G1_S1 - N2_G0_S1", "N2_G1_S1", "N2_G0_S1"),
        ("N1_G1_S1 - N1_G0_S1", "N1_G1_S1", "N1_G0_S1"),
        ("N0_G1_S1 - N0_G0_S1", "N0_G1_S1", "N0_G0_S1"),
        ("N0_G1_S0 - N0_G0_S0", "N0_G1_S0", "N0_G0_S0"),
        ("S1_EFFECT: N0_G0_S1 - N0_G0_S0", "N0_G0_S1", "N0_G0_S0"),
        ("N1_ON_G0: N1_G0_S1 - N0_G0_S1", "N1_G0_S1", "N0_G0_S1"),
        ("N2_ON_G0: N2_G0_S1 - N0_G0_S1", "N2_G0_S1", "N0_G0_S1"),
    ]
    paired_rows = []
    for label, ca, cb in comparisons:
        nma, gta, _ = ca.split("_")
        nmb, gtb, _ = cb.split("_")
        obs_ap, lo_ap, hi_ap = _bootstrap_ci(
            df_def[f"pix_ap_{nma}_{gta}"].to_numpy(dtype=np.float64),
            df_def[f"pix_ap_{nmb}_{gtb}"].to_numpy(dtype=np.float64),
            cats_def,
        )
        sa = df_prod[df_prod["config"] == ca].set_index("category")
        sb = df_prod[df_prod["config"] == cb].set_index("category")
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
    pd.DataFrame(paired_rows).to_csv(DOCS_8D / "paired_effects.csv", index=False)
    print(f"PHASE 8D COMPLETE in {(time.perf_counter()-t0)/60.0:.2f}m, peak_rss={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024.0:.1f}MB")


if __name__ == "__main__":
    main()

