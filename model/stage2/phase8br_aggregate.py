"""Phase 8B-R Stage F-I: Aggregate Stage C & DE outputs into Phase 8B tables, bootstrap, figures, and gallery."""
from __future__ import annotations

import hashlib
import json
import resource
import time
from pathlib import Path
from typing import Any, Dict, List

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from model.stage2.phase7a_build import _direction, _strongest_region
from model.stage2.phase7b2c_hybrid import render_hybrid_local_prose

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
AD1_DIR = ROOT_DIR / "mvtec_anomaly_detection"
DOCS_DIR = ROOT_DIR / "docs/phase8b"
RUNS_DIR = ROOT_DIR / "runs/phase8b"
PRED_DIR = RUNS_DIR / "predictions"
STAGE_DIR = ROOT_DIR / "runs/phase8br/stage_outputs"
FIG_DIR = DOCS_DIR / "figures"
GAL_DIR = RUNS_DIR / "explanation_records"
PILOT_CATS = ["screw", "cable", "grid", "capsule", "wood"]
OBJ_CATS = {"screw", "cable", "capsule"}
TEX_CATS = {"grid", "wood"}
ALL_ARMS = [
    "B0_CNN_ONLY_NN", "B1_SWIN_ONLY_NN", "FIXED_0010_NN", "STATIC_BALANCED",
    "D_RELIABILITY_BALANCED", "D_MEAN_S2", "D_SHUFFLED_S2_LABEL_FREE", "P0_PATCH_NN",
]


def main() -> None:
    t0 = time.perf_counter()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    (GAL_DIR / "gallery_cards").mkdir(parents=True, exist_ok=True)

    p1 = json.loads((ROOT_DIR / "model/data/manifests/v1/p1_one_class_mvtec_ad1.json").read_text())
    manifest_by_sid = {str(s["sample_id"]): s for s in p1["samples"]}

    per_cat_rows, per_img_rows, branch_rows, iv_rows, op_rows = [], [], [], [], []
    pred_inv = {}
    gallery_records = []

    for cat in PILOT_CATS:
        sc = json.loads((STAGE_DIR / f"stage_c_{cat}.json").read_text())
        per_img_rows.extend(sc["per_img_rows"])
        branch_rows.extend(sc["branch_rows"])
        iv_rows.extend(sc["iv_rows"])
        df_c_imgs = pd.DataFrame(sc["per_img_rows"])

        pred_path = PRED_DIR / f"{cat}_predictions.npz"
        pred_inv[cat] = {
            "path": str(pred_path),
            "sha256": hashlib.sha256(pred_path.read_bytes()).hexdigest(),
            "size_bytes": pred_path.stat().st_size,
        }

        for arm in ALL_ARMS:
            de = json.loads((STAGE_DIR / f"stage_de_{cat}_{arm}.json").read_text())
            s_arm = sc["arm_scalars"][arm]
            df_def_c = df_c_imgs[df_c_imgs["is_anomalous"] == 1]
            per_img_ap = float(df_def_c[f"pix_ap_{arm}"].mean())
            peak_in_gt = float(df_def_c[f"peak_in_gt_{arm}"].mean())
            per_cat_rows.append({
                "category": cat, "arm": arm,
                **{k: (round(v, 6) if isinstance(v, float) else v) for k, v in s_arm.items()},
                "pooled_pixel_ap": round(float(de["pooled_pixel_ap"]), 6),
                "per_image_pixel_ap": round(per_img_ap, 6),
                "pooled_pixel_auroc": round(float(de["pooled_pixel_auroc"]), 6),
                "aupro_0_05": round(float(de["aupro_0_05"]), 6),
                "aupro_0_30": round(float(de["aupro_0_30"]), 6),
                "peak_in_gt_rate": round(peak_in_gt, 6),
            })
            op_rows.append({
                "category": cat, "arm": arm,
                "calib_threshold": round(float(s_arm["threshold"]), 6),
                "frozen_recall": round(float(s_arm["recall"]), 6),
                "frozen_fpr": round(float(s_arm["fpr"]), 6),
                "retro_recall_5pct": round(float(s_arm["recall_at_5pct_fpr"]), 6),
                "retro_fpr_5pct": round(float(s_arm["retro_fpr_5pct"]), 6),
            })

        # Lazy single-image gallery card (highest D_RELIABILITY_BALANCED defect per category)
        with np.load(pred_path, allow_pickle=True) as npz:
            y = npz["is_anomalous"].astype(np.int32)
            sids = [str(x) for x in npz["sample_id"].tolist()]
            def_idxs = np.where(y == 1)[0]
            best_i = int(def_idxs[np.argmax(npz["score_D_RELIABILITY_BALANCED"][def_idxs])])
            m_nat = npz["map448_D_RELIABILITY_BALANCED"][best_i].copy()
            al_best = npz["d_alpha_28x28"][best_i].copy()
            dc_best = npz["d_cnn_s2_28x28"][best_i].copy()
            dv_best = npz["d_swin_s2_28x28"][best_i].copy()
            sc_d = float(npz["score_D_RELIABILITY_BALANCED"][best_i])
            sc_m = float(npz["score_D_MEAN_S2"][best_i])
            sc_s = float(npz["score_D_SHUFFLED_S2_LABEL_FREE"][best_i])

        reg = _strongest_region(m_nat)
        x1, y1, x2, y2 = reg["bbox_xyxy"]
        pm = np.zeros((448, 448), dtype=bool); pm[y1 : y2 + 1, x1 : x2 + 1] = True
        al448 = cv2.resize(al_best, (448, 448), interpolation=cv2.INTER_LINEAR)
        cid = f"real_{cat}_{best_i:03d}"
        rec_xai = {
            "case_id": cid, "product": cat, "model_id": "D_RELIABILITY_BALANCED",
            "inference_evidence": {
                "anomaly_score": round(sc_d, 6),
                "score_rule": "max_over_448x448_4scale_fused_map_no_threshold_pass_fail",
                "strongest_region_orig_coords": reg,
                "scale2_branch_evidence": {
                    "d_cnn_s2_peak": round(float(dc_best.max()), 6), "d_swin_s2_peak": round(float(dv_best.max()), 6),
                    "d_cnn_s2_mean": round(float(dc_best.mean()), 6), "d_swin_s2_mean": round(float(dv_best.mean()), 6),
                },
                "gate_weights_summary": {
                    "alpha_convention": "1.0=CNN_at_scale2, 0.0=Swin_at_scale2",
                    "alpha_in_predicted_region_mean": round(float(al448[pm].mean()), 6),
                    "alpha_rest_of_image_mean": round(float(al448[~pm].mean()) if (~pm).any() else float(al448.mean()), 6),
                    "alpha_global_mean": round(float(al_best.mean()), 6),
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
        rec_m = manifest_by_sid[sids[best_i]]
        with Image.open(AD1_DIR / rec_m["image_path"]) as im:
            pil = im.convert("RGB").resize((448, 448))
        gt_m = cv2.resize((np.array(Image.open(AD1_DIR / rec_m["mask_path"]).convert("L")) > 0).astype(np.float32), (448, 448), interpolation=cv2.INTER_NEAREST) > 0.5
        fig, axes = plt.subplots(1, 4, figsize=(13, 3.3))
        axes[0].imshow(pil); axes[0].set_title(f"{cat} ({cid})\nscore={sc_d:.2f}"); axes[0].axis("off")
        axes[1].imshow(m_nat, cmap="inferno"); axes[1].set_title("D_REL Map"); axes[1].axis("off")
        axes[2].imshow(al_best, cmap="viridis", vmin=0, vmax=1); axes[2].set_title("Gate alpha_2"); axes[2].axis("off")
        axes[3].imshow(pil); axes[3].contour(gt_m, levels=[0.5], colors="lime", linewidths=1.2); axes[3].set_title("RETROSPECTIVE GT"); axes[3].axis("off")
        fig.tight_layout(); fig.savefig(GAL_DIR / "gallery_cards" / f"{cid}.png", dpi=130); plt.close(fig)

    (DOCS_DIR / "prediction_inventory.json").write_text(json.dumps(pred_inv, indent=2), encoding="utf-8")
    df_cat = pd.DataFrame(per_cat_rows)
    df_cat.to_csv(DOCS_DIR / "per_category_results.csv", index=False)
    pd.DataFrame(op_rows).to_csv(DOCS_DIR / "matched_operating_points.csv", index=False)
    pd.DataFrame(branch_rows).to_csv(DOCS_DIR / "branch_reliability_real_defects.csv", index=False)
    pd.DataFrame(iv_rows).to_csv(DOCS_DIR / "adaptive_intervention_effects.csv", index=False)
    (GAL_DIR / "gallery_explanations.json").write_text(json.dumps(gallery_records, indent=2), encoding="utf-8")

    # Model comparison summary
    df_img = pd.DataFrame(per_img_rows)
    comp_rows = []
    for arm in ALL_ARMS:
        sub_c = df_cat[df_cat["arm"] == arm]
        tp_p, tn_p, fp_p, fn_p = int(sub_c["tp"].sum()), int(sub_c["tn"].sum()), int(sub_c["fp"].sum()), int(sub_c["fn"].sum())
        rec_p, fpr_p = tp_p / (tp_p + fn_p), fp_p / (fp_p + tn_p)
        obj_c, tex_c = sub_c[sub_c["category"].isin(OBJ_CATS)], sub_c[sub_c["category"].isin(TEX_CATS)]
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
    size_rows = []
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

    # 2000-rep paired bootstrap (compact scalar arrays)
    rng = np.random.Generator(np.random.PCG64(202608))
    paired_rows, boot_out = [], {}
    for comp in ("D_MEAN_S2", "D_SHUFFLED_S2_LABEL_FREE", "STATIC_BALANCED", "FIXED_0010_NN", "B1_SWIN_ONLY_NN", "B0_CNN_ONLY_NN"):
        for metric_lbl, prefix, sub_df in [("score_all", "score", df_img), ("pix_ap_def", "pix_ap", df_def)]:
            col1, col2 = f"{prefix}_D_RELIABILITY_BALANCED", f"{prefix}_{comp}"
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
                "comparator": comp, "metric": metric_lbl,
                "macro_diff": round(macro_obs, 6), "ci_low": round(float(lo), 6), "ci_high": round(float(hi), 6),
                "cat_wins": wins, "cat_losses": losses,
            })
            boot_out[f"{comp}_{metric_lbl}"] = {"macro_diff": macro_obs, "ci": [float(lo), float(hi)], "per_cat": {c: float(v.mean()) for c, v in diffs_by_cat.items()}}
    pd.DataFrame(paired_rows).to_csv(DOCS_DIR / "paired_model_differences.csv", index=False)
    (DOCS_DIR / "bootstrap_uncertainty.json").write_text(json.dumps(boot_out, indent=2), encoding="utf-8")

    # Figures (closed individually)
    fig, ax = plt.subplots(figsize=(8, 4.5)); ax.bar(df_comp["arm"], df_comp["macro_image_auroc"], color="#1f77b4"); ax.set_ylim(0.5, 1.0); ax.set_title("Fig 1: Macro Image AUROC (5 AD1 Products)"); plt.xticks(rotation=25, ha="right"); fig.tight_layout(); fig.savefig(FIG_DIR / "fig_01_model_comparison_auroc.png", dpi=140); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4.5)); ax.scatter(df_comp["pooled_fpr"], df_comp["pooled_recall"], s=80)
    for _, r in df_comp.iterrows(): ax.annotate(r["arm"], (r["pooled_fpr"], r["pooled_recall"]), fontsize=7)
    ax.axhline(0.90, color="green", linestyle="--"); ax.axvline(0.05, color="red", linestyle="--"); ax.set_xlabel("Pooled Normal FPR"); ax.set_ylabel("Pooled Recall"); ax.set_title("Fig 2: Frozen-Threshold Recall vs FPR"); fig.tight_layout(); fig.savefig(FIG_DIR / "fig_02_recall_vs_fpr.png", dpi=140); plt.close(fig)
    df_p = pd.DataFrame(paired_rows); df_p_ap = df_p[df_p["metric"] == "pix_ap_def"]
    fig, ax = plt.subplots(figsize=(7, 4.2)); ax.barh(df_p_ap["comparator"], df_p_ap["macro_diff"], xerr=[df_p_ap["macro_diff"] - df_p_ap["ci_low"], df_p_ap["ci_high"] - df_p_ap["macro_diff"]], color="#2ca02c"); ax.axvline(0, color="black"); ax.set_title("Fig 3-4: Paired Per-Image Pixel AP Diffs (D_REL - Comparator)"); fig.tight_layout(); fig.savefig(FIG_DIR / "fig_03_04_paired_diffs.png", dpi=140); plt.close(fig)
    df_sz = pd.DataFrame(size_rows); piv_sz = df_sz.pivot(index="arm", columns="size_bin", values="per_image_pixel_ap")[["tiny", "small", "medium_large"]]
    fig, ax = plt.subplots(figsize=(8, 4.5)); piv_sz.plot(kind="bar", ax=ax); ax.set_title("Fig 5: Size-Stratified Per-Image Pixel AP (Real AD1 Defects)"); plt.xticks(rotation=25, ha="right"); fig.tight_layout(); fig.savefig(FIG_DIR / "fig_05_size_stratified.png", dpi=140); plt.close(fig)
    df_br = pd.DataFrame(branch_rows)
    fig, ax = plt.subplots(figsize=(7, 4.2)); df_br.groupby("size_bin")[["alpha_in_mask", "alpha_out_mask"]].mean().plot(kind="bar", ax=ax); ax.set_ylim(0, 1); ax.set_title("Fig 6: Real-Defect Scale-2 Gate Weight Inside vs Outside Mask"); fig.tight_layout(); fig.savefig(FIG_DIR / "fig_06_branch_selection.png", dpi=140); plt.close(fig)
    d_cat = df_cat[df_cat["arm"] == "D_RELIABILITY_BALANCED"]
    fig, ax = plt.subplots(figsize=(7, 4.2)); ax.bar(d_cat["category"], d_cat["fpr"], color="#ff7f0e"); ax.axhline(0.05, color="red", linestyle="--"); ax.set_title("Fig 7: Observed Normal FPR Under 0.95 Calib Threshold (D_REL)"); fig.tight_layout(); fig.savefig(FIG_DIR / "fig_07_calib_vs_fpr.png", dpi=140); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4.2)); ax.bar(df_comp["arm"], df_comp["macro_aupro_0_05"], color="#9467bd"); ax.set_title("Fig 8: Exact Macro AUPRO@0.05 Across Real AD1 Products"); plt.xticks(rotation=25, ha="right"); fig.tight_layout(); fig.savefig(FIG_DIR / "fig_08_aupro_05.png", dpi=140); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4.2)); ax.bar(df_comp["arm"], df_comp["macro_pooled_pixel_ap"], color="#17becf"); ax.set_title("Fig 9-10: Macro Pooled Pixel AP (With Clean) Across Arms"); plt.xticks(rotation=25, ha="right"); fig.tight_layout(); fig.savefig(FIG_DIR / "fig_09_10_pooled_ap.png", dpi=140); plt.close(fig)

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    print(f"AGGREGATION COMPLETE in {time.perf_counter() - t0:.2f}s, peak_rss={rss:.1f} MB")


if __name__ == "__main__":
    main()

