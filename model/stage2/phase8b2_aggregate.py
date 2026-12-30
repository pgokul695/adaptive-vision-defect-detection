"""Phase 8B.2 aggregation, invariance check, paired bootstrap, and CSV/JSON generation."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DOCS_8B2 = ROOT / "docs/phase8b2"
OUT_8B2 = ROOT / "runs/phase8b2/stage_outputs"
OUT_8BR = ROOT / "runs/phase8br/stage_outputs"

CATS = ["screw", "cable", "grid", "capsule", "wood"]
ALL_ARMS = [
    "B0_CNN_ONLY_NN", "B1_SWIN_ONLY_NN", "FIXED_0010_NN", "STATIC_BALANCED",
    "D_RELIABILITY_BALANCED", "D_MEAN_S2", "D_SHUFFLED_S2_LABEL_FREE", "P0_PATCH_NN",
]


def _bootstrap_ci(
    vals_a: np.ndarray,
    vals_b: np.ndarray,
    cats: np.ndarray,
    n_boot: int = 2000,
    seed: int = 2026,
) -> tuple[float, float, float]:
    rng = np.random.Generator(np.random.PCG64(seed))
    diff = vals_a - vals_b
    cat_idx = {c: np.flatnonzero(cats == c) for c in CATS}
    obs = float(np.mean([diff[cat_idx[c]].mean() for c in CATS]))
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        c_means = []
        for c in CATS:
            idx = cat_idx[c]
            pick = rng.integers(0, len(idx), size=len(idx))
            c_means.append(diff[idx[pick]].mean())
        boots[b] = float(np.mean(c_means))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return obs, float(lo), float(hi)


def main() -> None:
    DOCS_8B2.mkdir(parents=True, exist_ok=True)

    # 1. Load stage_c (Phase 8B-R) and stage_c_native (Phase 8B.2) & verify image metric invariance
    img_rows_nat: List[Dict[str, Any]] = []
    img_rows_8br: List[Dict[str, Any]] = []
    branch_rows_8br: List[Dict[str, Any]] = []
    cat_scalars_8br: Dict[str, Dict[str, Any]] = {}
    max_score_diff = 0.0
    decision_mismatches = 0
    total_outcomes = 0

    for cat in CATS:
        sc_8br = json.loads((OUT_8BR / f"stage_c_{cat}.json").read_text())
        sc_nat = json.loads((OUT_8B2 / f"stage_c_native_{cat}.json").read_text())
        cat_scalars_8br[cat] = sc_8br["arm_scalars"]
        img_rows_8br.extend(sc_8br["per_img_rows"])
        img_rows_nat.extend(sc_nat["per_img_rows"])
        branch_rows_8br.extend(sc_8br["branch_rows"])

        assert len(sc_8br["per_img_rows"]) == len(sc_nat["per_img_rows"])
        for r0, r1 in zip(sc_8br["per_img_rows"], sc_nat["per_img_rows"]):
            assert r0["sample_id"] == r1["sample_id"]
            for arm in ALL_ARMS:
                total_outcomes += 1
                sd = abs(float(r0[f"score_{arm}"]) - float(r1[f"score_{arm}"]))
                if sd > max_score_diff:
                    max_score_diff = sd
                if int(r0[f"pred_{arm}"]) != int(r1[f"pred_{arm}"]):
                    decision_mismatches += 1

    invariance = {
        "total_model_image_outcomes_checked": total_outcomes,
        "expected_outcomes": 599 * 8,
        "max_image_score_diff": max_score_diff,
        "decision_mismatches": decision_mismatches,
        "image_metrics_strictly_invariant": bool(total_outcomes == 4792 and max_score_diff == 0.0 and decision_mismatches == 0),
    }
    (DOCS_8B2 / "image_metric_invariance.json").write_text(json.dumps(invariance, indent=2), encoding="utf-8")
    assert invariance["image_metrics_strictly_invariant"], f"Invariance failed: {invariance}"

    df_img = pd.DataFrame(img_rows_nat)
    df_def = df_img[df_img["is_anomalous"] == 1].copy()
    df_branch = pd.DataFrame(branch_rows_8br)

    # 2. Historical (A) vs Corrected 448 (B) vs Native (C)
    h_rows = []
    per_prod_rows = []
    for cat in CATS:
        sub_def = df_def[df_def["category"] == cat]
        for arm in ALL_ARMS:
            a_obj = json.loads((OUT_8BR / f"stage_de_{cat}_{arm}.json").read_text())
            bc_obj = json.loads((OUT_8B2 / f"pair_{cat}_{arm}.json").read_text())
            sc = cat_scalars_8br[cat][arm]

            a_ap = float(a_obj["pooled_pixel_ap"])
            b_ap = float(bc_obj["b_448_pooled_pixel_ap"])
            c_ap = float(bc_obj["c_native_pooled_pixel_ap"])
            a_aupro05 = float(a_obj["aupro_0_05"])
            c_aupro05 = float(bc_obj["c_native_aupro_0_05"])
            a_aupro30 = float(a_obj["aupro_0_30"])
            c_aupro30 = float(bc_obj["c_native_aupro_0_30"])

            h_rows.append({
                "category": cat,
                "arm": arm,
                "a_hist_448_pooled_ap": a_ap,
                "b_corr_448_pooled_ap": b_ap,
                "c_corr_native_pooled_ap": c_ap,
                "b_minus_a_pooled_ap": b_ap - a_ap,
                "c_minus_b_pooled_ap": c_ap - b_ap,
                "c_minus_a_pooled_ap": c_ap - a_ap,
                "a_hist_448_auroc": float(a_obj["pooled_pixel_auroc"]),
                "b_corr_448_auroc": float(bc_obj["b_448_pooled_pixel_auroc"]),
                "c_corr_native_auroc": float(bc_obj["c_native_pooled_pixel_auroc"]),
                "a_hist_448_aupro_0_05": a_aupro05,
                "c_corr_native_aupro_0_05": c_aupro05,
                "c_minus_a_aupro_0_05": c_aupro05 - a_aupro05,
                "a_hist_448_aupro_0_30": a_aupro30,
                "c_corr_native_aupro_0_30": c_aupro30,
                "c_minus_a_aupro_0_30": c_aupro30 - a_aupro30,
            })

            per_prod_rows.append({
                "category": cat,
                "arm": arm,
                "n_def": sc["n_def"],
                "n_norm": sc["n_norm"],
                "tp": sc["tp"],
                "fp": sc["fp"],
                "recall": sc["recall"],
                "fpr": sc["fpr"],
                "image_auroc": sc["image_auroc"],
                "image_ap": sc["image_ap"],
                "native_pooled_pixel_ap": c_ap,
                "native_pooled_pixel_auroc": float(bc_obj["c_native_pooled_pixel_auroc"]),
                "native_per_image_pixel_ap": float(sub_def[f"pix_ap_nat_{arm}"].mean()),
                "native_peak_in_gt_rate": float(sub_def[f"peak_in_gt_nat_{arm}"].mean()),
                "native_aupro_0_05": c_aupro05,
                "native_aupro_0_30": c_aupro30,
            })

    df_hist = pd.DataFrame(h_rows)
    df_prod = pd.DataFrame(per_prod_rows)
    df_hist.to_csv(DOCS_8B2 / "historical_vs_corrected_448_vs_native.csv", index=False)
    df_prod.to_csv(DOCS_8B2 / "corrected_per_product_results.csv", index=False)

    # 3. Eight-arm macro & pooled summary
    eight_rows = []
    for arm in ALL_ARMS:
        sub_p = df_prod[df_prod["arm"] == arm]
        sub_h = df_hist[df_hist["arm"] == arm]
        tp = int(sub_p["tp"].sum())
        fn = int(sub_p["n_def"].sum()) - tp
        fp = int(sub_p["fp"].sum())
        tn = int(sub_p["n_norm"].sum()) - fp
        eight_rows.append({
            "arm": arm,
            "pooled_tp": tp,
            "pooled_fn": fn,
            "pooled_fp": fp,
            "pooled_tn": tn,
            "pooled_recall": tp / (tp + fn),
            "pooled_fpr": fp / (fp + tn),
            "macro_image_auroc": float(sub_p["image_auroc"].mean()),
            "macro_image_ap": float(sub_p["image_ap"].mean()),
            "hist_448_macro_pooled_ap": float(sub_h["a_hist_448_pooled_ap"].mean()),
            "corr_448_macro_pooled_ap": float(sub_h["b_corr_448_pooled_ap"].mean()),
            "native_macro_pooled_pixel_ap": float(sub_p["native_pooled_pixel_ap"].mean()),
            "native_macro_pooled_pixel_auroc": float(sub_p["native_pooled_pixel_auroc"].mean()),
            "native_macro_per_image_pixel_ap": float(sub_p["native_per_image_pixel_ap"].mean()),
            "native_macro_peak_in_gt_rate": float(sub_p["native_peak_in_gt_rate"].mean()),
            "native_macro_aupro_0_05": float(sub_p["native_aupro_0_05"].mean()),
            "native_macro_aupro_0_30": float(sub_p["native_aupro_0_30"].mean()),
        })
    pd.DataFrame(eight_rows).to_csv(DOCS_8B2 / "corrected_eight_arm_results.csv", index=False)

    # 4. Size-stratified native results
    size_rows = []
    for sbin in ["tiny", "small", "medium_large"]:
        sub_s = df_def[df_def["size_bin"] == sbin]
        for arm in ALL_ARMS:
            size_rows.append({
                "size_bin": sbin,
                "arm": arm,
                "n_images": int(len(sub_s)),
                "native_mean_per_image_pixel_ap": float(sub_s[f"pix_ap_nat_{arm}"].mean()),
                "native_peak_in_gt_rate": float(sub_s[f"peak_in_gt_nat_{arm}"].mean()),
                "native_mean_region_score": float(sub_s[f"region_mean_nat_{arm}"].mean()),
                "native_mean_bg_score": float(sub_s[f"bg_mean_nat_{arm}"].mean()),
            })
    pd.DataFrame(size_rows).to_csv(DOCS_8B2 / "corrected_size_stratified_results.csv", index=False)

    # 5. Paired differences with 2,000 within-category bootstrap CIs
    pairs = [
        ("D_RELIABILITY_BALANCED", "D_MEAN_S2"),
        ("D_RELIABILITY_BALANCED", "FIXED_0010_NN"),
        ("D_RELIABILITY_BALANCED", "D_SHUFFLED_S2_LABEL_FREE"),
        ("FIXED_0010_NN", "B1_SWIN_ONLY_NN"),
        ("D_MEAN_S2", "B1_SWIN_ONLY_NN"),
        ("D_MEAN_S2", "FIXED_0010_NN"),
        ("B1_SWIN_ONLY_NN", "B0_CNN_ONLY_NN"),
        ("FIXED_0010_NN", "P0_PATCH_NN"),
    ]
    paired_rows = []
    cats_def = df_def["category"].to_numpy()
    for a_arm, b_arm in pairs:
        obs_ap, lo_ap, hi_ap = _bootstrap_ci(
            df_def[f"pix_ap_nat_{a_arm}"].to_numpy(dtype=np.float64),
            df_def[f"pix_ap_nat_{b_arm}"].to_numpy(dtype=np.float64),
            cats_def,
        )
        sub_a = df_prod[df_prod["arm"] == a_arm].set_index("category")
        sub_b = df_prod[df_prod["arm"] == b_arm].set_index("category")
        paired_rows.append({
            "comparison": f"{a_arm} - {b_arm}",
            "macro_native_per_image_ap_diff": round(obs_ap, 6),
            "per_image_ap_ci95_low": round(lo_ap, 6),
            "per_image_ap_ci95_high": round(hi_ap, 6),
            "macro_native_pooled_ap_diff": round(float((sub_a["native_pooled_pixel_ap"] - sub_b["native_pooled_pixel_ap"]).mean()), 6),
            "macro_native_aupro_0_05_diff": round(float((sub_a["native_aupro_0_05"] - sub_b["native_aupro_0_05"]).mean()), 6),
            "macro_native_aupro_0_30_diff": round(float((sub_a["native_aupro_0_30"] - sub_b["native_aupro_0_30"]).mean()), 6),
            "macro_image_auroc_diff": round(float((sub_a["image_auroc"] - sub_b["image_auroc"]).mean()), 6),
        })
    pd.DataFrame(paired_rows).to_csv(DOCS_8B2 / "corrected_paired_differences.csv", index=False)

    # 6. Corrected gate diagnosis (native region/bg + native 28x28 gate support)
    merged_g = pd.merge(
        df_branch,
        df_def[["category", "sample_id", "region_mean_nat_D_RELIABILITY_BALANCED", "bg_mean_nat_D_RELIABILITY_BALANCED",
                "region_mean_nat_D_MEAN_S2", "bg_mean_nat_D_MEAN_S2"]],
        on=["category", "sample_id"],
        how="inner",
    )
    merged_g["nat_region_shift"] = merged_g["region_mean_nat_D_RELIABILITY_BALANCED"] - merged_g["region_mean_nat_D_MEAN_S2"]
    merged_g["nat_bg_shift"] = merged_g["bg_mean_nat_D_RELIABILITY_BALANCED"] - merged_g["bg_mean_nat_D_MEAN_S2"]
    gate_agg = merged_g.groupby(["category", "size_bin"], as_index=False).agg(
        n_images=("sample_id", "count"),
        alpha_in_mask_28=("alpha_in_mask", "mean"),
        alpha_out_mask_28=("alpha_out_mask", "mean"),
        dc2_in_mask_28=("dc2_in_mask", "mean"),
        dv2_in_mask_28=("dv2_in_mask", "mean"),
        agree_rate=("agree", "mean"),
        nat_region_shift=("nat_region_shift", "mean"),
        nat_bg_shift=("nat_bg_shift", "mean"),
    )
    gate_agg.to_csv(DOCS_8B2 / "corrected_gate_diagnosis.csv", index=False)
    print("PHASE 8B.2 AGGREGATION COMPLETE")


if __name__ == "__main__":
    main()

