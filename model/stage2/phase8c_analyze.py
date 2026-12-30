"""Phase 8C offline CPU analysis of archived Phase 8B/8B.2 predictions."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
DOCS_8C = ROOT / "docs/phase8c"
PRED_DIR = ROOT / "runs/phase8b/predictions"
OUT_8B2 = ROOT / "runs/phase8b2/stage_outputs"

CATS = ["screw", "cable", "grid", "capsule", "wood"]
ARMS_448 = [
    "B0_CNN_ONLY_NN", "B1_SWIN_ONLY_NN", "FIXED_0010_NN", "STATIC_BALANCED",
    "D_RELIABILITY_BALANCED", "D_MEAN_S2", "D_SHUFFLED_S2_LABEL_FREE",
]
ALL_ARMS = ARMS_448 + ["P0_PATCH_NN"]


def _retro_recall_at_5pct_fpr(y_true: np.ndarray, scores: np.ndarray) -> float:
    neg = scores[y_true == 0]
    pos = scores[y_true == 1]
    max_fa = int(math.floor(0.05 * len(neg)))
    best_rec = 0.0
    for th in np.sort(np.unique(scores))[::-1]:
        if int((neg >= th).sum()) <= max_fa:
            rec = float((pos >= th).mean())
            if rec > best_rec:
                best_rec = rec
    return best_rec


def _summarize_map(m: np.ndarray) -> Dict[str, float]:
    flat = m.ravel()
    n = flat.size
    k01 = max(1, int(math.ceil(0.001 * n)))   # 201 px on 448x448
    k10 = max(1, int(math.ceil(0.01 * n)))    # 2008 px on 448x448
    top_k01 = float(np.partition(flat, n - k01)[n - k01 :].mean())
    top_k10 = float(np.partition(flat, n - k10)[n - k10 :].mean())
    return {
        "frozen_max": float(flat.max()),
        "top_0_1pct_mean": top_k01,
        "top_1pct_mean": top_k10,
        "p99_9": float(np.percentile(flat, 99.9)),
        "p99_0": float(np.percentile(flat, 99.0)),
    }


def main() -> None:
    DOCS_8C.mkdir(parents=True, exist_ok=True)

    # Load stage_c_native for size bins and native per-image AP
    img_rows: List[Dict[str, Any]] = []
    for cat in CATS:
        sc = json.loads((OUT_8B2 / f"stage_c_native_{cat}.json").read_text())
        img_rows.extend(sc["per_img_rows"])
    df_nat = pd.DataFrame(img_rows)
    sbin_by_sid = {str(r["sample_id"]): str(r["size_bin"]) for _, r in df_nat.iterrows()}

    # 1. Score-aggregation diagnostics (Section 4) + Branch distance tail stats (Section 6)
    p0_npz = np.load(ROOT / "runs/phase3f1/p0_patch_nn_test_final.npz", allow_pickle=True)
    p0_idx = {str(sid): i for i, sid in enumerate(p0_npz["sample_id"].tolist())}

    agg_rows = []
    norm_tail_rows = []
    rules = ["frozen_max", "top_0_1pct_mean", "top_1pct_mean", "p99_9", "p99_0"]

    for cat in CATS:
        with np.load(PRED_DIR / f"{cat}_predictions.npz", allow_pickle=True) as npz:
            sids = [str(x) for x in npz["sample_id"].tolist()]
            y = npz["is_anomalous"].astype(np.int32)
            sbins = np.array([sbin_by_sid[s] for s in sids])
            tiny_mask = (y == 0) | (sbins == "tiny")

            # Normal branch distance tail stats at scale 2 (28x28)
            dc2 = npz["d_cnn_s2_28x28"]
            dv2 = npz["d_swin_s2_28x28"]
            for bname, arr in [("CNN_S2_dc2", dc2), ("SWIN_S2_dv2", dv2)]:
                norm_vals = arr[y == 0].ravel()
                def_vals = arr[y == 1].ravel()
                med = float(np.median(norm_vals))
                mad = float(np.median(np.abs(norm_vals - med)))
                norm_tail_rows.append({
                    "category": cat,
                    "branch": bname,
                    "norm_mean": round(float(norm_vals.mean()), 4),
                    "norm_median": round(med, 4),
                    "norm_mad": round(mad, 4),
                    "norm_p95": round(float(np.percentile(norm_vals, 95)), 4),
                    "norm_p99": round(float(np.percentile(norm_vals, 99)), 4),
                    "norm_max": round(float(norm_vals.max()), 4),
                    "def_p99": round(float(np.percentile(def_vals, 99)), 4),
                    "def_max": round(float(def_vals.max()), 4),
                })

            for arm in ALL_ARMS:
                if arm == "P0_PATCH_NN":
                    maps = np.stack([
                        cv2.resize(p0_npz["anomaly_map"][p0_idx[s]].astype(np.float32), (448, 448), interpolation=cv2.INTER_LINEAR)
                        for s in sids
                    ], axis=0)
                else:
                    maps = npz[f"map448_{arm}"]

                summaries = {r: np.empty(len(sids), dtype=np.float64) for r in rules}
                for i in range(len(sids)):
                    sm = _summarize_map(maps[i])
                    for r in rules:
                        summaries[r][i] = sm[r]

                for r in rules:
                    sc = summaries[r]
                    norm_sc = sc[y == 0]
                    agg_rows.append({
                        "category": cat,
                        "arm": arm,
                        "rule": r,
                        "image_auroc": round(float(roc_auc_score(y, sc)), 6),
                        "image_ap": round(float(average_precision_score(y, sc)), 6),
                        "retro_recall_5pct_fpr": round(_retro_recall_at_5pct_fpr(y, sc), 6),
                        "tiny_vs_norm_auroc": round(float(roc_auc_score(y[tiny_mask], sc[tiny_mask])), 6) if (sbins == "tiny").any() else None,
                        "norm_p99_p50_ratio": round(float(np.percentile(norm_sc, 99) / max(1e-8, np.percentile(norm_sc, 50))), 4),
                    })

    df_agg = pd.DataFrame(agg_rows)
    df_agg.to_csv(DOCS_8C / "score_aggregation_diagnostics.csv", index=False)
    pd.DataFrame(norm_tail_rows).to_csv(DOCS_8C / "branch_norm_tail_stats.csv", index=False)

    # 2. Continuous branch complementarity (Section 5)
    df_def = df_nat[df_nat["is_anomalous"] == 1].copy()
    ap_b0 = df_def["pix_ap_nat_B0_CNN_ONLY_NN"].to_numpy(dtype=np.float64)
    ap_b1 = df_def["pix_ap_nat_B1_SWIN_ONLY_NN"].to_numpy(dtype=np.float64)
    ap_dr = df_def["pix_ap_nat_D_RELIABILITY_BALANCED"].to_numpy(dtype=np.float64)
    ap_dm = df_def["pix_ap_nat_D_MEAN_S2"].to_numpy(dtype=np.float64)
    ap_fx = df_def["pix_ap_nat_FIXED_0010_NN"].to_numpy(dtype=np.float64)
    ap_or = np.maximum(ap_b0, ap_b1)
    df_def["ap_oracle"] = ap_or
    df_def["cnn_better_05"] = (ap_b0 > ap_b1 + 0.05).astype(int)
    df_def["swin_better_05"] = (ap_b1 > ap_b0 + 0.05).astype(int)
    df_def["both_poor_25"] = (ap_or < 0.25).astype(int)

    comp_rows = []
    for grp_name, sub in [("ALL_OVERALL", df_def)] + [(f"cat_{c}", df_def[df_def["category"] == c]) for c in CATS] + [(f"size_{s}", df_def[df_def["size_bin"] == s]) for s in ["tiny", "small", "medium_large"]]:
        o = sub["ap_oracle"].mean()
        b0 = sub["pix_ap_nat_B0_CNN_ONLY_NN"].mean()
        b1 = sub["pix_ap_nat_B1_SWIN_ONLY_NN"].mean()
        dr = sub["pix_ap_nat_D_RELIABILITY_BALANCED"].mean()
        dm = sub["pix_ap_nat_D_MEAN_S2"].mean()
        fx = sub["pix_ap_nat_FIXED_0010_NN"].mean()
        comp_rows.append({
            "slice": grp_name,
            "n_defects": int(len(sub)),
            "mean_ap_b0": round(float(b0), 6),
            "mean_ap_b1": round(float(b1), 6),
            "mean_ap_d_rel": round(float(dr), 6),
            "mean_ap_d_mean": round(float(dm), 6),
            "mean_ap_fixed": round(float(fx), 6),
            "mean_oracle_max_b0_b1": round(float(o), 6),
            "oracle_minus_b0": round(float(o - b0), 6),
            "oracle_minus_b1": round(float(o - b1), 6),
            "oracle_minus_d_rel": round(float(o - dr), 6),
            "oracle_minus_d_mean": round(float(o - dm), 6),
            "frac_cnn_gt_swin_0_05": round(float(sub["cnn_better_05"].mean()), 4),
            "frac_swin_gt_cnn_0_05": round(float(sub["swin_better_05"].mean()), 4),
            "frac_complementary_0_05": round(float(((sub["cnn_better_05"] == 1) | (sub["swin_better_05"] == 1)).mean()), 4),
            "frac_both_poor_lt_0_25": round(float(sub["both_poor_25"].mean()), 4),
        })
    pd.DataFrame(comp_rows).to_csv(DOCS_8C / "continuous_branch_complementarity.csv", index=False)

    # Print quick macro summary for inspection
    macro_agg = df_agg.groupby(["arm", "rule"], as_index=False)[["image_auroc", "image_ap", "retro_recall_5pct_fpr"]].mean()
    print("=== MACRO SCORE AGGREGATION (5-CAT MEAN) ===")
    print(macro_agg[macro_agg["arm"].isin(["B1_SWIN_ONLY_NN", "FIXED_0010_NN", "D_MEAN_S2", "D_RELIABILITY_BALANCED", "P0_PATCH_NN"])].to_string(index=False))
    print("\n=== BRANCH TAIL STATS ===")
    print(pd.DataFrame(norm_tail_rows).to_string(index=False))
    print("\n=== CONTINUOUS COMPLEMENTARITY (OVERALL & SIZE) ===")
    print(pd.DataFrame(comp_rows)[pd.DataFrame(comp_rows)["slice"].isin(["ALL_OVERALL", "size_tiny", "size_small", "size_medium_large"])].to_string(index=False))


if __name__ == "__main__":
    main()

