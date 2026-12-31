"""Phase 8J CPU-only calibration threshold lock (J2/J3) and 4-arm evaluation (J0, J1, J2, J3)."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score

from model.stage2.phase8j_run import split_conformal_c1, split_conformal_pval_preds

ROOT = Path(__file__).resolve().parents[2]
AD1_DIR = ROOT / "mvtec_anomaly_detection"
RUNS_8J = ROOT / "runs/phase8j/cache"
DOCS_8J = ROOT / "docs/phase8j"
CATS = ["screw", "cable", "grid", "capsule", "wood"]


def _wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return max(0.0, center - half), min(1.0, center + half)


def main() -> None:
    DOCS_8J.mkdir(parents=True, exist_ok=True)
    p1 = json.loads((ROOT / "model/data/manifests/v1/p1_one_class_mvtec_ad1.json").read_text())
    m_by_sid = {str(s["sample_id"]): s for s in p1["samples"]}

    # 1. Nominal-only calibration threshold fitting for J2 (n_small) and J3 (n=59, k=57)
    th_8i = json.loads((ROOT / "docs/phase8i/calibration_threshold_lock.json").read_text())["thresholds"]
    thresh_table: Dict[str, Dict[str, Any]] = {}
    for cat in CATS:
        z = np.load(RUNS_8J / cat / "rebuilt_scores.npz", allow_pickle=True)
        small_sc = z["small_sc"]
        exp_sc = z["exp_sc"]
        th_j2, k_j2 = split_conformal_c1(small_sc, alpha=0.05)
        th_j3, k_j3 = split_conformal_c1(exp_sc, alpha=0.05)
        assert len(exp_sc) == 59 and k_j3 == 57, f"Expected n=59, k=57 for J3, got {len(exp_sc)}, {k_j3}"
        thresh_table[cat] = {
            "J0_G3_C0": {"threshold": float(th_8i[cat]["G3"]["C0_threshold"]), "op": ">=", "n_calib": int(th_8i[cat]["G3"]["n_calib"]), "k": None},
            "J1_G3_C1": {"threshold": float(th_8i[cat]["G3"]["C1_threshold"]), "op": ">", "n_calib": int(th_8i[cat]["G3"]["n_calib"]), "k": int(th_8i[cat]["G3"]["C1_k"])},
            "J2_REBUILT_C1_SMALL": {"threshold": th_j2, "op": ">", "n_calib": int(len(small_sc)), "k": k_j2},
            "J3_REBUILT_C1_59": {"threshold": th_j3, "op": ">", "n_calib": 59, "k": 57},
        }
    th_path = DOCS_8J / "calibration_thresholds.json"
    th_path.write_text(json.dumps(thresh_table, indent=2), encoding="utf-8")
    th_hash = hashlib.sha256(th_path.read_bytes()).hexdigest()

    # 2. Evaluate J0, J1 (from archived Phase 8H/8I) and J2, J3 (from identical rebuilt_scores.npz)
    df_8h = pd.read_csv(ROOT / "docs/phase8h/per_product_results.csv")
    df_8h_g3 = df_8h[df_8h["arm"] == "G3"].set_index("category")

    # Reconstruct archived J0/J1 per-image decisions for paired transitions
    from model.stage2.phase8i_audit import _n2_apply, _s1_score, _assemble
    import cv2

    per_prod_rows = []
    img_records = []
    for cat in CATS:
        # J0 / J1 archived G3 scores
        c8e = np.load(ROOT / f"runs/phase8e/cache/{cat}/dino_bank_and_splits.npz", allow_pickle=True)
        t8g = np.load(ROOT / f"runs/phase8g/cache/{cat}/test_n2_maps.npz", allow_pickle=True)
        s2_a = _n2_apply(c8e["dv2_test"], c8e["sorted_dino_tr"], float(c8e["n2_scale"][0]))
        m_arch = _assemble(t8g["cnn_s0"], t8g["b6_s1"], s2_a, t8g["b9_s3"])
        sc_arch = np.array([_s1_score(m_arch[i]) for i in range(len(m_arch))], dtype=np.float64)

        z = np.load(RUNS_8J / cat / "rebuilt_scores.npz", allow_pickle=True)
        small_sc, exp_sc, sc_reb, y, sids = z["small_sc"], z["exp_sc"], z["test_sc"], z["test_y"], [str(x) for x in z["test_sids"].tolist()]

        # Verify exact split-conformal p-value equivalence on test scores
        p_j2_th = (sc_reb > thresh_table[cat]["J2_REBUILT_C1_SMALL"]["threshold"]).astype(np.int32)
        p_j2_pv = split_conformal_pval_preds(small_sc, sc_reb, 0.05)
        assert np.array_equal(p_j2_th, p_j2_pv)

        p_j3_th = (sc_reb > thresh_table[cat]["J3_REBUILT_C1_59"]["threshold"]).astype(np.int32)
        p_j3_pv = split_conformal_pval_preds(exp_sc, sc_reb, 0.05)
        assert np.array_equal(p_j3_th, p_j3_pv)

        p_j0 = (sc_arch >= thresh_table[cat]["J0_G3_C0"]["threshold"]).astype(np.int32)
        p_j1 = (sc_arch > thresh_table[cat]["J1_G3_C1"]["threshold"]).astype(np.int32)

        is_tiny = np.array([
            (y[i] == 1) and (float((np.array(Image.open(AD1_DIR / m_by_sid[sids[i]]["mask_path"]).convert("L")) > 0).mean()) <= 0.005)
            for i in range(len(sids))
        ], dtype=bool)

        for i in range(len(sids)):
            img_records.append({
                "category": cat, "sample_id": sids[i], "is_anomalous": int(y[i]), "is_tiny": bool(is_tiny[i]),
                "pred_J0": int(p_j0[i]), "pred_J1": int(p_j1[i]), "pred_J2": int(p_j2_th[i]), "pred_J3": int(p_j3_th[i]),
            })

        for arm, sc_use, pred in [("J0", sc_arch, p_j0), ("J1", sc_arch, p_j1), ("J2", sc_reb, p_j2_th), ("J3", sc_reb, p_j3_th)]:
            tp = int(((pred == 1) & (y == 1)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
            fp = int(((pred == 1) & (y == 0)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
            tiny_rec = float(pred[is_tiny].mean()) if is_tiny.any() else None
            per_prod_rows.append({
                "category": cat, "arm": arm,
                "n_def": int((y == 1).sum()), "n_norm": int((y == 0).sum()),
                "tp": tp, "fn": fn, "fp": fp, "tn": tn,
                "recall": tp / max(1, tp + fn), "fpr": fp / max(1, fp + tn),
                "tiny_recall": tiny_rec,
                "image_auroc": float(roc_auc_score(y, sc_use)),
                "image_ap": float(average_precision_score(y, sc_use)),
            })

    df_prod = pd.DataFrame(per_prod_rows)
    df_prod.to_csv(DOCS_8J / "per_product_results.csv", index=False)

    # Aggregate 4-arm summary
    agg_rows = []
    for arm in ["J0", "J1", "J2", "J3"]:
        sub = df_prod[df_prod["arm"] == arm]
        tp, fn, fp, tn = int(sub["tp"].sum()), int(sub["fn"].sum()), int(sub["fp"].sum()), int(sub["tn"].sum())
        r_lo, r_hi = _wilson_ci(tp, 437)
        f_lo, f_hi = _wilson_ci(fp, 162)
        screw_sub = sub[sub["category"] == "screw"].iloc[0]
        wood_sub = sub[sub["category"] == "wood"].iloc[0]
        agg_rows.append({
            "arm": arm, "thresholds_sha256": th_hash[:16],
            "tp": tp, "fn": fn, "fp": fp, "tn": tn,
            "pooled_recall": round(tp / 437, 4), "pooled_recall_ci95": f"[{r_lo:.3f},{r_hi:.3f}]",
            "pooled_fpr": round(fp / 162, 4), "pooled_fpr_ci95": f"[{f_lo:.3f},{f_hi:.3f}]",
            "meets_90_5": bool(tp >= 394 and fp <= 8),
            "macro_image_auroc": round(float(sub["image_auroc"].mean()), 4),
            "screw_tiny_recall": round(float(screw_sub["tiny_recall"]), 4),
            "wood_fp": int(wood_sub["fp"]),
        })
    pd.DataFrame(agg_rows).to_csv(DOCS_8J / "aggregate_results.csv", index=False)

    # Paired comparisons: J3 - J2, J2 - J1, J3 - J0
    df_img = pd.DataFrame(img_records)
    rng = np.random.Generator(np.random.PCG64(2026))
    paired_rows = []
    for lbl, a_arm, b_arm in [("PRIMARY: J3 - J2", "J3", "J2"), ("SECONDARY: J2 - J1", "J2", "J1"), ("COMBINED: J3 - J0", "J3", "J0")]:
        df_d = df_img[df_img["is_anomalous"] == 1]
        df_n = df_img[df_img["is_anomalous"] == 0]
        b_rec, b_fpr = [], []
        for _ in range(2000):
            dtp = dfp = 0
            for c in CATS:
                sd = df_d[df_d["category"] == c]; sn = df_n[df_n["category"] == c]
                pk_d = rng.integers(0, len(sd), size=len(sd)); pk_n = rng.integers(0, len(sn), size=len(sn))
                dtp += int(sd[f"pred_{a_arm}"].to_numpy()[pk_d].sum()) - int(sd[f"pred_{b_arm}"].to_numpy()[pk_d].sum())
                dfp += int(sn[f"pred_{a_arm}"].to_numpy()[pk_n].sum()) - int(sn[f"pred_{b_arm}"].to_numpy()[pk_n].sum())
            b_rec.append(dtp / 437.0); b_fpr.append(dfp / 162.0)

        tp_rec = int(((df_d[f"pred_{a_arm}"] == 1) & (df_d[f"pred_{b_arm}"] == 0)).sum())
        tp_miss = int(((df_d[f"pred_{a_arm}"] == 0) & (df_d[f"pred_{b_arm}"] == 1)).sum())
        fp_rem = int(((df_n[f"pred_{a_arm}"] == 0) & (df_n[f"pred_{b_arm}"] == 1)).sum())
        fp_add = int(((df_n[f"pred_{a_arm}"] == 1) & (df_n[f"pred_{b_arm}"] == 0)).sum())
        paired_rows.append({
            "comparison": lbl,
            "tp_recovered": tp_rec, "tp_missed": tp_miss,
            "fp_removed": fp_rem, "fp_introduced": fp_add,
            "pooled_recall_diff": round((tp_rec - tp_miss) / 437.0, 4),
            "recall_diff_ci95": f"[{np.percentile(b_rec, 2.5):.4f}, {np.percentile(b_rec, 97.5):.4f}]",
            "pooled_fpr_diff": round((fp_add - fp_rem) / 162.0, 4),
            "fpr_diff_ci95": f"[{np.percentile(b_fpr, 2.5):.4f}, {np.percentile(b_fpr, 97.5):.4f}]",
        })
    pd.DataFrame(paired_rows).to_csv(DOCS_8J / "paired_transitions.csv", index=False)
    print("PHASE 8J EVALUATION COMPLETE")


if __name__ == "__main__":
    main()

