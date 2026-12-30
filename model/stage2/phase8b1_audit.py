"""Phase 8B.1: Offline CPU-only audit of geometry, 8-arm reconciliation, operating points, gate & complementarity."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import label as scipy_label
from sklearn.metrics import average_precision_score, roc_auc_score

from model.stage2.aupro_bounded import compute_bounded_aupro
from model.stage2.aupro_reference import compute_reference_aupro
from model.stage2.phase8br_bounded_metrics import compute_bounded_pixel_ap_auroc

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
AD1_DIR = ROOT_DIR / "mvtec_anomaly_detection"
DOCS_DIR = ROOT_DIR / "docs/phase8b1"
PRED_DIR = ROOT_DIR / "runs/phase8b/predictions"
STAGE_DIR = ROOT_DIR / "runs/phase8br/stage_outputs"
PILOT_CATS = ["screw", "cable", "grid", "capsule", "wood"]
ALL_ARMS = [
    "B0_CNN_ONLY_NN", "B1_SWIN_ONLY_NN", "FIXED_0010_NN", "STATIC_BALANCED",
    "D_RELIABILITY_BALANCED", "D_MEAN_S2", "D_SHUFFLED_S2_LABEL_FREE", "P0_PATCH_NN",
]


def main() -> None:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    p1 = json.loads((ROOT_DIR / "model/data/manifests/v1/p1_one_class_mvtec_ad1.json").read_text())
    manifest_by_sid = {str(s["sample_id"]): s for s in p1["samples"]}
    calib_lock = json.loads((ROOT_DIR / "docs/phase8b/calibration_lock.json").read_text())
    calib_scores = json.loads((ROOT_DIR / "docs/phase8b/calibration_scores.json").read_text())
    df_comp = pd.read_csv(ROOT_DIR / "docs/phase8b/model_comparison.csv")
    df_cat = pd.read_csv(ROOT_DIR / "docs/phase8b/per_category_results.csv")

    # 1. Metric geometry audit + 599 ID alignment
    geom_rows: List[Dict[str, Any]] = []
    all_img_rows: List[Dict[str, Any]] = []
    gate_diag_rows: List[Dict[str, Any]] = []
    sids_by_cat: Dict[str, List[str]] = {}

    for cat in PILOT_CATS:
        sc = json.loads((STAGE_DIR / f"stage_c_{cat}.json").read_text())
        all_img_rows.extend(sc["per_img_rows"])
        with np.load(PRED_DIR / f"{cat}_predictions.npz", allow_pickle=True) as npz:
            sids = [str(x) for x in npz["sample_id"].tolist()]
            sids_by_cat[cat] = sids
            y = npz["is_anomalous"].astype(np.int32)
            al28 = npz["d_alpha_28x28"]
            dc28 = npz["d_cnn_s2_28x28"]
            dv28 = npz["d_swin_s2_28x28"]
            m_d = npz["map448_D_RELIABILITY_BALANCED"]
            m_m = npz["map448_D_MEAN_S2"]

        pos_448, neg_448, cc_448 = 0, 0, 0
        orig_dims = set()
        for i, sid in enumerate(sids):
            rec_m = manifest_by_sid[sid]
            oh, ow = int(rec_m["height"]), int(rec_m["width"])
            orig_dims.add(f"{oh}x{ow}")
            if rec_m["has_mask"] and rec_m.get("mask_path"):
                m_nat = (np.array(Image.open(AD1_DIR / rec_m["mask_path"]).convert("L")) > 0).astype(np.uint8)
                m448 = (cv2.resize(m_nat.astype(np.float32), (448, 448), interpolation=cv2.INTER_NEAREST) > 0.5).astype(np.uint8)
                m28 = cv2.resize(m_nat.astype(np.float32), (28, 28), interpolation=cv2.INTER_AREA) > 0.0
            else:
                m448 = np.zeros((448, 448), dtype=np.uint8)
                m28 = np.zeros((28, 28), dtype=bool)
            p_c = int(m448.sum())
            pos_448 += p_c
            neg_448 += (448 * 448) - p_c
            if p_c > 0:
                _, nf = scipy_label(m448)
                cc_448 += int(nf)

            # Adaptive vs Mean inside-mask & background map shift
            al_i = al28[i]
            m448_b = m448.astype(bool)
            sbin = sc["per_img_rows"][i]["size_bin"]
            if y[i] == 1 and m448_b.any():
                in_shift = float((m_d[i][m448_b] - m_m[i][m448_b]).mean())
                bg_shift = float((m_d[i][~m448_b] - m_m[i][~m448_b]).mean()) if (~m448_b).any() else 0.0
                a_in = float(al_i[m28].mean()) if m28.any() else float(al_i.mean())
                a_out = float(al_i[~m28].mean()) if (~m28).any() else float(al_i.mean())
                dc_in = float(dc28[i][m28].mean()) if m28.any() else 0.0
                dv_in = float(dv28[i][m28].mean()) if m28.any() else 0.0
            else:
                in_shift = 0.0
                bg_shift = float((m_d[i] - m_m[i]).mean())
                a_in = float(al_i.mean())
                a_out = float(al_i.mean())
                dc_in, dv_in = float(dc28[i].mean()), float(dv28[i].mean())

            gate_diag_rows.append({
                "category": cat, "sample_id": sid, "is_anomalous": int(y[i]), "size_bin": sbin,
                "alpha_in": a_in, "alpha_out": a_out,
                "alpha_sat": float(((al_i >= 0.95) | (al_i <= 0.05)).mean()),
                "dc2_in": dc_in, "dv2_in": dv_in,
                "map_shift_in_mask": in_shift, "map_shift_bg": bg_shift,
                "img_score_shift": float(m_d[i].max() - m_m[i].max()),
            })

        for arm in ALL_ARMS:
            geom_rows.append({
                "category": cat, "arm": arm, "n_images": len(sids),
                "raw_map_size": "224x224" if arm == "P0_PATCH_NN" else "448x448",
                "orig_image_geometry": ",".join(sorted(orig_dims)),
                "scoring_geometry": "448x448",
                "total_pixels": len(sids) * 448 * 448,
                "positive_pixels": pos_448, "negative_pixels": neg_448,
                "connected_components_4conn": cc_448,
                "mask_interp": "INTER_NEAREST", "map_interp": "INTER_LINEAR",
            })

    pd.DataFrame(geom_rows).to_csv(DOCS_DIR / "metric_geometry_audit.csv", index=False)
    df_gd = pd.DataFrame(gate_diag_rows)
    df_gd.groupby(["category", "size_bin"])[["alpha_in", "alpha_out", "alpha_sat", "dc2_in", "dv2_in", "map_shift_in_mask", "map_shift_bg", "img_score_shift"]].mean().reset_index().to_csv(DOCS_DIR / "adaptive_gate_diagnosis.csv", index=False)

    # 2. Eight-arm reconciliation & Operating-point audit
    df_img = pd.DataFrame(all_img_rows)
    assert len(df_img) == 599 and len(df_img["sample_id"].unique()) == 599
    y_all = df_img["is_anomalous"].to_numpy()

    eight_rows, op_rows = [], []
    for arm in ALL_ARMS:
        rc = df_comp[df_comp["arm"] == arm].iloc[0]
        sc_all = df_img[f"score_{arm}"].to_numpy()
        pooled_auroc = float(roc_auc_score(y_all, sc_all))
        need_tp = max(0, 394 - int(rc["pooled_tp"]))
        need_fp_red = max(0, int(rc["pooled_fp"]) - 8)
        eight_rows.append({**rc.to_dict(), "pooled_image_auroc": round(pooled_auroc, 6), "extra_tp_needed_for_90": need_tp, "fewer_fp_needed_for_5": need_fp_red})

        for cat in PILOT_CATS:
            sub_c = df_cat[(df_cat["arm"] == arm) & (df_cat["category"] == cat)].iloc[0]
            cal_fpr = float(np.mean(np.array(calib_scores[cat][arm]) >= float(sub_c["threshold"]))) if arm != "P0_PATCH_NN" else None
            op_rows.append({
                "category": cat, "arm": arm,
                "n_calib": len(calib_scores[cat][arm]) if arm != "P0_PATCH_NN" else None,
                "threshold": sub_c["threshold"], "calib_empirical_fpr": round(cal_fpr, 6) if cal_fpr is not None else None,
                "test_normal_fpr": sub_c["fpr"], "test_recall": sub_c["recall"],
                "image_auroc": sub_c["image_auroc"], "retro_recall_5pct": sub_c["recall_at_5pct_fpr"],
            })
    pd.DataFrame(eight_rows).to_csv(DOCS_DIR / "eight_arm_reconciliation.csv", index=False)
    pd.DataFrame(op_rows).to_csv(DOCS_DIR / "operating_point_audit.csv", index=False)

    # 3. Branch complementarity & Oracle diagnostics (437 defective images, 162 normal images)
    df_def = df_img[df_img["is_anomalous"] == 1]
    df_norm = df_img[df_img["is_anomalous"] == 0]
    b0_d, b1_d, dr_d = df_def["pred_B0_CNN_ONLY_NN"] == 1, df_def["pred_B1_SWIN_ONLY_NN"] == 1, df_def["pred_D_RELIABILITY_BALANCED"] == 1
    b0_n, b1_n, dr_n = df_norm["pred_B0_CNN_ONLY_NN"] == 1, df_norm["pred_B1_SWIN_ONLY_NN"] == 1, df_norm["pred_D_RELIABILITY_BALANCED"] == 1

    comp_json = {
        "n_def": int(len(df_def)), "n_norm": int(len(df_norm)),
        "both_b0_b1_correct": int((b0_d & b1_d).sum()),
        "b0_cnn_alone_correct": int((b0_d & (~b1_d)).sum()),
        "b1_swin_alone_correct": int(((~b0_d) & b1_d).sum()),
        "neither_b0_b1_correct": int(((~b0_d) & (~b1_d)).sum()),
        "d_recovered_cnn_only": int((dr_d & b0_d & (~b1_d)).sum()),
        "d_recovered_swin_only": int((dr_d & (~b0_d) & b1_d).sum()),
        "d_detected_missed_by_both": int((dr_d & (~b0_d) & (~b1_d)).sum()),
        "d_lost_detected_by_both": int(((~dr_d) & b0_d & b1_d).sum()),
        "d_new_fp_vs_b0_and_b1_union": int((dr_n & (~(b0_n | b1_n))).sum()),
        "union_b0_b1_recall": round(float((b0_d | b1_d).mean()), 6),
        "union_b0_b1_fpr": round(float((b0_n | b1_n).mean()), 6),
    }
    (DOCS_DIR / "real_branch_complementarity.json").write_text(json.dumps(comp_json, indent=2), encoding="utf-8")

    # Oracle diagnostics
    oracle_ap = np.maximum(df_def["pix_ap_B0_CNN_ONLY_NN"].to_numpy(), df_def["pix_ap_B1_SWIN_ONLY_NN"].to_numpy()).mean()
    best_cat_static_ap = df_cat[df_cat["arm"].isin(["B0_CNN_ONLY_NN", "B1_SWIN_ONLY_NN", "FIXED_0010_NN", "STATIC_BALANCED"])].groupby("category")["per_image_pixel_ap"].max().mean()
    d_ap = float(df_def["pix_ap_D_RELIABILITY_BALANCED"].mean())
    oracle_rows = [
        {"diagnostic": "Union_B0_or_B1_frozen_recall", "value": comp_json["union_b0_b1_recall"], "union_fpr": comp_json["union_b0_b1_fpr"]},
        {"diagnostic": "Per_image_B0_vs_B1_Pixel_AP_oracle", "value": round(float(oracle_ap), 6), "adaptive_regret": round(float(oracle_ap - d_ap), 6)},
        {"diagnostic": "Best_category_static_arm_Pixel_AP_oracle", "value": round(float(best_cat_static_ap), 6), "adaptive_regret": round(float(best_cat_static_ap - float(df_cat[df_cat['arm']=='D_RELIABILITY_BALANCED']['per_image_pixel_ap'].mean())), 6)},
    ]
    pd.DataFrame(oracle_rows).to_csv(DOCS_DIR / "oracle_diagnostics.csv", index=False)

    # 4. External-sort multi-run parity check (forcing >1 run with ties across run boundary)
    import model.stage2.phase8br_bounded_metrics as bm
    orig_cap = bm.RUN_CAP_PIXELS
    try:
        bm.RUN_CAP_PIXELS = 400  # Force multiple runs on 32x32=1024 px images
        rng = np.random.Generator(np.random.PCG64(777))
        maps = [rng.uniform(1.0, 10.0, size=(32, 32)).astype(np.float32) for _ in range(4)]
        # Inject tie group crossing chunk/run boundaries
        for m in maps:
            m[0:4, 0:4] = 7.75
        masks = [np.zeros((32, 32), dtype=np.uint8) for _ in range(4)]
        masks[0][0:3, 0:3] = 1
        masks[2][10:15, 10:15] = 1
        ap_b, auc_b = compute_bounded_pixel_ap_auroc(zip(maps, masks), ROOT_DIR / "runs/phase8br/scratch")
        y_f = np.concatenate([m.ravel() for m in masks])
        s_f = np.concatenate([m.ravel() for m in maps])
        ap_sk, auc_sk = float(average_precision_score(y_f, s_f)), float(roc_auc_score(y_f, s_f))
        aupro_b = compute_bounded_aupro(zip(maps, masks), max_fpr=0.05, temp_root=ROOT_DIR / "runs/phase8br/scratch")["aupro"]
        aupro_r = compute_reference_aupro(np.stack(maps), np.stack(masks), max_fpr=0.05)["aupro"]
        parity = {
            "forced_multi_run_cap": 400,
            "ap_diff": abs(ap_b - ap_sk), "auroc_diff": abs(auc_b - auc_sk),
            "aupro_diff": abs(aupro_b - aupro_r),
            "all_passed": abs(ap_b - ap_sk) <= 1e-10 and abs(auc_b - auc_sk) <= 1e-10 and abs(aupro_b - aupro_r) <= 1e-6,
        }
        (DOCS_DIR / "external_sort_parity.json").write_text(json.dumps(parity, indent=2), encoding="utf-8")
    finally:
        bm.RUN_CAP_PIXELS = orig_cap

    print("PHASE 8B.1 AUDIT COMPLETE:", json.dumps(comp_json), parity)


if __name__ == "__main__":
    main()

