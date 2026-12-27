"""Phase 3F.2D CPU-only audit of AD2 scoring correction, calibration/score consistency, and final tables."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent.parent


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    out_dir = ROOT_DIR / "docs/phase3f2d"
    out_dir.mkdir(parents=True, exist_ok=True)

    index_records = json.loads((ROOT_DIR / "docs/phase3f2c/test_public_index.json").read_text(encoding="utf-8"))
    expected_ids = [r["sample_id"] for r in index_records]
    assert len(expected_ids) == 1084 and len(set(expected_ids)) == 1084
    labels = np.asarray([r["label"] for r in index_records], dtype=np.int32)
    cats = [r["category"] for r in index_records]
    categories = sorted(set(cats))

    cal_scores = json.loads((ROOT_DIR / "docs/phase3f2b/calibration_scores_all7.json").read_text(encoding="utf-8"))
    df_cat = pd.read_csv(ROOT_DIR / "docs/phase3f2c/ad2_public_per_category_results.csv")
    df_run = pd.read_csv(ROOT_DIR / "docs/phase3f2c/ad2_public_per_run_results.csv")
    assert len(df_cat) == 56 and len(df_run) == 7

    run_keys = [
        "P0_PATCH_NN",
        "A3_FIXED_FUSION_seed42", "A0_CNN_ONLY_seed42",
        "A3_FIXED_FUSION_seed123", "A0_CNN_ONLY_seed123",
        "A3_FIXED_FUSION_seed456", "A0_CNN_ONLY_seed456",
    ]

    score_range_audit: Dict[str, Any] = {}
    calib_vs_public_fpr: List[Dict[str, Any]] = []

    for rk in run_keys:
        npz = np.load(ROOT_DIR / f"runs/phase3f2c/predictions/{rk}.npz", allow_pickle=False)
        assert npz["sample_id"].tolist() == expected_ids, f"ID mismatch in {rk}"
        sc = npz["anomaly_score"].astype(np.float64)
        mp = npz["anomaly_map"].astype(np.float32)
        assert np.all(np.isfinite(sc)) and np.all(np.isfinite(mp))

        map_max = mp.reshape(len(sc), -1).max(axis=1).astype(np.float64)
        max_diff_from_map_max = float(np.max(np.abs(sc - map_max)))

        score_range_audit[rk] = {
            "score_min": float(sc.min()),
            "score_max": float(sc.max()),
            "map_min": float(mp.min()),
            "map_max": float(mp.max()),
            "strictly_in_0_1": bool((mp >= 0.0).all() and (mp <= 1.0).all()),
            "max_abs_diff_score_vs_map_max": max_diff_from_map_max,
        }

        # Recompute global threshold & per-category thresholds from calibration_scores_all7.json
        all_cal_vals = np.asarray([r["score"] for c in categories for r in cal_scores[rk][c]], dtype=np.float64)
        gl_thr_re = float(np.quantile(all_cal_vals, 0.95))

        for c in categories:
            c_cal_vals = np.asarray([r["score"] for r in cal_scores[rk][c]], dtype=np.float64)
            pc_thr_re = float(np.quantile(c_cal_vals, 0.95))
            cal_fp_re = int((c_cal_vals >= pc_thr_re).sum())
            cal_n_re = int(len(c_cal_vals))

            mask_c = np.asarray([x == c for x in cats])
            sc_c = sc[mask_c]
            lb_c = labels[mask_c]

            pc_det = (sc_c >= pc_thr_re).astype(np.int32)
            gl_det = (sc_c >= gl_thr_re).astype(np.int32)

            row = df_cat[(df_cat["run_key"] == rk) & (df_cat["category"] == c)].iloc[0]
            assert abs(pc_thr_re - float(row["pc_thr"])) < 1e-11
            assert abs(gl_thr_re - float(row["gl_thr"])) < 1e-11
            assert cal_fp_re == int(row["calib_fp"]) and cal_n_re == int(row["calib_n"])
            assert int(((lb_c == 1) & (pc_det == 1)).sum()) == int(row["pc_tp"])
            assert int(((lb_c == 0) & (pc_det == 1)).sum()) == int(row["pc_fp"])
            assert int(((lb_c == 0) & (pc_det == 0)).sum()) == int(row["pc_tn"])
            assert int(((lb_c == 1) & (pc_det == 0)).sum()) == int(row["pc_fn"])
            assert int(((lb_c == 1) & (gl_det == 1)).sum()) == int(row["gl_tp"])
            assert int(((lb_c == 0) & (gl_det == 1)).sum()) == int(row["gl_fp"])
            assert int(((lb_c == 0) & (gl_det == 0)).sum()) == int(row["gl_tn"])
            assert int(((lb_c == 1) & (gl_det == 0)).sum()) == int(row["gl_fn"])

            calib_vs_public_fpr.append({
                "run_key": rk,
                "category": c,
                "calib_fp": cal_fp_re,
                "calib_n": cal_n_re,
                "calib_fpr": round(cal_fp_re / cal_n_re, 6),
                "pub_pc_fp": int(row["pc_fp"]),
                "pub_n_normal": int(row["n_normal"]),
                "pub_pc_fpr": float(row["pc_fpr"]),
                "pub_gl_fp": int(row["gl_fp"]),
                "pub_gl_fpr": float(row["gl_fpr"]),
            })

    # Post-hoc 3-category vs 5-category share of P0 - A3_mean
    comp = json.loads((ROOT_DIR / "docs/phase3f2c/ad2_public_comparisons.json").read_text(encoding="utf-8"))
    top3 = {"vial", "fruit_jelly", "walnuts"}
    other5 = {"can", "fabric", "rice", "sheet_metal", "wallplugs"}
    top3_rows = [r for r in comp["per_category_deltas"] if r["category"] in top3]
    other5_rows = [r for r in comp["per_category_deltas"] if r["category"] in other5]

    net_aupro_sum = sum(r["p0_minus_a3_aupro"] for r in comp["per_category_deltas"])
    top3_aupro_sum = sum(r["p0_minus_a3_aupro"] for r in top3_rows)
    other5_aupro_sum = sum(r["p0_minus_a3_aupro"] for r in other5_rows)

    net_ap_sum = sum(r["p0_minus_a3_ap"] for r in comp["per_category_deltas"])
    top3_ap_sum = sum(r["p0_minus_a3_ap"] for r in top3_rows)
    other5_ap_sum = sum(r["p0_minus_a3_ap"] for r in other5_rows)

    posthoc_share = {
        "top3_categories": sorted(top3),
        "other5_categories": sorted(other5),
        "aupro_0_05": {
            "macro_mean_delta": net_aupro_sum / 8.0,
            "top3_sum_delta": top3_aupro_sum,
            "top3_mean_delta": top3_aupro_sum / 3.0,
            "top3_share_of_net_pct": 100.0 * top3_aupro_sum / net_aupro_sum,
            "other5_sum_delta": other5_aupro_sum,
            "other5_mean_delta": other5_aupro_sum / 5.0,
            "other5_share_of_net_pct": 100.0 * other5_aupro_sum / net_aupro_sum,
        },
        "pixel_ap": {
            "macro_mean_delta": net_ap_sum / 8.0,
            "top3_sum_delta": top3_ap_sum,
            "top3_mean_delta": top3_ap_sum / 3.0,
            "top3_share_of_net_pct": 100.0 * top3_ap_sum / net_ap_sum,
            "other5_sum_delta": other5_ap_sum,
            "other5_mean_delta": other5_ap_sum / 5.0,
            "other5_share_of_net_pct": 100.0 * other5_ap_sum / net_ap_sum,
        },
    }

    audit_summary = {
        "verified_unique_public_ids": 1084,
        "verified_all_56_confusion_and_threshold_rows": True,
        "score_range_audit": score_range_audit,
        "posthoc_share": posthoc_share,
    }
    (out_dir / "phase3f2d_audit_summary.json").write_text(json.dumps(audit_summary, indent=2), encoding="utf-8")
    pd.DataFrame(calib_vs_public_fpr).to_csv(out_dir / "calib_vs_public_fpr.csv", index=False)

    # Create separate correction lock without touching original lock
    lock_files = [
        "docs/phase3f2b/phase3f2_final_eval_lock.json",
        "docs/phase3f2c/execution_lock.json",
        "model/data/transforms.py",
        "model/stage2/phase3f2c_eval_public.py",
        "model/stage2/aupro_bounded.py",
        "docs/phase3f2c/ad2_public_per_category_results.csv",
        "docs/phase3f2c/ad2_public_per_run_results.csv",
        "docs/phase3f2c/ad2_public_comparisons.json",
        "docs/phase3f2c/prediction_inventory.json",
        "docs/phase3f2d/phase3f2d_audit_summary.json",
        "docs/phase3f2d/calib_vs_public_fpr.csv",
    ] + [f"runs/phase3f2c/predictions/{rk}.npz" for rk in run_keys]

    corr_lock = {
        "phase": "3F.2D",
        "description": "Post-access scoring correction addendum lock (unclipped float32 native-resolution upsampling for P0_PATCH_NN; unchanged saved predictions).",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "original_final_eval_lock_sha256": _sha256(ROOT_DIR / "docs/phase3f2b/phase3f2_final_eval_lock.json"),
        "original_execution_lock_sha256": _sha256(ROOT_DIR / "docs/phase3f2c/execution_lock.json"),
        "artifacts": {rel: _sha256(ROOT_DIR / rel) for rel in lock_files},
    }
    (out_dir / "scoring_correction_lock.json").write_text(json.dumps(corr_lock, indent=2), encoding="utf-8")
    print(json.dumps(audit_summary, indent=2))


if __name__ == "__main__":
    main()

