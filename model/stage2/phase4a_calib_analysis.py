"""Phase 4A Section 2: Bounded P0 per-category calibration analysis using frozen banks & archived test scores."""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import confusion_matrix, roc_auc_score

from model.data.split_manager import SplitManager
from model.data.transforms import PairedTransform
from model.stage2.patch_nn import PatchNNDetector, load_category_bank

ROOT_DIR = Path(__file__).resolve().parent.parent.parent


def main() -> None:
    docs_dir = ROOT_DIR / "docs/phase4a"
    docs_dir.mkdir(parents=True, exist_ok=True)

    manifest = SplitManager.load_manifest(ROOT_DIR / "model/data/manifests/v1/p1_one_class_mvtec_ad1.json")
    ds_root = ROOT_DIR / "mvtec_anomaly_detection"
    banks_dir = ROOT_DIR / "runs/phase3f1/banks"

    calib_by_cat: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for s in manifest["samples"]:
        if s["experimental_split"] == "calib_nominal":
            calib_by_cat[s["category"]].append(s)
    categories = sorted(calib_by_cat.keys())

    # 1. Compute P0 max scores strictly on P1 calib_nominal (N=362) using frozen archived banks
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    detector = PatchNNDetector(pretrained=True).to(device)
    detector.eval()
    tf = PairedTransform(profile="test", image_size=224)

    per_cat_calib: Dict[str, Any] = {}
    for cat in categories:
        b_dict = load_category_bank(banks_dir / f"{cat}_bank.pt", map_location="cpu")
        bank_gpu = b_dict["bank_tensor"].to(device)
        c_recs = sorted(calib_by_cat[cat], key=lambda x: str(x["sample_id"]))
        scores: List[float] = []
        for start in range(0, len(c_recs), 8):
            batch_recs = c_recs[start : start + 8]
            imgs = torch.stack([tf(Image.open(ds_root / r["image_path"]).convert("RGB"), None)[0] for r in batch_recs], dim=0).to(device)
            out = detector.predict_with_bank(imgs, bank_gpu, bank_chunk_size=4096)
            scores.extend(out["anomaly_score"].cpu().tolist())
        arr = np.asarray(scores, dtype=np.float64)
        thr = float(np.quantile(arr, 0.95))
        n_cal = len(arr)
        per_cat_calib[cat] = {
            "num_calib_normals": n_cal,
            "conformal_95_valid_ge_19": bool(n_cal >= 19),
            "empirical_resolution": round(1.0 / max(1, n_cal), 4),
            "threshold_95pct": thr,
            "empirical_calib_fpr": round(float((arr >= thr).mean()), 6),
            "calib_mean": round(float(arr.mean()), 4),
            "calib_p50": round(float(np.median(arr)), 4),
            "calib_max": round(float(arr.max()), 4),
        }
        del bank_gpu
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Freeze per-category calibration lock BEFORE reading test scores
    calib_lock_out = {
        "note": "calibration_lock.json in phase3f1 archived global_image_threshold only; calib_nominal scores recomputed from frozen archived banks on P1 calib_nominal (never test normals).",
        "target_fpr": 0.05,
        "quantile_method": "numpy.quantile(linear)",
        "comparison_operator": ">=",
        "per_category": per_cat_calib,
    }
    (docs_dir / "p0_per_category_calibration_lock.json").write_text(json.dumps(calib_lock_out, indent=2), encoding="utf-8")

    # 2. Evaluate archived test_final scores under BOTH global (frozen) and per-category (diagnostic) thresholds
    gt = np.load(ROOT_DIR / "runs/phase3d/test_final_gt.npz", allow_pickle=False)
    p0_npz = np.load(ROOT_DIR / "runs/phase3f1/p0_patch_nn_test_final.npz", allow_pickle=False)
    assert p0_npz["sample_id"].tolist() == gt["sample_id"].tolist()

    cats_arr = gt["category"].astype(str)
    lbls_arr = gt["label"].astype(np.int32)
    scores_arr = p0_npz["anomaly_score"].astype(np.float64)
    orig_dec = p0_npz["calibrated_decision"].astype(np.int32)

    alt_dec = np.zeros_like(orig_dec)
    for cat in categories:
        cm = cats_arr == cat
        alt_dec[cm] = (scores_arr[cm] >= per_cat_calib[cat]["threshold_95pct"]).astype(np.int32)

    rows = []
    for cat in categories:
        cm = cats_arr == cat
        l_c = lbls_arr[cm]
        s_c = scores_arr[cm]
        d_orig = orig_dec[cm]
        d_alt = alt_dec[cm]
        auroc = float(roc_auc_score(l_c, s_c))
        tn0, fp0, fn0, tp0 = confusion_matrix(l_c, d_orig, labels=[0, 1]).ravel()
        tn1, fp1, fn1, tp1 = confusion_matrix(l_c, d_alt, labels=[0, 1]).ravel()
        s_norm = s_c[l_c == 0]
        s_anom = s_c[l_c == 1]
        rows.append({
            "category": cat,
            "n_calib": per_cat_calib[cat]["num_calib_normals"],
            "conformal_ge_19": per_cat_calib[cat]["conformal_95_valid_ge_19"],
            "emp_res": per_cat_calib[cat]["empirical_resolution"],
            "cat_thr": round(per_cat_calib[cat]["threshold_95pct"], 4),
            "image_auroc": round(auroc, 4),
            "norm_p50": round(float(np.median(s_norm)), 2),
            "norm_max": round(float(np.max(s_norm)), 2),
            "anom_p50": round(float(np.median(s_anom)), 2),
            "anom_max": round(float(np.max(s_anom)), 2),
            "orig_recall": round(float(tp0 / (tp0 + fn0)), 4),
            "orig_fpr": round(float(fp0 / (fp0 + tn0)), 4),
            "alt_recall": round(float(tp1 / (tp1 + fn1)), 4),
            "alt_fpr": round(float(fp1 / (fp1 + tn1)), 4),
            "alt_tp": int(tp1), "alt_fp": int(fp1), "alt_tn": int(tn1), "alt_fn": int(fn1),
        })

    with (docs_dir / "p0_calibration_comparison.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    tn0, fp0, fn0, tp0 = confusion_matrix(lbls_arr, orig_dec, labels=[0, 1]).ravel()
    tn1, fp1, fn1, tp1 = confusion_matrix(lbls_arr, alt_dec, labels=[0, 1]).ravel()
    anom_m = lbls_arr == 1
    rec_misses = int(((orig_dec[anom_m] == 0) & (alt_dec[anom_m] == 1)).sum())
    new_misses = int(((orig_dec[anom_m] == 1) & (alt_dec[anom_m] == 0)).sum())

    summary = {
        "orig_global": {"tp": int(tp0), "fp": int(fp0), "tn": int(tn0), "fn": int(fn0), "pooled_recall": round(float(tp0 / 1258), 4), "pooled_fpr": round(float(fp0 / 467), 4), "macro_recall": round(float(np.mean([r["orig_recall"] for r in rows])), 4), "macro_fpr": round(float(np.mean([r["orig_fpr"] for r in rows])), 4)},
        "alt_per_category": {"tp": int(tp1), "fp": int(fp1), "tn": int(tn1), "fn": int(fn1), "pooled_recall": round(float(tp1 / 1258), 4), "pooled_fpr": round(float(fp1 / 467), 4), "macro_recall": round(float(np.mean([r["alt_recall"] for r in rows])), 4), "macro_fpr": round(float(np.mean([r["alt_fpr"] for r in rows])), 4)},
        "recovered_misses": rec_misses,
        "new_misses": new_misses,
        "net_miss_reduction": rec_misses - new_misses,
        "pixel_ap_and_aupro_unchanged": True,
    }
    (docs_dir / "p0_calibration_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("P0 Calibration Analysis:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

