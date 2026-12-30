"""Phase 8B.2 isolated sequential CPU worker."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import resource
import time
from typing import Any, Dict, Iterable, Tuple

import cv2
import numpy as np
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score

from model.stage2.aupro_bounded import compute_bounded_aupro
from model.stage2.phase8b2_bounded_metrics import compute_exact_bounded_pixel_ap_auroc

ROOT_DIR = Path(__file__).resolve().parents[2]
AD1_DIR = ROOT_DIR / "mvtec_anomaly_detection"
PRED_DIR = ROOT_DIR / "runs/phase8b/predictions"
OUT_DIR = ROOT_DIR / "runs/phase8b2/stage_outputs"
SCRATCH_DIR = ROOT_DIR / "runs/phase8b2/scratch"

ALL_ARMS = [
    "B0_CNN_ONLY_NN", "B1_SWIN_ONLY_NN", "FIXED_0010_NN", "STATIC_BALANCED",
    "D_RELIABILITY_BALANCED", "D_MEAN_S2", "D_SHUFFLED_S2_LABEL_FREE", "P0_PATCH_NN",
]


def _iter_pairs(
    cat: str,
    arm: str,
    resolution: str,
    manifest_by_sid: Dict[str, Any],
) -> Iterable[Tuple[np.ndarray, np.ndarray]]:
    with np.load(PRED_DIR / f"{cat}_predictions.npz", allow_pickle=True) as npz:
        sids = [str(x) for x in npz["sample_id"].tolist()]
        if arm == "P0_PATCH_NN":
            p0_npz = np.load(ROOT_DIR / "runs/phase3f1/p0_patch_nn_test_final.npz", allow_pickle=True)
            p0_idx = {str(sid): i for i, sid in enumerate(p0_npz["sample_id"].tolist())}
            for sid in sids:
                rec = manifest_by_sid[sid]
                oh, ow = int(rec["height"]), int(rec["width"])
                raw_map = p0_npz["anomaly_map"][p0_idx[sid]].astype(np.float32)
                if rec["has_mask"] and rec.get("mask_path"):
                    m_nat = (np.array(Image.open(AD1_DIR / rec["mask_path"]).convert("L")) > 0).astype(np.uint8)
                else:
                    m_nat = np.zeros((oh, ow), dtype=np.uint8)
                if resolution == "448":
                    amap = cv2.resize(raw_map, (448, 448), interpolation=cv2.INTER_LINEAR)
                    mask = (cv2.resize(m_nat.astype(np.float32), (448, 448), interpolation=cv2.INTER_NEAREST) > 0.5).astype(np.uint8)
                else:
                    amap = cv2.resize(raw_map, (ow, oh), interpolation=cv2.INTER_LINEAR)
                    mask = m_nat
                yield amap, mask
        else:
            maps = npz[f"map448_{arm}"]
            for i, sid in enumerate(sids):
                rec = manifest_by_sid[sid]
                oh, ow = int(rec["height"]), int(rec["width"])
                raw_map = maps[i].astype(np.float32)
                if rec["has_mask"] and rec.get("mask_path"):
                    m_nat = (np.array(Image.open(AD1_DIR / rec["mask_path"]).convert("L")) > 0).astype(np.uint8)
                else:
                    m_nat = np.zeros((oh, ow), dtype=np.uint8)
                if resolution == "448":
                    amap = raw_map
                    mask = (cv2.resize(m_nat.astype(np.float32), (448, 448), interpolation=cv2.INTER_NEAREST) > 0.5).astype(np.uint8)
                else:
                    amap = cv2.resize(raw_map, (ow, oh), interpolation=cv2.INTER_LINEAR)
                    mask = m_nat
                yield amap, mask


def run_score_pair(cat: str, arm: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    out_p = OUT_DIR / f"pair_{cat}_{arm}.json"
    if out_p.is_file():
        return
    t0 = time.perf_counter()
    p1 = json.loads((ROOT_DIR / "model/data/manifests/v1/p1_one_class_mvtec_ad1.json").read_text())
    manifest_by_sid = {str(s["sample_id"]): s for s in p1["samples"]}

    # B: 448x448 fixed merge (AP/AUROC only; AUPRO at 448 reused or verified)
    t_448_0 = time.perf_counter()
    ap_448, auc_448 = compute_exact_bounded_pixel_ap_auroc(_iter_pairs(cat, arm, "448", manifest_by_sid), SCRATCH_DIR)
    t_448 = time.perf_counter() - t_448_0

    # C: Native resolution (AP, AUROC, AUPRO@0.05, AUPRO@0.30)
    t_nat_0 = time.perf_counter()
    ap_nat, auc_nat = compute_exact_bounded_pixel_ap_auroc(_iter_pairs(cat, arm, "native", manifest_by_sid), SCRATCH_DIR)
    t_ap_nat = time.perf_counter() - t_nat_0

    t_aupro05_0 = time.perf_counter()
    aupro_05_nat = compute_bounded_aupro(_iter_pairs(cat, arm, "native", manifest_by_sid), max_fpr=0.05, temp_root=SCRATCH_DIR)["aupro"]
    t_aupro05 = time.perf_counter() - t_aupro05_0

    t_aupro30_0 = time.perf_counter()
    aupro_30_nat = compute_bounded_aupro(_iter_pairs(cat, arm, "native", manifest_by_sid), max_fpr=0.30, temp_root=SCRATCH_DIR)["aupro"]
    t_aupro30 = time.perf_counter() - t_aupro30_0

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    out_obj = {
        "category": cat,
        "arm": arm,
        "b_448_pooled_pixel_ap": ap_448,
        "b_448_pooled_pixel_auroc": auc_448,
        "c_native_pooled_pixel_ap": ap_nat,
        "c_native_pooled_pixel_auroc": auc_nat,
        "c_native_aupro_0_05": aupro_05_nat,
        "c_native_aupro_0_30": aupro_30_nat,
        "timing_s": {
            "b_448_ap_auroc": round(t_448, 2),
            "c_native_ap_auroc": round(t_ap_nat, 2),
            "c_native_aupro_0_05": round(t_aupro05, 2),
            "c_native_aupro_0_30": round(t_aupro30, 2),
            "total": round(time.perf_counter() - t0, 2),
        },
        "peak_rss_mb": round(rss, 2),
    }
    out_p.write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
    print(f"DONE {cat} {arm}: total={out_obj['timing_s']['total']}s rss={out_obj['peak_rss_mb']}MB", flush=True)


def run_stage_c(cat: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    out_p = OUT_DIR / f"stage_c_native_{cat}.json"
    if out_p.is_file():
        return
    t0 = time.perf_counter()
    p1 = json.loads((ROOT_DIR / "model/data/manifests/v1/p1_one_class_mvtec_ad1.json").read_text())
    manifest_by_sid = {str(s["sample_id"]): s for s in p1["samples"]}
    calib_lock = json.loads((ROOT_DIR / "docs/phase8b/calibration_lock.json").read_text())
    p0_calib = json.loads((ROOT_DIR / "docs/phase3f1/calibration_lock.json").read_text())
    p0_th = float(p0_calib["global_image_threshold"])
    p0_npz = np.load(ROOT_DIR / "runs/phase3f1/p0_patch_nn_test_final.npz", allow_pickle=True)
    p0_idx = {str(sid): i for i, sid in enumerate(p0_npz["sample_id"].tolist())}

    npz = np.load(PRED_DIR / f"{cat}_predictions.npz", allow_pickle=True)
    sids = [str(x) for x in npz["sample_id"].tolist()]
    y = npz["is_anomalous"].astype(np.int32)
    dtypes = [str(x) for x in npz["defect_type"].tolist()]

    per_img_rows = []
    for i, sid in enumerate(sids):
        rec = manifest_by_sid[sid]
        oh, ow = int(rec["height"]), int(rec["width"])
        if rec["has_mask"] and rec.get("mask_path"):
            m_nat = (np.array(Image.open(AD1_DIR / rec["mask_path"]).convert("L")) > 0).astype(np.uint8)
            frac = float(m_nat.mean())
            sbin = "tiny" if frac <= 0.005 else ("small" if frac <= 0.02 else "medium_large")
        else:
            m_nat = np.zeros((oh, ow), dtype=np.uint8)
            sbin = "normal"

        row = {"category": cat, "sample_id": sid, "is_anomalous": int(y[i]), "defect_type": dtypes[i], "size_bin": sbin, "orig_h": oh, "orig_w": ow}
        for arm in ALL_ARMS:
            sc = float(p0_npz["anomaly_score"][p0_idx[sid]]) if arm == "P0_PATCH_NN" else float(npz[f"score_{arm}"][i])
            th = p0_th if arm == "P0_PATCH_NN" else float(calib_lock["thresholds"][cat][arm])
            row[f"score_{arm}"] = sc
            row[f"pred_{arm}"] = int(sc >= th)
            raw_m = p0_npz["anomaly_map"][p0_idx[sid]].astype(np.float32) if arm == "P0_PATCH_NN" else npz[f"map448_{arm}"][i].astype(np.float32)
            amap_nat = cv2.resize(raw_m, (ow, oh), interpolation=cv2.INTER_LINEAR)
            if y[i] == 1 and m_nat.any():
                ap_i, _ = compute_exact_bounded_pixel_ap_auroc([(amap_nat, m_nat)], SCRATCH_DIR)
                py, px = np.unravel_index(int(np.argmax(amap_nat)), amap_nat.shape)
                row[f"pix_ap_nat_{arm}"] = ap_i
                row[f"peak_in_gt_nat_{arm}"] = int(m_nat[py, px] > 0)
                row[f"region_mean_nat_{arm}"] = float(amap_nat[m_nat > 0].mean())
                row[f"bg_mean_nat_{arm}"] = float(amap_nat[m_nat == 0].mean())
            else:
                row[f"pix_ap_nat_{arm}"] = None
                row[f"peak_in_gt_nat_{arm}"] = None
                row[f"region_mean_nat_{arm}"] = None
                row[f"bg_mean_nat_{arm}"] = float(amap_nat.mean())
        per_img_rows.append(row)

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    out_p.write_text(json.dumps({
        "category": cat,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "peak_rss_mb": round(rss, 2),
        "per_img_rows": per_img_rows,
    }), encoding="utf-8")
    print(f"DONE stage_c_native {cat}: elapsed={round(time.perf_counter() - t0, 2)}s rss={round(rss, 2)}MB", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["score_pair", "stage_c"], required=True)
    ap.add_argument("--cat", required=True)
    ap.add_argument("--arm", default="")
    args = ap.parse_args()
    if args.mode == "score_pair":
        run_score_pair(args.cat, args.arm)
    else:
        run_stage_c(args.cat)


if __name__ == "__main__":
    main()

