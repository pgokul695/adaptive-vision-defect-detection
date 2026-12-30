"""Phase 8B.2 Step 1 & 2: Input inventory, protocol lock, and bounded-merge stress test."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import resource
import time
from typing import Any, Dict, List

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score
import yaml

from model.stage2.aupro_bounded import compute_bounded_aupro
import model.stage2.phase8b2_bounded_metrics as b2m

ROOT = Path(__file__).resolve().parents[2]
DOCS_8B2 = ROOT / "docs/phase8b2"
RUNS_8B2 = ROOT / "runs/phase8b2"
AD1_DIR = ROOT / "mvtec_anomaly_detection"
PRED_DIR = ROOT / "runs/phase8b/predictions"

CATS = ["screw", "cable", "grid", "capsule", "wood"]
ALL_ARMS = [
    "B0_CNN_ONLY_NN", "B1_SWIN_ONLY_NN", "FIXED_0010_NN", "STATIC_BALANCED",
    "D_RELIABILITY_BALANCED", "D_MEAN_S2", "D_SHUFFLED_S2_LABEL_FREE", "P0_PATCH_NN",
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _exact_aupro_ref(maps: list[np.ndarray], masks: list[np.ndarray], max_fpr: float = 0.05) -> float:
    from scipy.ndimage import label
    comps = []
    neg_scores = []
    total_neg = 0
    for amap, mask in zip(maps, masks):
        m = (mask > 0).astype(np.uint8)
        neg_scores.append(amap[m == 0].ravel())
        total_neg += int((m == 0).sum())
        lbl, n_c = label(m, structure=np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.int32))
        for c in range(1, n_c + 1):
            sc = np.sort(amap[lbl == c].ravel())
            comps.append(sc)
    neg_all = np.sort(np.concatenate(neg_scores))
    ths = np.unique(np.concatenate([neg_all] + comps))[::-1]
    fprs, pros = [0.0], [0.0]
    for th in ths:
        fp = len(neg_all) - int(np.searchsorted(neg_all, th, side="left"))
        fpr = fp / max(1, total_neg)
        if comps:
            pro = float(np.mean([(len(c) - int(np.searchsorted(c, th, side="left"))) / len(c) for c in comps]))
        else:
            pro = 0.0
        fprs.append(fpr)
        pros.append(pro)
        if fpr >= max_fpr:
            break
    fpr_arr = np.array(fprs, dtype=np.float64)
    pro_arr = np.array(pros, dtype=np.float64)
    if fpr_arr[-1] > max_fpr and len(fpr_arr) >= 2:
        t = (max_fpr - fpr_arr[-2]) / max(1e-12, fpr_arr[-1] - fpr_arr[-2])
        pro_arr[-1] = pro_arr[-2] + t * (pro_arr[-1] - pro_arr[-2])
        fpr_arr[-1] = max_fpr
    elif fpr_arr[-1] < max_fpr:
        fpr_arr = np.append(fpr_arr, max_fpr)
        pro_arr = np.append(pro_arr, pro_arr[-1])
    return float(np.trapz(pro_arr, fpr_arr) / max_fpr)


def run_prepare() -> None:
    DOCS_8B2.mkdir(parents=True, exist_ok=True)
    RUNS_8B2.mkdir(parents=True, exist_ok=True)
    scratch = RUNS_8B2 / "scratch"
    scratch.mkdir(parents=True, exist_ok=True)

    # 1. Verify inputs & geometry inventory
    p1 = json.loads((ROOT / "model/data/manifests/v1/p1_one_class_mvtec_ad1.json").read_text())
    manifest_by_sid = {str(s["sample_id"]): s for s in p1["samples"]}
    p0_npz = np.load(ROOT / "runs/phase3f1/p0_patch_nn_test_final.npz", allow_pickle=True)
    p0_idx = {str(sid): i for i, sid in enumerate(p0_npz["sample_id"].tolist())}

    inv_rows: List[Dict[str, Any]] = []
    total_images = 0
    for cat in CATS:
        npz_path = PRED_DIR / f"{cat}_predictions.npz"
        npz_hash = _sha256(npz_path)
        with np.load(npz_path, allow_pickle=True) as npz:
            sids = [str(x) for x in npz["sample_id"].tolist()]
            y = npz["is_anomalous"].astype(np.int32)
            total_images += len(sids)
            sample_m = manifest_by_sid[sids[0]]
            orig_h, orig_w = int(sample_m["height"]), int(sample_m["width"])
            all_same_dims = all(
                int(manifest_by_sid[s]["height"]) == orig_h and int(manifest_by_sid[s]["width"]) == orig_w
                for s in sids
            )
            assert all_same_dims, f"Mixed dimensions in {cat}"
            p0_present = all(s in p0_idx for s in sids)
            assert p0_present, f"Missing P0 sample_ids in {cat}"
            n_def = int((y == 1).sum())
            n_norm = int((y == 0).sum())
            # Count native positive pixels & connected components and check if any defect is lost at 448x448
            nat_pos_px = 0
            pos_448_px = 0
            nat_cc = 0
            cc_448 = 0
            defects_lost_at_448 = 0
            for i, sid in enumerate(sids):
                rec = manifest_by_sid[sid]
                if rec["has_mask"] and rec.get("mask_path"):
                    m_nat = (np.array(Image.open(AD1_DIR / rec["mask_path"]).convert("L")) > 0).astype(np.uint8)
                    m_448 = (cv2.resize(m_nat.astype(np.float32), (448, 448), interpolation=cv2.INTER_NEAREST) > 0.5).astype(np.uint8)
                    nat_pos_px += int(m_nat.sum())
                    pos_448_px += int(m_448.sum())
                    n_c_nat, _ = cv2.connectedComponents(m_nat, connectivity=4)
                    n_c_448, _ = cv2.connectedComponents(m_448, connectivity=4)
                    nat_cc += max(0, n_c_nat - 1)
                    cc_448 += max(0, n_c_448 - 1)
                    if m_nat.sum() > 0 and m_448.sum() == 0:
                        defects_lost_at_448 += 1
            for arm in ALL_ARMS:
                inv_rows.append({
                    "category": cat,
                    "arm": arm,
                    "n_images": len(sids),
                    "n_def": n_def,
                    "n_norm": n_norm,
                    "orig_geometry": f"{orig_h}x{orig_w}",
                    "raw_map_geometry": "224x224" if arm == "P0_PATCH_NN" else "448x448",
                    "native_positive_pixels": nat_pos_px,
                    "native_negative_pixels": len(sids) * orig_h * orig_w - nat_pos_px,
                    "pos_pixels_448": pos_448_px,
                    "native_connected_components_4conn": nat_cc,
                    "connected_components_448_4conn": cc_448,
                    "defects_lost_at_448": defects_lost_at_448,
                    "source_npz": str(npz_path.relative_to(ROOT)) if arm != "P0_PATCH_NN" else "runs/phase3f1/p0_patch_nn_test_final.npz",
                    "source_npz_sha256": npz_hash if arm != "P0_PATCH_NN" else _sha256(ROOT / "runs/phase3f1/p0_patch_nn_test_final.npz"),
                })

    assert total_images == 599, f"Expected 599 images, got {total_images}"
    assert len(inv_rows) == 40, f"Expected 40 rows, got {len(inv_rows)}"
    pd.DataFrame(inv_rows).to_csv(DOCS_8B2 / "prediction_and_geometry_inventory.csv", index=False)

    # 2. Freeze protocol & lock
    protocol = {
        "phase": "Phase 8B.2",
        "title": "Versioned CPU-Only Localization Rescoring (448x448 Fixed Merge vs Native Resolution)",
        "constraints": {
            "cpu_only": True,
            "max_rss_target_gib": 6.0,
            "max_rss_ceiling_gib": 8.0,
            "min_host_mem_available_gib": 6.0,
            "min_disk_free_gib": 15.0,
            "max_additional_storage_gib": 12.0,
            "wall_clock_cap_minutes": 120,
            "no_dev_shm_scratch": True,
        },
        "geometry": {
            "preprocessing": "PairedTransform(profile='test') direct BILINEAR resize (no crop or padding)",
            "restoration_448_to_native": "cv2.resize(..., (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)",
            "restoration_p0_224_to_native": "cv2.resize(..., (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)",
            "mask_native": "uint8 binary > 0 at original mask dimensions, never resized down",
            "preserve_raw_distances": True,
        },
        "metrics": {
            "pooled_pixel_ap": "Exact stepwise AP via phase8b2_bounded_metrics.compute_exact_bounded_pixel_ap_auroc",
            "pooled_pixel_auroc": "Exact trapezoidal AUROC via phase8b2_bounded_metrics.compute_exact_bounded_pixel_ap_auroc",
            "per_image_pixel_ap": "Mean exact stepwise AP over defective images only",
            "aupro_0_05": "aupro_bounded.compute_bounded_aupro(max_fpr=0.05)",
            "aupro_0_30": "aupro_bounded.compute_bounded_aupro(max_fpr=0.30)",
        },
        "git_history_note": "Original pre-8B.1 phase8br_bounded_metrics.py was untracked in git; exact historical binary cannot be recovered from git.",
    }
    proto_path = DOCS_8B2 / "phase8b2_protocol.yaml"
    proto_path.write_text(yaml.safe_dump(protocol, sort_keys=False), encoding="utf-8")

    locked_files = [
        "docs/phase8b2/phase8b2_protocol.yaml",
        "model/stage2/phase8b2_bounded_metrics.py",
        "model/stage2/phase8br_bounded_metrics.py",
        "model/stage2/aupro_bounded.py",
        "docs/phase8b/calibration_lock.json",
        "docs/phase3f1/calibration_lock.json",
        "docs/phase8b/model_comparison.csv",
        "runs/phase3f1/p0_patch_nn_test_final.npz",
    ] + [f"runs/phase8b/predictions/{c}_predictions.npz" for c in CATS]
    lock_obj = {
        "protocol_sha256": _sha256(proto_path),
        "locked_inputs": {rel: _sha256(ROOT / rel) for rel in locked_files},
    }
    (DOCS_8B2 / "phase8b2_protocol_lock.json").write_text(json.dumps(lock_obj, indent=2), encoding="utf-8")

    # 3. Stress test fixed-buffer bounded merge across pathological fixtures
    rng = np.random.Generator(np.random.PCG64(2026))
    fixtures = []

    # Fixture A: constant scores (with >1 run)
    f_const_s = [np.full((64, 64), 3.25, dtype=np.float32) for _ in range(4)]
    f_const_y = [(rng.random((64, 64)) > 0.8).astype(np.uint8) for _ in range(4)]
    fixtures.append(("constant_all_equal", f_const_s, f_const_y))

    # Fixture B: highly tied across runs
    vals = np.array([0.5, 2.5, 7.75, 14.0, 22.5], dtype=np.float32)
    f_tied_s = [rng.choice(vals, size=(64, 64)).astype(np.float32) for _ in range(4)]
    f_tied_y = [(rng.random((64, 64)) > 0.85).astype(np.uint8) for _ in range(4)]
    fixtures.append(("highly_tied_across_runs", f_tied_s, f_tied_y))

    # Fixture C: tightly clustered FP32
    f_clust_s = [(10.0 + rng.normal(0.0, 1e-5, size=(64, 64))).astype(np.float32) for _ in range(4)]
    f_clust_y = [(rng.random((64, 64)) > 0.9).astype(np.uint8) for _ in range(4)]
    fixtures.append(("tightly_clustered_fp32", f_clust_s, f_clust_y))

    # Fixture D: imbalanced + unbounded FP32 (> 1.0) with boundary ties
    f_imb_s = [rng.uniform(0.0, 85.0, size=(64, 64)).astype(np.float32) for _ in range(4)]
    for s in f_imb_s:
        s[0:8, 0:8] = 42.125
    f_imb_y = [np.zeros((64, 64), dtype=np.uint8) for _ in range(4)]
    f_imb_y[1][2:5, 2:5] = 1
    f_imb_y[3][20:24, 20:24] = 1
    fixtures.append(("imbalanced_unbounded_fp32", f_imb_s, f_imb_y))

    orig_cap = b2m.RUN_CAP_PIXELS
    orig_chunk = b2m.MERGE_CHUNK_PIXELS
    parity_results = []
    try:
        b2m.RUN_CAP_PIXELS = 1500  # Force >= 11 sorted runs on 16,384 px
        b2m.MERGE_CHUNK_PIXELS = 512  # Force multi-chunk streaming across tie boundaries
        for name, maps, masks in fixtures:
            ap_b, auc_b = b2m.compute_exact_bounded_pixel_ap_auroc(zip(maps, masks), scratch)
            aupro_b = compute_bounded_aupro(zip(maps, masks), max_fpr=0.05, temp_root=scratch)["aupro"]
            s_flat = np.concatenate([m.ravel() for m in maps])
            y_flat = np.concatenate([m.ravel() for m in masks])
            # Sklearn AP & AUROC
            ap_sk = float(average_precision_score(y_flat, s_flat))
            auc_sk = float(roc_auc_score(y_flat, s_flat))
            aupro_ref = _exact_aupro_ref(maps, masks, max_fpr=0.05)
            parity_results.append({
                "fixture": name,
                "ap_bounded": ap_b,
                "ap_sklearn": ap_sk,
                "ap_diff": abs(ap_b - ap_sk),
                "auroc_bounded": auc_b,
                "auroc_sklearn": auc_sk,
                "auroc_diff": abs(auc_b - auc_sk),
                "aupro_0_05_bounded": aupro_b,
                "aupro_0_05_ref": aupro_ref,
                "aupro_diff": abs(aupro_b - aupro_ref),
                "passed": bool(abs(ap_b - ap_sk) <= 1e-10 and abs(auc_b - auc_sk) <= 1e-10 and abs(aupro_b - aupro_ref) <= 1e-4),
            })
    finally:
        b2m.RUN_CAP_PIXELS = orig_cap
        b2m.MERGE_CHUNK_PIXELS = orig_chunk

    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    parity_out = {
        "all_passed": all(r["passed"] for r in parity_results),
        "forced_run_cap_pixels": 1500,
        "forced_merge_chunk_pixels": 512,
        "peak_rss_mb": round(rss_mb, 2),
        "fixtures": parity_results,
    }
    (DOCS_8B2 / "numerical_parity_and_memory.json").write_text(json.dumps(parity_out, indent=2), encoding="utf-8")
    print("PREPARE COMPLETE:", parity_out["all_passed"], "peak_rss_mb:", parity_out["peak_rss_mb"])


if __name__ == "__main__":
    run_prepare()

