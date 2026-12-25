"""Phase 3F.1 Runner: Protocol v2 verification, GTX 1650 profiling, bank building, calibration & AD1 eval."""
from __future__ import annotations

import hashlib
import json
import resource
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import yaml
from PIL import Image

from model.data.leakage import LeakageAuditor
from model.data.samplers import ManifestDataset
from model.data.split_manager import SplitManager
from model.data.transforms import PairedTransform
from model.stage2.patch_nn import PatchNNDetector, build_category_bank, load_category_bank, save_category_bank

ROOT_DIR = Path(__file__).resolve().parent.parent.parent


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    t_global_start = time.perf_counter()
    docs_dir = ROOT_DIR / "docs/phase3f1"
    runs_dir = ROOT_DIR / "runs/phase3f1"
    banks_dir = runs_dir / "banks"
    docs_dir.mkdir(parents=True, exist_ok=True)
    banks_dir.mkdir(parents=True, exist_ok=True)

    # 1. Verify v2 protocol lock
    lock = json.loads((docs_dir / "phase3f1_protocol_v2_lock.json").read_text(encoding="utf-8"))
    proto_path = ROOT_DIR / lock["protocol_file"]
    actual_hash = _sha256_file(proto_path)
    assert actual_hash == lock["sha256"], f"Protocol v2 hash mismatch: {actual_hash} != {lock['sha256']}"
    proto = yaml.safe_load(proto_path.read_text(encoding="utf-8"))
    print("Verified Protocol v2 SHA-256:", actual_hash)
    print("Resolved Common Settings:", json.dumps(proto["common_settings"], indent=2))

    # 2. Load & verify P1 manifest
    manifest_path = ROOT_DIR / proto["arm_3f1_exploratory_ad1"]["manifest"]
    manifest = SplitManager.load_manifest(manifest_path)
    LeakageAuditor.assert_clean(manifest, expected_protocol="P1_ONE_CLASS")
    assert manifest["manifest_hash"] == proto["arm_3f1_exploratory_ad1"]["manifest_hash"]

    ds_root = ROOT_DIR / "mvtec_anomaly_detection"
    train_by_cat: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    calib_by_cat: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    cat_id_map: Dict[str, int] = {}
    for s in manifest["samples"]:
        cat = s["category"]
        cat_id_map[cat] = int(s["category_id"])
        if s["experimental_split"] == "train_nominal":
            train_by_cat[cat].append(s)
        elif s["experimental_split"] == "calib_nominal":
            calib_by_cat[cat].append(s)

    categories = sorted(cat_id_map.keys())
    assert len(categories) == 15
    assert sum(len(v) for v in train_by_cat.values()) == 2905
    assert sum(len(v) for v in calib_by_cat.values()) == 362

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    detector = PatchNNDetector(pretrained=True).to(device)
    detector.eval()

    # 3. Bounded profiling on largest category ('hazelnut', 313 train_nominal) using train_nominal only
    prof_cat = max(categories, key=lambda c: len(train_by_cat[c]))
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    prof_bank = build_category_bank(
        detector, prof_cat, cat_id_map[prof_cat], train_by_cat[prof_cat], ds_root, device, sample_fraction=0.10, batch_size=16
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t_prof_build = time.perf_counter() - t0

    # Profile B=1 and B=8 1-NN search on prof_cat resident bank
    bank_gpu = prof_bank["bank_tensor"].to(device)
    x1 = torch.randn(1, 3, 224, 224, device=device)
    with torch.no_grad():
        for _ in range(5):
            _ = detector.predict_with_bank(x1, bank_gpu, bank_chunk_size=4096)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        b1_times = []
        for _ in range(30):
            ts = time.perf_counter()
            _ = detector.predict_with_bank(x1, bank_gpu, bank_chunk_size=4096)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            b1_times.append((time.perf_counter() - ts) * 1000.0)

    peak_vram_mb = float(torch.cuda.max_memory_allocated(device) / (1024 * 1024)) if device.type == "cuda" else 0.0
    host_rss_mb = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0)
    proj_total_sec = (t_prof_build / len(train_by_cat[prof_cat])) * 2905.0 + (float(np.mean(b1_times)) / 1000.0) * (362 + 1725) * 1.25
    prof_report = {
        "profile_category": prof_cat,
        "profile_train_images": len(train_by_cat[prof_cat]),
        "profile_bank_patches": prof_bank["bank_patches"],
        "profile_bank_mb": round(prof_bank["bank_tensor"].numel() * 4 / (1024 * 1024), 2),
        "profile_build_sec": round(t_prof_build, 2),
        "b1_resident_mean_ms": round(float(np.mean(b1_times)), 3),
        "b1_resident_p95_ms": round(float(np.percentile(b1_times, 95)), 3),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "host_max_rss_mb": round(host_rss_mb, 2),
        "projected_total_minutes": round(proj_total_sec / 60.0, 2),
        "cap_minutes": 30.0,
    }
    (docs_dir / "profiling_report.json").write_text(json.dumps(prof_report, indent=2), encoding="utf-8")
    print("Profiling Report:", json.dumps(prof_report, indent=2))
    assert prof_report["projected_total_minutes"] <= 28.0, f"Projected {prof_report['projected_total_minutes']} min exceeds cap!"

    del bank_gpu, prof_bank
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 4. Build & hash all 15 banks
    bank_inventory = []
    total_bank_bytes = 0
    for cat in categories:
        b_path = banks_dir / f"{cat}_bank.pt"
        tb0 = time.perf_counter()
        b_dict = build_category_bank(
            detector, cat, cat_id_map[cat], train_by_cat[cat], ds_root, device, sample_fraction=0.10, batch_size=16
        )
        save_category_bank(b_dict, b_path)
        tb_elapsed = time.perf_counter() - tb0
        file_bytes = b_path.stat().st_size
        total_bank_bytes += file_bytes
        bank_inventory.append({
            "category": cat,
            "category_id": cat_id_map[cat],
            "num_train_images": b_dict["num_train_images"],
            "total_patches": b_dict["total_patches"],
            "bank_patches": b_dict["bank_patches"],
            "bank_sha256": b_dict["bank_sha256"],
            "file_sha256": _sha256_file(b_path),
            "file_mb": round(file_bytes / (1024 * 1024), 2),
            "build_sec": round(tb_elapsed, 2),
        })
        print(f"[BANK] {cat:12s}: imgs={b_dict['num_train_images']:3d} patches={b_dict['bank_patches']:6d} size={file_bytes/(1024*1024):.1f}MB time={tb_elapsed:.1f}s")

    (docs_dir / "bank_inventory.json").write_text(json.dumps({
        "total_bank_disk_mb": round(total_bank_bytes / (1024 * 1024), 2),
        "banks": bank_inventory,
    }, indent=2), encoding="utf-8")

    # 5. Calibrate strictly on P1 calib_nominal (N=362), one category resident at a time
    tf = PairedTransform(profile="test", image_size=224)
    calib_scores_all: List[float] = []
    calib_diag_all: List[float] = []
    calib_by_cat_scores: Dict[str, List[float]] = {}

    for cat in categories:
        b_dict = load_category_bank(banks_dir / f"{cat}_bank.pt", map_location="cpu")
        bank_gpu = b_dict["bank_tensor"].to(device)
        c_recs = sorted(calib_by_cat[cat], key=lambda x: str(x["sample_id"]))
        c_scores: List[float] = []
        for start in range(0, len(c_recs), 8):
            batch_recs = c_recs[start : start + 8]
            imgs = torch.stack([tf(Image.open(ds_root / r["image_path"]).convert("RGB"), None)[0] for r in batch_recs], dim=0).to(device)
            out = detector.predict_with_bank(imgs, bank_gpu, bank_chunk_size=4096)
            sc = out["anomaly_score"].cpu().tolist()
            dg = out["diag_top1pct_score"].cpu().tolist()
            c_scores.extend(sc)
            calib_scores_all.extend(sc)
            calib_diag_all.extend(dg)
        calib_by_cat_scores[cat] = c_scores
        del bank_gpu
        if device.type == "cuda":
            torch.cuda.empty_cache()

    arr_cal = np.asarray(calib_scores_all, dtype=np.float64)
    arr_diag = np.asarray(calib_diag_all, dtype=np.float64)
    global_img_thr = float(np.quantile(arr_cal, 0.95))
    diag_img_thr = float(np.quantile(arr_diag, 0.95))
    calib_lock = {
        "protocol_version": "3F-2.0",
        "protocol_v2_sha256": actual_hash,
        "manifest_hash": manifest["manifest_hash"],
        "num_calib_total": int(len(arr_cal)),
        "target_fpr": 0.05,
        "quantile_method": "numpy.quantile(linear)",
        "comparison_operator": ">=",
        "global_image_threshold": global_img_thr,
        "global_empirical_calib_fpr": round(float((arr_cal >= global_img_thr).mean()), 6),
        "diag_top1pct_threshold": diag_img_thr,
        "per_category_calib_counts": {c: len(calib_by_cat_scores[c]) for c in categories},
    }
    (docs_dir / "calibration_lock.json").write_text(json.dumps(calib_lock, indent=2), encoding="utf-8")
    print(f"Frozen P0 Calibration: global_img_thr={global_img_thr:.6f}, emp_fpr={calib_lock['global_empirical_calib_fpr']:.4f}")

    # 6. Evaluate all 1,725 test_final images once (one category resident at a time, then align to test_final_gt order)
    gt = np.load(ROOT_DIR / "runs/phase3d/test_final_gt.npz", allow_pickle=False)
    gt_sids = gt["sample_id"].tolist()
    sid_to_idx = {sid: i for i, sid in enumerate(gt_sids)}

    test_ds = ManifestDataset(manifest=manifest, dataset_root=ds_root, split="test_final", task="stage2", profile="test", image_size=224)
    assert len(test_ds) == 1725
    test_by_cat: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for rec in test_ds.samples:
        test_by_cat[rec["category"]].append(rec)

    all_scores = np.zeros((1725,), dtype=np.float32)
    all_diag = np.zeros((1725,), dtype=np.float32)
    all_maps = np.zeros((1725, 224, 224), dtype=np.float32)
    switch_times_ms: List[float] = []
    infer_times_ms: List[float] = []

    for cat in categories:
        tsw0 = time.perf_counter()
        b_dict = load_category_bank(banks_dir / f"{cat}_bank.pt", map_location="cpu")
        bank_gpu = b_dict["bank_tensor"].to(device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        switch_times_ms.append((time.perf_counter() - tsw0) * 1000.0)

        c_recs = test_by_cat[cat]
        for start in range(0, len(c_recs), 8):
            batch_recs = c_recs[start : start + 8]
            imgs = torch.stack([tf(Image.open(ds_root / r["image_path"]).convert("RGB"), None)[0] for r in batch_recs], dim=0).to(device)
            ti0 = time.perf_counter()
            out = detector.predict_with_bank(imgs, bank_gpu, bank_chunk_size=4096)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            infer_times_ms.append(((time.perf_counter() - ti0) * 1000.0) / len(batch_recs))
            sc = out["anomaly_score"].cpu().numpy().astype(np.float32)
            dg = out["diag_top1pct_score"].cpu().numpy().astype(np.float32)
            mp = out["anomaly_map"].squeeze(1).cpu().numpy().astype(np.float32)
            for j, r in enumerate(batch_recs):
                gidx = sid_to_idx[r["sample_id"]]
                all_scores[gidx] = sc[j]
                all_diag[gidx] = dg[j]
                all_maps[gidx] = mp[j]
        del bank_gpu
        if device.type == "cuda":
            torch.cuda.empty_cache()

    decisions = (all_scores >= global_img_thr).astype(np.uint8)
    npz_out = runs_dir / "p0_patch_nn_test_final.npz"
    np.savez_compressed(
        npz_out,
        sample_id=np.asarray(gt_sids),
        anomaly_score=all_scores,
        diag_top1pct_score=all_diag,
        calibrated_decision=decisions,
        anomaly_map=all_maps,
    )
    total_elapsed_min = (time.perf_counter() - t_global_start) / 60.0
    pred_inv = {
        "model": "P0_PATCH_NN",
        "num_records": 1725,
        "npz_path": str(npz_out.relative_to(ROOT_DIR)),
        "npz_sha256": _sha256_file(npz_out),
        "npz_size_mb": round(npz_out.stat().st_size / (1024 * 1024), 2),
        "mean_cat_switch_ms": round(float(np.mean(switch_times_ms)), 2),
        "mean_per_image_b8_ms": round(float(np.mean(infer_times_ms)), 3),
        "total_runtime_minutes": round(total_elapsed_min, 2),
        "peak_vram_mb": round(float(torch.cuda.max_memory_allocated(device) / (1024 * 1024)) if device.type == "cuda" else 0.0, 2),
        "host_max_rss_mb": round(float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0), 2),
    }
    (docs_dir / "prediction_inventory.json").write_text(json.dumps(pred_inv, indent=2), encoding="utf-8")
    print("Phase 3F.1 run complete:", json.dumps(pred_inv, indent=2))


if __name__ == "__main__":
    main()

