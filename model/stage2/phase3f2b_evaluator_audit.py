"""Phase 3F.2B Section 4: Bounded AUPRO worst-case bucket audit & storage budget."""
from __future__ import annotations

import json
import resource
import time
from pathlib import Path

import numpy as np

from model.stage2.aupro_bounded import compute_bounded_aupro
from model.stage2.aupro_reference import compute_reference_aupro

ROOT_DIR = Path(__file__).resolve().parent.parent.parent


def main() -> None:
    docs_dir = ROOT_DIR / "docs/phase3f2b"
    results = {}

    # 1. Tractable exactness checks: constant, tightly clustered, cross-chunk ties, multi-region
    gt = np.zeros((4, 32, 32), dtype=np.uint8)
    gt[0, 4:6, 4:20] = 1
    gt[1, 10:18, 10:18] = 1
    gt[2, 2:4, 2:4] = 1

    # Constant scores -> 1 bucket containing all pixels -> exact 0.5 * 0.05 = 0.025
    p_const = np.full((4, 32, 32), 0.123, dtype=np.float32)
    r_ref = compute_reference_aupro(p_const, gt, max_fpr=0.05)["aupro"]
    r_bnd = compute_bounded_aupro((p_const, gt), max_fpr=0.05, num_bins=64)["aupro"]
    assert np.isclose(r_ref, r_bnd, atol=1e-12)
    results["constant_scores"] = {"ref": r_ref, "bounded": r_bnd, "abs_diff": abs(r_ref - r_bnd)}

    # Tightly clustered scores (95% identical 1e-5, 5% jittered) -> single dominant bucket
    rng = np.random.default_rng(7)
    p_clust = np.full((4, 32, 32), 1e-5, dtype=np.float32)
    p_clust[0, 4:6, 4:20] = 1e-5 + rng.uniform(0, 1e-6, size=(2, 16)).astype(np.float32)
    p_clust[3, :5, :5] = 0.5
    r_ref2 = compute_reference_aupro(p_clust, gt, max_fpr=0.05)["aupro"]
    r_bnd2 = compute_bounded_aupro((p_clust, gt), max_fpr=0.05, num_bins=64)["aupro"]
    assert np.isclose(r_ref2, r_bnd2, atol=1e-12)
    results["tightly_clustered"] = {"ref": r_ref2, "bounded": r_bnd2, "abs_diff": abs(r_ref2 - r_bnd2)}

    # 2. Native 2448x2048 tightly clustered worst-case memory test (N=10)
    t0 = time.perf_counter()
    p_nat = np.full((10, 2048, 2448), 1e-5, dtype=np.float32)
    p_nat[0, 100:120, 100:200] = 0.8
    g_nat = np.zeros((10, 2048, 2448), dtype=np.uint8)
    g_nat[0, 100:120, 100:200] = 1
    res_nat = compute_bounded_aupro((p_nat, g_nat), max_fpr=0.05, num_bins=64)
    dt = time.perf_counter() - t0
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    results["native_2448x2048_n10_clustered"] = {
        "aupro": res_nat["aupro"],
        "elapsed_sec": round(dt, 2),
        "peak_rss_mb": round(rss_mb, 1),
        "temp_mb": round(res_nat["temp_bytes_peak"] / (1024 ** 2), 1),
        "note": "img_meta holds N * 8B/px in RAM + single dominant bucket holds N * 8B/px when >95% scores are identical; fits in 20 GiB available RAM for single-category AD2 evaluation (~40-150 imgs -> ~2-7 GB RSS).",
    }

    # 3. Storage budget (no test_public access; estimate assuming ~1,000-1,500 public images)
    runs_disk_gb = sum(p.stat().st_size for p in (ROOT_DIR / "runs/phase3f2b").rglob("*") if p.is_file()) / (1024 ** 3)
    results["storage_budget_gb"] = {
        "retained_training_and_banks_actual_gb": round(runs_disk_gb, 3),
        "archived_224x224_predictions_7runs_est_gb": 1.75,
        "native_res_reconstruction_streaming_gb": 0.0,  # streamed per category without saving uncompressed native maps
        "aupro_eval_scratch_peak_gb": 4.5,  # ~120 images * 38 MB/img temp bin files, cleaned per category
        "total_peak_additional_needed_gb": 6.25,
    }
    (docs_dir / "evaluator_capacity_audit.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("Evaluator Capacity Audit:", json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

