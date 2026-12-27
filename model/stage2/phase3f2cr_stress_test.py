"""Phase 3F.2C-R Section 5: Stress-test external k-way merge AUPRO & Pixel AP."""
from __future__ import annotations

import json
import resource
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

from model.stage2.aupro_bounded import compute_bounded_aupro
from model.stage2.aupro_reference import compute_reference_aupro

ROOT_DIR = Path(__file__).resolve().parent.parent.parent


def main() -> None:
    scratch = ROOT_DIR / "runs/phase3f2c/tmp_scratch"
    scratch.mkdir(parents=True, exist_ok=True)
    report = {}

    # 1. Exact parity on tractable fixtures
    rng = np.random.default_rng(7)
    gt = np.zeros((4, 32, 32), dtype=np.uint8)
    gt[0, 4:6, 4:20] = 1
    gt[1, 10:18, 10:18] = 1
    gt[2, 2:4, 2:4] = 1

    fixtures = {
        "constant": np.full((4, 32, 32), 0.25, dtype=np.float32),
        "clustered_ties": np.where(rng.random((4, 32, 32)) < 0.9, 1e-5, rng.uniform(0, 1, (4, 32, 32))).astype(np.float32),
        "random": rng.uniform(0, 1, (4, 32, 32)).astype(np.float32),
    }
    for name, pm in fixtures.items():
        ref_au = compute_reference_aupro(pm, gt, max_fpr=0.05)["aupro"]
        ref_ap = float(average_precision_score(gt.ravel(), pm.ravel()))
        bnd = compute_bounded_aupro((pm, gt), max_fpr=0.05, temp_root=scratch, compute_ap=True)
        assert abs(bnd["aupro"] - ref_au) < 1e-12, f"{name} aupro: {bnd['aupro']} vs {ref_au}"
        assert abs(bnd["pixel_ap"] - ref_ap) < 1e-12, f"{name} ap: {bnd['pixel_ap']} vs {ref_ap}"
        report[f"parity_{name}"] = {"aupro_diff": abs(bnd["aupro"] - ref_au), "ap_diff": abs(bnd["pixel_ap"] - ref_ap)}

    # 2. Native scaling tests (2448x2048 N=10, 25, 40 clustered; 4224x1056 N=25 clustered)
    def _gen(n, h, w, mode):
        r = np.random.default_rng(42)
        for i in range(n):
            if mode == "clustered":
                pm = np.full((h, w), 1e-5, dtype=np.float32)
                if i == 0:
                    pm[100:120, 100:200] = 0.8
            else:
                pm = r.uniform(0, 1, size=(h, w)).astype(np.float32)
            gm = np.zeros((h, w), dtype=np.uint8)
            if i == 0:
                gm[100:120, 100:200] = 1
            yield pm, gm

    for label, n, h, w, mode in [
        ("2448x2048_n10_clustered", 10, 2048, 2448, "clustered"),
        ("2448x2048_n25_clustered", 25, 2048, 2448, "clustered"),
        ("2448x2048_n40_clustered", 40, 2048, 2448, "clustered"),
        ("4224x1056_n25_clustered", 25, 1056, 4224, "clustered"),
        ("2448x2048_n10_random", 10, 2048, 2448, "random"),
    ]:
        t0 = time.perf_counter()
        res = compute_bounded_aupro(_gen(n, h, w, mode), max_fpr=0.05, temp_root=scratch, compute_ap=True)
        dt = time.perf_counter() - t0
        rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        assert list(scratch.iterdir()) == [], "Scratch not cleaned!"
        report[label] = {
            "aupro": round(res["aupro"], 6),
            "pixel_ap": round(res["pixel_ap"], 6),
            "elapsed_sec": round(dt, 2),
            "peak_rss_mb": round(rss_mb, 1),
            "temp_mb": round(res["temp_bytes_peak"] / (1024 ** 2), 1),
        }
        print(f"[STRESS] {label:25s}: time={dt:5.2f}s peak_rss={rss_mb:6.1f}MB temp={report[label]['temp_mb']:6.1f}MB")

    (ROOT_DIR / "docs/phase3f2cr/stress_test_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

