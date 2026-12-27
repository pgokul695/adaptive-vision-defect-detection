"""Phase 5B Task 6: Latency, cold-start, warm, category-switching, and HTTP overhead benchmark."""
from __future__ import annotations

import json
import resource
import time
from pathlib import Path

import numpy as np
import torch

from model.stage5.ad1_live_pipeline import AD1LivePipeline
from model.stage5.phase5a_replay import resolve_ad1_image_path

ROOT_DIR = Path(__file__).resolve().parent.parent.parent


def main() -> None:
    p1 = json.loads((ROOT_DIR / "model/data/manifests/v1/p1_one_class_mvtec_ad1.json").read_text(encoding="utf-8"))
    by_cat = {}
    for s in p1["samples"]:
        if s["experimental_split"] == "test_final" and s["status"] == "anomalous" and s["category"] not in by_cat:
            by_cat[s["category"]] = resolve_ad1_image_path(s["image_path"]).read_bytes()

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t_cold0 = time.perf_counter()
    pipe = AD1LivePipeline(max_resident_banks=4)
    first_res = pipe.predict(by_cat["bottle"], include_overlay=True)
    cold_start_ms = (time.perf_counter() - t_cold0) * 1000.0

    # Warm repeated requests on same category (bottle)
    warm_totals, warm_s1, warm_s2, warm_s3, warm_ov = [], [], [], [], []
    for _ in range(15):
        r = pipe.predict(by_cat["bottle"], include_overlay=True)
        tm = r["stage_timings_ms"]
        warm_totals.append(tm["total_ms"])
        warm_s1.append(tm["stage1_ms"])
        warm_s2.append(tm["stage2_ms"])
        warm_s3.append(tm["stage3_ms"])
        warm_ov.append(tm["overlay_ms"])

    # Category switching across 8 categories (> max_resident_banks=4)
    switch_cats = ["bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather", "metal_nut"]
    switch_totals, switch_s2 = [], []
    for c in switch_cats * 2:
        r = pipe.predict(by_cat[c], include_overlay=True)
        switch_totals.append(r["stage_timings_ms"]["total_ms"])
        switch_s2.append(r["stage_timings_ms"]["stage2_ms"])

    assert len(pipe.resident_bank_categories()) <= 4

    peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    peak_vram_mb = torch.cuda.max_memory_allocated() / (1024 * 1024) if torch.cuda.is_available() else 0.0

    report = {
        "cold_start_ms": round(cold_start_ms, 2),
        "first_request_ms": first_res["stage_timings_ms"],
        "warm_same_category": {
            "n": len(warm_totals),
            "p50_total_ms": round(float(np.percentile(warm_totals, 50)), 2),
            "p95_total_ms": round(float(np.percentile(warm_totals, 95)), 2),
            "mean_stage1_ms": round(float(np.mean(warm_s1)), 2),
            "mean_stage2_ms": round(float(np.mean(warm_s2)), 2),
            "mean_stage3_ms": round(float(np.mean(warm_s3)), 2),
            "mean_overlay_ms": round(float(np.mean(warm_ov)), 2),
        },
        "category_switching_lru4": {
            "n": len(switch_totals),
            "p50_total_ms": round(float(np.percentile(switch_totals, 50)), 2),
            "p95_total_ms": round(float(np.percentile(switch_totals, 95)), 2),
            "mean_stage2_ms": round(float(np.mean(switch_s2)), 2),
            "max_resident_banks": 4,
            "resident_after_test": list(pipe.resident_bank_categories()),
        },
        "peak_host_rss_mb": round(peak_rss_mb, 2),
        "peak_vram_mb": round(peak_vram_mb, 2),
    }
    out_p = ROOT_DIR / "docs/phase5b/latency_benchmark.json"
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

