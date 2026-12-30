"""Phase 8B.2 sequential isolated worker supervisor with resource checks."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
DOCS_8B2 = ROOT / "docs/phase8b2"
CATS = ["screw", "cable", "grid", "capsule", "wood"]
ALL_ARMS = [
    "B0_CNN_ONLY_NN", "B1_SWIN_ONLY_NN", "FIXED_0010_NN", "STATIC_BALANCED",
    "D_RELIABILITY_BALANCED", "D_MEAN_S2", "D_SHUFFLED_S2_LABEL_FREE", "P0_PATCH_NN",
]


def _mem_available_gib() -> float:
    with open("/proc/meminfo", "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                kb = int(line.split()[1])
                return kb / (1024.0 * 1024.0)
    return 0.0


def _disk_free_gib() -> float:
    return shutil.disk_usage(str(ROOT)).free / (1024.0 ** 3)


def _check_budget(t_start: float) -> None:
    mem_avail = _mem_available_gib()
    disk_free = _disk_free_gib()
    elapsed_min = (time.perf_counter() - t_start) / 60.0
    if mem_avail < 6.0:
        raise RuntimeError(f"MemAvailable {mem_avail:.2f} GiB < 6.0 GiB")
    if disk_free < 15.0:
        raise RuntimeError(f"Disk free {disk_free:.2f} GiB < 15.0 GiB")
    if elapsed_min > 120.0:
        raise RuntimeError(f"Elapsed {elapsed_min:.1f} min > 120.0 min cap")


def main() -> None:
    t0 = time.perf_counter()
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT)

    # Record resource_profile.json from the completed screw FIXED_0010_NN profile
    prof_path = ROOT / "runs/phase8b2/stage_outputs/pair_screw_FIXED_0010_NN.json"
    prof = json.loads(prof_path.read_text())
    n_imgs = {"screw": 160, "cable": 150, "grid": 78, "capsule": 132, "wood": 79}
    px_scale = {"screw": 1.0, "cable": 150/160, "grid": 78/160, "capsule": (132*1000*1000)/(160*1024*1024), "wood": 79/160}
    proj_sec = sum(8 * prof["timing_s"]["total"] * px_scale[c] for c in CATS) + 5 * 20.0
    (DOCS_8B2 / "resource_profile.json").write_text(json.dumps({
        "profile_unit": "screw + FIXED_0010_NN (448x448 fixed-merge + 1024x1024 native AP/AUROC/AUPRO@0.05/0.30)",
        "measured_elapsed_s": prof["timing_s"]["total"],
        "measured_peak_rss_mb": prof["peak_rss_mb"],
        "measured_peak_rss_gib": round(prof["peak_rss_mb"] / 1024.0, 3),
        "projected_total_minutes": round(proj_sec / 60.0, 2),
        "wall_clock_cap_minutes": 120,
        "rss_target_gib": 6.0,
        "rss_ceiling_gib": 8.0,
        "host_mem_available_gib_at_start": round(_mem_available_gib(), 2),
        "disk_free_gib_at_start": round(_disk_free_gib(), 2),
    }, indent=2), encoding="utf-8")

    # 1. Stage C (per-category native image-level & gate scalars)
    for cat in CATS:
        _check_budget(t0)
        subprocess.run(
            [sys.executable, str(ROOT / "model/stage2/phase8b2_worker.py"), "--mode", "stage_c", "--cat", cat],
            check=True, env=env,
        )

    # 2. All 40 (category, arm) pairs (skips already-completed pair_screw_FIXED_0010_NN.json)
    for cat in CATS:
        for arm in ALL_ARMS:
            _check_budget(t0)
            subprocess.run(
                [sys.executable, str(ROOT / "model/stage2/phase8b2_worker.py"), "--mode", "score_pair", "--cat", cat, "--arm", arm],
                check=True, env=env,
            )

    print(f"ALL 40 PAIRS + 5 STAGE_C COMPLETE in {(time.perf_counter() - t0)/60.0:.2f} min", flush=True)


if __name__ == "__main__":
    main()

