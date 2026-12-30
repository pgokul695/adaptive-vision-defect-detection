"""Phase 8B-R supervisor: executes Stage C & Stage DE in fresh isolated subprocesses with RSS <= 8 GiB."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
OUT_DIR = ROOT_DIR / "runs/phase8br/stage_outputs"
PILOT_CATS = ["screw", "cable", "grid", "capsule", "wood"]
ALL_ARMS = [
    "B0_CNN_ONLY_NN", "B1_SWIN_ONLY_NN", "FIXED_0010_NN", "STATIC_BALANCED",
    "D_RELIABILITY_BALANCED", "D_MEAN_S2", "D_SHUFFLED_S2_LABEL_FREE", "P0_PATCH_NN",
]


def main() -> None:
    t0 = time.perf_counter()
    max_rss_observed = 0.0

    for cat in PILOT_CATS:
        cmd = [sys.executable, "model/stage2/phase8br_worker.py", "--mode", "stage_c", "--cat", cat]
        subprocess.check_call(cmd, cwd=str(ROOT_DIR))
        d = json.loads((OUT_DIR / f"stage_c_{cat}.json").read_text())
        max_rss_observed = max(max_rss_observed, float(d["peak_rss_mb"]))
        assert d["peak_rss_mb"] < 8192, f"RSS exceeded 8 GiB in stage_c {cat}: {d['peak_rss_mb']}"
        print(f"[STAGE_C] {cat}: {d['elapsed_s']}s, peak_rss={d['peak_rss_mb']} MB", flush=True)

    for cat in PILOT_CATS:
        for arm in ALL_ARMS:
            cmd = [sys.executable, "model/stage2/phase8br_worker.py", "--mode", "stage_de", "--cat", cat, "--arm", arm]
            subprocess.check_call(cmd, cwd=str(ROOT_DIR))
            d = json.loads((OUT_DIR / f"stage_de_{cat}_{arm}.json").read_text())
            max_rss_observed = max(max_rss_observed, float(d["peak_rss_mb"]))
            assert d["peak_rss_mb"] < 8192, f"RSS exceeded 8 GiB in stage_de {cat}/{arm}: {d['peak_rss_mb']}"
            print(f"[STAGE_DE] {cat}/{arm}: {d['elapsed_s']}s, peak_rss={d['peak_rss_mb']} MB, aupro05={d['aupro_0_05']:.4f}", flush=True)

    print(f"[SUPERVISOR COMPLETE] total={time.perf_counter() - t0:.1f}s, max_worker_rss={max_rss_observed:.1f} MB")


if __name__ == "__main__":
    main()

