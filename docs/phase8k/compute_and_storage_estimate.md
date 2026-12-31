# Phase 8K — Compute, Storage & Two-Step Execution Gate

## 1. Resource Projections (GTX 1650 4 GB VRAM, 32 GB Host RAM)
- **Option A — Primary Operational Detector Only (`G3 + J3`, 12 VisA categories):**
  - GPU extraction & bank scoring (`~10,821` images vs `1,629` in AD1 Phase 8J): **`~78 min` GPU** (executed in **2 resumable 6-category batches** of `~39 min` each to stay within a 60-min per-session cap) + **`~35 min` CPU** native localization (`AUPRO@0.05` + `Pixel AP`).
  - Peak VRAM: `~0.20 GB`; Peak RSS: `~5.5 GiB` (`<= 6.0 GiB` target, `<= 8.0 GiB` ceiling).
- **Option B — Primary `G3 + J3` + Secondary `Phase 8H` Adaptive Controls (12 VisA categories):**
  - Adds `~160 min` GPU for `rebuilt_fit` clean + synthetic stream extraction + gate training (`~238 min` GPU total across 4–5 resumable batches) + `~55 min` CPU native localization.
- **Storage Estimate:** VisA archive (`~2.0 GB`) + extracted (`~2.5 GB`) + per-category caches/banks (`~3.0 GB`) + disk scratch (`~1.0 GB`) = **`~8.5 GB`** total (`~82.4 GB` currently free -> `>= 73 GB` free >> `15 GB` minimum).

## 2. Two-Step Execution Gate
- **Step A (Nominal-Only Acquisition, Fitting & Threshold Lock):** Download/verify `split_csv/1cls.csv` manifest SHA-256, verify source-disjoint `59`-source `calib_nominal` vs `rebuilt_fit`, extract banks/`N2` and lock `calibration_thresholds.json` with **zero access to test images, labels, or masks**.
- **Step B (Sealed External Evaluation):** Requires separate approval after Step A lock. Run prediction workers to save raw test scores/maps and hash them (`predictions_sha256`), then run label-based scoring in a separate read-only pass.

