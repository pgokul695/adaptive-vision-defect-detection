# Phase 8A Operating Point & Metric Definitions

## 1. Image-Level Detection Target (`>= 90%` Recall at `<= 5%` Normal FPR)
- **Target Satisfaction Rule:** Predeclare **both** (a) **pooled** `test_final` recall `>= 0.90` (`>= 394/437`) with pooled `test_final` normal FPR `<= 0.05` (`<= 8/162`), AND (b) **category-macro** recall `>= 0.90` with category-macro normal FPR `<= 0.05` at thresholds frozen **exclusively on `calib_nominal`**.
- **Separate Reporting (Never Conflated):**
  1. **Frozen `calib_nominal` thresholds:** Empirical `q = 0.95` (or `max_fa = floor(0.05 * n_calib)` = `1` FA per category) frozen on `calib_nominal` (`screw=32`, `cable=22`, `grid=26`, `capsule=22`, `wood=25`; total `127`).
  2. **Retrospective ROC recall at attainable `FPR <= 5%`** (reported for diagnostic upper-bound only; never used to claim target satisfaction).
  3. **Image AUROC** (ranking metric, separate from operational recall/FPR).
- **Calibration Precision Limitation:** With `n_calib = 22–32` per product, the per-image FPR step is `3.1%–4.5%` (`1/22 = 4.55%`, binomial 95% CI `[0.1%, 22.8%]`), so per-product thresholded FPR has wide estimation variance; pooled `test_final` normal FPR (`n = 162`, step `0.62%`) provides tighter precision.

## 2. Localization Estimands (Kept Separate from Detection)
1. **Category-macro pooled Pixel AP** (including clean images with all-zero masks).
2. **Per-image Pixel AP** (defective images only).
3. **Exact `AUPRO@0.05`** using the corrected Phase 3E.1/3F.2C-R bounded-memory evaluator (4/8-connected regions, equal region weight, all negative pixels including clean images).
4. **Size-stratified results** using predeclared native mask-area fraction tiers: `tiny` (`<= 0.5%` of image pixels), `small` (`0.5%–2.0%`), `medium_large` (`> 2.0%`).

