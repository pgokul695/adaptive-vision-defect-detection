# Phase 3A — Category-Aware Calibration Design

Implemented in `model/stage2/calibration.py` (`Stage2Calibrator`):
- Consumes **exclusively** `P1_ONE_CLASS` `calib_nominal` (verified `status="normal"` and `official_split in ("train", "validation")`).
- Computes global image threshold, global pixel threshold (99th percentile), and per-category image/pixel thresholds via normal-score quantiles (`1 - target_fpr`).
- **Sample-Size Safeguard**: Computes `min_samples_needed = ceil(1 / target_fpr)` and explicitly flags `sufficient_for_target_fpr=False` when per-category `N < min_samples_needed` (e.g. `N≈24` per MVTec AD1 category cannot reliably calibrate `target_fpr=0.01`, where `1/24 = 4.17%`).
- Keeps image thresholds, pixel thresholds, and descriptive oracle thresholds strictly separated.

