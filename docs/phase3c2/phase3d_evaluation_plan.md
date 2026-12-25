# Phase 3D — Frozen Real-Defect Evaluation Plan (Written Before Full Training)

## 1. Scope & Historical Exposure Disclosure
- Evaluates the 12 shared 15-category `P1_ONE_CLASS` models (`A0_CNN_ONLY`, `A3_FIXED_FUSION`, `A4_ADAPTIVE_FUSION`, `A6_FILM` × seeds `42, 123, 456`) at the fixed `5,460`-update endpoint (`test_final`, `N=1,725` official MVTec AD1 test images).
- `best_val` checkpoints are reported separately; never select the best seed.
- **Prior Exposure Disclosure**: Earlier `bottle` legacy experiments (Phase 0) and Stage 1 evaluations (Phase 2) exposed `test_final` aggregate properties. Therefore, the 15-category dataset must not be described as completely unseen, though Stage 2 model selection and weights remain strictly independent of real defects.

## 2. Primary & Secondary Metrics
- **Primary Comparison 1**: `A4_ADAPTIVE_FUSION − A3_FIXED_FUSION` on real-defect **macro pixel average precision (`pixel_aupr`)** across all 15 categories.
- **Primary Comparison 2**: `A6_FILM − A4_ADAPTIVE_FUSION` on the same metric (`+0.005` screening threshold).
- **Secondary Measures**: `AUPRO@0.30`, `image_auroc`, `image_aupr`, localization `dice`/`iou`, and clean-normal false-positive rate (`fpr`).
- Report raw paired seed differences (`42, 123, 456`), per-category effects, object vs texture aggregates, and resource costs.

## 3. Calibration & Threshold Separation
- Threshold-free ranking metrics (`pixel_aupr`, `aupro`, `auroc`) are reported separately from frozen-threshold decisions and diagnostic oracle thresholds.
- Normal-only calibration uses `P1 calib_nominal` (`N=362` total; `~4–35` samples per category). Per-category `calib_nominal` counts and minimum attainable FPR granularity (`1 / N_cat`) will be reported explicitly alongside global vs per-category thresholds.

