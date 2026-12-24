# Phase 2 — Stage 1 Experimental Protocols

## 1. R-CLOSED (`r_closed_stage1_mvtec_ad1.json`, hash `e43625ac0048`)
- **Categories**: All 15 MVTec AD1 categories.
- **Train (`2,905`)**: `P1 train_nominal` (normal images only).
- **Val (`362`)**: `P1 val_nominal` (model selection).
- **Calib (`362`)**: `P1 calib_nominal` (temperature scaling).
- **Final Test (`1,725`)**: `P1 test_final` (evaluated separately on normal-only, anomalous-only, and combined).

## 2. R-OPEN (`r_open_stage1_mvtec_ad1.json`, hash `963ed9a60b19`)
- **9 Known Categories**: `bottle`, `cable`, `capsule`, `carpet`, `grid`, `hazelnut`, `leather`, `metal_nut`, `pill`.
  - `known_train=1,857`, `known_val=231`, `known_calib=231`, `known_test=1,076`.
- **3 Dev-Unknown Categories** (novelty method & threshold selection only): `screw`, `tile`, `toothbrush` (`dev_unknown=319`).
- **3 Eval-Unknown Categories** (strictly held out until selection & thresholds frozen): `transistor`, `wood`, `zipper` (`eval_unknown=330`).
- P4 `dev_support` and `eval_support` remain completely reserved.

