# Phase 8I — Phase 8H Reconciliation Addendum

1. **Aggregate & Oracle Counts:**
   - `G3`: `399/437` TP, `19/162` FP; DP oracle (`<=8` FP): **`407/437` TP at `8/162` FP**.
   - `G2`: `397/437` TP, `23/162` FP; DP oracle (`<=8` FP): **`406/437` TP at `8/162` FP**.
2. **`screw` Defect Breakdown (`G3`):**
   - Total `screw` defects: `119` (`100` `tiny`, `19` `non-tiny`).
   - `G3` misses: `29/119` total — **all `29` missed screw defects are `tiny` (`29/100`), while `0/19` `non-tiny` screw defects are missed**.
3. **`wood` False Positives:**
   - `G3` has **`9/19`** `wood` FPs (`G2 = 11`, `EQUAL_STATIC = 10`, `ADAPTIVE_SPATIAL = 10`, `LEARNED_GLOBAL = 11`, `LEARNED_PRODUCT = 11`).
4. **Lock & Development-Screen Audit:**
   - Products: `screw, cable, grid, capsule, wood`; Backbones: `resnet50.a1_in1k` (`s0: 112×112`), `swin_tiny_patch4_window7_224.ms_in1k` (unused in `G2/G3`), `vit_small_patch14_dinov2.lvd142m` (`blocks 3,6,11,9`); `N2` normalization + `S1` (`2008` px) + `np.quantile(0.95, linear)` (`>=`).
   - `phase8h_train_and_eval.py` was written/edited after `phase8h_protocol_lock.json` (`2026-12-30`). In `phase8h_fit_and_eval.py`, the `dev_val` screen ran first and printed `DEV SCREEN` before `calib_nominal` and `test_final` evaluation.
   - **Estimand warning:** `dev_val` scale-0 AP (`0.5745` vs `0.5226` at `112×112` on synthetic masks) is NOT directly comparable to full 4-scale native real-defect AP (`0.7019` vs `0.7060`).

