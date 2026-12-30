# Phase 8G — Phase 8F Reconciliation Addendum

1. **S-M vs Phase 8D `N2_G0_S1` Parity:** Verified across all 5 categories (`599` images) that `S-M` matches Phase 8D `N2_G0_S1` identically (`max_thresh_diff = 0.0`, exact `TP/FP` match on every product). Note: `448x448` `S-M` map arrays were not persisted as separate `.npz` files in Phase 8D/8E, so map-level parity is verified by deterministic reconstruction from `runs/phase8b/predictions/*.npz` + `runs/phase8d/cache/*`.
2. **Estimand Reconciliation (`0.6264` vs `0.6457`):** `0.626406` (`docs/phase8f/conditional_oracle_headroom.csv`) is the **pooled** mean of native defective-only per-image Pixel AP across all `437` defective images; `0.645694` (`docs/phase8e/matched_results_summary.csv`) is the **5-category macro** mean of per-category means.
3. **Historical CNN Coefficient:** `d_global_mean_full_precision = 0.720949...` is confirmed from `docs/phase8b/calibration_lock.json` (computed on `train_nominal` from `runs/phase6j/d_reliability_balanced.pt`).
4. **Interpretation Correction:** Remaining `Swin-Tiny` scales `0, 1, 3` are a *hypothesis* for why `screw`/`cable` lag, not an established cause; no adaptive CNN–DINOv2 gate has been evaluated yet.
5. **DP Oracle (`FP <= 8` Shared Budget, [phase8f_dp_oracle.json](file:///home/gokul-p/Project/Main%20Project/docs/phase8g/phase8f_dp_oracle.json)):**
   - Verified DP against brute force on a 3-category fixture.
   - **`V-T`:** `394/437` TP at `8/162` FP (`reaches_394 = true`) under label-aware per-product thresholds.
   - **`V-M`:** `365/437` TP at `8/162` FP (`reaches_394 = false`, `29` TP short).
   - This is a label-aware oracle diagnostic, distinct from a single global threshold, a within-every-product 5% FPR limit (`368/437`), and frozen `calib_nominal` calibration (`389/437` TP, `27/162` FP).

