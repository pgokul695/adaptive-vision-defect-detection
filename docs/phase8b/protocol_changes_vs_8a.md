# Phase 8B Protocol Changes vs. Phase 8A Draft

1. **Label-Free Shuffled Intervention (`D_SHUFFLED_S2_LABEL_FREE`):** Replaced Phase 6J's within-kind shuffle with a deterministic within-product derangement (`seed = 8080`) that uses zero anomaly labels, defect labels, or masks.
2. **Exact Calibration Estimator Resolution:** Resolved `np.quantile(scores, 0.95, method="linear")` with `>=` (matching `P0`), while explicitly reporting split-conformal `k = ceil((n_calib + 1) * 0.95)` (`= n_calib` max score for `n_calib = 22..32`).
3. **Full-Precision `D_MEAN_S2`:** Computed at full FP32 precision from `train_nominal` rather than using the rounded `0.6755` summary.
4. **Archived `P0_PATCH_NN` Integration:** Reused verified `runs/phase3f1/p0_patch_nn_test_final.npz` and `docs/phase3f1/calibration_lock.json` (`global_image_threshold = 57.8872` and per-category `P0` results).

