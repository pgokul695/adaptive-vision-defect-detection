# Phase 8B Failure Analysis (Frozen `calib_nominal` Thresholds on AD1 `test_final`)

1. **Calibration Granularity & Normal Shift:** `calib_nominal` contains `22–32` normal images per category (`3.1%–4.5%` quantile step), causing high threshold variance. On `test_final`, `D_RELIABILITY_BALANCED` suffered `27/162` false positives (`16.67%` pooled FPR), `B1_SWIN_ONLY_NN` suffered `35/162` (`21.60%`), and `FIXED_0010_NN` suffered `18/162` (`11.11%`).
2. **Misses on Small / Object Defects:** Object categories (`screw`, `cable`, `capsule`) had lower frozen recall (`0.4692` macro for `D_RELIABILITY_BALANCED`, `0.5161` for `B1_SWIN_ONLY_NN`) than texture categories (`grid`, `wood`: `0.8890` and `0.8877`, with `FIXED_0010_NN` and `D_MEAN_S2` reaching `0.9487`).
3. **Tiny-Defect Localization:** On `188` `tiny` real defects (`<= 0.5%` mask area), `D_RELIABILITY_BALANCED` (`0.4747` per-image Pixel AP) underperformed `FIXED_0010_NN` (`0.4911`), `D_MEAN_S2` (`0.4907`), and `STATIC_BALANCED` (`0.4865`).
4. **Deployed `P0_PATCH_NN` (`224×224`):** Strong on `medium_large` (`0.7612` recall, `0.5719` Pixel AP) and `AUPRO@0.30` (`0.8809`), but weak on `tiny` defects (`0.2234` recall, `0.3182` Pixel AP) due to `224×224` resolution.

