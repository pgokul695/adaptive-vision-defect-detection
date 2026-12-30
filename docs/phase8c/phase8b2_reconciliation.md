# Phase 8B.2 Closure & Reconciliation

## Verification Summary
- **40 `(category, arm)` records:** Verified in [historical_vs_corrected_448_vs_native.csv](file:///home/gokul-p/Project/Main%20Project/docs/phase8b2/historical_vs_corrected_448_vs_native.csv) and [corrected_per_product_results.csv](file:///home/gokul-p/Project/Main%20Project/docs/phase8b2/corrected_per_product_results.csv).
- **4,792 image-level outcomes:** Verified in [image_metric_invariance.json](file:///home/gokul-p/Project/Main%20Project/docs/phase8b2/image_metric_invariance.json) (`max_image_score_diff = 0.0`, `decision_mismatches = 0`).
- **Fixed-buffer merge & native geometry:** Verified in [numerical_parity_and_memory.json](file:///home/gokul-p/Project/Main%20Project/docs/phase8b2/numerical_parity_and_memory.json) (`ap_diff <= 1.39e-17`, `auroc_diff <= 1.67e-16`, `aupro_diff <= 1.01e-16`) and [prediction_and_geometry_inventory.csv](file:///home/gokul-p/Project/Main%20Project/docs/phase8b2/prediction_and_geometry_inventory.csv) (`defects_lost_at_448 = 0`).

## Resource-Protocol Deviation Record
- **Phase 8B.2 approved wall-clock cap:** `120.00` minutes.
- **Actual Phase 8B.2 wall-clock duration:** `123.30` minutes (`+3.30` minutes overrun).
- **Root cause:** `P0_PATCH_NN` (`224x224` bilinearly upsampled to `1000x1000` / `1024x1024`) produced large plateau tie groups inside `aupro_bounded` (`capsule P0_PATCH_NN = 809.20s`, `wood P0_PATCH_NN = 481.84s`), while the supervisor checked elapsed time only before launching each subprocess (`wood P0_PATCH_NN` started at ~115 min and finished at 123.30 min).
- **Disposition:** Recorded explicitly as a minor resource-protocol deviation; all peak RSS measurements (`<= 3.69 GiB`) remained well below the `6.0 GiB` target and `8.0 GiB` ceiling.

