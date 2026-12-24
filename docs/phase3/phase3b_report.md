# Phase 3B Report — Controlled Multi-Category Pilot & Variance Analysis

- **Execution**: All 12 trajectories (`A0`, `A1`, `A4`, `A5` × seeds `42, 123, 456`) completed `1,740` successful FP32 updates each (`20,880` total) on GTX 1650 (`~17–22 min`/trajectory) with `0` failures and `0` official `test_final` evaluations.
- **V1 Macro Pixel AUPR (Endpoint 1740)**: `A0_CNN_ONLY = 0.9552 ± 0.0013`, `A1_SWIN_ONLY = 0.9519 ± 0.0024`, `A4_ADAPTIVE_FUSION = 0.9587 ± 0.0018`, `A5_CATEGORY_GATE = 0.9589 ± 0.0019`.
- **VN Clean Normal FPR (at P1 `calib_nominal` `target_fpr=0.05`)**: `A0 = 0.0580 ± 0.0133`.
- **Conclusion (Scenario B)**: Dual-backbone adaptive fusion (`A4`) clearly outperforms single-backbone baselines (`A0`, `A1`), especially on V2 scar robustness (`+0.0125` / `+0.0248`), whereas `A5_CATEGORY_GATE` shows negligible gain over `A4` (`+0.0002`). Proceed to targeted `A6_FILM` / `A7_CATEGORY_ADAPTER` evaluation in Phase 3C.

