# Phase 8K — Statistical Analysis Plan & Decision Rules

1. **Primary Operational Target (`G3 + J3`):**
   - `pooled_recall >= 0.90` AND `pooled_fpr <= 0.05` simultaneously at the frozen `C1` (`k=57` of `59`) operating point.
   - Exact integer `TP >= ceil(0.90 * N_def_test)` and `FP <= floor(0.05 * N_norm_test)` will be computed from the verified `split_csv/1cls.csv` manifest in Step A (expected `N_def_test = 1,200` -> `TP >= 1,080`, `N_norm_test ≈ 962` -> `FP <= 48`; exact denominators `PENDING_LOCAL_MANIFEST`).
   - Report exact counts, pooled and 12-product macro rates, per-product results, and Wilson 95% CIs, keeping observed attainment separate from population uncertainty.
2. **Primary Adaptive Research Comparison (if budgeted):**
   - `ADAPTIVE_SPATIAL - LEARNED_PRODUCT` on native category-macro per-defective-image Pixel AP, plus `G3` and `ADAPTIVE_SHUFFLED` controls, with 2,000 product/class-stratified source-grouped bootstrap CIs.
   - Report tiny-defect AP (`mask_area_frac <= 0.005`) and exact native `AUPRO@0.05` via `aupro_bounded.py` + `phase8b2_bounded_metrics.py`.
3. **Strict Anti-Leakage Rules:** No oracle thresholds, no threshold sweeps, no product-specific repairs, and no model selection on VisA outcomes.

