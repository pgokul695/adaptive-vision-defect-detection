# Phase 8A Statistical & Reproducibility Plan

1. **Paired Inference Unit:** All 7 models (`B0`, `B1`, `FIXED_0010`, `STATIC_BALANCED`, `D_RELIABILITY_BALANCED`, `D_MEAN_S2`, `D_SHUFFLED_S2_LABEL_FREE`) evaluated on identical `599` `test_final` images (`162` normal, `437` defective) across the 5 AD1 products.
2. **Uncertainty:** 2,000-replicate paired bootstrap over `test_final` images within each product (reporting both pooled and category-macro 95% CIs).
3. **Single-Seed Scope:** `D_RELIABILITY_BALANCED` and `STATIC_BALANCED` were trained under a single seed (`seed = 42`) and `B_16384` bank seed (`42`). Image-level bootstrap CIs quantify **test-image sampling uncertainty conditional on the observed training/bank seed**, NOT training-seed variability.
4. **Principal Comparison & Multi-Seed Confirmation Rule:**
   - Primary adaptation comparison: `D_RELIABILITY_BALANCED` vs `D_MEAN_S2` and `D_SHUFFLED_S2_LABEL_FREE`.
   - Primary system comparison: `D_RELIABILITY_BALANCED` vs `STATIC_BALANCED` and `B1_SWIN_ONLY_NN` / `FIXED_0010_NN`.
   - Multi-seed confirmation (3 seeds: `42`, `123`, `456`) is justified only if `D_RELIABILITY_BALANCED` shows positive pooled + macro image-detection improvement without degrading `AUPRO@0.05` or `tiny` Pixel AP below `FIXED_0010_NN` by more than `-0.02`.

