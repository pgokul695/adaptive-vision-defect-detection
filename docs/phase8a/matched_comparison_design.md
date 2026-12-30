# Phase 8A Matched Comparison Design (5-Product AD1 Real-Defect Plan)

## 1. Separated Research Questions
- **Q-A (Adaptation vs. Mean Gate):** `D_RELIABILITY_BALANCED` vs. `D_MEAN_S2` (constant `alpha = 0.6755` computed exclusively from `train_nominal` with leave-one-source-out bank exclusion). Isolates spatial/input-dependent gate adaptation from average branch weighting.
- **Q-B (Adaptation vs. Label-Free Shuffled Gate):** `D_RELIABILITY_BALANCED` vs. `D_SHUFFLED_S2_LABEL_FREE`. **Important:** Phase 6J's `D_SHUFFLED_S2` shuffled within `(category, kind)`, which would require ground-truth anomaly/defect labels on `test_final`. Phase 8A replaces it with a **label-free within-product derangement** across all `test_final` images of the same product. Isolates spatial/image alignment of `alpha_2`.
- **Q-C (Architecture Comparison):** `D_RELIABILITY_BALANCED` vs. `STATIC_BALANCED`, `FIXED_0010_NN`, `B1_SWIN_ONLY_NN`, and `B0_CNN_ONLY_NN`. Compares distinct gating/branch architectures on identical `B_16384` banks.
- **Q-D (Heterogeneity by Defect Size & Product):** Stratified across `screw`, `cable`, `grid`, `capsule`, `wood` and predeclared mask-area size tiers.

## 2. Separate Engineering Reference
- `P0_PATCH_NN` (224×224, ResNet-50 layer2+3) is retained solely as a separate engineering reference; differences against `D_RELIABILITY_BALANCED` reflect resolution (`224` vs `448`), backbones, and scale hierarchy, not adaptive gating alone.

