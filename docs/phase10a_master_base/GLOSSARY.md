# Glossary

- **`S0_58`:** Frozen primary detector (`ResNet-50` stage 0 + `DINOv2 ViT-S/14` `[6,11,9]`, `448×448`, `16,384` `FP32` banks, `N2`, `top-2,008`, rank-58-of-59 strict `>`).
- **`G3_J3`:** Same `ResNet-50 + DINOv2` architecture calibrated at rank `57/59` (used on VisA in `Phase 8K` and `dev_5` in `Phase 8J`).
- **`P0`:** Historical `224×224` PatchNN baseline (`POST /v2/predict` default).
- **`N2`:** Empirical tail-rank normalization mapping 1-NN distances onto LOSO training quantiles.
- **`Q2_EQUAL_STATIC`:** `0.5 * A_448 + 0.5 * C_OVERLAP_896` multi-resolution localization blend (`dev_5` only).
- **`F0 / F1 / F2`:** Stage 3 5-fold OOF typing arms (full image / full + matched control crop / full + `S0_58`-guided crop).
- **`dev_5 / additional_9 / eligible_14`:** `5` development AD1 categories / `9` transfer AD1 categories / combined `14` AD1 categories (`toothbrush` excluded).
- **`90/5` Target:** Operational target of `>= 90%` defect recall at `<= 5%` normal false-positive rate.

