# Executive Summary — DefectLens (`S0_58`)

**Recommended Project Title:** Multi-Scale CNN–Vision Transformer Surface Defect Detection with Normal-Only Calibration, Deterministic Explainability, and Guided-Crop Typing  
**Human Evaluation:** `NOT CONDUCTED` | **Production Default:** `POST /v2/predict` (`P0`); `v3` (`S0_58`) is opt-in (`OFF` by default).

## Key Findings
1. **Primary Detector (`S0_58`, `eligible_14` MVTec AD1, `1,683` test images):** Frozen `ResNet-50` (`112×112`) + `DINOv2 ViT-S/14` (`[6, 11, 9]`) at `448×448`, `16,384`-patch `FP32` banks, `N2` empirical tail-rank normalization, `top-2,008` pooling, and rank-58-of-59 strict `>` calibration achieved **`1,173 / 1,228` TP (`95.52%` pooled recall)**, **`16 / 455` FP (`3.52%` pooled FPR)**, **`98.65%` precision**, **`97.06%` F1**, **`0.992170` macro AUROC**, and **`10 / 14`** products individually meeting `>=90%` recall at `<=5%` FPR. (`additional_9`: `779/791 TP, 9/293 FP`; `dev_5`: `394/437 TP, 7/162 FP`; `toothbrush` separate `S0_TOOTHBRUSH_ALT_29_25`: `30/30 TP, 2/12 FP`.)
2. **Adaptive Gating Negative Result:** Synthetic-supervised spatial gating (`D_RELIABILITY_BALANCED`, `G2`, `Q6 T=2`) consistently underperformed matched static equal-weight fusion (`Q6 T=2` trailed `Q2_EQUAL_STATIC` by `-0.020395` macro Def-Img AP on `dev_5`).
3. **External VisA (`G3_J3`, Rank 57/59, `2,162` images):** `773 / 1,200` TP (`64.42%` recall), `47 / 962` FP (`4.89%` FPR), `0.9286` macro AUROC — confirms cross-dataset domain gap.
4. **Routing, Explainability & Guided-Crop Typing:** Stage 1 routing achieved `1,682 / 1,683` (`99.94%`) with `0` alarm flips (`1,172 / 1,228` joint); Phase 9B additive top-`2,008` explainer achieved `1,683 / 1,683` (`100%`) numerical validity; `F2` guided-crop typing raised joint OOF typing from `594/1,228` (`P0`) and `736/1,228` (`F0`) to **`871/1,228` (`70.93%`)**, yet failed the `>=90%` at `>=50%` selective display screen (`86.12%` at `26.66%` cov), so `v3` keeps `typing_status="not_run"`.

