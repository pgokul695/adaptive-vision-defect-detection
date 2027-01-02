# 07. Final Model and Verified Benchmark Results

## 1. Primary Detector (`S0_58`)
- **Architecture:** Frozen `ResNet-50` stage 0 (`112×112×256`) + `DINOv2 ViT-S/14` blocks `[6, 11, 9]` (`56×56`, `28×28`, `14×14`, `384`-d) at `448×448` input; `16,384`-reference `FP32` banks (`4,900` at scale 3); `N2` empirical tail-rank normalization; fixed equal-weight (`0.25`) fusion; top-`2,008` (1%) mean pooling; rank-58-of-59 strict `>` normal-only thresholding.
- **Transfer First (`additional_9`, 9 products, 1,084 images):** `779 / 791` TP (`98.48%` recall), `9 / 293` FP (`3.07%` FPR), `0.998761` macro AUROC, `0.991341` macro pAUROC@0.05, `7 / 9` meeting `90/5`.
- **Development Subset (`dev_5`, 5 products, 599 images):** `394 / 437` TP (`90.16%` recall), `7 / 162` FP (`4.32%` FPR), `0.979267` macro AUROC, `0.942853` macro pAUROC@0.05, `3 / 5` meeting `90/5`.
- **Combined (`eligible_14`, 14 products, 1,683 images):** **`1,173 TP / 55 FN / 16 FP / 439 TN`**; pooled recall **`95.52%`** (`[94.22%, 96.54%]`), pooled FPR **`3.52%`** (`[2.18%, 5.64%]`), precision **`98.65%`**, specificity **`96.48%`**, F1 **`97.06%`**, accuracy **`95.78%`**, macro AUROC **`0.992170`**, macro pAUROC@0.05 **`0.974024`**, **`10 / 14`** products individually meeting `90/5`.
- **Separately Reported `toothbrush` (`S0_TOOTHBRUSH_ALT_29_25`, 42 images):** `30 / 30` TP (`100.00%` recall), `2 / 12` FP (`16.67%` FPR). Never merged into `S0_58`.

## 2. Sealed External VisA (`G3_J3`, Rank 57 of 59, Phase 8K)
- `2,162` test images (`1,200` defective, `962` normal) across `12` VisA products under rank-57-of-59 strict `>` (`G3_J3`, **not** `S0_58` rank-58): **`773 / 1,200` TP (`64.42%` recall)**, **`47 / 962` FP (`4.89%` FPR)**, **`0.9286` macro AUROC** (`0.9193` pooled AUROC). Simultaneous `>= 90%` at `<= 5%` NOT MET.

## 3. Automatic Product Routing (`Phase 9D`)
- `1,682 / 1,683` (`99.94%`) routing accuracy (`0` abstentions; `missing_cable/006.png -> metal_nut`), **`0` alarm decision flips** (`1,173 TP / 55 FN / 16 FP / 439 TN`), and **`1,172 / 1,228` (`95.44%`)** joint product+detection recall.

## 4. Multi-Resolution Localization (`Q2_EQUAL_STATIC`, `dev_5` Only, Phase 8Q.2)
- `0.5 * A_448 + 0.5 * C_OVERLAP_896` achieved **`0.786025`** macro Def-Img AP on the `403` rank-57 `A`-detected `dev_5` defects and **`0.771985`** on all `437` `dev_5` defects (`0.673652` native Pixel AP, `0.877812` AUPRO@0.05). Not attributed to rank-58 `S0_58`, `additional_9`, or `v3`.

## 5. Defect Typing (`Phases 9E–9G`, Supervised OOF)
- Historical `P0` joint typing: **`594 / 1,228`** (`48.37%`).
- Full-image routed `S0_58` (`E3`/`F0`): **`736 / 1,228`** (`59.93%`).
- `S0_58`-guided crop `F2`: **`871 / 1,228`** (`70.93%` joint, `871 / 1,172 = 74.32%` conditional, `+10.99 pp` vs `F0`, `+18.08 pp` vs `F1` control crop).
- `F2` selective display (`Phase 9G` nested CV): **`273 / 317`** (`86.12%` precision) at `317 / 1,189` (`26.66%` coverage) — **failed** `>= 90%` at `>= 50%` screen; typing remains disabled (`typing_status = "not_run"`).

