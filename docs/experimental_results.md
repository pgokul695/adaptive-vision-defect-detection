# Experimental Results & Research Progression

This document summarizes the complete empirical progression of **DefectLens** from the early Phase 0 `bottle` proof-of-concept through the final frozen `S0_58` detector, `Q2_EQUAL_STATIC` localizer, `F2` typing study, and sealed `VisA` evaluation.

> **Historical Context Preserved:** The original Phase 0 report in this file (`Bottle` PoC: Image AUROC `1.0000`, Pixel AUROC `0.8580`, `stage2_finetuned.pt` Val Dice `0.6081`, `bottle` LOOCV sub-classification `84.00%` on $N=25$) documented the initial single-category baseline before multi-category MVTec AD (`14+1` categories) and external `VisA` (`12` categories) benchmarking. Those early `P0` numbers were superseded by the multi-product protocols below; `stage2_finetuned.pt` remains preserved as the legacy `/v2/predict` fallback.

---

## 1. Detection Progression Across Phases (`dev_5` & `eligible_14`)

![Detection Model Comparison](assets/detection_model_comparison.png)

| Phase / Model | Scope | TP / Def | FP / Norm | Recall | FPR | Macro AUROC | Outcome |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`P0` / `8B.2` (`FIXED_0010_NN` / `STATIC_BALANCED`)** | `dev_5` (599) | — | — | — | — | ~0.8517 | Early Swin+CNN baseline; missed `137/437` union |
| **`8E` / `8G` (`G3_J3`, rank `57/59`)** | `dev_5` (599) | `403/437` | `17/162` | `92.22%` | `10.49%` | `0.980307` | DINOv2 ViT-S/14 breakthrough; FPR > 5% |
| **`8T` (`S0_58`, rank `58/59`)** | `dev_5` (599) | `394/437` | `7/162` | `90.16%` | `4.32%` | `0.979267` | Met `90/5` pooled on `dev_5` |
| **`8V` (`S0_58`, rank `58/59`)** | `additional_9` (1,084) | `779/791` | `9/293` | `98.48%` | `3.07%` | `0.998761` | Primary 9-product transfer |
| **`8W` / `9A.2` (`S0_58` Combined)** | **`eligible_14` (1,683)** | **`1,173/1,228`** | **`16/455`** | **`95.52%`** | **`3.52%`** | **`0.992170`** | **Final frozen detector (`10/14` meet `90/5`)** |
| **`8X` (`S0_TOOTHBRUSH_ALT_29_25`)** | `toothbrush` (42) | `30/30` | `2/12` | `100.00%` | `16.67%` | — | Reported separately (small sample) |
| **`8K` (`G3_J3`, sealed external)** | `VisA` (2,162) | `773/1,200` | `47/962` | `64.42%` | `4.89%` | `0.9286` | Sealed one-shot external test |

---

## 2. Adaptive Fusion Ablations

![Adaptive Fusion Ablations](assets/adaptive_fusion_ablations.png)

Across four independent tests (`8B.2`, `8H`, `8K` VisA, `8Q.2`), learned adaptive gates did not outperform matched static/mean baselines:
- `8B.2`: `D_RELIABILITY_BALANCED` vs `D_MEAN_S2` = `-0.013660` native per-image Pixel AP (`[-0.019807, -0.007775]`).
- `8H`: `G2` (`397/437` TP, `23/162` FP) vs `G3` (`399/437` TP, `19/162` FP).
- `8K` (`VisA`): `ADAPTIVE_SPATIAL` (`0.9163`) < `ADAPTIVE_SHUFFLED` (`0.9222`) < `G3_J3` (`0.9286`).

---

## 3. Multi-Resolution Localization (`Q2_EQUAL_STATIC`, `dev_5`) & Tiny-Defect Gap

![Tiny vs Non-Tiny Results](assets/tiny_vs_nontiny_results.png)

- **`Q2_EQUAL_STATIC` (`Phase 8Q.2`, `dev_5`):** Equal blend of `A_448` and `C_OVERLAP_896` reached **`0.786025`** Def-Img AP on `403` `A`-detected defects (`0.771985` on all `437`, Native Pixel AP `0.6737`, AUPRO@0.05 `0.8778`).
- **Tiny vs. Non-Tiny (`S0_58`, `eligible_14`):** `98.70%` (`908/920`) non-tiny recall vs. `86.04%` (`265/308`) tiny recall.

---

## 4. Defect Typing (`Phase 9E`–`9G`, 5-Fold OOF)

![Defect Typing Progression](assets/defect_typing_progression.png)

- `P0` = `594`, `F0` = `736`, `F1` = `649`, **`F2` = `871/1,228` (`70.93%`**, `74.32%` conditional, `+10.99 pp` vs `F0`).
- Selective `F2` (`Phase 9G`) reached `273/317` (`86.12%`) at `26.66%` coverage (`317/1,189`), failing the `>=90%@50%` deployment gate; production keeps `typing_status = "not_run"`.

See [Benchmarks](benchmarks.md) and [VERIFIED_RESULTS.json](phase10a_master_base/VERIFIED_RESULTS.json) for complete tables and confidence intervals.
