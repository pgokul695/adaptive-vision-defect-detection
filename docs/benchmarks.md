# Verified Benchmarks & Comparative Results

All metrics below are verified against [VERIFIED_RESULTS.json](phase10a_master_base/VERIFIED_RESULTS.json) and the locked phase logs.

---

## 1. Frozen `S0_58` Detection on MVTec AD (`eligible_14`)

| Split / Subset | Products | Test Images (Def / Norm) | TP / FN / FP / TN | Recall | FPR | Precision | F1 | Macro AUROC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`additional_9` (Primary Transfer)** | 9 | 1,084 (791 / 293) | 779 / 12 / 9 / 284 | **98.48%** | **3.07%** | 98.86% | 98.67% | **0.998761** |
| **`dev_5` (Exploratory)** | 5 | 599 (437 / 162) | 394 / 43 / 7 / 155 | **90.16%** | **4.32%** | 98.25% | 94.03% | **0.979267** |
| **`eligible_14` (Combined)** | **14** | **1,683 (1,228 / 455)** | **1,173 / 55 / 16 / 439** | **95.52%** | **3.52%** | **98.65%** | **97.06%** | **0.992170** |
| `toothbrush` (`S0_TOOTHBRUSH_ALT_29_25`, separate) | 1 | 42 (30 / 12) | 30 / 0 / 2 / 10 | 100.00% | 16.67% | 93.75% | 96.77% | — |

- **`eligible_14` Additional Metrics:** Macro pAUROC@0.05 = `0.974024`, Macro Recall = `96.50%`, Macro FPR = `4.13%`, Specificity = `96.48%`, Accuracy = `95.78%`.
- **Defect Size Stratification (`eligible_14`):** Tiny recall = **`86.04%`** (`265/308`), Non-tiny recall = **`98.70%`** (`908/920`).
- **Operational Target (`>=90%` Recall at `<=5%` FPR):** Met pooled (`95.52%` / `3.52%`) and individually on **`10/14`** products.

![Per-Product Recall and FPR on eligible_14](assets/eligible14_per_product_recall_fpr.png)

---

## 2. Sealed External Evaluation on VisA (`G3_J3`, Rank `57/59`)

| Arm | TP / 1,200 | FP / 962 | Recall | FPR | Macro AUROC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`G3_J3` (Primary Fixed CNN–DINOv2)** | **773** | **47** | **64.42%** | **4.89%** | **0.9286** |
| `LEARNED_PRODUCT` | — | — | — | — | 0.9035 |
| `ADAPTIVE_SPATIAL` | — | — | — | — | 0.9163 |
| `ADAPTIVE_SHUFFLED` | — | — | — | — | 0.9222 |

> VisA was evaluated once under a sealed protocol (`Phase 8K`). `G3_J3` met the `<=5%` FPR cap (`4.89%`) but did not reach `90%` recall (`64.42%`), driven by tiny-defect misses (`420/920` tiny defects missed).

![MVTec vs VisA](assets/mvtec_vs_visa.png)

---

## 3. Localization (`Q2_EQUAL_STATIC`, `dev_5` Only)

| Pipeline | Population | Def-Img AP | Native Pixel AP | AUPRO@0.05 |
| :--- | :--- | :---: | :---: | :---: |
| `Q0` (`A_448` baseline) | `403` `A`-detected (`dev_5`) | `0.7296` | — | — |
| **`Q2_EQUAL_STATIC`** | **`403` `A`-detected (`dev_5`)** | **`0.786025`** | — | — |
| **`Q2_EQUAL_STATIC`** | **All `437` defects (`dev_5`)** | **`0.771985`** | **`0.6737`** | **`0.8778`** |

---

## 4. Routing, Defect Typing (`F2`), XAI, and Runtime

- **Stage 1 Routing (`Phase 9D`, `eligible_14`):** `1,682/1,683` (`99.94%`) correct, `0` alarm flips, `1,172/1,228` joint detection.
- **Defect Typing (`Phase 9E`–`9G`, 5-fold OOF on `1,228` defects):** `P0 = 594`, `F0 = 736`, `F1 = 649`, **`F2 = 871/1,228` (`70.93%`**, `74.32%` conditional, `+10.99 pp` vs `F0`). Selective `F2` = `273/317` (`86.12%`) at `317/1,189` (`26.66%` cov) — did not pass `>=90%@50%` gate.
- **Deterministic XAI (`Phase 9B`):** `1,683/1,683` valid explanations; **Human Evaluation = `NOT CONDUCTED`**.
- **Warm `S0_58` Runtime (`Phase 9A.2`):** `p50 = 339.39 ms`, `p95 = 376.74 ms`, peak VRAM = `532.64 MB`.

![Runtime and Resource Comparison](assets/runtime_resource_comparison.png)
