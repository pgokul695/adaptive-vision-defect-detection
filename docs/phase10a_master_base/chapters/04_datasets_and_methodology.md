# 04. Datasets and Experimental Methodology

## 1. Dataset & Evaluation Population Register

| Population | Products | Train / Fit Normals | Calibration Normals | Test Defective | Test Normal | Total Test | Exposure Status |
|---|---:|---:|---:|---:|---:|---:|---|
| **`dev_5`** (`screw, cable, grid, capsule, wood`) | 5 | 1,036 (`rebuilt_fit`) | 295 (`59 × 5`) | 437 | 162 | 599 | Previously exposed (AD1) |
| **`additional_9`** (`bottle, carpet, hazelnut, leather, metal_nut, pill, tile, transistor, zipper`) | 9 | 1,568 | 531 (`59 × 9`) | 791 | 293 | 1,084 | Previously exposed (AD1) |
| **`eligible_14`** (`dev_5 + additional_9`) | 14 | 2,604 | 826 (`59 × 14`) | 1,228 | 455 | 1,683 | Previously exposed (AD1) |
| **`toothbrush`** (`S0_TOOTHBRUSH_ALT_29_25`) | 1 | 25 | 29 (`+6 val_nominal` reserved) | 30 | 12 | 42 | Previously exposed (AD1), separate recipe |
| **VisA (`G3_J3`, Phase 8K)** | 12 | 8,242 | 708 (`59 × 12`) | 1,200 | 962 | 2,162 | Project-level holdout (sealed once) |
| **MVTec AD2** | — | — | — | — | — | — | **Closed / Never accessed** in Phase 8–10A |

## 2. Why `toothbrush` Cannot Use the `S0_58` Recipe
MVTec AD1 `toothbrush` has only **60** official training normals (`val_nominal = 6` reserved). Reserving `59` calibration normals as required by `S0_58` would leave only `1` fitting image, whereas `S0_58` requires sufficient fit normals to populate `16,384`-patch memory banks. Therefore, Phase 8X evaluated `toothbrush` separately under `S0_TOOTHBRUSH_ALT_29_25` (`25` fit normals, `29` calibration normals, rank `29/29` strict `>`, `tau = 4.366484`), yielding `30/30` TP and `2/12` FP (`16.67%` FPR). It is permanently excluded from `eligible_14` and disabled in `v3`.

## 3. Leakage Prevention & Group-Disjoint Cross-Validation
- **One-Class Normal Fitting:** Memory banks (`16,384` patches at scales `0–2`) and `N2` normalizers exclude every calibration and test image; `N2` empirical ranks are computed with leave-one-source-out (`LOSO`) exclusion during fitting.
- **Stage 3 Typing (`Phase 4A–9G`):** Evaluated via 5-fold `StratifiedGroupKFold(random_state=42)` across `1,228` defects (`72` classes, `0` group leaks across folds). Scaling (`StandardScaler`) and nested margin cutoffs (`Phase 9G`) are fitted strictly inside each training fold.
- **Threats to Validity:** Repeated AD1 development exposure (`eligible_14` is exposed-data replay, not independent validation); `90/5` individual product failures (`4/14` fail: `screw`, `carpet`, `wood`, `zipper`); VisA domain shift (`64.42%` recall); and unknown ImageNet/LVD-142M pretrained-backbone overlap.

