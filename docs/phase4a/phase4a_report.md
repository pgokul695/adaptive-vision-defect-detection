# Phase 4A Execution Report — Exploratory Defect-Type Classification & Calibration Analysis

## 1. Local Evidence & Supervised Split (`phase4a_cv_manifest.json`)
- **Eligible Multi-Class Subset**: `14` MVTec AD1 categories, `1,228` unique anomalous images (`0` exact duplicate `image_sha256`), `72` category-specific defect classes.
- **Excluded**: `toothbrush` (`30` images, single class `defective`).
- **Composite Labels Retained**: `pill/combined` (`17`), `zipper/combined` (`16`), `cable/combined` (`11`), `wood/combined` (`11`) kept as explicit image-level classes (never split across disconnected mask components).
- **CV Protocol**: `5-fold` `StratifiedGroupKFold(random_state=42)` per category (`0` group leaks; `100%` class coverage in every train and validation fold). Prior `test_final` exposure is explicitly disclosed.

## 2. Bounded P0 Per-Category Calibration Analysis (`p0_calibration_summary.json`)
- Recomputed `calib_nominal` (`N=362`) scores using frozen `runs/phase3f1/banks/*.pt` (`calibration_lock.json` archived only the global threshold `57.887`; zero test normals touched).
- **Conformal Caveat**: `toothbrush` has `n_calib = 6 < 19` (`empirical_resolution = 0.1667`), so a finite distribution-free 95% upper prediction bound from split-conformal ranks is unavailable there.
- **Outcome**:
  - Original global `P0` (`57.887`): `pooled_recall = 0.5254` (`661/1258`), `pooled_fpr = 0.0835` (`39/467`), `macro_fpr = 0.0622`.
  - Diagnostic per-category 95th-percentile `P0`: `pooled_recall = 0.7266` (`914/1258`, **`+0.2012`**; `307` recovered, `54` new misses, net `+253`), `pooled_fpr = 0.0964` (`45/467`), `macro_fpr = 0.1039` (still below `A3` `0.1356` pooled / `0.1276` macro FPR). Pixel AP (`0.4740`) and AUPRO (`0.8976`) are unchanged.

## 3. Defect-Type Classification Results (14 Categories, 1,228 Images, Unweighted Macro Mean)
| Setting | Macro F1 | Balanced Acc | Notes |
|---|---:|---:|---|
| Majority-Class Baseline | `0.1020` | — | Per-category train-fold mode |
| **A. Full Image** | `0.6268` | `0.6288` | Frozen ResNet-50 `2048`-d + `LogisticRegression` |
| **B. Ground-Truth Crop** | **`0.7734`** | **`0.7780`** | **`+0.1466` Macro F1** over Full Image (`screw` `0.359 → 0.939`, `transistor` `0.603 → 0.926`) |
| **C. Pred Crop (`P0`, ungated)** | `0.2788` | — | GT-crop classifier applied to `0.5 * map_max` bbox |
| **C. Pred Crop (`A3 s42/123/456`, ungated)** | `0.4016 / 0.4284 / 0.4364` | — | Input mismatch vs tight GT crop |

### D. End-to-End Detection + Classification (`1,228` Eligible Defects, `455` Eligible Normals)
| Detector | Missed Detections | Detected & Wrong | Detected & Correct | End-to-End Acc | Cond. Acc \| Detected | Eligible Normal FPs |
|---|---:|---:|---:|---:|---:|---:|
| `P0_global_orig` | `584` | `354` | `290` | `0.2362` | `0.4503` | `37` |
| `P0_percat_diag` | `342` | `526` | `360` | `0.2932` | `0.4063` | `42` |
| `A3_s42_global` | `382` | `400` | `446` | `0.3632` | `0.5272` | `78` |
| `A3_s123_global` | `387` | `374` | `467` | **`0.3803`** | `0.5553` | `52` |
| `A3_s456_global` | `490` | `308` | `430` | `0.3502` | **`0.5827`** | `53` |

## 4. Recommendations
1. **Are available defect labels adequate?** Yes for exploratory 5-fold CV across `14` categories (`72` classes; `min_class_count >= 8`), excluding `toothbrush` (single-class).
2. **Do GT crops outperform full images?** Yes (`0.7734` vs `0.6268` macro F1, `+0.1466`), especially on small/localized defects (`screw`, `transistor`, `pill`, `cable`).
3. **Where is end-to-end performance lost?** Both **missed detections** (`27.8%–47.6%` of eligible defects) AND **predicted-crop mismatch** (`0.7734` GT-crop F1 → `0.2788–0.4364` pred-crop F1 when using a GT-crop-trained classifier on `0.5 * map_max` boxes).
4. **Does category-specific calibration improve recall?** Yes — `+20.12` pp pooled recall (`0.5254 → 0.7266`) at `+1.29` pp pooled FPR (`0.0835 → 0.0964`), remaining below `A3`'s FPR (`0.1356`).
5. **Phase 4B focus**: Focus on **localization/crop-alignment + classifier robustness to predicted crops** (e.g., training/evaluating the classifier on predicted/jittered regions or tighter map-thresholding + category-calibrated Stage 2 detection), rather than tuning the GT-crop classifier alone.

