# Phase 8V Report — Frozen `S0_58` Transfer to Nine Additional Eligible MVTec AD1 Products

**Status:** COMPLETE. Evaluated only `bottle, carpet, hazelnut, leather, metal_nut, pill, tile, transistor, zipper` (`remaining_9`), preserving `dev_5` (`screw, cable, grid, capsule, wood`). Zero `toothbrush` execution, VisA, AD2, Gemini, gate training, or threshold sweeps. **These are previously exposed (`P0`/Stage 1–5B) AD1 products, NOT all 15 AD1 categories and NOT untouched independent validation.**

## 1. Phase 8T Provenance & Backbone Verification ([phase8t_provenance_and_backbones.md](file:///home/gokul-p/Project/Main%20Project/docs/phase8v/phase8t_provenance_and_backbones.md))
- Resolved the 3 Phase 8T authored-file hash differences (all `Modify` timestamps `11:44:57–11:44:58` occurred before calibration `11:45:57` and test scoring `12:16:00`; scoring/thresholds are 100% reproducible).
- Verified cached `timm` weights against `docs/phase8k/step_a_report.md`: `resnet50.a1_in1k` (`773525d5821de224f8f30c33377b7a795d7863e08522698200d3217d3f2a41bb`) and `vit_small_patch14_dinov2.lvd142m` (`04d27f3400d059fc0cfd7d17dd1909a75bf3ea8fb3eeb48b97cb99e57ee20081`).

## 2. Calibration-Before-Test Chronology & Profiling
- **Normal-Only `bottle` Profile ([profiling_bottle.json](file:///home/gokul-p/Project/Main%20Project/docs/phase8v/profiling_bottle.json)):** `99.88 s`, `n_fit=129`, `n_cal=59`, `replay_max_abs_diff = 0.0`, `191.5 MB` VRAM, `2.718 GiB` RSS, projected `14.98 min` (`<= 90 min`).
- **Calibration Lock ([calibration_thresholds_lock.json](file:///home/gokul-p/Project/Main%20Project/docs/phase8v/calibration_thresholds_lock.json)):** All 9 FP32 banks & rank-58/59 strict `>` thresholds locked (`sha256: 25fda51985b9099bda8c676d548bd0ed8b45a8aa454b6b4fab536197d1bab4ed`) before any test decoding (`16m23s` total).
- **Opaque-ID Test Prediction & Seal ([prediction_seal.json](file:///home/gokul-p/Project/Main%20Project/docs/phase8v/prediction_seal.json)):** `1,084` test images predicted with labels/masks withheld (`7m36s`).

## 3. Population Results ([population_summary.json](file:///home/gokul-p/Project/Main%20Project/docs/phase8v/population_summary.json))

| Population | Cats | TP / FN / FP / TN | Pooled Rec [95% Wilson] | Pooled FPR [95% Wilson] | Macro Rec / FPR | Macro AUROC | Macro pAUROC@0.05 | Tiny Rec | Non-Tiny Rec | Indiv `90/5` | Target Met? |
|---|---:|---|---|---|---|---|---:|---|---|---|---|
| **`remaining_9`** | **9** | **`779 / 12 / 9 / 284`** | **`98.48%`** `[0.9737, 0.9913]` | **`3.07%`** `[0.0162, 0.0573]` | **`98.76% / 3.11%`** | **`0.998761`** | **`0.991341`** | `94.17%` (`113/120`) | `99.25%` (`666/671`) | **`7/9`** | **True** (`>=712, <=14`) |
| `dev_5` (8T) | 5 | `394 / 43 / 7 / 155` | `90.16%` `[0.8701, 0.9261]` | `4.32%` `[0.0211, 0.0865]` | `92.43% / 5.96%` | `0.980307` | `0.942853` | `80.85%` (`152/188`) | `97.19%` (`242/249`) | `3/5` | **True** (`>=394, <=8`) |
| **`eligible_14`** | **14** | **`1173 / 55 / 16 / 439`** | **`95.52%`** `[0.9422, 0.9654]` | **`3.52%`** `[0.0218, 0.0564]` | **`96.50% / 4.13%`** | **`0.992170`** | **`0.974024`** | `86.04%` (`265/308`) | `98.70%` (`908/920`) | **`10/14`** | **True** (`>=1106, <=22`) |

- **`remaining_9` Bootstrap 95% CIs (2,000 product×class replicates, conditional on banks & calib):** Pooled Recall `[0.9760, 0.9924]`, Macro Recall `[0.9790, 0.9951]`, Pooled FPR `[0.0137, 0.0512]`, Macro FPR `[0.0123, 0.0536]`, Macro AUROC `[0.9973, 0.9997]`.

## 4. Per-Product `remaining_9` Detection & Bounded Native Localization ([per_product_remaining9.csv](file:///home/gokul-p/Project/Main%20Project/docs/phase8v/per_product_remaining9.csv))

| Category | TP / FN / FP / TN | Recall | FPR | AUROC | pAUROC@0.05 | Native Px AP | Def-Img AP | AUPRO@0.05 | Indiv `90/5` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `bottle` | `63 / 0 / 1 / 19` | 1.0000 | 0.0500 | 1.0000 | 1.0000 | 0.8820 | 0.9090 | 0.8707 | **True** |
| `carpet` | `89 / 0 / 2 / 26` | 1.0000 | 0.0714 | 1.0000 | 1.0000 | 0.8228 | 0.8679 | 0.9436 | False |
| `hazelnut` | `69 / 1 / 0 / 40` | 0.9857 | 0.0000 | 1.0000 | 1.0000 | 0.8224 | 0.8403 | 0.9097 | **True** |
| `leather` | `92 / 0 / 1 / 31` | 1.0000 | 0.0313 | 1.0000 | 1.0000 | 0.6799 | 0.8157 | 0.9635 | **True** |
| `metal_nut` | `93 / 0 / 0 / 22` | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 0.8415 | 0.8708 | 0.8385 | **True** |
| `pill` | `132 / 9 / 0 / 26` | 0.9362 | 0.0000 | 0.9959 | 0.9734 | 0.7280 | 0.7799 | 0.9267 | **True** |
| `tile` | `84 / 0 / 0 / 33` | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 0.7177 | 0.8516 | 0.7342 | **True** |
| `transistor` | `39 / 1 / 2 / 58` | 0.9750 | 0.0333 | 0.9958 | 0.9573 | 0.7345 | 0.6377 | 0.6981 | **True** |
| `zipper` | `118 / 1 / 3 / 29` | 0.9916 | 0.0938 | 0.9971 | 0.9914 | 0.5813 | 0.7148 | 0.7490 | False |

- **Note on Localization:** Native Pixel AP (`0.7567` macro across `remaining_9`), Def-Img AP (`0.8097`), and AUPRO@0.05 (`0.8482`) above are for `S0_58` (`A_448`) alone; `Q2` fusion metrics are not attributed to `S0_58`.

## 5. `toothbrush` Conformal Limitation & Resources ([resource_log.json](file:///home/gokul-p/Project/Main%20Project/docs/phase8v/resource_log.json))
- **`toothbrush` Limitation:** With only `60` official `train/good` normals, reserving `59` calibration normals leaves `1` fit source (blocking LOSO `N2`), while a `12`-normal calibration set (`calib_nominal + val_nominal`, rank `12/12` strict `>`) has a nominal conformal expected FPR of `1 / 13 = 7.69% > 5%` and discrete `1/12` test-normal resolution (`0%` or `8.33%`). Not implemented in Phase 8V.
- **Resources:** Calibration `16m23s`, prediction `7m36s`, evaluation `7m17s` (`~31m` total `<= 180m`), peak RSS `2.746 GiB <= 6.0 GiB`, free disk `44.25 GiB >= 15.0 GiB`.
- **Reproduction:** See [reproduction.md](file:///home/gokul-p/Project/Main%20Project/docs/phase8v/reproduction.md). Stopping for review.

