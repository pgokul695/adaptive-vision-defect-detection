# Phase 3F.2C — Locked MVTec AD2 `test_public` Evaluation Report

## 1. Execution & Integrity Summary

- **Protocol & Lock:** Executed strictly under `docs/phase3f2b/phase3f2_final_eval_lock.json` (`sha256: efad7a598bbad98c6a338b6dd0872421a6e78e6486b253cc21aafc6d220954e6`) and `docs/phase3f2c/execution_lock.json`.
- **Scope Compliance:** Evaluated **only** MVTec AD2 `test_public` (`1,084` images across 8 categories: `379` normal, `705` anomalous). Zero `test_private` or `test_private_mixed` files were accessed. Zero retraining, threshold tuning, Colab usage, or production changes occurred.
- **Seed 42 Disclosure:** All three decoder seeds (`42`, `123`, `456`) are retained in the primary results; `seed=42` input pairing remains marked `UNVERIFIED`. The predeclared supplementary `A3 − A0` comparison restricted to verified paired seeds `123` and `456` is reported alongside the 3-seed primary comparison.
- **Native-Resolution Upsampling Fix:** During initial scoring, `invert_map_to_original` in `model/data/transforms.py` had a legacy `np.clip(pred_map, 0.0, 1.0)` that clamped `P0_PATCH_NN` distance maps (`[0.47, 84.38]`) to `1.0`. Added `clip_0_1=False` for `phase3f2c_eval_public.py` and recomputed `P0_PATCH_NN` scores from the unchanged saved `.npz` maps (`A0`/`A3` maps are strictly in `(0, 1)`, so their scores were unaffected).
- **Post-Evaluation Lock Check:** Verified via `phase3f2c_analyze.py` (`post_eval_lock_verified: true`) that all 8 `P0` banks and all 6 `A3`/`A0` checkpoints match the locked SHA-256 hashes.

## 2. Headline Results (1,084 `test_public` Images, Exact Native Resolution)

| Run / Method | Macro AU-PRO@0.05 | Macro Pixel AP | Macro Image AUROC | Per-Cat Macro Recall | Per-Cat Macro FPR | Per-Cat Pooled Recall | Per-Cat Pooled FPR |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **P0_PATCH_NN** | **0.185722** | **0.115074** | **0.654598** | 0.248313 | **0.089962** | 0.241135 (`170/705`) | **0.113456** (`43/379`) |
| **A3_FIXED_FUSION (3-seed mean ± SD)** | 0.068270 ± 0.004868 | 0.063128 ± 0.015650 | 0.584943 ± 0.011304 | 0.433598 ± 0.003678 | 0.315057 ± 0.024388 | 0.440189 ± 0.001638 | 0.318382 ± 0.017568 |
| **A0_CNN_ONLY (3-seed mean ± SD)** | 0.073735 ± 0.011448 | 0.066368 ± 0.017461 | 0.597511 ± 0.014817 | 0.443717 ± 0.012998 | 0.291070 ± 0.005936 | 0.449645 ± 0.011258 | 0.302551 ± 0.016964 |

### Individual Seed Runs & Global-Threshold Sensitivity

| Run Key | AU-PRO@0.05 | Pixel AP | Img AUROC | Per-Cat TP/FP/TN/FN | Global Pooled Recall | Global Pooled FPR | Global TP/FP/TN/FN |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `P0_PATCH_NN` | 0.185722 | 0.115074 | 0.654598 | 170 / 43 / 336 / 535 | 0.127660 | 0.092348 | 90 / 35 / 344 / 615 |
| `A3_FIXED_FUSION_seed42` | 0.065812 | 0.046488 | 0.590050 | 311 / 113 / 266 / 394 | 0.270922 | 0.195251 | 191 / 74 / 305 / 514 |
| `A3_FIXED_FUSION_seed123` | 0.065121 | 0.065343 | 0.592793 | 309 / 125 / 254 / 396 | 0.224113 | 0.176781 | 158 / 67 / 312 / 547 |
| `A3_FIXED_FUSION_seed456` | 0.073877 | 0.077552 | 0.571987 | 311 / 124 / 255 / 394 | 0.341844 | 0.250660 | 241 / 95 / 284 / 464 |
| `A0_CNN_ONLY_seed42` | 0.063799 | 0.052018 | 0.604676 | 311 / 110 / 269 / 394 | 0.319149 | 0.234828 | 225 / 89 / 290 / 480 |
| `A0_CNN_ONLY_seed123` | 0.071153 | 0.061278 | 0.607383 | 326 / 122 / 257 / 379 | 0.285106 | 0.237467 | 201 / 90 / 289 / 504 |
| `A0_CNN_ONLY_seed456` | 0.086254 | 0.085808 | 0.580475 | 314 / 112 / 267 / 391 | 0.353191 | 0.290237 | 249 / 110 / 269 / 456 |

*(Note: Switching between per-category and global image thresholds leaves `AU-PRO@0.05`, `Pixel AP`, and `Image AUROC` strictly invariant.)*

## 3. Paired Comparisons

| Comparison | Macro AU-PRO@0.05 Δ (mean ± SD) | Macro Pixel AP Δ (mean ± SD) | Macro Img AUROC Δ (mean ± SD) | Per-Cat Macro FPR Δ |
| --- | --- | --- | --- | --- |
| **`P0 − A3` (all 3 seeds)** | **+0.117452 ± 0.004868** (`+0.1199`, `+0.1206`, `+0.1118`) | **+0.051946 ± 0.015650** | **+0.069655 ± 0.011304** | **−0.225095 ± 0.024388** |
| **`P0 − A0` (all 3 seeds)** | **+0.111987 ± 0.011448** (`+0.1219`, `+0.1146`, `+0.0995`) | **+0.048706 ± 0.017461** | **+0.057087 ± 0.014816** | **−0.201108 ± 0.005936** |
| `A3 − A0` (all 3 seeds) | −0.005465 ± 0.007212 (`+0.0020`, `−0.0060`, `−0.0124`) | −0.003240 ± 0.006472 | −0.012568 ± 0.003533 | +0.023987 ± 0.019472 |
| `A3 − A0` (seeds `123, 456` only) | −0.009205 ± 0.004487 (`−0.0060`, `−0.0124`) | −0.002096 ± 0.008712 | −0.011539 ± 0.004315 | +0.035173 ± 0.002735 |

## 4. Per-Category Breakdown (`P0` vs `A3` 3-seed mean & `A0` 3-seed mean)

| Category | Normal / Anom | P0 AU-PRO@0.05 | A3 Mean AU-PRO | A0 Mean AU-PRO | `P0 − A3` AU-PRO | P0 Img AUROC | A3 Mean AUROC | P0 Per-Cat FPR | A3 Mean FPR |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `can` | 72 / 90 | **0.108284** | 0.053716 | 0.014832 | +0.054568 | 0.483488 | **0.567953** | **0.208333** | 0.250000 |
| `fabric` | 66 / 90 | 0.022509 | **0.034107** | 0.026884 | −0.011598 | 0.542256 | **0.621381** | 0.303030 | **0.156566** |
| `fruit_jelly` | 20 / 60 | **0.311803** | 0.036715 | 0.101984 | +0.275088 | **0.933333** | 0.659167 | **0.000000** | 0.050000 |
| `rice` | 42 / 90 | 0.093916 | **0.125618** | 0.121998 | −0.031702 | **0.656614** | 0.654585 | **0.000000** | 0.452381 |
| `sheet_metal` | 24 / 90 | **0.057379** | 0.045923 | 0.048687 | +0.011456 | **0.594907** | 0.551852 | **0.125000** | 0.458333 |
| `vial` | 35 / 105 | **0.555474** | 0.153228 | 0.174738 | +0.402246 | **0.720816** | 0.556463 | **0.000000** | 0.314286 |
| `wallplugs` | 60 / 90 | **0.079689** | 0.018407 | 0.015754 | +0.061282 | **0.604630** | 0.425247 | **0.033333** | 0.561111 |
| `walnuts` | 60 / 90 | **0.256720** | 0.078447 | 0.085004 | +0.178273 | **0.700741** | 0.642901 | **0.050000** | 0.277778 |

- **Leave-One-Category-Out (LOCO) Sensitivity:** Dropping any single category leaves `P0 − A3` macro `AU-PRO@0.05` strongly positive, ranging from **`+0.076767`** (dropping `vial`) to **`+0.138759`** (dropping `rice`). Dropping `fruit_jelly` yields `+0.094932`. Thus `P0`'s localization advantage is not driven by a single category.

## 5. Resource Usage (`prediction_inventory.json` & `eval_resource_peaks.json`)

- **`P0_PATCH_NN`:** `68.69 ms/img` batch-1 inference (`73.48 ms` bank switch per category change), `519.31 MB` peak GPU VRAM, `211.55 s` total inference across 1,084 images.
- **`A3_FIXED_FUSION`:** `33.40–34.52 ms/img`, `0.0 ms` switch, `1,242.37–1,247.26 MB` peak VRAM, `168.89–179.90 s` total inference.
- **`A0_CNN_ONLY`:** `19.56–20.17 ms/img`, `0.0 ms` switch, `986.24–991.26 MB` peak VRAM, `148.49–214.92 s` total inference.
- **Bounded-Memory Scoring Peak:** `5,823.07 MB` host RSS (`<= 12 GiB` target) and `5,967.0 MB` peak temporary scratch disk.

## 6. Direct Answers to the 5 Phase 3F.2C Questions

1. **Does `P0_PATCH_NN` outperform `A3_FIXED_FUSION` on AD2 `test_public`?**
   **Yes, decisively on localization, ranking, and false-alarm control.** `P0` achieves `0.185722` macro `AU-PRO@0.05` vs `A3`'s `0.068270 ± 0.004868` (`+0.117452`), `0.115074` macro `Pixel AP` vs `0.063128` (`+0.051946`), `0.654598` macro `Image AUROC` vs `0.584943` (`+0.069655`), and `8.996%` per-category normal FPR vs `A3`'s `31.506%`, at the cost of lower per-category recall (`24.83%` vs `43.36%`) and slower batch-1 latency (`68.69 ms` vs `33.8 ms`).
2. **Does `A3_FIXED_FUSION` outperform `A0_CNN_ONLY`?**
   **No.** On AD2 `test_public`, `A3` trails `A0` on all three continuous metrics (`AU-PRO@0.05`: `0.068270` vs `0.073735`, `Δ = −0.005465 ± 0.007212`; `Pixel AP`: `0.063128` vs `0.066368`; `Image AUROC`: `0.584943` vs `0.597511`), including on the verified `123/456` seed subset (`AU-PRO@0.05 Δ = −0.009205 ± 0.004487`), while using more VRAM (`~1,245 MB` vs `~989 MB`) and higher latency (`~33.8 ms` vs `~19.9 ms`).
3. **Is `P0`'s advantage consistent across categories?**
   **Mostly yes, with two texture exceptions.** `P0` beats `A3` on `6/8` categories in `AU-PRO@0.05` (`vial +0.402`, `fruit_jelly +0.275`, `walnuts +0.178`, `wallplugs +0.061`, `can +0.055`, `sheet_metal +0.011`) and trails slightly on `fabric (−0.012)` and `rice (−0.032)`. LOCO sensitivity confirms the macro gain persists (`>= +0.0768`) regardless of which category is dropped.
4. **How well do validation-normal calibrated thresholds transfer to `test_public` normals?**
   **Poorly for `A0`/`A3`, moderately for `P0`.** Targeted at ~5% FPR on `302` validation normals, `A3` and `A0` suffer `31.51%` and `29.11%` macro FPR on `test_public` normals (`wallplugs` `56.1%`, `sheet_metal` `45.8%`, `rice` `45.2%`), indicating substantial shift between validation and `test_public` normals (e.g. lighting/shift variations). `P0` maintains `0.0%` FPR on `fruit_jelly`, `rice`, `vial`, and `3.3%–5.0%` on `wallplugs`/`walnuts`, though `fabric` (`30.3%`) and `can` (`20.8%`) elevate its macro FPR to `9.00%`.
5. **What is the resolution / small-defect limitation?**
   All methods operate on `224×224` inputs upsampled to native AD2 resolutions (up to `2448×2048`), which limits absolute `AU-PRO@0.05` across all methods (`<= 0.186` macro) compared to higher-resolution industrial inspection.

Matched qualitative examples (`fruit_jelly`, `vial`, `walnuts`) are saved in `docs/phase3f2c/figures/matched_*.png`.

