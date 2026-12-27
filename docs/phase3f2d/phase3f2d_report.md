# Phase 3F.2D — AD2 Scoring Correction Audit & Stage 2 Benchmark Closure

## 1. Score & Calibration Consistency Audit

### 1.1 Image-Score vs. Pixel-Map Paths
- **`P0_PATCH_NN`:** `PatchNNDetector.predict_with_bank` (`model/stage2/patch_nn.py:72-83`) outputs unbounded `float32` Euclidean 1-NN distance maps (`224×224`, bilinearly upsampled from `28×28` `layer2+layer3`) and `anomaly_score = flat.max(dim=1).values`. Verified on all `1,084` `test_public` predictions (`P0_PATCH_NN.npz`): `map_min = 0.4681`, `map_max = 84.3810`, `max_abs_diff(anomaly_score, map.max) = 0.0`.
- **`A3_FIXED_FUSION` & `A0_CNN_ONLY` (seeds `42, 123, 456`):** Both `phase3f2b_calibrate_all7.py` and `phase3f2c_eval_public.py` run `m(imgs, category_ids=cids)` at `224×224` (`PairedTransform(profile="test", image_size=224)`), returning sigmoid `anomaly_map` and dedicated image-head sigmoid `anomaly_score`. Across all 6 `.npz` archives, every pixel of every map lies strictly in `(0, 1)` (`map_min >= 6.72e-8`, `map_max <= 0.99997`), proving `np.clip(pred_map, 0.0, 1.0)` was a mathematical no-op on `A0` and `A3`.
- **Calibration Consistency:** `phase3f2d_audit.py` recomputed `np.quantile(..., 0.95)` per-category and global thresholds and `(score >= thr)` decisions directly from `docs/phase3f2b/calibration_scores_all7.json` and `runs/phase3f2c/predictions/*.npz`. All **56 `(run, category)` rows** (`calib_fp`, `calib_n`, `pc_thr`, `gl_thr`, `pc_tp/fp/tn/fn`, `gl_tp/fp/tn/fn`) matched `ad2_public_per_category_results.csv` exactly.
- **Conclusion:** Clipping affected **only** `P0_PATCH_NN` native-resolution `AU-PRO@0.05` and `Pixel AP` during `--score`; `P0` image scores, calibration thresholds, `Image AUROC`, and all confusion counts were 100% unaffected.

## 2. Backward Trace to AD1 (Phase 3F.1) and Phase 4 (4A/4B/4C) & Backend

| Consumer / Phase | Function / File | `P0` Map Representation Used | Classification | Evidence |
| --- | --- | --- | --- | --- |
| AD1 `P0` inference & metrics | `model/stage2/phase3f1_run.py`, `phase3f1_analyze.py` | Raw `224×224` `float32` distance maps (`invert_map_to_original` not called) | **Unaffected** | `phase3f1_run.py:242-260` saves `224×224` `float32` maps; `phase3f1_analyze.py:36-44` evaluates against `224×224` `gt_masks` |
| AD1 `P0` image scores & calib | `model/stage2/phase3f1_run.py`, `phase4a_calib_analysis.py` | Raw unbounded `max` score (`224×224`) | **Unaffected** | `phase3f1_run.py:176,240,252` |
| Phase 4A/4B crop & OOF | `model/stage4/phase4a_run.py`, `phase4b_run.py` | Raw `224×224` `float32` `anomaly_map`, relative `0.5 * mmax` threshold | **Unaffected** | `phase4a_run.py:48,149,321`; `phase4b_run.py:223,268` |
| Phase 4C sliding window (G) | `model/stage4/phase4c_window.py` | Raw `224×224` `float64` summed-area table (`invert_map_to_original` not called) | **Unaffected** | `phase4c_window.py:25-39` |
| AD1 `P0` matplotlib figure | `model/stage2/phase3f1_analyze.py:215-224` | Auto-scaled `imshow` on `224×224` `float32` map | **Unaffected** | Only `a0_42`/`a3_42` use `vmin=0, vmax=1` |
| Backend `/v1/predict` overlay | `backend/app/services/inference_service.py:217-230` | Stage 2 bottle checkpoint (`[0, 1]` sigmoid), not `P0` | **Unaffected** | `P0` is not deployed in production |

## 3. Reconciled MVTec AD2 `test_public` Benchmark (1,084 Source IDs)

All 7 `.npz` files contain the exact same ordered `1,084` unique `sample_id`s (`379` normal, `705` anomalous across 8 categories).

### 3.1 Operating-Point & Localization Summary

| Run / Method | AU-PRO@0.05 | Pixel AP | Img AUROC | Per-Cat Macro Rec / FPR | Per-Cat Pooled Rec / FPR | Per-Cat TP/FP/TN/FN | Global Pooled Rec / FPR | Global TP/FP/TN/FN |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `P0_PATCH_NN` | **0.185722** | **0.115074** | **0.654598** | 0.248313 / **0.089962** | 0.241135 / **0.113456** | 170 / 43 / 336 / 535 | 0.127660 / **0.092348** | 90 / 35 / 344 / 615 |
| `A3_FIXED_FUSION_seed42` | 0.065812 | 0.046488 | 0.590050 | 0.437798 / 0.286936 | 0.441135 / 0.298153 | 311 / 113 / 266 / 394 | 0.270922 / 0.195251 | 191 / 74 / 305 / 514 |
| `A3_FIXED_FUSION_seed123` | 0.065121 | 0.065343 | 0.592793 | 0.432044 / 0.330416 | 0.438298 / 0.329815 | 309 / 125 / 254 / 396 | 0.224113 / 0.176781 | 158 / 67 / 312 / 547 |
| `A3_FIXED_FUSION_seed456` | 0.073877 | 0.077552 | 0.571987 | 0.430952 / 0.327818 | 0.441135 / 0.327177 | 311 / 124 / 255 / 394 | 0.341844 / 0.250660 | 241 / 95 / 284 / 464 |
| **`A3` 3-Seed Mean ± SD** | 0.068270 ± 0.004868 | 0.063128 ± 0.015650 | 0.584943 ± 0.011304 | 0.433598 / 0.315057 | 0.440189 / 0.318382 | — | 0.278960 / 0.207564 | — |
| `A0_CNN_ONLY_seed42` | 0.063799 | 0.052018 | 0.604676 | 0.434226 / 0.285322 | 0.441135 / 0.290237 | 311 / 110 / 269 / 394 | 0.319149 / 0.234828 | 225 / 89 / 290 / 480 |
| `A0_CNN_ONLY_seed123` | 0.071153 | 0.061278 | 0.607383 | 0.458532 / 0.297177 | 0.462411 / 0.321900 | 326 / 122 / 257 / 379 | 0.285106 / 0.237467 | 201 / 90 / 289 / 504 |
| `A0_CNN_ONLY_seed456` | 0.086254 | 0.085808 | 0.580475 | 0.438393 / 0.290711 | 0.445390 / 0.295515 | 314 / 112 / 267 / 391 | 0.353191 / 0.290237 | 249 / 110 / 269 / 456 |
| **`A0` 3-Seed Mean ± SD** | 0.073735 ± 0.011448 | 0.066368 ± 0.017461 | 0.597511 ± 0.014817 | 0.443717 / 0.291070 | 0.449645 / 0.302551 | — | 0.319149 / 0.254177 | — |

> **Operating-point caveat:** Because `P0` has much lower normal FPR (`9.0%` macro vs `31.5%` for `A3` under per-category thresholds) and lower recall (`24.8%` vs `43.4%`), these fixed operating points **do not establish recall superiority at matched FPR**; `Image AUROC` (`0.6546` vs `0.5849`) is the threshold-free image-level ranking comparator.
> **Seed 42 disclosure:** `seed=42` input pairing remains `UNVERIFIED` and is retained in the 3-seed primary summary. On the predeclared verified `123/456` subset, `A3 − A0` is `−0.009205 ± 0.004487` `AU-PRO@0.05` and `−0.002096 ± 0.008712` `Pixel AP`.

### 3.2 Calibration-Normal vs. `test_public`-Normal FPR by Category

| Category | `calib_n` / `pub_n` | `P0` Calib FPR | `P0` Pub PC / GL FPR | `A3` Calib FPR | `A3` Pub PC / GL FPR (3-seed mean) | `A0` Calib FPR | `A0` Pub PC / GL FPR (3-seed mean) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `can` | 46 / 72 | 0.065 | 0.208 / 0.000 | 0.065 | 0.250 / 0.060 | 0.065 | 0.259 / 0.097 |
| `fabric` | 43 / 66 | 0.070 | 0.303 / 0.106 | 0.070 | 0.157 / 0.242 | 0.070 | 0.081 / 0.258 |
| `fruit_jelly` | 37 / 20 | 0.054 | 0.000 / 0.000 | 0.054 | 0.050 / 0.000 | 0.054 | 0.000 / 0.000 |
| `rice` | 35 / 42 | 0.057 | 0.000 / 0.000 | 0.057 | 0.452 / 0.635 | 0.057 | 0.460 / 0.714 |
| `sheet_metal` | 19 / 24 | 0.053 | 0.125 / 0.000 | 0.053 | 0.458 / 0.292 | 0.053 | 0.347 / 0.236 |
| `vial` | 41 / 35 | 0.073 | 0.000 / 0.000 | 0.073 | 0.314 / 0.019 | 0.073 | 0.314 / 0.086 |
| `wallplugs` | 33 / 60 | 0.061 | 0.033 / 0.383 | 0.061 | 0.561 / 0.272 | 0.061 | 0.567 / 0.406 |
| `walnuts` | 48 / 60 | 0.062 | 0.050 / 0.083 | 0.062 | 0.278 / 0.128 | 0.062 | 0.300 / 0.156 |

### 3.3 `P0 − A3` Per-Category Deltas, LOCO Sensitivity, and Post-Hoc 3-vs-5 Share

- **8-Category `P0 − A3` `AU-PRO@0.05` Deltas:** `vial +0.402246`, `fruit_jelly +0.275088`, `walnuts +0.178273`, `wallplugs +0.061282`, `can +0.054568`, `sheet_metal +0.011456`, `fabric −0.011598`, `rice −0.031702` (macro mean **`+0.117452`**).
- **LOCO `P0 − A3` `AU-PRO@0.05` Range:** `+0.076767` (dropping `vial`) to `+0.138759` (dropping `rice`).
- **Descriptive Post-Hoc Split:**
  - `{vial, fruit_jelly, walnuts}`: **`91.06%`** of net `AU-PRO@0.05` gain (`mean Δ = +0.285202`) and **`106.50%`** of net `Pixel AP` gain (`mean Δ = +0.147527`).
  - `{can, fabric, rice, sheet_metal, wallplugs}`: **`8.94%`** of net `AU-PRO@0.05` gain (`mean Δ = +0.016801`) and **`−6.50%`** of net `Pixel AP` gain (`mean Δ = −0.005403`).

## 4. Resource Bounds, Test Suite, and Benchmark Closure

- **Memory & Scratch:** External k-way merge in `aupro_bounded.py` is bounded by its run/merge buffers (`RUN_CAP_PIXELS=4_000_000`, `MERGE_CHUNK_PIXELS=262_144`) and other live allocations (not constant total process RAM). Measured full AD2 `test_public` peaks: **`5,823.07 MB` host RSS** and **`5,967.0 MB` temp scratch**.
- **Test Suite Status:** `PYTHONPATH=. pytest -q --tb=short` reported **`67 passed, 3 failed`**. All Phase 1–3F tests passed. Git history (`e253495 -> 200d999`) confirms the 3 failures in `backend/tests/test_api_keys_and_predict.py` and `backend/tests/test_real_inference_pipeline.py` are pre-existing: commit `200d999` changed `backend/app/services/inference_service.py:230` from `data:image/png;base64,` to `data:image/jpeg;base64,` without updating those 3 test assertions.

## 5. Reproduction

```bash
PYTHONPATH=. python3 model/stage2/phase3f2c_analyze.py
PYTHONPATH=. python3 model/stage2/phase3f2d_audit.py
PYTHONPATH=. pytest tests/test_phase3f2b_aupro_bounded.py tests/test_phase3f2c_eval_public.py -q
```

