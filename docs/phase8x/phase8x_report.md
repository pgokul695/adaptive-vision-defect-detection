# Phase 8X Report — Separately Reported Small-Sample `toothbrush` Evaluation (`S0_TOOTHBRUSH_ALT_29_25`)

**Status:** COMPLETE (`toothbrush` only). Preserves `additional_9`, `dev_5`, and `eligible_14` (`S0_58`) unchanged. Zero VisA, AD2, Gemini, gate training, threshold sweeps, or production changes.

## 1. Protocol, Split & Exposure ([source_manifest.json](file:///home/gokul-p/Project/Main%20Project/docs/phase8x/source_manifest.json), [phase8x_protocol_lock.json](file:///home/gokul-p/Project/Main%20Project/docs/phase8x/phase8x_protocol_lock.json))
- **Split (`60` unique official `train/good`):** `6` `val_nominal` preserved untouched; `29` calibration (`6` `calib_nominal` + `23` `train_nominal` sorted by `sha256(sample_id)`); `25` fit (`train_nominal`), 100% disjoint from calibration, validation, and `42` test images.
- **Earlier Exposure:** `toothbrush` was evaluated in `Phase 3F.1 P0` (and excluded from `Phase 4A–5B` typing due to single defect class `defective`); unexposed to `G3`/`DINOv2` prior to Phase 8X.

## 2. Small Reference Banks & Calibration Replay ([bank_inventory.json](file:///home/gokul-p/Project/Main%20Project/docs/phase8x/bank_inventory.json), [calibration_thresholds_lock.json](file:///home/gokul-p/Project/Main%20Project/docs/phase8x/calibration_thresholds_lock.json))
- **Bank Counts (`replace=False`, FP32, `PCG64(42)`):**
  - `s0_cnn` (`112×112`): `16,384` before exclusion; `15,676–15,767` (mean `15,728.64`) after LOSO query exclusion.
  - `s1_b6` (`56×56`): `16,384` before exclusion; `15,703–15,768` (mean `15,728.64`) after exclusion.
  - `s2_b11` (`28×28`): `16,384` before exclusion; `15,715–15,749` (mean `15,728.64`) after exclusion.
  - `s3_b9` (`14×14`): all **`4,900`** (`25 × 196`) positions before exclusion; **exactly `4,704`** (`24 × 196`) after excluding the query source.
- **Replay Parity:** `replay_max_abs_diff = 0.0` through the prediction path.
- **Calibration Rule:** Strict `>` `max(29)` (`tau = 4.36648428`, `calib_self_fp = 0`, `calib_eq_tau = 1`). `1/30 (3.33%)` is the nominal exceedance bound under exchangeability, not a guarantee for this fitted product and not rank `58` of `59`.
- **Opaque Prediction Seal ([prediction_seal.json](file:///home/gokul-p/Project/Main%20Project/docs/phase8x/prediction_seal.json)):** `42` test images predicted with labels/masks withheld (`sha256: f2583399922f89415360b544203e3e9b5ece94139daaf81145a74c45a6b08b90`).

## 3. Separate `toothbrush` Results ([toothbrush_metrics.json](file:///home/gokul-p/Project/Main%20Project/docs/phase8x/toothbrush_metrics.json))
- **Confusion Counts (`42` test images: `30` defects, `12` normals):** **`TP = 30, FN = 0, FP = 2, TN = 10`**.
- **Detection Metrics:**
  - Recall: **`100.00%`** (`30/30`, 95% Wilson `[0.8865, 1.0000]`) | Tiny (`9/9`): `100.00%` | Non-Tiny (`21/21`): `100.00%`.
  - FPR: **`16.67%`** (`2/12`, 95% Wilson `[0.0470, 0.4480]`).
  - Precision: `0.9375` | Specificity: `0.833333` | F1: `0.967742` | Accuracy: `0.952381`.
  - **Image AUROC: `1.000000`**, **`pAUROC@0.05 = 1.000000`** (all `30` defects rank strictly above all `12` normals, while `max(29)` passes `2/12` normals).
  - **`>= 27/30 TP` and `0/12 FP` Check:** **False** (`FP = 2 > 0`).
- **Bounded Native Localization (`S0_TOOTHBRUSH_ALT_29_25`):** Native Pixel AP `0.576108`, Def-Img AP `0.577397`, AUPRO@0.05 `0.788756`.
- **Small Test-Normal Interpretation:** With `12` test normals, each single FP shifts observed FPR by **`1/12 = 8.33` percentage points** (`0/12 = 0%`, `1/12 = 8.33%`, `2/12 = 16.67%`). Even observing `0/12` FPs has a 95% Wilson upper bound of `24.25%` (`[0.0000, 0.2425]`), so `0/12` FPs cannot establish an underlying FPR below `5%`.

## 4. 15-Product Coverage Table (Recipe-Separated, [coverage_15_table.csv](file:///home/gokul-p/Project/Main%20Project/docs/phase8x/coverage_15_table.csv))
`additional_9` (`779/791 TP, 9/293 FP`), `dev_5` (`394/437 TP, 7/162 FP`), and `eligible_14` (`1173/1228 TP, 16/455 FP`) remain unchanged under `S0_58`, while `toothbrush` (`30/30 TP, 2/12 FP`) is listed separately under `S0_TOOTHBRUSH_ALT_29_25` with no mixed-recipe headline aggregate.

## 5. Resources & Reproduction ([resource_log.json](file:///home/gokul-p/Project/Main%20Project/docs/phase8x/resource_log.json), [reproduction.md](file:///home/gokul-p/Project/Main%20Project/docs/phase8x/reproduction.md))
- Fit/cal `34.36s` (`191.5 MB` VRAM, `2.029 GiB` RSS), predict + eval `~44s` (`1.627 GiB` RSS), free disk `44.18 GiB >= 15.0 GiB`. Stopping for review.

