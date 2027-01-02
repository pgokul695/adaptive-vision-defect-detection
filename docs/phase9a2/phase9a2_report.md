# Phase 9A.2 Report — Frozen Single-Image `S0_58` Replay Against Historical Benchmark

**Status:** **`PASS`** (reproducibility verification of `S058Adapter` across all `1,683` eligible MVTec AD1 test sources; NOT new validation). Stopped before Phase 9B. Zero bank fitting, recalibration, `toothbrush`, automatic routing, Stage 3 typing, `Q2` fusion, VisA, AD2, Gemini, human review, or backend/production edits.

## 1. Phase 9A.1 Reconciliation ([reconciliation_9a1.json](file:///home/gokul-p/Project/Main%20Project/docs/phase9a2/reconciliation_9a1.json), [reference_inventory.json](file:///home/gokul-p/Project/Main%20Project/docs/phase9a2/reference_inventory.json))
- **`826` Calibration Normals:** `S058Adapter` matched `runs/phase9a1/banks/{cat}/g3_banks_n2_cal.npz` (`dev_5`) and `runs/phase8v/banks/{cat}/g3_banks_n2_cal.npz` (`additional_9`) to `0.0` max abs score diff (`1` rank-58 tie per product, `0` decision mismatches against locked strict `>` thresholds).
- **`dev_5` vs Phase 8M & Phase 8J:** Reconstructed `dev_5` calibration maps matched Phase 8M `g3_j3_maps.npz` to **`0.0`**, and `exp_sc` matched Phase 8J `rebuilt_scores.npz` within `2.38e-7` to `6.55e-7 <= 1e-5` (original 8J/8M bank bytes were not saved on disk; Phase 8T's 3-file provenance limitation is preserved).

## 2. `1,683`-Source Replay & Parity ([parity_summary.json](file:///home/gokul-p/Project/Main%20Project/docs/phase9a2/parity_summary.json), [parity_14_products.csv](file:///home/gokul-p/Project/Main%20Project/docs/phase9a2/parity_14_products.csv), [prediction_seal.json](file:///home/gokul-p/Project/Main%20Project/docs/phase9a2/prediction_seal.json))
All `1,683` test images were decoded one at a time from original image bytes with opaque IDs (`labels`/`masks`/`paths` withheld from `S058Adapter`) and sealed before joining historical outcomes.

- **Aggregate Confusion Counts (`decision_mismatches = 0`, `discrepancies = []`):**
  - `dev_5` (`599`): **`394 TP / 43 FN / 7 FP / 155 TN`**
  - `additional_9` (`1,084`): **`779 TP / 12 FN / 9 FP / 284 TN`**
  - `eligible_14` (`1,683`): **`1,173 TP / 55 FN / 16 FP / 439 TN`** (**`95.52%` pooled recall**, **`3.52%` pooled FPR**).
- **Per-Product Score & Map Parity:**
  - `additional_9` (`1,084` images): **`1,084/1,084` exact `0.0` score diff** and **`0.0` max `448×448` map diff** vs Phase 8V.
  - `dev_5` (`599` images): **`599/599` exact `0.0` `448×448` map diff** vs Phase 8M `g3_j3_maps.npz`, and `599/599` tolerance-only score matches (`6.71e-7` to `1.65e-6 <= 1e-5`) vs Phase 8J `rebuilt_scores.npz`.

## 3. Resources & Latency ([resource_log.json](file:///home/gokul-p/Project/Main%20Project/docs/phase9a2/resource_log.json))
- Cold start: `1.2724 s` | Total `1,683`-image replay: `589.19 s` (`9.82 min <= 90 GPU min` / `180 wall min`)
- Warmed single-image latency: **`p50 = 339.39 ms`**, **`p95 = 376.74 ms`** | Product-switch mean: **`738.46 ms`**
- Peak VRAM: **`532.64 MB`** (`<= 3.5 GiB`) | Peak RSS: **`1.859 GiB`** (`<= 8.0 GiB`) | Free disk: **`42.19 GiB`** (`>= 15.0 GiB`).
- **Reproduction:** See [reproduction.md](file:///home/gokul-p/Project/Main%20Project/docs/phase9a2/reproduction.md). Stopping for review before Phase 9B.

