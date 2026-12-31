# Phase 8K Step B Report — Sealed VisA External Validation (Option B)

**Status:** Step B COMPLETE & LOCKED. Zero threshold sweeps, model reselection, VisA tuning, AD2 private access, Gemini calls, or production changes.

## 1. Final Preflight & Reconciliation
- **Protocol & Locks:**
  - `phase8k_visa_protocol_v2.yaml` SHA-256 verified: `98dd373fdea206726f698a1c8053a9fd2ca79d0e770fbac90c64c533756042f0`.
  - All 12 recovered FP32 banks (`runs/phase8k/step_a1_fp32_banks/{cat}/banks_fp32.npz`) verified exact SHA-256 and `float32` dtype.
  - Lock-check deviation recorded: `docs/phase8k/step_b_execution_addendum_v2.md` actual SHA-256 `3e27891c8632c2e2...` vs `f1f32245ac982de4...` in `step_b_execution_lock_v2.json`; all executable scripts (`phase8k_stage_test.py`, `phase8k_predict_step_b.py`, `phase8k_score_step_b.py`) and `step_a1_recovery_results.json` matched `True`.
- **FP16 `pcb1` Reconciliation:**
  - `1.1897087097e-04` (`failed_preflight_pcb1.log`): maximum score difference across all 59 `pcb1 / G3_J3` calibration normals under FP16 banks, occurring on `visa:pcb1:pcb1/Data/Images/Normal/0506.JPG` (`3.3796074390 -> 3.3794884682`, well below `tau`).
  - `1.5735626221e-05`: score difference on the boundary image `visa:pcb1:pcb1/Data/Images/Normal/0224.JPG` (`5.1599130630 == tau -> 5.1599287987`, flipping `strict >` from `0` to `1`).
- **Locked Step B Preflight (`--preflight-calib --banks-dir runs/phase8k/step_a1_fp32_banks`):**
  - `2,832` calibration scores (`708 × 4`) verified: `max_abs_score_diff = 0.0` (exact `0.00e+00` parity), `total_decision_mismatches = 0`, all `48` thresholds reproduced at `k = 57/59`, `2` strict exceedances per product-arm ([preflight_calib_replay.json](file:///home/gokul-p/Project/Main%20Project/docs/phase8k/preflight_calib_replay.json)).
- **Regression Tests:** `python -m pytest tests/test_phase8k_readiness.py tests/test_phase8k_step_a.py tests/test_phase8k_step_b.py tests/test_phase8k_step_a1.py -q` — **14 passed**.

## 2. Step B1 Isolation & Prediction Seal
- **Staging (`phase8k_stage_test.py`):** Staged `2,162` official VisA test images with opaque IDs (`visa_test_0000..visa_test_2161`, `PCG64(9991)`), `masks_extracted = 0`, public manifest SHA-256 `13c07107d15610fd2c262b92e778e35db3ec195d6c7bf1b478cc19f46d2f5061`.
- **Prediction (`phase8k_predict_step_b.py --predict-test --banks-dir runs/phase8k/step_a1_fp32_banks`):** Completed all 12 products sequentially (`26m12s`, peak RSS `2.22 GiB`, `8,648` arm-image outcomes, `2,162` unique IDs/arm, lossless `float32` `448x448` maps).
- **Seal:** [step_b_prediction_seal.json](file:///home/gokul-p/Project/Main%20Project/docs/phase8k/step_b_prediction_seal.json) (`SHA-256: 5feedbbf04e51cf49be1bd5d00c9e8fe42517f9a5ca9421c6f922a1f66c71d5a`), verified before mask/label release.

## 3. Primary Detector Results: `G3_J3` (Reported First)
- **Counts:** `TP = 773 / 1,200`, `FP = 47 / 962`, `TN = 915`, `FN = 427`.
- **Simultaneous Operational Target (`>= 1,080 TP` and `<= 48 FP`):** **NOT MET** (`meets_1080_tp_and_48_fp = false`).
  - **Pooled Recall:** `64.42%` (Wilson 95% CI `[61.67%, 67.08%]`); **12-Product Macro Recall:** `64.42%`.
  - **Pooled FPR:** `4.89%` (Wilson 95% CI `[3.69%, 6.44%]`, observed `47/962 <= 48/962`, though Wilson upper bound exceeds `5%`); **12-Product Macro FPR:** `5.04%`.
- **Ranking & Localization:**
  - Pooled Image AUROC: `0.9193`; 12-Product Macro Image AUROC: `0.9286`.
  - 12-Product Macro Native Pixel AP: `0.4411`; Macro Native `AUPRO@0.05`: `0.7459`.
  - Macro Per-Defective-Image Native AP: `0.4890` (Tiny `<= 0.5%` area: `0.4361`).

## 4. All Four Arms & Adaptive Localization Comparisons

| Arm | TP / 1200 | FP / 962 | Pooled Recall | Pooled FPR | Macro AUROC | Macro Native AP | Macro Native AUPRO@0.05 | Macro Def-Img AP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `G3_J3` | **773** | **47** | **64.42%** | **4.89%** | **0.9286** | 0.4411 | **0.7459** | **0.4890** |
| `LEARNED_PRODUCT` | 746 | 49 | 62.17% | 5.09% | 0.9232 | 0.4479 | 0.7169 | 0.4668 |
| `ADAPTIVE_SPATIAL` | 743 | 49 | 61.92% | 5.09% | 0.9245 | **0.4493** | 0.7248 | 0.4722 |
| `ADAPTIVE_SHUFFLED` | 759 | 48 | 63.25% | 4.99% | 0.9240 | 0.4377 | 0.7232 | 0.4611 |

- **Paired Native Per-Defective-Image Pixel AP (2,000 product-stratified bootstrap replicates):**
  - `ADAPTIVE_SPATIAL - LEARNED_PRODUCT`: **`+0.00541`** (`95% CI [+0.00262, +0.00844]`; tiny: **`+0.00709`**, `[+0.00347, +0.01114]`).
  - `ADAPTIVE_SPATIAL - ADAPTIVE_SHUFFLED`: **`+0.01113`** (`95% CI [+0.00749, +0.01470]`; tiny: **`+0.01254`**, `[+0.00776, +0.01752]`).
  - `ADAPTIVE_SPATIAL - G3_J3`: **`-0.01675`** (`95% CI [-0.02272, -0.01089]`; tiny: **`-0.02135`**, `[-0.02916, -0.01351]`).
- Full per-product table (`48` rows) in [step_b_per_product.csv](file:///home/gokul-p/Project/Main%20Project/docs/phase8k/step_b_per_product.csv) and JSON in [step_b_scores.json](file:///home/gokul-p/Project/Main%20Project/docs/phase8k/step_b_scores.json).

## 5. Resource Profile & Reproduction
- **B1 Prediction:** `26m12s`, peak RSS `2.22 GiB` (`<= 6 GiB` target / `8 GiB` hard stop).
- **B2 Bounded Scoring:** `1h26m45s`, RSS `1.27 GiB`, disk-backed scratch (`runs/phase8k/step_b_scratch/`), `60,039,954,432` bytes (`~55.92 GiB`) free disk remaining (`>= 15 GiB`).
- **Reproduction Commands:**
  1. `python -m model.stage2.phase8k_predict_step_b --preflight-calib --banks-dir runs/phase8k/step_a1_fp32_banks`
  2. `python -m model.stage2.phase8k_stage_test`
  3. `python -m model.stage2.phase8k_predict_step_b --predict-test --banks-dir runs/phase8k/step_a1_fp32_banks`
  4. `python -m model.stage2.phase8k_score_step_b`

