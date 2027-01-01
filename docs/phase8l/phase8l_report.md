# Phase 8L Report — Post-Hoc VisA Integrity, Adaptive-Fusion Transfer, and Missed-Defect Audit

**Status:** Post-hoc exploratory audit COMPLETE (CPU-only, sealed archives only). Preserves [step_b_report.md](file:///home/gokul-p/Project/Main%20Project/docs/phase8k/step_b_report.md), locks, predictions, and scores unchanged. AD2 private splits remain untouched.

## 1. Provenance & Reproduction of Sealed Results
- **Execution-Lock Deviation Resolved:** See [provenance_addendum.md](file:///home/gokul-p/Project/Main%20Project/docs/phase8l/provenance_addendum.md). Stripping `+1` trailing blank line (`\n`) from `step_b_execution_addendum_v2.md` recovers the exact locked hash `f1f32245...` (`15:19:15` lock vs `15:19:27` file write, prior to `15:33:01` first test decode). Zero impact on code, thresholds, or metrics.
- **Confusion Matrices & IDs Reproduced (`2,162` unique IDs/arm):**
  - `G3_J3`: `TP=773, FN=427, FP=47, TN=915` (Pooled Recall `64.42%`, Pooled FPR `4.89%`)
  - `LEARNED_PRODUCT`: `TP=746, FN=454, FP=49, TN=913`
  - `ADAPTIVE_SPATIAL`: `TP=743, FN=457, FP=49, TN=913`
  - `ADAPTIVE_SHUFFLED`: `TP=759, FN=441, FP=48, TN=914`
- **Bootstrap Audit:** `stratified_bootstrap_ci` (`n_boot=2000`, `PCG64(42)`) resamples paired per-defective-image native AP differences within each of the 12 categories (`1/12` equal macro weight). Intervals capture within-category test-image sampling uncertainty conditional on frozen banks/heads/thresholds, not retraining or unseen products.
- **Unavailable Mechanism Evidence:** Raw `alpha` gate maps and `c0`/`d0` branch maps were not archived during Step B1; per-pixel gate-value mechanism analysis on VisA test images is marked **UNAVAILABLE**.

## 2. Adaptive-Fusion Transfer Analysis
Full per-product and LOPO tables in [paired_comparisons.csv](file:///home/gokul-p/Project/Main%20Project/docs/phase8l/paired_comparisons.csv) and [leave_one_product_out.csv](file:///home/gokul-p/Project/Main%20Project/docs/phase8l/leave_one_product_out.csv).

| Contrast (Native Per-Def-Img AP) | Macro Diff (95% CI) | Tiny `<=0.5%` (95% CI) | Non-Tiny `>0.5%` (95% CI) | Product W / L / T (`±1e-4`) | LOPO Range |
|---|---:|---:|---:|---:|---:|
| `ADAPTIVE_SPATIAL - LEARNED_PRODUCT` | **`+0.00541`** `[+0.00262, +0.00844]` | **`+0.00709`** `[+0.00347, +0.01114]` | `-0.00019` `[-0.00147, +0.00105]` | `7 / 4 / 1` | `[+0.00367, +0.00710]` |
| `ADAPTIVE_SPATIAL - ADAPTIVE_SHUFFLED` | **`+0.01113`** `[+0.00749, +0.01470]` | **`+0.01254`** `[+0.00776, +0.01752]` | **`+0.01049`** `[+0.00657, +0.01423]` | `9 / 3 / 0` | `[+0.00807, +0.01297]` |
| `ADAPTIVE_SPATIAL - G3_J3` | **`-0.01675`** `[-0.02272, -0.01089]` | **`-0.02135`** `[-0.02916, -0.01351]` | **`+0.01186`** `[+0.00448, +0.01881]` | `3 / 9 / 0` | `[-0.02520, -0.01249]` |
| `LEARNED_PRODUCT - G3_J3` | **`-0.02216`** `[-0.02841, -0.01592]` | **`-0.02845`** `[-0.03662, -0.01986]` | **`+0.01205`** `[+0.00554, +0.01834]` | `3 / 9 / 0` | `[-0.03073, -0.01629]` |

- **Key Finding:** All 12 LOPO intervals for `ADAPTIVE_SPATIAL - LEARNED_PRODUCT` and `ADAPTIVE_SPATIAL - ADAPTIVE_SHUFFLED` remain strictly positive (the gain does not depend on a single product). However, `ADAPTIVE_SPATIAL` helps specifically on `tiny` defects relative to `LEARNED_PRODUCT` (`+0.00709`), whereas blending `DINOv2 b3` at scale 0 hurts `tiny` defects relative to pure CNN `s0` (`G3_J3`: `-0.02135`) while helping `non-tiny` defects (`+0.01186`).
- **AD1 vs VisA Reconciliation:** See [ad1_visa_reconciliation.md](file:///home/gokul-p/Project/Main%20Project/docs/phase8l/ad1_visa_reconciliation.md).

## 3. Diagnosis of `G3_J3`'s 427 Misses
Full breakdown in [missed_defects_audit.csv](file:///home/gokul-p/Project/Main%20Project/docs/phase8l/missed_defects_audit.csv) and [audit_summary.json](file:///home/gokul-p/Project/Main%20Project/docs/phase8l/audit_summary.json).

- **By Native Defect Size:**
  - `large (> 10%)`: `0 / 37` missed (`0.0%`)
  - `medium (2%–10%)`: `0 / 55` missed (`0.0%`)
  - `small (0.5%–2%)`: `7 / 188` missed (`3.7%`)
  - `tiny (<= 0.5%)`: **`420 / 920` missed (`45.7%`) — `98.4%` (`420/427`) of all misses are tiny defects.**
- **Nominal Rank & Margin (`score - tau`):**
  - `TP`: median calib rank `59.0/59`, median margin `+1.551`
  - `FN`: median calib rank `51.0/59`, median margin `-0.567` (`254/427` near-threshold `margin >= -0.5` or `rank >= 50`; `173/427` deep-nominal)
  - `FP`: median calib rank `58.0/59`, median margin `+0.277`
  - `TN`: median calib rank `29.0/59`, median margin `-1.241`
- **Localization on Misses vs Detections:**
  - Mean native per-image AP: `0.4890` (all `1,200` defects), `0.5456` (`773` detected `TP`), `0.3866` (`427` missed `FN`).
  - **`156 / 427` (`36.5%`)** of missed defects have strong localization (`AP >= 0.50`) despite failing the `S1` (`top 2,008 px = 1.0%` of `448×448`) image score, while `143 / 427` (`33.5%`) have poor localization (`AP < 0.20`). Calibration alone cannot recover `90/5` without changing how tiny defects are scored.

## 4. Thesis Claims Table

| Claim | Supported? | Evidence |
|---|---|---|
| `G3_J3` achieves `90%` recall at `<= 5%` FPR on VisA | **No** | `64.42%` recall (`773/1200`), `4.89%` FPR (`47/962`) |
| `ADAPTIVE_SPATIAL` beats `LEARNED_PRODUCT` & `ADAPTIVE_SHUFFLED` on VisA localization | **Yes (post-hoc LOPO-stable)** | `+0.00541` `[+0.00262, +0.00844]` & `+0.01113` `[+0.00749, +0.01470]` |
| `ADAPTIVE_SPATIAL` beats `G3_J3` (pure CNN `s0`) overall | **No** | `-0.01675` `[-0.02272, -0.01089]` overall; `+0.01186` on non-tiny, `-0.02135` on tiny |
| `G3_J3` misses are concentrated in tiny (`<= 0.5%`) defects | **Yes** | `420/427` (`98.4%`) misses are `<= 0.5%` area; `0/92` missed for `> 2%` |

## 5. Recommended Next Experiment (Not Launched)
- **Test a smaller `S1` top-k image-scoring pool (e.g., `top 250–500 px` / `0.12%–0.25%` of `448×448` or multi-scale `max` + `top-k` tail) on AD1 first**, because `36.5%` (`156/427`) of VisA misses already have `AP >= 0.50` but are diluted by `S1`'s `2,008`-pixel (`1.0%`) averaging window. Preserve AD2 private evaluation for separate approval.

## 6. Resources & Reproduction
- **Resources:** `1h3m11s` CPU, peak RSS `1.182 GiB` (`<= 6 GiB` target / `8 GiB` hard stop).
- **Reproduction:** `python -m pytest tests/test_phase8l_audit.py -q && python -m model.stage2.phase8l_audit`.

