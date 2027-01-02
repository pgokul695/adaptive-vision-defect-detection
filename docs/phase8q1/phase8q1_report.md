# Phase 8Q.1 Report — Offline Gate Saturation & Reliability Audit (`T1=1.0` vs `T2=2.0`)

**Status:** COMPLETE (exploratory `dev_val` analysis only; zero `test_final` access, zero retraining). **`t2_screen_passed = true`**.

## 1. Provenance & Separation Audit
- **Phase 8Q Locks & Counts Verified:** All 4 files in `phase8q_protocol_lock.json` matched `True`; `685` `train_fit` and `167` `dev_val` sources confirmed (`59` `calib_nominal` and `test_final` completely excluded).
- **Head-Training Separation vs Full-Pipeline Independence:** `Q3..Q6` gradient updates used `train_fit` (`685`) strictly disjoint from `dev_val` (`167`). However, `dev_val` normals participated in the shared `rebuilt_fit` (`852`) `A` and `C` memory banks and `N2` empirical CDFs (with `source != i` excluded per query), so full-pipeline source independence is partial.
- **Target & Metric Audit:** `T1` reproduces `dev_gate_mean = 0.5520`, `dev_within_img_std = 0.4105`, `dev_saturation_frac = 0.5942`, `dev_branch_choice_bal_acc = 0.9382` identically. Notice `build_8ch_gate_input` includes `M_C - M_A` (channel 2), so `(M_C > M_A)` is directly observable from gate inputs. In `224×224` `INTER_NEAREST` masks, `7/167` `thin_scratch` items had `0` positive pixels (`n_nonempty_syn = 160` reported cleanly below).

## 2. `T1` vs `T2` Saturation Diagnosis ([gate_diagnostics.csv](file:///home/gokul-p/Project/Main%20Project/docs/phase8q1/gate_diagnostics.csv))

| Stratum | T1 Mean | T1 Sat (`<0.05` or `>0.95`) | T1 Acc | T1 Regret | T2 Mean | T2 Sat | T2 Acc | T2 Regret |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `all_dev` | 0.5520 | **0.5942** | 0.1006 | 0.3130 | 0.5372 | **0.1800** | 0.1006 | 0.2926 |
| `clean_images` | 0.5350 | 0.5952 | 0.1009 | 0.2978 | 0.5235 | 0.1987 | 0.1009 | 0.2782 |
| `syn_defect_interior` | 0.2745 | 0.6023 | **0.9498** | **0.0804** | 0.3155 | 0.1322 | **0.9498** | 0.2305 |
| `strong_adv (|d|>=1)` | 0.2032 | 0.8235 | **0.9908** | **0.0519** | 0.2498 | 0.1810 | **0.9908** | 0.2435 |
| `ambiguous (|d|<0.25)` | 0.4340 | 0.0044 | 0.7322 | 0.0534 | 0.4656 | 0.0005 | 0.7322 | 0.0582 |
| `cat_cable_interior` | 0.2534 | 0.6653 | **0.9806** | **0.0470** | 0.2881 | 0.2086 | **0.9806** | 0.1869 |
| `fam_thin_scratch_int` | 0.8498 | 0.7331 | **0.9707** | **0.0497** | 0.7913 | 0.2405 | **0.9707** | 0.2129 |

- **Why `T1` Saturated:** Inside defect interiors, `T1` was `94.98%` accurate (`99.08%` on strong-advantage pixels, `98.06%` on `cable` with `0.0` wrong saturations, `97.07%` on `thin_scratch` with `0.0147` wrong saturations), while remaining unsaturated (`0.44%`) on ambiguous pixels (`|M_C - M_A| < 0.25`). Temperature `T2 = 2.0` cut overall saturation from `59.42%` to `18.00%`, preserved `94.98%` branch-choice accuracy, and increased interior score regret (`0.0804 -> 0.2305`) by softening away from `0/1` on strong-advantage pixels.

## 3. Utility Evaluation & 2,000-Replicate Bootstrap ([utility_comparison.csv](file:///home/gokul-p/Project/Main%20Project/docs/phase8q1/utility_comparison.csv), [audit_summary.json](file:///home/gokul-p/Project/Main%20Project/docs/phase8q1/audit_summary.json))

| Arm (`n_nonempty_syn = 160`) | Macro Syn AP | Pooled Syn AP | Tiny/Thin AP | Clean Amp vs `Q0` |
|---|---:|---:|---:|---:|
| `Q0_GLOBAL` | 0.5021 | 0.5053 | 0.4588 | 1.0000 |
| `Q1_FINE` | 0.5767 | 0.5772 | 0.5961 | 0.9165 |
| `Q2_EQUAL_STATIC` | 0.5799 | 0.5832 | 0.5785 | 0.9582 |
| `Q4_LEARNED_PRODUCT` | 0.5730 | 0.5772 | 0.5697 | 0.9661 |
| `Q5_ADAPTIVE_IMAGE` | 0.6071 | 0.6088 | **0.6002** | 0.9461 |
| `Q6_T1_SPATIAL` | **0.6103** | **0.6102** | 0.5990 | **0.8379** |
| `Q6_T2_SPATIAL` | **0.6098** | **0.6101** | **0.5994** | 0.8571 |
| `Q6_T2_PRODUCT_MEAN` | 0.5832 | 0.5860 | 0.5826 | 0.9529 |
| `Q6_T2_IMAGE_MEAN` | 0.5722 | 0.5756 | 0.5722 | 0.9482 |
| `Q6_T2_SHUFFLED` | 0.5376 | 0.5402 | 0.5266 | 0.9245 |
| `Q6_T2_SPATIAL_PERM` | 0.5176 | 0.5204 | 0.5059 | 0.9482 |

- **Paired Bootstrap (`T2` vs comparators):**
  - `T2 - Q6_T1_SPATIAL`: **`-0.0005`** (`95% CI [-0.0046, +0.0031]`)
  - `T2 - Q4_LEARNED_PRODUCT`: **`+0.0368`** (`95% CI [+0.0153, +0.0604]`)
  - `T2 - Q6_T2_IMAGE_MEAN`: **`+0.0375`** (`95% CI [+0.0221, +0.0542]`)
  - `T2 - Q6_T2_SHUFFLED`: **`+0.0721`** (`95% CI [+0.0448, +0.1006]`)

## 4. Decision & Recommendation
- **`t2_screen_passed = true`:** `T2` passes every original Phase 8Q dev criterion (`sat_frac = 0.1800 <= 0.50`) AND all additional safeguards (`T2 - T1 = -0.0005 >= -0.005`, tiny `T2 - T1 = +0.0004 >= -0.005`, and beats `Q4`, `Q6_T2_IMAGE_MEAN`, `Q6_T2_SHUFFLED`).
- **Tests & Resources:** `33 passed`, peak RSS `4.657 GiB` (`<= 8 GiB`).
- **Recommendation (Not Executed):** Request a separately approved, frozen AD1 `test_final` evaluation of Phase 8Q (`Q0..Q6` with `T2=2.0` on `Q6` and its matched controls). Stopped for review.

