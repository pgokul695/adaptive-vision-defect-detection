# Phase 8K — Phase 8J Closure & Execution Chronology

## 1. Verified Raw Counts, Identity & 32-Combination Diagnostic
- `J3` (rebuilt `G3` + `C1` `n=59, k=57`): **`403/437` TP, `17/162` FP**.
- `J2` (rebuilt `G3` + `C1` `n=small`): **`375/437` TP, `5/162` FP**.
- `J2` and `J3` share identical `test_sc` and `test_sids` across all `599` test images (`rebuilt_scores.npz`).
- 32 product-wise `C0/C1` combinations: `max_tp_at_fp<=8 = 373`, `min_fp_at_tp>=394 = 10`, `any_meets_both = False`.

## 2. Execution Chronology Audit
- `docs/phase8j/phase8j_protocol_lock.json`: `mtime = 1798642215.41` (locked before extraction).
- `runs/phase8j/cache/{cat}/rebuilt_scores.npz`: `mtime = 1798642600.26` (`screw`) to `1798643126.98` (`wood`).
- `docs/phase8j/calibration_thresholds.json`: `mtime = 1798643147.71`.
- `docs/phase8j/aggregate_results.csv`: `mtime = 1798643154.96`.
- **Distinction:** `phase8j_run.py` computed `test_sc` alongside `small_sc` and `exp_sc` before `calibration_thresholds.json` was hashed (procedural ordering deviation), **but no leakage occurred** because `phase8j_evaluate.py` computed `split_conformal_c1` solely from `small_sc` and `exp_sc`, hashed `calibration_thresholds.json`, and never exposed `test_sc` or `test_y` to threshold selection.

## 3. Source-Group Exclusion & Required Explicit Statements
- Verified `len(set(rebuilt_fit_ids) & set(expanded_calib_ids)) == 0` across all 5 categories; repurposed `train_nominal` images had prior exploratory exposure in Phases 6–8I.
- **No tested frozen rule met `90/5`** (`TP >= 394` & `FP <= 8` simultaneously).
- **`J3 - J2`** measures the larger-set calibration procedure, including the change in attainable rank (`k=n` vs `k=57` of `59`).
- **`J2 - J1`** bank effect is from **one** rebuilt-bank realization.
- The `59`-normal, third-highest threshold (`k=57`) is **not** a `95%/95%` tolerance guarantee for a fixed deployed threshold.

