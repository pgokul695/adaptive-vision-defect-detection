# Phase 8J — Matched-Bank Normal-Only Calibration Report

## 1. Step 1 Audit: Archived `G3` (`C0` vs `C1`) & 32-Combination Diagnostic
- **Archived `C0 -> C1` transitions ([archived_c0_c1_transitions.csv](file:///home/gokul-p/Project/Main%20Project/docs/phase8j/archived_c0_c1_transitions.csv)):** `C1` (`363 TP / 7 FP`) introduces `0` new detections and `0` new FPs relative to `C0` (`399 TP / 19 FP`).
- **32 product-wise `C0/C1` combinations ([thirty_two_combinations.csv](file:///home/gokul-p/Project/Main%20Project/docs/phase8j/thirty_two_combinations.csv)):** Maximum TP at `<= 8` FP is `373`; minimum FP at `>= 394` TP is `10`; **`0/32` combinations meet both `TP >= 394` and `FP <= 8` simultaneously**.
- **Nominal source inventory ([nominal_source_inventory.json](file:///home/gokul-p/Project/Main%20Project/docs/phase8j/nominal_source_inventory.json)):** No unused normals exist outside `train_nominal`, `val_nominal`, and `calib_nominal`. Repurposed `train_nominal` deterministically by `sha256(sample_id)` to form `59`-source `expanded_calib` (`22..32` original `calib_nominal` + `27..37` `train_nominal`) and strictly disjoint `rebuilt_fit` (`138..229` sources).

## 2. Matched-Bank `G3` Results (`J0`–`J3`, [aggregate_results.csv](file:///home/gokul-p/Project/Main%20Project/docs/phase8j/aggregate_results.csv), [paired_transitions.csv](file:///home/gokul-p/Project/Main%20Project/docs/phase8j/paired_transitions.csv))

| Arm | TP/437 (Recall) [95% CI] | FP/162 (FPR) [95% CI] | Meets 90/5? | Macro AUROC | Screw Tiny Rec | Wood FP/19 |
|---|---|---|---|---:|---:|---:|
| `J0` (Orig `G3` + `C0`) | 399 (0.9130) `[0.883,0.936]` | 19 (0.1173) `[0.076,0.176]` | False | 0.9756 | 0.7100 | 9 |
| `J1` (Orig `G3` + `C1`) | 363 (0.8307) `[0.793,0.863]` | 7 (0.0432) `[0.021,0.086]` | False | 0.9756 | 0.6200 | 1 |
| `J2` (Rebuilt `G3` + `C1` `n_small`) | 375 (0.8581) `[0.822,0.888]` | **5 (0.0309)** `[0.013,0.070]` | False | **0.9803** | 0.6500 | 1 |
| `J3` (Rebuilt `G3` + `C1` `n=59, k=57`) | **403 (0.9222)** `[0.893,0.944]` | 17 (0.1049) `[0.067,0.162]` | False | **0.9803** | **0.7600** | 7 |

- **Primary (`J3 - J2`, calibration support on identical rebuilt scorer):** `+28` TP recovered, `0` missed (`+0.0641` recall, `95% CI [+0.0435, +0.0870]`), and `+12` FPs introduced (`+0.0741` FPR, `95% CI [+0.0370, +0.1173]`). At `n=59, k=57` (3rd-highest), `cable` (`2/58 = 3.45%` FP) and `capsule` (`1/23 = 4.35%` FP) remain `<= 5%` FPR while hitting `94.6%–95.4%` recall, whereas `wood` (`1 -> 7/19` FPs) and `grid` (`1 -> 3/21` FPs) reflect `test_final` normal distribution shift.
- **Secondary (`J2 - J1`, bank rebuild effect):** `+13` TP recovered, `1` missed (`+0.0275` recall), `2` FPs removed, `0` introduced (`-0.0123` FPR), and macro AUROC rises `0.9756 -> 0.9803`.
- **Combined (`J3 - J0`):** `+0.0092` recall (`[-0.0023, +0.0229]`), `-0.0123` FPR (`[-0.0432, +0.0185]`).
- **Map/score invariance:** `J2` and `J3` use the exact same `rebuilt_scores.npz` per category (`test_map_sha256` verified).
- **Resources:** `11.77 min` GPU (`191.5 MB` VRAM, `5.44 GiB` RSS) + `39s` CPU (`rebuilt_bank_metadata.json`, `resource_profile.json`).

## 3. Conclusion & Single Next Experiment Recommendation
- Neither `J2` (`375/437` TP, `5/162` FP) nor `J3` (`403/437` TP, `17/162` FP) meets `TP >= 394` AND `FP <= 8` simultaneously on these 5 exposed AD1 products.
- **Recommended single next experiment:** **One locked independent evaluation on an unexposed benchmark split (e.g., MVTec AD2 `test_public` or held-out VisA split) using `G3` (`J2`/`J3` `C1` calibration)** — because the 5 AD1 products have now been repeatedly used for architectural diagnostics and exhibit an irreducible `wood` normal distribution shift between `train/calib` and `test_final` that cannot be resolved without touching test normals. Stopping here for review.

