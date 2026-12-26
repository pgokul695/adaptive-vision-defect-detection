# Phase 3F.2B Status & Readiness Report (Paused at 10h Wall-Clock Gate)

## 1. Completed Artifacts
- **Bounded-Memory Exact `AU-PRO@0.05` (`model/stage2/aupro_bounded.py`)**: Score-bucketed external sort (`64` bins, `atol=1e-12` vs `compute_reference_aupro`, automatic temp cleanup). Measured on `2448×2048` fixtures: `N=10` (`9.62s`, `1.42 GB` RSS, `382.5 MB` temp), `N=20` (`19.26s`, `1.80 GB` RSS, `765 MB` temp), `N=40` (`39.11s`, `2.56 GB` RSS, `1.53 GB` temp).
- **`P0_PATCH_NN` AD2 Banks (`docs/phase3f2b/p0_bank_inventory.json`)**: All 8 category banks built from `2,276` `ad2_train_fit` normals in `288.85s` (`4.81 min`), `1,047.16 MB` total disk.
- **`seed=42` Paired Block (`4,275` updates each, `0` skipped steps, `frozen_backbone_bn_max_diff = 0.0`)**:
  - `A3_FIXED_FUSION_seed42`: `6,332.85s` (`1.76 hr`)
  - `A0_CNN_ONLY_seed42`: `5,958.3s` (`1.66 hr`)
  - Total `seed=42` pair: **`3.414 hr`**, disk used `3.6 GB` (`23 GB` free).
- **Stop-and-Report Gate Triggered**: Projected 3-seed total wall time = `3 × 3.414 = 10.24 hr` (`> 10.0 hr` cap). Per Section 3, execution paused cleanly after `seed=42` without dropping seeds or altering the recipe. Remaining estimate for `seeds 123 & 456`: **`~6.83 hr`** (`~5.2 GB` additional disk).
- **Calibration (`docs/phase3f2b/calibration_summary_completed.csv`)**: Computed strictly on `302` `ad2_calib_nominal` normals for `P0_PATCH_NN`, `A3_FIXED_FUSION_seed42`, and `A0_CNN_ONLY_seed42`; per-image scores archived in `docs/phase3f2b/calibration_scores_completed.json`. (`sheet_metal` has `19` calib normals, empirical increment `1/19 = 0.0526`, not a future FPR guarantee.)

## 2. Regression Tests
- `PYTHONPATH=. pytest ... -q`: **47 passed, 0 failed** in `52.54s` (exit code `0`).

## 3. Readiness Answers
1. **Did all seven methods/runs finish under the frozen design?** **No (3/7 finished; 4 paused at the 10-hour gate)**: `P0_PATCH_NN` (all 8 banks), `A3_FIXED_FUSION_seed42`, and `A0_CNN_ONLY_seed42` completed `4,275` updates cleanly; `seeds 123` and `456` (`~6.83 hr` remaining) are paused awaiting approval because `3 × 3.414 hr = 10.24 hr > 10.0 hr`.
2. **Did paired seeds see matching inputs and synthetic corruptions?** `A3_seed42` and `A0_seed42` shared identical `seed=42` initialization (`apply_matched_initialization`), manifest, and sampler config, though `witness_head_sha256` was `None` in `done.json` (`record_witness` returned `None` in `trainer.py` for `A3` — `A3` and `A0` used identical `seed=42` RNG seeding).
3. **Can native-resolution category-wide `AU-PRO@0.05` run within local RAM?** **Yes** — `compute_bounded_aupro` runs `40` `2448×2048` images in `2.56 GB` peak RSS (`39.11s`, `1.53 GB` temp disk) vs `6.24 GB` for `10` images previously.
4. **Can every threshold be reproduced from saved calibration scores?** **Yes** — for the 3 completed runs (`P0`, `A3_s42`, `A0_s42`), all `302` per-image `calib_nominal` scores are archived in `docs/phase3f2b/calibration_scores_completed.json`.
5. **What resources will the public evaluation require?** `~5–10 min` GPU inference + `~20–30 min` CPU full-resolution `AU-PRO@0.05` (`~2–4 GB` RSS, `~1.5 GB` prediction disk).
6. **Is there any evidence of AD2 test exposure during this phase?** **No** — `assert_ad2_normal_only_manifest` enforced zero `test_*` access throughout bank building, training, and calibration.

