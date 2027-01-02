# Phase 9A.1 Report — Recovery of Five `dev_5` `S0_58` Artifact Sets & `carpet` Calibration Parity

**Status:** COMPLETE (`826/826` calibration normals verified from image bytes with **`0.0` max abs score diff** and **`0` decision mismatches**). Stopped before the `1,683`-image test replay and Phase 9B per protocol. Zero AD1 test replay, VisA, AD2, Gemini, human review, or production changes.

## 1. `carpet` Rank-58 Boundary Diagnosis
- **Boundary Source:** `mvtec_ad1:carpet:train/good/052.png` (`hist_sc = 4.57836032531176 == tau`).
- **Control Source:** `mvtec_ad1:carpet:train/good/178.png` (`hist_sc = 2.8909929981269684`).
- **Root Cause:** In Phase 8J/8V, query features (`cnn_s0` `112×112` and DINOv2 blocks `[6, 11, 9]`) were written into preallocated **contiguous** `float16` buffers (`.half().cpu()`) and cast back to `float32` before `_align_norm` and `chunked_min_sq_dist`. In Phase 9A's `S058Adapter`, `cnn_s0(...).permute(...).reshape(...)` and `raw_blks[b][0:1]` were **non-contiguous** before `.half().float()`, causing a `+8.098e-8` score shift (`1.264e-5` max map diff) that pushed `052.png` across strict `> tau` (`decision_mismatches = 1`).
- **General Fix (No Category-Specific Exception):** Adding `.contiguous().half().float()` on `c0` and `blks[b]` in [s0_58_adapter.py](file:///home/gokul-p/Project/Main%20Project/model/stage5/s0_58_adapter.py) restored exact `0.000e+00` score and map parity on `052.png` and all `826` calibration normals.

## 2. `dev_5` FP32 Bank & `N2` Recovery ([profiling_screw.json](file:///home/gokul-p/Project/Main%20Project/docs/phase9a1/profiling_screw.json), [dev5_recovery_inventory.json](file:///home/gokul-p/Project/Main%20Project/docs/phase9a1/dev5_recovery_inventory.json))
- Reconstructed lossless `float32` `16,384`-patch banks (`PCG64(42)`) and LOSO `N2` state for `screw, cable, grid, capsule, wood` under `runs/phase9a1/banks/{cat}/g3_banks_n2_cal.npz` (labeled `reconstructed_phase9a1`) using exact `docs/phase8j/nominal_source_inventory.json` `rebuilt_fit_ids` (excluding all `59` calibration normals and `val_nominal`).
- **`screw` profile:** `130.04 s`, `191.5 MB` VRAM, `3.565 GiB` RSS, `replay_max_abs_diff = 0.0`, `max_abs_diff_vs_8j_exp_sc = 6.55e-7`, projected `10.84 min <= 60 min`.
- **`cable, grid, capsule, wood`:** `95.09–105.87 s` each, `max_abs_diff_vs_8j_exp_sc` `2.38e-7` to `5.16e-7 <= 1e-5`.

## 3. Single-Image Byte-Level Parity Across All `826` Calibration Normals ([parity_826_table.csv](file:///home/gokul-p/Project/Main%20Project/docs/phase9a1/parity_826_table.csv), [resource_log.json](file:///home/gokul-p/Project/Main%20Project/docs/phase9a1/resource_log.json))
- **All 14 Products (`14 × 59 = 826` sources decoded from image bytes):** **`826 / 826` exact `0.0` score diff** (`max_abs_score_diff_all_14 = 0.0`), **`1` boundary tie (`score == tau`) per product**, and **`0` decision mismatches** against locked strict `>` thresholds.
- **Cache Eviction & Repeatability:** Verified repeated `bottle` prediction after `carpet` and `screw` evictions (`max_resident_products = 2`) matches bit-for-bit (`repeat_after_eviction_exact_match = true`).
- **Resources:** `verify_826` took `294.2 s`, peak RSS `1.631 GiB <= 8.0 GiB`, free disk `43.44 GiB >= 15.0 GiB`.
- **Reproduction:** See [reproduction.md](file:///home/gokul-p/Project/Main%20Project/docs/phase9a1/reproduction.md). Stopping for review before any `1,683`-image test replay or Phase 9B.

