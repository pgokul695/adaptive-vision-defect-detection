# Phase 8S Report — Fixed Multi-Resolution Map Fusion (`0.5A + 0.5C`) as an Image-Level Detector

**Status:** COMPLETE. Exploratory CPU-only evaluation on previously exposed MVTec AD1 products (`599` test images, `59` held-out calibration normals per product). Zero VisA, AD2, Gemini, retraining, or production changes.

## 1. Feasibility & Archive Provenance ([feasibility_and_parity.json](file:///home/gokul-p/Project/Main%20Project/docs/phase8s/feasibility_and_parity.json))
- **Paired Archives Verified:** `exp_scores_448` / `test_scores_448` (`448×448 float32`) in `runs/phase8m/maps/{cat}/g3_j3_maps.npz` and `cal_maps_896` / `test_maps_896` (`896×896 float32`) in `runs/phase8o/maps/{cat}/c_overlap_896_maps.npz` match 1-to-1 on all `59` held-out calibration normals and `599` test images per product.
- **Disjointness & `N2` Provenance:** `rebuilt_fit_ids` (`229 screw, 143 cable, 179 grid, 138 capsule, 163 wood`) are 100% disjoint from `cal_sids` (`59`) and `test_sids` (`599`). Phase 8O `C_OVERLAP_896` used LOSO `N2` excluding all 9 tiles per source.
- **Prior Detector Check:** No prior phase evaluated `0.5 * upsampled_A + 0.5 * C` as an image-level detector (Phases 8Q/8Q.2/8R evaluated it only as a localizer sharing `A_448`'s decisions).

## 2. Key-Separated Calibration & Replay ([calibration_threshold_lock.json](file:///home/gokul-p/Project/Main%20Project/docs/phase8s/calibration_threshold_lock.json))
- **Replay Parity:** `S0` (`A_448`) and `S2` (`C_OVERLAP_896`) `C1` thresholds (`57th` ascending order statistic of `59` normals, strict `>`) matched `docs/phase8o/calibration_threshold_lock.json` to `0.00e+00`.
- **Frozen Operating Counts Verified:** `S0 = 403 TP / 17 FP`, `S2 = 378 TP / 18 FP`.
- **`S1` vs `S0`:** Upsampling `A_448` to `896×896` (`S1`, `k=8029`) produced **`0` decision changes** relative to `S0` (`403 TP, 34 FN, 17 FP, 145 TN`).

## 3. Detection & Utility Comparison ([arm_comparison.csv](file:///home/gokul-p/Project/Main%20Project/docs/phase8s/arm_comparison.csv), [paired_bootstrap.json](file:///home/gokul-p/Project/Main%20Project/docs/phase8s/paired_bootstrap.json))

| Arm | TP/437 | FN | FP/162 | TN | Pooled Rec | Macro Rec | Pooled FPR | Macro FPR | Macro AUROC | Macro pAUROC (0–5%) | Tiny TP/188 | LSO TP / FP | Custom Util (`437`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `S0` (`A_448`) | 403 | 34 | **17** | **145** | 92.22% | 93.96% | **10.49%** | **13.74%** | 0.980307 | 0.942853 | 161 | **308 / 13** | 0.743661 |
| `S1` (`A_896`) | 403 | 34 | **17** | **145** | 92.22% | 93.96% | **10.49%** | **13.74%** | 0.980307 | 0.942853 | 161 | **308 / 13** | 0.743661 |
| `S2` (`C_896`) | 378 | 59 | 18 | 144 | 86.50% | 88.94% | 11.11% | 16.29% | 0.973978 | 0.934515 | 150 | 279 / 14 | 0.711842 |
| `S3` (`0.5A+0.5C`) | **407** | **30** | 18 | 144 | **93.14%** | **94.39%** | 11.11% | 16.20% | **0.983842** | **0.956461** | **170** | 303 / 14 | **0.744501** |

- **Paired Bootstrap (`S3 − S0`, `2,000` product×class stratified replicates):**
  - Macro Recall: `+0.004256` `[-0.008988, +0.017008]` | Pooled Recall: `+0.009153` `[-0.006865, +0.025172]`
  - Macro FPR: `+0.024682` `[-0.017901, +0.070422]` | Pooled FPR: `+0.006173` `[-0.030864, +0.043210]`
  - Macro AUROC: `+0.003535` `[-0.000530, +0.007879]` | Macro pAUROC (0–5%): `+0.013608` `[-0.003793, +0.027343]`
- **`Q2` Map Parity:** Recomputed `Q2` native AP on `403` (`0.786025`) and `437` (`0.771985`) matched Phase 8Q.2 to `< 1e-6`. Custom detection-weighted utility (`AP if alarmed else 0`) on `437` defects is `0.744501` (`S3`) vs `0.743661` (`S0`).

## 4. Transitions (`S3` vs `S0`, [transitions_s3_vs_s0.json](file:///home/gokul-p/Project/Main%20Project/docs/phase8s/transitions_s3_vs_s0.json))
- **Defects (`437`):** `398` both TP, **`+9` recovered** (`9` tiny `screw`), **`-5` new misses** (`5` `cable`), `25` both FN. Leave-screw-out (`341` defects): `303 TP / 14 FP` (`S3`) vs `308 TP / 13 FP` (`S0`).
- **Normals (`162`):** `13` both FP, **`-4` removed** (`1 screw, 2 cable, 1 capsule`), **`+5` new FPs** (`1 screw, 1 capsule, 3 wood`), `140` both TN.
- **`9` Both-`A`-and-`C` FP Normals (`1 screw, 3 grid, 5 wood`):** **`9/9` remain FPs** under `S3`.

## 5. Decision & Cost ([resource_and_summary.json](file:///home/gokul-p/Project/Main%20Project/docs/phase8s/resource_and_summary.json))
1. **Meets `>= 394 TP` and `<= 8 FP`?** **No** (`407 TP`, `18 FP > 8`).
2. **Dominates `S0` (higher recall at `<=` FP, or lower FP at `>=` recall)?** **No.**
3. **Exact Tradeoff:** `S3` gains `+4` TP (`+9` tiny `screw`, `-5` `cable`) at the cost of `+1` FP (`18` vs `17`, driven by `+3` `wood` FPs minus `2` `cable` FPs).
4. **Additional Inference Cost vs Phase 8P (`P1`):** Running `C_OVERLAP_896` on 100% of images adds `~2.87–3.04 s/image` (archived Phase 8O timing) vs `~2.07 s/image` at `70.12%` alarm prevalence (`+0.31 s/image` on a `10.49%` normal-only stream) in `P1`. Measured CPU scoring + `Q2` AP verification time in Phase 8S was `1367.73 s` (`1473.26 s` total), peak RSS `2.107 GiB` (`<= 8.0 GiB`), free disk `46.94 GiB` (`>= 15.0 GiB`).
5. **Reproduction:** See [reproduction.md](file:///home/gokul-p/Project/Main%20Project/docs/phase8s/reproduction.md). Stopping for review.

