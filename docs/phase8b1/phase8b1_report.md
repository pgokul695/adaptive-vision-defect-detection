# Phase 8B.1 — Independent Numerical Integrity, Experimental Validity & Adaptive Fusion Failure Diagnosis

## 1. Executive Summary
1. **Experimental Integrity & P0 Parity:** Chronological disk timestamps confirm `resource_stress_test.json` (`10:44:07`) completed prior to Stage C (`10:48:47`) and Stage DE (`11:50:03`). `P0_PATCH_NN` exactly reproduces the archived Phase 3F.1 5-category results (`203/437` TP, `25/162` FP, macro image AUROC `0.828904`).
2. **Numerical Integrity Audit (`external_sort_parity.json` & `metric_geometry_audit.csv`):**
   - **Found & fixed a multi-run external merge bug** in `model/stage2/phase8br_bounded_metrics.py` (`_merge_runs_to_one`), which caused `ap_diff = 0.005593` and `auroc_diff = 0.016712` when `RUN_CAP_PIXELS = 400` forced 11 runs with tie-crossing (`aupro_diff = 0.0`). After fixing `_merge_runs_to_one` to sort concatenated `>= safe_floor` slices, parity is exact (`ap_diff = 0.0`, `auroc_diff = 0.0`, `aupro_diff = 0.0`).
   - **Found a geometry deviation:** All 40 Phase 8B-R evaluations scored masks at `448x448` (`INTER_NEAREST`) rather than native `1024x1024` / `1000x1000`. Image-level metrics are unaffected; localization metrics reflect `448x448` geometry. Historical `docs/phase8b/` files are preserved untouched, and a separately versioned CPU-only rescoring protocol (`Phase 8B.2`) is proposed in `docs/phase8b1/recovery_protocol_deviations.md`.
3. **Eight-Arm Real-Defect Reconciliation (`docs/phase8b1/eight_arm_reconciliation.csv`):**

| Arm | Pooled TP/437 | Pooled Recall | Pooled FP/162 | Pooled FPR | Macro Img AUROC | Macro Img AP | Macro AUPRO@0.05 | Macro Per-Img AP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `B0_CNN_ONLY_NN` | 168 | 0.3844 | 24 | 0.1481 | 0.7565 | 0.8699 | 0.4860 | 0.3405 |
| `B1_SWIN_ONLY_NN` | 269 | 0.6156 | 35 | 0.2160 | 0.8268 | 0.9133 | 0.6464 | 0.5085 |
| `FIXED_0010_NN` | 249 | 0.5698 | 18 | 0.1111 | **0.8517** | 0.9243 | 0.6402 | 0.5249 |
| `STATIC_BALANCED` | 262 | 0.5995 | 23 | 0.1420 | 0.8473 | **0.9249** | **0.6499** | 0.5269 |
| `D_RELIABILITY_BALANCED` | 256 | 0.5858 | 27 | 0.1667 | 0.8316 | 0.9134 | 0.6444 | 0.5163 |
| `D_MEAN_S2` | 259 | 0.5927 | 19 | 0.1173 | 0.8492 | 0.9243 | 0.6484 | **0.5294** |
| `D_SHUFFLED_S2_LABEL_FREE` | 253 | 0.5789 | 22 | 0.1358 | 0.8471 | 0.9234 | 0.6439 | 0.5233 |
| `P0_PATCH_NN` | 203 | 0.4645 | 25 | 0.1543 | 0.8289 | 0.9214 | 0.5914 | 0.4275 |

4. **Ranked Bottlenecks Preventing >=90% Recall at <=5% FPR:**
   - **Rank 1 — Weak underlying branch representations & calibration variance:** Even an oracle union of `B0` and `B1` (`Union_B0_or_B1_frozen_recall`) reaches only `0.6865` recall at `0.3025` union FPR (`137/437` defects are missed by both `B0` and `B1`), and `n_calib = 22..32` yields `calib_empirical_fpr = 0.0625..0.0909` that drifts to `0.1111..0.2160` pooled test FPR. Threshold tuning alone cannot reach `90/5`.
   - **Rank 2 — Synthetic-to-real gate failure (`D_RELIABILITY_BALANCED`):** On real `tiny` defects (`wood`, `capsule`, `cable`, `grid`), the gate assigns `alpha_in = 0.619..0.909` to CNN even where Swin has larger defect separation (`dv2_in > dc2_in`), while shifting normal-image scores up by `+0.089..+0.752` (`grid`, `wood`, `capsule`, `cable`).
   - **Rank 3 — Static fusion (`FIXED_0010_NN`, `D_MEAN_S2`) already captures most attainable gain:** `Per_image_B0_vs_B1_Pixel_AP_oracle = 0.507632` (`adaptive_regret = 0.013167`) and `Best_category_static_arm_Pixel_AP_oracle = 0.536076` (`adaptive_regret = 0.019809`).

## 2. Research Advancement Decision
**Selected Decision: `F` — Preserve adaptive fusion as an ablation finding and carry a stronger primary detector alongside it** (with `C` as a secondary long-term research direction).
- Neither `D_RELIABILITY_BALANCED` nor any frozen ResNet-50/Swin-T NN arm (`0.7565..0.8517` macro AUROC) approaches the `>= 0.90` pooled recall at `<= 0.05` FPR target, and `FIXED_0010_NN` / `D_MEAN_S2` strictly outperform `D_RELIABILITY_BALANCED` across AUROC, FPR, and Pixel AP.
- Next steps should: (1) obtain explicit approval for `Phase 8B.2` CPU-only rescoring under native GT geometry and the fixed merge, and (2) carry `FIXED_0010_NN` / `D_MEAN_S2` (or a stronger primary anomaly representation) forward while preserving the synthetic-vs-real adaptive gate study as a negative/diagnostic finding.

