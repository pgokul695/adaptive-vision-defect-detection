# Phase 8B.2 — Versioned CPU-Only Localization Rescoring Report

## 1. Scope & Protocol Compliance
- Executed CPU-only rescoring of all 8 arms × 5 MVTec AD1 categories (`599` test images = `4,792` model-image outcomes) from archived `runs/phase8b/predictions/*.npz` and `runs/phase3f1/p0_patch_nn_test_final.npz`.
- No new model inference, bank construction, training, calibration, threshold changes, or external calls were performed.
- Historical `docs/phase8b/`, `docs/phase8br/`, and `docs/phase8b1/` artifacts remain untouched.
- **Limitation:** The original pre-8B.1 `model/stage2/phase8br_bounded_metrics.py` was untracked in git, so exact historical source bytes cannot be recovered; however, `phase8b2_bounded_metrics.py` (`compute_exact_bounded_pixel_ap_auroc`) is verified to machine precision (`<= 1.67e-16` vs `sklearn`) across constant, highly tied, tightly clustered, and imbalanced unbounded FP32 fixtures ([numerical_parity_and_memory.json](file:///home/gokul-p/Project/Main%20Project/docs/phase8b2/numerical_parity_and_memory.json)).

## 2. Image-Level Invariance & Geometry Verification
- [image_metric_invariance.json](file:///home/gokul-p/Project/Main%20Project/docs/phase8b2/image_metric_invariance.json): All `4,792` `(category, arm, sample_id)` image scores and binary decisions match Phase 8B-R (`max_image_score_diff = 0.0`, `decision_mismatches = 0`).
- [prediction_and_geometry_inventory.csv](file:///home/gokul-p/Project/Main%20Project/docs/phase8b2/prediction_and_geometry_inventory.csv): Zero defects were completely lost at `448x448` (`defects_lost_at_448 = 0`), though `INTER_NEAREST` downsampling altered 4-connected component counts on all 5 products (`screw`: `140 -> 144`, `cable`: `163 -> 160`, `grid`: `174 -> 188`, `capsule`: `118 -> 132`, `wood`: `171 -> 168`).

## 3. Corrected Eight-Arm Results (Native Resolution & Image Metrics)

| Arm | Pooled Recall (TP/437) | Pooled FPR (FP/162) | Macro Img AUROC | Hist 448 Pooled AP (A) | Corr 448 Pooled AP (B) | Native Pooled AP (C) | Native Per-Img AP | Native AUPRO@0.05 | Native AUPRO@0.30 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `B0_CNN_ONLY_NN` | 0.3844 (168) | 0.1481 (24) | 0.7565 | 0.1245 | 0.1980 | 0.1952 | 0.3315 | 0.5000 | 0.8488 |
| `B1_SWIN_ONLY_NN` | **0.6156 (269)** | 0.2160 (35) | 0.8268 | 0.1617 | 0.3558 | 0.3575 | 0.5113 | 0.6620 | 0.8791 |
| `FIXED_0010_NN` | 0.5698 (249) | **0.1111 (18)** | **0.8517** | 0.1639 | 0.3546 | 0.3542 | 0.5233 | 0.6566 | 0.8875 |
| `STATIC_BALANCED` | 0.5995 (262) | 0.1420 (23) | 0.8473 | 0.1659 | **0.3633** | **0.3642** | 0.5278 | **0.6663** | 0.8870 |
| `D_RELIABILITY_BALANCED` | 0.5858 (256) | 0.1667 (27) | 0.8316 | 0.1645 | 0.3623 | 0.3625 | 0.5158 | 0.6612 | **0.8887** |
| `D_MEAN_S2` | 0.5927 (259) | 0.1173 (19) | 0.8492 | 0.1662 | 0.3623 | 0.3627 | **0.5295** | 0.6650 | 0.8884 |
| `D_SHUFFLED_S2_LABEL_FREE` | 0.5789 (253) | 0.1358 (22) | 0.8471 | 0.1644 | 0.3599 | 0.3603 | 0.5232 | 0.6605 | 0.8858 |
| `P0_PATCH_NN` | 0.4645 (203) | 0.1543 (25) | 0.8289 | **0.1739** | 0.3453 | 0.3400 | 0.4171 | 0.6001 | 0.8838 |

## 4. Direct Answers to Required Questions

1. **Did the external merge bug affect the actual historical rankings?**
   **Yes, substantially on `pooled_pixel_ap`.** Under the buggy Phase 8B-R merge (`A`), `P0_PATCH_NN` (`0.1739`) falsely ranked 1st while all `448x448` arms were compressed to `0.1245–0.1662`. Fixing the merge (`B`) doubles `448x448` pooled AP (`0.1980–0.3633`), moving `STATIC_BALANCED` (`0.3633` 448, `0.3642` native) and `D_MEAN_S2` (`0.3623` 448, `0.3627` native) to 1st/2nd and dropping `P0_PATCH_NN` to 7th.
2. **How much did native resolution change tiny-defect localization?**
   Moving from `448x448` to native resolution changed `macro_pooled_pixel_ap` by only `-0.0052` to `+0.0017` and raised `macro_aupro_0_05` by `+0.009` to `+0.017`. On native `tiny` defects (`n=188`), `D_MEAN_S2` leads (`0.4931` per-image Pixel AP), followed by `FIXED_0010_NN` (`0.4904`) and `STATIC_BALANCED` (`0.4904`), vs `D_RELIABILITY_BALANCED` (`0.4755`) and `P0_PATCH_NN` (`0.3023`).
3. **Does adaptive fusion still underperform its matched mean gate?**
   **Yes.** In [corrected_paired_differences.csv](file:///home/gokul-p/Project/Main%20Project/docs/phase8b2/corrected_paired_differences.csv), `D_RELIABILITY_BALANCED - D_MEAN_S2` is `-0.013660` (95% CI `[-0.019807, -0.007775]`) on native per-image Pixel AP, `-0.000247` on native pooled Pixel AP, `-0.003820` on native AUPRO@0.05, and `-0.017600` on image AUROC.
4. **Which arm now leads each localization metric?**
   `STATIC_BALANCED` leads native pooled Pixel AP (`0.3642`) and native AUPRO@0.05 (`0.6663`); `D_MEAN_S2` leads native per-image Pixel AP (`0.5295`); `D_RELIABILITY_BALANCED` slightly leads native AUPRO@0.30 (`0.8887` vs `0.8884`); `P0_PATCH_NN` leads native Pixel AUROC (`0.9588`).
5. **Does the branch-reliability diagnosis survive the correction?**
   **Yes** ([corrected_gate_diagnosis.csv](file:///home/gokul-p/Project/Main%20Project/docs/phase8b2/corrected_gate_diagnosis.csv)). Note that the frozen-decision `B0 ∪ B1` union (`0.6865` recall at `0.3025` FPR) is a **frozen-decision diagnostic**, not an upper bound on feature-level fusion.
6. **Does Decision F still follow from the corrected evidence?**
   **Yes.** Preserve adaptive fusion as a negative/diagnostic ablation finding and carry `FIXED_0010_NN` / `D_MEAN_S2` (or a stronger primary anomaly detector) alongside it.

## 5. Resource Usage Note
- Peak worker RSS across all 45 runs: `3,690.79 MB` (`3.60 GiB` <= `6.0 GiB` target, `<= 8.0 GiB` ceiling).
- Total sequential runtime: `123.30 min` (`3.30 min` over the `120 min` target because `capsule P0_PATCH_NN` took `809.2s` and `wood P0_PATCH_NN` took `481.8s` in `aupro_bounded` plateau tie handling on `224->1000/1024` upsampled maps).

