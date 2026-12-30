# Phase 8D — Matched Branch Normalization and Image-Score Aggregation Report

## 1. Reproduction & Provenance
- **Protocol & lock:** [phase8d_protocol.yaml](file:///home/gokul-p/Project/Main%20Project/docs/phase8d/phase8d_protocol.yaml), [phase8d_protocol_lock.json](file:///home/gokul-p/Project/Main%20Project/docs/phase8d/phase8d_protocol_lock.json).
- **Self-match exclusion:** Verified in [normalization_provenance.json](file:///home/gokul-p/Project/Main%20Project/docs/phase8d/normalization_provenance.json) (`source_img_idx != i` excluded every patch of query image `i` during `train_nominal` fitting).
- **Exact `N0/S0` parity ([reproduction_checks.json](file:///home/gokul-p/Project/Main%20Project/docs/phase8d/reproduction_checks.json)):**
  - `calib_nominal`: `max_score_diff = 0.0`, `threshold_diff = 0.0` across all 5 categories (`B1`, `N0_G0_S0`, `N0_G1_S0`).
  - `test_final`: `max_map_diff <= 9.54e-07`, `max_score_diff <= 9.54e-07`.
- **Resource profile:** `3.9 min` GPU (`659.8 MB` peak VRAM, `2.08 GiB` RSS) for `train_nominal` + `calib_nominal`, plus `16.80 min` CPU (`2.53 GiB` peak RSS) for native-resolution evaluation (total `~20.7 min`, well below `30 GPU min` / `90 wall min` caps).

## 2. Complete 12-Configuration Factorial Results ([factorial_summary.csv](file:///home/gokul-p/Project/Main%20Project/docs/phase8d/factorial_summary.csv))

| Config | Pooled TP/437 (Recall) | Pooled FP/162 (FPR) | Macro Img AUROC | Macro Retro Rec@5%FPR | Native Pooled Px AP | Native Per-Img AP | Native Tiny AP | Native AUPRO@0.05 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `N0_G0_S0` | 259 (0.5927) | 19 (0.1173) | 0.8492 | 0.5090 | 0.3627 | 0.5295 | 0.5129 | 0.6650 |
| `N0_G0_S1` | 319 (0.7300) | 17 (0.1049) | 0.8947 | 0.6706 | 0.3627 | 0.5295 | 0.5129 | 0.6650 |
| `N0_G1_S0` | 256 (0.5858) | 27 (0.1667) | 0.8316 | 0.4277 | 0.3625 | 0.5158 | 0.4836 | 0.6612 |
| `N0_G1_S1` | 320 (0.7323) | 19 (0.1173) | 0.8841 | 0.6439 | 0.3625 | 0.5158 | 0.4836 | 0.6612 |
| `N1_G0_S0` | 299 (0.6842) | 28 (0.1728) | 0.8691 | 0.5095 | **0.4062** | **0.5704** | **0.5600** | **0.7092** |
| `N1_G0_S1` | **339 (0.7757)** | 23 (0.1420) | 0.9141 | 0.6962 | **0.4062** | **0.5704** | **0.5600** | **0.7092** |
| `N1_G1_S0` | 239 (0.5469) | 29 (0.1790) | 0.8138 | 0.2182 | 0.3692 | 0.5227 | 0.4693 | 0.6794 |
| `N1_G1_S1` | 327 (0.7483) | 24 (0.1481) | 0.8733 | 0.5494 | 0.3692 | 0.5227 | 0.4693 | 0.6794 |
| `N2_G0_S0` | 267 (0.6110) | 19 (0.1173) | 0.8797 | 0.5559 | 0.3890 | 0.5585 | 0.5518 | 0.6971 |
| `N2_G0_S1` | 323 (0.7391) | **15 (0.0926)** | **0.9204** | **0.7270** | 0.3890 | 0.5585 | 0.5518 | 0.6971 |
| `N2_G1_S0` | 275 (0.6293) | 26 (0.1605) | 0.8765 | 0.5366 | 0.3897 | 0.5565 | 0.5459 | 0.6947 |
| `N2_G1_S1` | 323 (0.7391) | **15 (0.0926)** | 0.9168 | 0.7034 | 0.3897 | 0.5565 | 0.5459 | 0.6947 |

## 3. Answers to Research Questions ([paired_effects.csv](file:///home/gokul-p/Project/Main%20Project/docs/phase8d/paired_effects.csv))
1. **How much comes from `top_1pct_mean` (`S1`) alone?**
   `N0_G0_S1 - N0_G0_S0`: `+0.045491` macro image AUROC (`0.8492 -> 0.8947`), `+0.137300` pooled recall (`259 -> 319`), and `-0.012346` pooled FPR (`19 -> 17` FP), with identical localization metrics.
2. **Does branch normalization improve the matched mean-gate model (`G0`)?**
   **Yes, substantially:**
   - `N2_G0_S1 - N0_G0_S1`: `+0.025704` AUROC (`0.8947 -> 0.9204`), `+0.029022` native per-image AP (95% CI `[+0.024004, +0.034096]`), `+0.026300` pooled Pixel AP, `+0.032135` AUPRO@0.05, and `-0.012346` pooled FPR (`17 -> 15` FP).
   - `N1_G0_S1 - N0_G0_S1`: `+0.019424` AUROC (`0.9141`), `+0.040920` native per-image AP (95% CI `[+0.028672, +0.051744]`), `+0.043466` pooled Pixel AP, `+0.044263` AUPRO@0.05.
3. **Does adaptation (`G1`) add measurable value after normalization?**
   **No.** In the predeclared primary comparison `N2_G1_S1 - N2_G0_S1`, `G1` is `-0.001954` on native per-image AP (95% CI `[-0.006107, +0.001677]`), `-0.002439` on AUPRO@0.05, `-0.003634` on image AUROC, and `0.0` on pooled recall/FPR. Under `N1`, `G1` degrades sharply (`-0.047720` per-image AP, `-0.040845` AUROC).
4. **Does normalization reduce false alarms on normal images?**
   Under `N2_G0_S1`, pooled normal false alarms drop to `15/162` (`0.0926` FPR) vs `19/162` (`0.1173`) in `N0_G0_S0`.
5. **Does it preserve or improve tiny-defect localization?**
   **Yes.** `N1_G0` raises native `tiny` AP from `0.5129` to `0.5600` (`+0.0471`), and `N2_G0` raises it to `0.5518` (`+0.0389`), with negligible `N2` tail saturation ([tail_saturation_analysis.csv](file:///home/gokul-p/Project/Main%20Project/docs/phase8d/tail_saturation_analysis.csv), `<= 0.0003` on 4 categories and `0.0051` on `wood` tiny CNN).
6. **Does any configuration meet `>=90%` recall at `<=5%` FPR?**
   **No.** The highest `macro_retro_recall_5pct_fpr` is `0.7270` (`N2_G0_S1`), and frozen `calib_nominal` operating points give `0.7391` recall at `0.0926` FPR (`N2_G0_S1`) or `0.7757` recall at `0.1420` FPR (`N1_G0_S1`). Both underlying branch ranking and small-sample calibration remain limiting.

## 4. Recommendation for the Next Experiment
Even with `N2` tail normalization and `S1` top-1% aggregation pushing `D_MEAN_S2` to `0.9204` macro AUROC, the existing frozen `PerPatchScale2Gate` (`G1`) adds zero measurable benefit over `G0` (`-0.001954` AP, `-0.003634` AUROC) because it was trained with synthetic CutPaste supervision on unnormalized distances and acts only at scale 2 (25% weight). **Recommended next experiment:** **Option D** (`ResNet-50` + frozen self-supervised `DINOv2 ViT-S/14` evaluated under `N2` tail normalization + `S1` top-1% aggregation), followed by train-normal-only multi-scale reliability gating only if CNN + DINOv2 exhibits genuine branch complementarity under `N2`.

