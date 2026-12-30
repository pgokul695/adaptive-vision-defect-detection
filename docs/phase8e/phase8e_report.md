# Phase 8E — Controlled Scale-2 Representation Experiment Report

## 1. Provenance, Alignment & Reproduction
- **Phase 8D provenance note:** `model/stage2/phase8d_profile_and_fit.py` was edited after `docs/phase8d/phase8d_protocol_lock.json` to fix the `chunked_min_sq_dist` import and cache `al_cal`; `phase8d_profile_and_fit.py` was not included in `phase8d_protocol_lock.json`'s `locked_inputs`. Phase 8D `N2_G0_S1` (`0.920421` macro AUROC, `323/437` TP, `15/162` FP) is reproduced identically by `S-M` (`max_thresh_diff = 0.0`). Note that `S-T` (scale-2 Swin-only under `N2/S1`) differs from archived `B1_SWIN_ONLY_NN` (`N0/S0`).
- **Backbone & alignment ([backbone_provenance_and_alignment.json](file:///home/gokul-p/Project/Main%20Project/docs/phase8e/backbone_provenance_and_alignment.json)):** Official `timm` `vit_small_patch14_dinov2.lvd142m` (`Apache-2.0`, `88.2 MB`), frozen `eval()`, CLS token excluded, `32×32 -> 28×28` bilinear interpolation (`align_corners=False`), L2-normalized 384-dim patch tokens.
- **Bank & exclusion parity ([bank_and_norm_inventory.json](file:///home/gokul-p/Project/Main%20Project/docs/phase8e/bank_and_norm_inventory.json)):** Reused exact `sel_b` `16,384` coordinates from Phase 8B `28×28` banks (`source_img_idx` 100% matched); `N2` leave-one-image-out verified by stable `sample_id`.
- **Resources:** `3.77 min` GPU (`171.83 MB` peak VRAM, `1.89 GiB` RSS) + `18.85 min` CPU (`2.29 GiB` peak RSS), total `~22.6 min` (caps: `60 GPU min`, `120 wall min`, `6 GiB` RSS).

## 2. Matched Four-Arm Results ([matched_results_summary.csv](file:///home/gokul-p/Project/Main%20Project/docs/phase8e/matched_results_summary.csv))

| Arm | Pooled TP/437 (Recall) | Pooled FP/162 (FPR) | Macro Img AUROC | Macro Img AP | Macro Retro Rec@5%FPR | Native Pooled Px AP | Native Per-Img AP | Native Tiny AP | Native AUPRO@0.05 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `S-T` | 325 (0.7437) | 24 (0.1481) | 0.9078 | 0.9582 | 0.6581 | 0.3719 | 0.5330 | 0.5166 | 0.6851 |
| `S-M` | 323 (0.7391) | 15 (0.0926) | 0.9204 | 0.9637 | 0.7270 | 0.3890 | 0.5585 | 0.5518 | 0.6971 |
| `V-T` | **389 (0.8902)** | 27 (0.1667) | **0.9741** | **0.9893** | **0.8693** | **0.4945** | **0.6457** | **0.6282** | **0.7894** |
| `V-M` | 357 (0.8169) | **13 (0.0802)** | 0.9558 | 0.9808 | 0.8440 | 0.4351 | 0.6033 | 0.5961 | 0.7452 |

## 3. Paired Effects, Transitions & Branch Complementarity ([paired_comparisons.csv](file:///home/gokul-p/Project/Main%20Project/docs/phase8e/paired_comparisons.csv), [complementarity_and_transitions.json](file:///home/gokul-p/Project/Main%20Project/docs/phase8e/complementarity_and_transitions.json))
- **Primary (`V-M - S-M`):** `+0.035375` macro image AUROC, `+0.077803` pooled recall (`36` defects recovered, `2` missed), `-0.012346` pooled FPR (`2` FPs removed, `0` introduced), `+0.046093` native pooled Pixel AP, `+0.044814` native per-image Pixel AP (`95% CI [+0.037771, +0.052250]`), `+0.048058` AUPRO@0.05. Gains hold across all 5 categories (`screw`, `cable`, `grid`, `capsule`, `wood`; [per_product_results.csv](file:///home/gokul-p/Project/Main%20Project/docs/phase8e/per_product_results.csv)).
- **Secondary (`V-T - S-T`):** `+0.066238` macro AUROC, `+0.146453` pooled recall, `+0.112681` native per-image AP (`95% CI [+0.096586, +0.128512]`), `+0.104346` AUPRO@0.05.
- **Scale-2 branch complementarity (`CNN_S2` vs `DINO_S2`):** `mean_cnn_s2_ap = 0.4579`, `mean_dino_s2_ap = 0.5690` (vs `mean_swin_s2_ap = 0.4808`). `CNN > DINO` by `>=0.05` on `23.11%` of defects and `DINO > CNN` on `58.12%`, while `both_poor (<0.25)` drops from `20.14%` (CNN/Swin) to `11.21%` (CNN/DINO). Notably, `V-M` cuts `V-T`'s normal false alarms in half (`27/162 -> 13/162`, `8.02%` FPR), but `V-M`'s fixed `72%` CNN weight (`d_global_mean = 0.7209`) suppresses DINOv2 on defects (`V-M - V-T = -0.0424` per-image AP).

## 4. Answers to Key Questions & Next Step
1. **Stronger scale-2 features improve ranking & low-FPR recall?** Yes (`V-M` AUROC `0.9558`, retro recall @ 5% FPR `0.8440`; `V-T` AUROC `0.9741`, retro recall `0.8693`).
2. **Tiny-defect localization?** Improves substantially (`S-M -> V-M`: `0.5518 -> 0.5961`; `S-T -> V-T`: `0.5166 -> 0.6282`).
3. **Does CNN add value beyond DINO at scale 2?** Yes (`CNN > DINO` on `23.11%` of defects, and `V-M` halves `V-T` false alarms from `27` to `13`).
4. **Is frozen `90/5` met?** Not yet (`V-T`: `89.0%` recall at `16.7%` FPR; `V-M`: `81.7%` recall at `8.0%` FPR).
5. **Next priority:** Because `V-M` (`72%` CNN) over-weights CNN while `V-T` (`0%` CNN) has `16.7%` FPR, **a new adaptive gate (or multi-scale DINOv2 + CNN fusion with `N2` normalization and calibration)** is now strongly justified. Stopping here for review before any gate training or full backbone replacement.

