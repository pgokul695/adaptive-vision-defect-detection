# 06. Research Evolution and Ablation Studies

## 1. Narrative Arc: From Learned Spatial Gating to Fixed Multi-Depth `S0_58`
1. **Stage 1 Routing & `P0` Baseline (Phases 2–5B.1):** Established `closed_set_router.joblib` (`1,724/1,725` on AD1 `test_final` after fixing `l2_norm=True` on `missing_cable/006.png -> metal_nut`) and `P0` 224×224 PatchNN (`59%` recall, `0.9062` macro AUROC).
2. **Adaptive CNN–Swin Gate Experiments (Phases 6G–6M, 8B–8B.2):** Investigated reliability-supervised spatial gating (`D_RELIABILITY_BALANCED`), size-balanced synthetic training (`6J`), pooled context (`6K`), and local cross-attention (`M_ATTN`, `6M`). Native-resolution rescoring (`Phase 8B.2`) proved that `D_RELIABILITY_BALANCED` underperformed matched `D_MEAN_S2` (`-0.013660` macro per-image Pixel AP, 95% CI `[-0.019807, -0.007775]`), and no arm met `90/5`.
3. **Representation & Pooling Breakthrough (Phases 8C–8J):**
   - `Phase 8C` diagnosed `25.4%` representation misses in `ResNet-50 + Swin-T` and `+0.0455` AUROC gain from `top_1pct_mean` over raw `max`.
   - `Phase 8D` introduced `N2` empirical tail-rank normalization + `S1` top-2,008 pooling (`N2_G0_S1` reached `0.9204` AUROC).
   - `Phase 8E–8G` replaced scale-2–3 Swin features with `DINOv2 ViT-S/14` blocks `[6, 11, 9]` (`G3`), jumping to `0.976`+ AUROC on `dev_5`.
   - `Phase 8H` tested a learned CNN–DINOv2 spatial gate (`G2`), which trailed fixed `G3` (`397/23` vs `399/19`).
   - `Phase 8I–8J` increased calibration support from `6` to `59` normals (`J3`: `403 TP / 17 FP` on `dev_5`).
4. **Multi-Resolution Localization & Stricter Calibration (Phases 8M–8X):**
   - `Phase 8N–8Q.2` tested 2×2 tiled `896×896`, overlapping `3×3` `896×896` (`C_OVERLAP_896`), and multi-resolution adaptive gate `Q6 T=2`. `Q2_EQUAL_STATIC` (`0.5*A_448 + 0.5*C_896`) achieved `0.786025` macro Def-Img AP on `403` `A`-detected `dev_5` defects (`0.771985` on all `437`), outperforming `Q6 T=2` by `+0.020395`.
   - `Phase 8T–8X` locked rank-58-of-59 (`S0_58`) across `dev_5` (`394/437 TP, 7/162 FP`), `additional_9` (`779/791 TP, 9/293 FP`), `eligible_14` (`1,173/1,228 TP, 16/455 FP`), and `toothbrush` (`S0_TOOTHBRUSH_ALT_29_25`, `30/30 TP, 2/12 FP`).
5. **External Validation, XAI, Local Integration & Typing (Phases 8K, 7A–7C.1, 9A–9G):**
   - `Phase 8K` sealed external VisA (`G3_J3`: `773/1,200 TP, 47/962 FP, 64.42%` recall, `0.9286` AUROC).
   - `Phase 9A–9G` verified `1,683`-image `S0_58` parity, 100% additive XAI validity, local `/v3/predict` + `/v3/predict/auto` (`1,682/1,683` routing), `F2` guided-crop typing (`871/1,228`), and selective-display screen failure (`86.12%` at `26.66%`).

