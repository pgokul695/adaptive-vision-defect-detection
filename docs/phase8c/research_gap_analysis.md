# Phase 8C — Research Gap Analysis

## Summary of Empirical Gaps (H1–H5)
1. **H5 (Image-Score Aggregation) — Confirmed Major Factor, Insufficient Alone:**
   Replacing `frozen_max` with `top_1pct_mean` on archived `448x448` maps raises 5-category macro image AUROC from `0.8492` to **`0.8947`** (`D_MEAN_S2`) and `0.8517` to **`0.8919`** (`FIXED_0010_NN`), and lifts retrospective recall at `<=5%` FPR from `0.5090` to `0.6706–0.6802`. However, it still falls `~22` percentage points short of `90%` recall at `<=5%` FPR.
2. **H1 (Base Representation Strength) — Confirmed Primary Ceiling:**
   On native-resolution masks, `25.4%` of all defects (`111/437`) and `29.8%` of `tiny` defects (`56/188`) have `max(AP_CNN, AP_Swin) < 0.25`. Neither frozen ImageNet-1k `ResNet-50` nor `Swin-Tiny` separates these real industrial defects from normal patches.
3. **H2 (Normal-Reference Normalization & Coverage) — Confirmed Contributing Factor:**
   Scalar-mean normalization leaves Swin `norm_p99` (`6.58` on `grid`, `4.56` on `capsule`) and `norm_max` (`27.82` on `wood`) unaligned with CNN (`3.40`, `3.28`, `4.26`), corrupting `max` scoring and unweighted/learned distance blends.
4. **H3 & H4 (Gate Supervision & Spatial Support):**
   `D_RELIABILITY_BALANCED` underperforms `D_MEAN_S2` (`-0.013660` native per-image Pixel AP, 95% CI `[-0.019807, -0.007775]`) because synthetic CutPaste reliability supervision fails to transfer to real defects and over-weights CNN on `tiny` defects even when Swin has higher separation.

## Preserving the Adaptive CNN–Transformer Research Identity
- **Why not abandon adaptive fusion?** `B1 > B0 + 0.05` on `62.7%` of defects while `B0 > B1 + 0.05` on `10.3%` of defects (`73.0%` complementary overall), and `D_MEAN_S2` (`0.5295` native per-image AP) outperforms both `B0` (`0.3315`) and `B1` (`0.5113`). The CNN–Transformer pairing is genuinely complementary, **but** needs (a) noise-robust score aggregation + tail-aligned normalization and (b) stronger self-supervised Transformer features (`DINOv2 ViT-S/14` or `ViT-B/14`) paired with high-res CNN (`ResNet-50` / `WideResNet-50-2`), where the CNN supplies true fine-scale (`112×112`, `56×56`) spatial detail that a single-stride ViT (`32×32` at `448×448`) lacks!

