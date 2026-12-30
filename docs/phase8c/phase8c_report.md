# Phase 8C — Representation Bottleneck Analysis, Literature Review & Next-Generation Adaptive Fusion Design

## Executive Summary
Phase 8C audited the Phase 8B.2 corrected baseline (`FIXED_0010_NN` `0.8517` AUROC, `STATIC_BALANCED` `0.3642` native pooled Pixel AP, `D_MEAN_S2` `0.5295` native per-image Pixel AP, `D_RELIABILITY_BALANCED` `-0.013660` vs `D_MEAN_S2`), the exact Stage 2 fusion math, contemporary industrial anomaly detection literature through December 2026, and archived FP32 predictions (`599` images).

## Explainability Continuity Across Candidate Directions
Every ranked candidate in [next_experiment_decision_matrix.csv](file:///home/gokul-p/Project/Main%20Project/docs/phase8c/next_experiment_decision_matrix.csv) preserves: (1) CNN-specific measurable distance evidence, (2) Transformer-specific measurable distance evidence, (3) explicit spatial gating $\alpha(x)$ with matched mean/shuffled controls, and (4) compatibility with the Phase 7C deterministic/hybrid explanation pipeline. Replacing the dual-branch architecture with standalone PatchCore or EfficientAD is **rejected** because it eliminates the adaptive CNN–Transformer research contribution.

## Explicit Answers to the 12 Required Questions

1. **Why are our results below stronger published industrial anomaly detection approaches?**
   Four verified factors: (a) **Noisy `max` image scoring** vs neighborhood-smoothed/top-tail aggregation (`top_1pct_mean` alone adds `+0.0455` AUROC to `D_MEAN_S2`, reaching `0.8947`); (b) **Weaker ImageNet-1k backbones** (`ResNet-50 + Swin-Tiny`) vs `WideResNet-50-2` or self-supervised `DINOv2` (`LVD-142M`); (c) **Scalar-mean distance normalization** leaving heavy Swin tail spikes (`norm_max` up to `27.82` on `wood`); and (d) **Hard 5-product subset** (`screw`, `cable`, `grid`, `capsule`, `wood`) rather than 15-category MVTec AD averages.
2. **What is established by our archived evidence and what remains speculative?**
   *Established:* Image-score `max` loses `~0.04–0.05` AUROC (`score_aggregation_diagnostics.csv`); `25.4%` of real defects (`111/437`) have `max(AP_B0, AP_B1) < 0.25` (`continuous_branch_complementarity.csv`); scalar-mean normalization leaves Swin `norm_p99` up to `2×` CNN's (`branch_norm_tail_stats.csv`); `D_RELIABILITY_BALANCED` underperforms `D_MEAN_S2` (`-0.013660`). *Speculative until tested:* Whether `DINOv2 ViT-S/14` or `Median/MAD` normalization closes the `25.4%` both-poor defect gap.
3. **Can better image-score aggregation materially improve performance without changing the extractor?**
   **Yes, partially, but not enough for 90/5.** Switching `frozen_max -> top_1pct_mean` lifts `D_MEAN_S2` macro AUROC from `0.8492` to `0.8947` and `retro_recall_5pct_fpr` from `0.5090` to `0.6706` (`FIXED_0010_NN`: `0.5093 -> 0.6802`), still `~22` points below `90%` recall at `5%` FPR.
4. **How much complementary information remains between CNN and Swin?**
   On native Pixel AP, `73.0%` of defects show `|AP_B0 - AP_B1| >= 0.05` (`62.7%` Swin > CNN, `10.3%` CNN > Swin), and `D_MEAN_S2` (`0.5063`) outperforms `B0` (`0.3192`) and `B1` (`0.4908`) and nearly matches the per-image `max(B0, B1)` oracle (`0.5090`, `regret = 0.0027`).
5. **Is adaptive fusion worth pursuing further?**
   **Yes, as a controlled research mechanism**, *after* fixing distance tail normalization (Option A) and upgrading the Transformer representation (Option D). Pursuing new gate architectures on top of unnormalized, `max`-scored, ImageNet-1k features is not justified.
6. **Does the current paired-bank architecture restrict fusion?**
   **Yes, in two ways:** (a) `phase8b_run.py` actually performs **scale-2-only (25% weight) independent-NN distance blending**, not true feature-level or multi-scale adaptive fusion ([current_fusion_mathematics.md](file:///home/gokul-p/Project/Main%20Project/docs/phase8c/current_fusion_mathematics.md)); (b) random/strided `B_16384` sampling lacks greedy coreset coverage.
7. **Would self-supervised pretrained features address the bottleneck?**
   **Expected yes (ranked #1 representation upgrade),** based on contemporary CVPR 2025 / WACV 2025 evidence (`AnomalyDINO`, `Dinomaly`) showing `DINOv2` patch embeddings substantially outperform ImageNet-1k backbones on industrial defects, though exact gains on our 5-product P1 protocol remain to be measured in Phase 8D+.
8. **Should we retain Swin, replace it, or add an alternative reference?**
   **Retain `Swin-Tiny` as the Phase 8B/8D reference comparator**, and **test `DINOv2 ViT-S/14` as an alternative Transformer branch** paired with `ResNet-50` (Option D) *after* isolating normalization/aggregation in Option A. Note that `DINOv2` has a fixed `32×32` spatial grid at `448×448` (depth-only, not a spatial pyramid like Swin), making CNN fine-scale (`112×112`, `56×56`) complementarity even more natural!
9. **What experiment is most likely to improve anomaly detection while preserving adaptive fusion as the core research contribution?**
   **Primary next experiment: Option A ([phase8d_protocol_draft.yaml](file:///home/gokul-p/Project/Main%20Project/docs/phase8c/phase8d_protocol_draft.yaml))** — isolate `train_nominal` Median/MAD (and empirical tail-rank) normalization + `top_1pct_mean` image scoring on existing `ResNet-50 + Swin-Tiny` (`~15 min` CPU/GPU), followed immediately by **Option D** (`ResNet-50 + DINOv2 ViT-S/14`) if Option A plateaus `<= 0.90` AUROC.
10. **What is the estimated compute cost on our workstation?**
    - Option A: `~15 min`, `<= 3.5 GiB` RAM, `<= 1.8 GB` VRAM, `~0.5 GB` disk.
    - Option D (if triggered): `~45 min`, `<= 5.0 GiB` RAM, `<= 2.5 GB` VRAM (fits GTX 1650 4 GB), `~2.0 GB` disk.
11. **Is the 90% recall at 5% FPR target realistically supported by any existing arm?**
    **No.** Even with retrospective `top_1pct_mean` aggregation, the highest `retro_recall_5pct_fpr` is `0.6802` (`FIXED_0010_NN`), and `25.4%` of defects fail on both branches.
12. **What independent evaluation is still needed?**
    Because AD1 `test_final` and AD2 `test_public` are previously exposed, any winning Phase 8D+ architecture must undergo **one locked, unexposed evaluation** on held-out MVTec AD2 `test_private` / `test_private_mixed` or an untouched VisA split under frozen `calib_nominal` thresholds.

