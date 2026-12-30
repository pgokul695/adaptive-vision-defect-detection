# Phase 8C — Contemporary Industrial Anomaly Detection Literature Review

## 1. Protocol & Comparison Caveats
Reported metrics in [literature_comparison.csv](file:///home/gokul-p/Project/Main%20Project/docs/phase8c/literature_comparison.csv) reflect **author-reported** MVTec AD numbers (typically 15-category full-normal training under standard official splits, often with `WideResNet-50-2` or `DINOv2` backbones, multi-patch neighborhood pooling, and Gaussian smoothing), whereas our Phase 8B.2 numbers (`0.8492–0.8517` macro image AUROC) reflect our **strict 5-hard-category exploratory subset** (`screw`, `cable`, `grid`, `capsule`, `wood`) under P1 `train_nominal` splits, frozen `ResNet-50 + Swin-Tiny` ImageNet-1k features, and raw unsmoothed `max` image scoring.

## 2. Why Published Methods Outperform Our Current Arms
1. **Image-score aggregation & spatial smoothing:** PatchCore (Roth et al., CVPR 2022) uses neighborhood-aware local patch aggregation + `sigma=4` Gaussian smoothing + reweighted top-score ratio (`s*`), avoiding single-pixel background spikes. Our Phase 8C diagnostic proves that simply replacing raw `max` with `top_1pct_mean` raises `D_MEAN_S2` image AUROC from `0.8492` to `0.8947` (`+0.0455`) with zero backbone changes.
2. **Backbone representation quality:** Modern methods use `WideResNet-50-2` (PatchCore, SimpleNet, RD4AD, PaDiM) or self-supervised **`DINOv2` (`LVD-142M`)** (AnomalyDINO, Damm et al. WACV 2025; Dinomaly, Guo et al. CVPR 2025; Dual-Layer DINOv3 DT-FS). ImageNet-1k supervised `ResNet-50` + `Swin-Tiny` misses `25.4%` of real defects (`max(AP_B0, AP_B1) < 0.25`) in our Phase 8C audit.
3. **Bank coverage & coreset selection:** PatchCore uses greedy coreset subsampling across all training patches (`B_16384` random/strided blocks in our pipeline do not guarantee worst-case normal manifold coverage).
4. **Subset difficulty:** Our 5-product pilot (`screw`, `cable`, `grid`, `capsule`, `wood`) intentionally excludes easy texture/object categories where baseline AUROC is already `>0.98` (e.g. `bottle`, `leather`, `hazelnut`, `tile`).

## 3. Preserving the Adaptive Fusion Research Question
- **Reject:** Replacing the project with standalone PatchCore or EfficientAD (would abandon the CNN–Transformer adaptive fusion contribution).
- **Adopt:** Pairing a stronger frozen **self-supervised Transformer branch (`DINOv2 ViT-S/14` or `ViT-B/14`)** or **improved normal-reference normalization + coreset** with our CNN branch (`ResNet-50` / `WideResNet-50-2`) and explicit spatial/reliability gating.

