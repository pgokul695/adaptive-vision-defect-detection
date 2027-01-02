# 02. Literature Review and Research Gap

## 1. Protocol & Comparison Caveat
Published metrics summarized in `tables/literature_comparison.csv` reflect **author-reported** MVTec AD numbers under standard 15-category official splits (often with `WideResNet-50-2` or `DINOv2-B/14`, Gaussian smoothing, and multi-patch neighborhood pooling). They must **not** be directly equated with our 5-product hard development subset (`screw`, `cable`, `grid`, `capsule`, `wood`) or our strict normal-only rank-58 calibration protocol without matched evaluation conditions.

## 2. Core Literature Families Reviewed
1. **Patch Memory-Bank & Nearest-Neighbor Methods (PatchCore, PaDiM):**
   - *PatchCore* (Roth et al., CVPR 2022) extracts mid-level `WideResNet-50-2` features, builds a greedy coreset memory bank, and scores via locally aggregated nearest-neighbor distances (`0.991–0.996` reported image AUROC). Relevant directly to our `P0` baseline and `S0_58` memory-bank pipeline.
   - *PaDiM* (Defard et al., ICPR 2021) models per-location multivariate Gaussians (`~0.95–0.98` reported image AUROC), efficient but sensitive to spatial misalignment (e.g., `screw`).
2. **Distillation, Student-Teacher & Discriminative Synthesis (EfficientAD, RD4AD, SimpleNet, DRAEM):**
   - *EfficientAD* (Batzner et al., WACV 2024), *RD4AD* (Deng & Li, CVPR 2022), *SimpleNet* (Liu et al., CVPR 2023), and *DRAEM* (Zavrtanik et al., ICCV 2021) achieve strong standard-split AUROC (`~0.98–0.998`), but student-teacher/UNet training couples representation learning to synthetic anomaly distributions — a key failure mode we observed directly when synthetic-supervised spatial gates failed to transfer to real defects.
3. **Self-Supervised Vision Transformer & Unified Methods (AnomalyDINO, Dinomaly, UniAD, WinCLIP, AnomalyCLIP):**
   - *AnomalyDINO* (Damm et al., WACV 2025) and *Dinomaly* (Guo et al., CVPR 2025) demonstrate that self-supervised `DINOv2` (`LVD-142M`) representations capture fine semantic and structural anomalies far better than ImageNet-1k supervised backbones (`ResNet-50`/`Swin-T`). Our Phase 8E–8G ablations directly confirmed this: replacing scale-2–3 Swin features with `DINOv2 ViT-S/14` blocks `[6, 11, 9]` unlocked `0.9922` macro AUROC on `eligible_14`.
4. **CNN–Transformer Fusion, Adaptive Gating, Calibration & Explainability:**
   - Multi-scale CNN + Transformer fusion aims to combine high-frequency CNN edge/texture sensitivity (`ResNet-50` `112×112`) with global/mid-level Transformer context (`DINOv2` `56×56`, `28×28`, `14×14`).
   - Normal-only rank calibration (split-conformal / order-statistic thresholding) avoids test-label leakage, while deterministic additive top-`k` explanations eliminate VLM hallucination risk.

## 3. Identified Research Gaps Addressed
1. **Unverified Synthetic-to-Real Gate Transfer:** Prior adaptive fusion designs rarely test whether synthetic-trained spatial gates beat matched static controls (`mean`/`equal` blend) on real defects. We tested this explicitly with shuffled-gate, product-mean, and static-blend controls.
2. **Operating-Point vs. AUROC Gap:** High AUROC (`>0.90`) does not guarantee `>=90%` recall at `<=5%` FPR under strict normal-only calibration (`screw` and tiny `<0.5%` defects).
3. **Faithful Explainability Without Hallucination:** VLM narratives frequently fabricate calibrated probabilities or region rules; deterministic additive top-`k` attribution provides auditable, 100% numerically grounded explanations.
4. **End-to-End Routing & Selective Typing:** Evaluating detection, closed-set routing, and out-of-fold typing *jointly* under strict no-leakage accounting reveals bottlenecks invisible in isolated benchmarks.

