# Phase 2 — Shared vs Independent Feature Extraction Analysis

## Architectural Comparison
- **Architecture A (Independent Lightweight Router)**: `Input -> MobileNetV3-Small (1.52M params) -> CategoryClassifier -> Stage 2`.
- **Architecture B (Shared Backbone Router)**: `Input -> Stage 2 ResNet-50/Swin-T -> CategoryClassifier -> Stage 2 Fusion`.

## Empirical Measurements (GTX 1650)
- **Numerical Equivalence**: Because `stage2_finetuned.pt` froze its ResNet-50 and Swin-T backbones during Phase 0 fine-tuning, `Stage2Model.fusion.cnn_backbone` produces `0.0` max absolute difference vs `timm` pretrained `resnet50` under identical `224x224` ImageNet preprocessing.
- **Independent Router Overhead**: `mobilenetv3_small` uses `9.15 MB` peak inference VRAM, `5.675 ms` CUDA feature extraction (`41.76 ms` total CUDA P50 including CPU→GPU transfer; `29.96 ms` CPU P50), vs `46.028 ms` for Stage 2 forward pass.

## Recommendation for Phase 3
Adopt **Architecture A (Independent Lightweight Router)** for production routing:
1. Unknown categories are rejected in `~30–42 ms` (`9.15 MB` VRAM) before invoking Stage 2 (`876.8 MB` VRAM) + explainability + VLM reasoning.
2. In Phase 3, Stage 2 backbones may be adapted via FiLM/LoRA across categories; keeping Stage 1 independent prevents Stage 2 weight updates from invalidating Stage 1 category boundaries and simplifies future SKU onboarding.

