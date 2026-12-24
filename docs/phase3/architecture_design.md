# Phase 3A — Universal Stage 2 Architecture Design

## Overview
`model/stage2/architectures.py` implements `UniversalStage2Model` and `ARCHITECTURE_REGISTRY` covering 9 variants (`A0`..`A8`) over shared `CNNBackbone` (ResNet-50), `ViTBackbone` (Swin-Tiny), `FPNMerge`, and `LocalizationHead`.

## Unified Execution Interface
- `extract_features(images)` → `{"cnn_features": [C1..C4], "vit_features": [V1..V4]}`
- `fuse_features(features, category_ids)` → `{"pyramid": [P1..P4], "gate_weights": [...], "cat_emb": Tensor}`
- `localize(fused_features, category_ids)` → `(anomaly_map [B,1,H,W], anomaly_score [B])`
- `forward(images, category_ids)` → unified output dictionary retaining `cnn_features`, `vit_features`, `gate_weights`, `pyramid`, and `cat_emb` for downstream explainability.

## Training Modes (`set_training_mode`)
- **Mode F (Frozen Backbones — Pilot Default)**: Both backbones frozen (`requires_grad=False`, permanently `.eval()`).
- **Mode P (Partial Fine-Tuning)**: Unfreezes CNN `layer4` and Swin `layers_3`.
- **Mode E (End-to-End Fine-Tuning)**: Differential parameter groups (`backbone_lr` vs `head_lr`).

