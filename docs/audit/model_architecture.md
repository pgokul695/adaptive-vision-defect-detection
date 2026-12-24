# Model Architecture & Execution Trace (Phase 0)

Verified from actual source code in `model/` and `backend/app/services/inference_service.py`.

---

## 1. End-to-End Execution Pipeline

```mermaid
flowchart LR
    IMG["Input Image (RGB, resized 224x224, ImageNet norm)"] --> S1["Stage 1: CategoryClassifier (STUB - fixed to 'bottle')"]
    S1 --> CNN["CNNBackbone: ResNet-50 (out_indices 1..4)"]
    S1 --> VIT["ViTBackbone: Swin-Tiny (out_indices 0..3)"]
    CNN -->|"C1..C4: [B, 256/512/1024/2048, 56/28/14/7]"| FUS["HierarchicalAdaptiveFusion"]
    VIT -->|"V1..V4: [B, 96/192/384/768, 56/28/14/7]"| FUS
    FUS -->|"P1..P4: [B, 256, 56/28/14/7]"| LOC["LocalizationHead (FPN Decoder)"]
    LOC -->|"anomaly_map [B,1,224,224], anomaly_score [B]"| THR{"score >= 0.617?"}
    THR -->|"No"| NORM["Normal Verdict"]
    THR -->|"Yes"| CROP["RoI Crop (compute_crop_from_prediction -> 224x224)"]
    CROP --> TTA["5-View TTA + Fusion P1..P4 GAP (1024-d)"]
    TTA --> SVM["Stage 3: StandardScaler + Linear SVC"]
    SVM --> EXP["Grad-CAM + Attention Rollout + Fusion Gate"]
    EXP --> REAS["Reasoning: Gemini API / Template Fallback"]
```

---

## 2. Component Specifications

| Component | Source | Input Shape | Output Shape | Trainable / Frozen | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **CNNBackbone** | `model/backbones/cnn_backbone.py` | `[B, 3, 224, 224]` | `[B,256,56,56]`, `[B,512,28,28]`, `[B,1024,14,14]`, `[B,2048,7,7]` | Frozen in `finetune.py` & warmup; unfrozen ep 6–30 in `train.py` | `timm` `resnet50`, `features_only=True` |
| **ViTBackbone** | `model/backbones/vit_backbone.py` | `[B, 3, 224, 224]` | `[B,96,56,56]`, `[B,192,28,28]`, `[B,384,14,14]`, `[B,768,7,7]` | Same as CNNBackbone | `timm` `swin_tiny_patch4_window7_224`; auto-permutes NHWC→NCHW |
| **ScaleProjection** | `model/fusion/adaptive_fusion.py` | `C_i` or `V_i` | `[B, 256, H_i, W_i]` | Trainable | 1x1 Conv2d + BatchNorm2d + ReLU (8 projections total) |
| **AdaptiveGate** | `model/fusion/adaptive_fusion.py` | `cnn_proj`, `vit_proj` `[B, 256, H_i, W_i]` | `fused [B, 256, H_i, W_i]`, `alpha [B, 256]` | Trainable | GAP both → concat `[B, 512]` → MLP(512→128→256) + Sigmoid |
| **FPNMerge** | `model/fusion/adaptive_fusion.py` | 4 fused maps `[56..7]` | `P1..P4` `[B, 256, 56/28/14/7]` | Trainable | Nearest-neighbor top-down upsample + add + 3x3 Conv-BN-ReLU |
| **LocalizationHead** | `model/heads/localization_head.py` | `[P1, P2, P3, P4]` | `anomaly_map [B, 1, 224, 224]`, `anomaly_score [B]` | Trainable | Upsample P2..P4 to 56×56 → concat 1024ch → 1×1 bottleneck (256) → 2× bilinear + 3×3 Conv (128→64) → 1×1 Conv + Sigmoid (bias `-2.5`). Score = mean of top 1% pixels (`topk_score_ratio=0.01`). |
| **Stage 3 SVM** | `model/checkpoints/subclassifier_svm.joblib` | 5-view TTA RoI crops `[5, 3, 224, 224]` | Class probabilities `[3]` (`broken_large`, `broken_small`, `contamination`) | Frozen `StandardScaler` + `SVC(kernel='linear', C=1.0, probability=True)` | Features = GAP over `P1..P4` concatenated to 1024-d, averaged probabilities across 5 TTA views |
| **Explainability** | `model/explainability/` | `[B, 3, 224, 224]` | `combined_cam [B,1,224,224]`, `attention_map [B,1,224,224]`, `cnn_weights`/`vit_weights` `[4]` | Eval mode (autograd on input for Grad-CAM) | Attention Rollout defaults to `final_block` (Stage 3 Block 1) to avoid multi-layer corner attention sink |
| **Reasoning** | `model/reasoning/` | `EvidencePackage` + blended overlay PIL | `ReasoningOutput` (`text`, `source`, `consistency_flag`) | External API (`gemini-3.5-flash-lite`, fallback `gemini-3.6-flash`) or template | `check_consistency()` validates verdict & defect type alignment with deterministic Stage 2/3 outputs |

---

## 3. Losses, Preprocessing & Concurrency

- **Loss**: `SegmentationLoss` = `1.0 * FocalLoss(alpha=0.25, gamma=2.0)` + `1.0 * DiceLoss(smooth=1.0)`.
- **Preprocessing**: RGB resize to `224x224` (bilinear), `ToTensor()`, ImageNet normalization (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`).
- **Backend Concurrency**: Single Uvicorn worker (`--workers 1`) with `inference_lock = asyncio.Lock()` serializing GPU/hook inference in `backend/app/services/inference_service.py`.

