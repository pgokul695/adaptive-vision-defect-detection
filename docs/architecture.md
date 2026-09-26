# Adaptive Vision Defect Detection — Architecture Specification

## Overview

**Adaptive Vision Defect Detection** is a hierarchical hybrid computer vision pipeline designed for industrial surface defect detection and multi-faceted explainability. The core innovation addresses the classic trade-off in visual inspection: convolutional neural networks (CNNs) excel at extracting fine-grained, high-frequency local surface textures, whereas Vision Transformers (ViTs, specifically Swin Transformers) capture long-range contextual relationships and structural semantics.

By adaptively fusing these two representations at multiple feature hierarchy levels using learned gating mechanisms and a Feature Pyramid Network (FPN) merge, the system achieves superior one-class anomaly detection and precise anomaly localization.

---

## Three-Stage Inspection Pipeline

```
                       +---------------------------+
                       |  Input Inspection Image   |
                       +-------------+-------------+
                                     |
                                     v
                 +---------------------------------------+
                 | Stage 1: Product Category Classifier  |
                 |  (Optional / Multi-Product Lines)    |
                 +-------------------+-------------------+
                                     | Condition / Category (e.g. "bottle")
                                     v
                 +---------------------------------------+
                 | Stage 2: Category-Conditioned         |
                 | One-Class Anomaly Localization        |
                 | - CNN Backbone (Local Texture)        |
                 | - Swin Transformer (Global Context)   |
                 | - Learned Per-Scale Fusion Gate       |
                 | - Top-Down FPN Merge & Head           |
                 +-------------------+-------------------+
                                     |
                         [Is Anomaly Detected?]
                                    / \
                             No    /   \   Yes
                            <-----+     +-----> [Localized Defect Mask / RoI]
                            |                     |
                            v                     v
                     Normal Output       +------------------------------------+
                                         | Stage 3: Defect-Type Subclassifier |
                                         | (Classifies defect on RoI crop)    |
                                         +-----------------+------------------+
                                                           |
                                                           v
                                              Defect Type & Severity
```

### Stage 1: Product Category Classifier (Optional / Stub)
- **Role**: On multi-product factory lines where varied items pass under a single inspection camera, Stage 1 identifies the incoming item category (e.g., bottle, capsule, screw).
- **Current State**: STUB ONLY. Initial development targets a single product category at a time (e.g., `bottle`), conditioned via configuration or environment parameters.
- **Future Extension**: Lightweight multi-class classification backbone routing images dynamically to category-specific weights or conditioned embeddings.

### Stage 2: Category-Conditioned One-Class Anomaly Localization (Core)
- **Role**: Detects anomalous regions on nominal items trained under the one-class classification paradigm (trained exclusively on defect-free samples, augmented with synthetic pseudo-anomalies such as CutPaste/DRAEM).
- **Dual-Branch Backbones**:
  - **Local Branch**: CNN Backbone (ResNet-50 or EfficientNet-B4 via `timm`) capturing high-resolution shallow edge and texture discrepancies.
  - **Global Branch**: Swin Transformer (via `timm`) utilizing shifted window self-attention to model long-range structural dependencies and geometric distortions across patch hierarchies.
- **Hierarchical Adaptive Fusion**:
  - Multi-scale intermediate feature maps extracted at 3-4 semantic levels: $\{C_2, C_3, C_4, C_5\}$ and $\{S_2, S_3, S_4, S_5\}$.
  - **Learned Per-Scale Dynamic Gating**: For each scale $i$, a learned spatial/channel gate $\alpha_i(x) \in [0, 1]$ determines whether the local CNN texture or Swin global context dominates:
    $$F_i^{\text{fused}} = \alpha_i \odot F_i^{\text{CNN}} + (1 - \alpha_i) \odot F_i^{\text{Swin}}$$
  - **Top-Down FPN Merge**: Aggregates multi-scale fused features via lateral convolutions and top-down upsampling to generate high-resolution anomaly heatmaps.
- **Localization Head**: Convolutional decoder outputting a pixel-level anomaly segmentation map and an overall anomaly score.

### Stage 3: Defect-Type Sub-Classifier
- **Role**: Triggered only when Stage 2 flags an anomaly above an operational threshold.
- **Mechanism**: Extracts the localized region-of-interest (RoI) bounding box/crop from the defect mask and categorizes the anomaly into specific physical defect typologies (e.g., *broken_large*, *broken_small*, *contamination*, *crack*, *scratch* for bottles).

---

## Explainability & Interpretability Suite

Industrial quality assurance requires trust and auditability. The pipeline provides four distinct, synchronized explainability modalities:

1. **Grad-CAM (CNN Branch)**:
   - Visualizes gradient activations from the convolutional feature maps, highlighting localized surface texture irregularities.
2. **Attention Rollout (ViT Branch)**:
   - Traces Swin self-attention matrices across window layers to show where global structural attention collapsed or shifted.
3. **Fusion Importance (Gate Weights)**:
   - Visualizes the spatial distribution of learned gating weights $\alpha_i(x)$, revealing whether the network relied on local texture or global contextual cues for the verdict.
4. **IAD-R1 Reasoning Explanation (Gemini API)**:
   - Generates natural-language diagnostic reasoning using Google Gemini (Flash / Flash-Lite).
   - Combines predicted defect types, localized bounding box metadata, confidence scores, and visual descriptors into structured defect analysis (cause hypothesis, severity rating, and suggested line action).

---

## System Architecture: Backend & Frontend

- **Backend (FastAPI)**:
  - Serves model inference asynchronously via `/inspect`.
  - Exposes `/history` and `/metrics` routes for inspection analytics and line performance monitoring.
  - Interacts with SQLite/SQLAlchemy for lightweight persistent audit logging.
- **Frontend ("DefectLens" — Vite + React + Tailwind CSS)**:
  - Modern industrial inspection dashboard.
  - Real-time drag-and-drop image upload.
  - Synchronized interactive visualizer: Side-by-side view of Original Image, Binary Mask, Anomaly Heatmap, Grad-CAM, Attention Rollout, Fusion Importance, and Gemini Reasoning cards.
  - Inspection history timeline and aggregate defect statistics.
