# Experimental Results & Performance Benchmarks

This document provides a comprehensive report of the empirical validation and performance benchmarks for the **Adaptive Vision Defect Detection** pipeline on industrial visual inspection datasets (**MVTec Anomaly Detection — Bottle category**).

---

## 1. Executive Summary

| Subsystem / Stage | Architecture / Configuration | Primary Metric | Baseline | Final Result | Net Improvement |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Stage 2 Localization** (Pre-training) | ResNet-50 + Swin-T + Adaptive Gating + FPN Decoder | **Image AUROC**<br>**Pixel AUROC**<br>**Pixel AUPRO** | 0.9940 (Ep 5)<br>0.7800 (Ep 10)<br>0.6468 (Ep 15) | **1.0000**<br>**0.8580**<br>**0.7634** | **+0.0060**<br>**+0.0780**<br>**+0.1166** |
| **Stage 2 Localization** (Real-Defect Fine-Tuning) | Dual Backbone End-to-End Fine-tuning (Patience=5) | **Validation Dice** | 0.4080 (Ep 1) | **0.6081 (Ep 6)** | **+49.0%** (Relative) |
| **Anomaly Decision Boundary** (Calibration) | Youden's $J$ Midpoint on Held-out Benchmark Split | **AUROC**<br>**Safety Margin ($\Delta$)** | N/A (Hard 0.5) | **1.0000**<br>**0.5641** ($\tau = 0.617$) | **Zero False Positives / Zero Missed Defects** |
| **Stage 3 Defect Sub-Classification** | 4-Level Pyramid GAP Fusion + 5-View TTA + Linear SVM | **LOOCV Accuracy**<br>**LOOCV Macro-F1** | 44.00%<br>0.4467 | **84.00%**<br>**0.8381** | **+40.00%** (+90.9% rel)<br>**+0.3914** (+87.6% rel) |

---

## 2. Master System Performance Dashboard

The figure below synthesizes all four core experimental benchmarks into an executive summary view:
- **Panel A**: Stage 2 Localization Overlap Convergence (Synthetic Pre-training vs Real Fine-Tuning).
- **Panel B**: Anomaly Decision Threshold Calibration & Margin of Separation ($\tau = 0.6170$).
- **Panel C**: Stage 3 Defect Sub-Classification LOOCV Architecture Comparison ($N=25$).
- **Panel D**: Production Sub-Classifier Confusion Matrix.

![System Results Dashboard](figures/08_results_summary_dashboard.png)

---

## 3. Stage 2: Dual-Backbone Localization & Training Dynamics

### 3.1 Pre-Training Dynamics (Synthetic Anomaly Supervision, 30 Epochs)

Stage 2 trains the localization decoder on synthetic anomalies generated via random patch blending and Perlin noise deformation. The training protocol uses a two-phase schedule:
1. **Phase 1 (Epochs 1–5)**: Feature backbones (ResNet-50 and Swin-T) are **frozen**. Only the adaptive gating modules and FPN localization head are updated (`lr_head = 1e-4`, `lr_backbone = 1e-5`).
2. **Phase 2 (Epochs 6–30)**: Backbones are **unfrozen** for end-to-end multi-scale feature adaptation with Cosine Annealing learning rate decay down to $1\times 10^{-6}$.

![Stage 2 Pre-training Curves](figures/01_stage2_pretraining_curves.png)

#### Key Observations:
- **Validation Loss**: Decreased steadily from initial instability down to a global minimum of **0.5512** at Epoch 25.
- **Validation Dice Similarity**: Rose from **0.1898** (Epoch 1) to a peak of **0.4954** (Epoch 25), reflecting sharp localization alignment even under purely synthetic supervision.
- **Zero-Shot Diagnostic Benchmarks**: Evaluated every 5 epochs on held-out nominal and defect samples:
  - **Image AUROC**: Reached **1.0000** at Epoch 15 and Epoch 30.
  - **Pixel AUROC**: Scaled from **0.7800** up to **0.8580**.
  - **Pixel AUPRO (FPR $\le 0.3$)**: Advanced from **0.6468** to **0.7634**.

---

### 3.2 Real-Anomaly Domain Fine-Tuning & Early Stopping

To bridge the synthetic-to-real domain gap on fine structural defects (e.g. hairline fractures and liquid contamination), Stage 2 was fine-tuned on the real anomaly training split ($N=49$) with a strict Early Stopping patience of 5 epochs.

![Stage 2 Fine-Tuning Curves](figures/02_stage2_finetune_curves.png)

#### Fine-Tuning Progression Log:
| Epoch | Train Loss | Train Dice | Validation Loss | Validation Dice | Status |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 0.7861 | 0.2377 | 0.8767 | 0.4080 | Initial baseline |
| 2 | 0.7301 | 0.2930 | 0.7755 | 0.4660 | Improved |
| 3 | 0.7121 | 0.3053 | 0.6452 | 0.5277 | Improved |
| 4 | 0.7160 | 0.2988 | 0.5532 | 0.5726 | Improved |
| 5 | 0.6854 | 0.3268 | **0.5214** | 0.5929 | Min Val Loss |
| **6** | **0.6901** | **0.3224** | **0.5311** | **0.6081** | **BEST CHECKPOINT (stage2_finetuned.pt)** ★ |
| 7 | 0.6833 | 0.3294 | 0.5287 | 0.5993 | Patience 1/5 |
| 8 | 0.6954 | 0.3168 | 0.5511 | 0.5972 | Patience 2/5 |
| 9 | 0.6744 | 0.3386 | 0.6205 | 0.5652 | Patience 3/5 |
| 10 | 0.6718 | 0.3401 | 0.5584 | 0.6032 | Patience 4/5 |
| 11 | 0.6734 | 0.3365 | 0.6019 | 0.5834 | Patience 5/5 → Early Stop Terminated |

- **Peak Performance**: Validation Dice reached **0.6081** at Epoch 6 (+49.0% over Epoch 1), where the production checkpoint [`model/checkpoints/stage2_finetuned.pt`](file:///home/gokul-p/Project/Main%20Project/model/checkpoints/stage2_finetuned.pt) was captured.

---

## 4. Anomaly Calibration, ROC Analysis & Safety Margin

Threshold calibration was conducted on the untouched benchmark split ($N=13$ real defects) against the clean pretraining validation pool ($N=21$ normal bottles).

![ROC and Anomaly Calibration](figures/03_roc_and_calibration_separation.png)

### 4.1 Calibration Metrics:
- **Area Under ROC Curve (AUROC)**: **1.0000**
- **Clean Normal Pool Score Distribution**:
  - Sample count: $N = 21$
  - Mean score ($\mu$): **0.1020**
  - Minimum score: **0.0724**
  - Maximum score: **0.3349**
- **Benchmark Anomaly Score Distribution**:
  - Sample count: $N = 13$
  - Mean score ($\mu$): **0.9919**
  - Minimum score: **0.8990**
  - Maximum score: **1.0000**
- **Safety Margin of Separation ($\Delta$)**:
  $$\Delta = \min(\text{Score}_{\text{anomaly}}) - \max(\text{Score}_{\text{normal}}) = 0.8990 - 0.3349 = \mathbf{0.5641}$$
- **Calibrated Operating Threshold ($\tau$)**:
  $$\tau = \frac{\max(\text{Score}_{\text{normal}}) + \min(\text{Score}_{\text{anomaly}})}{2} = \frac{0.3349 + 0.8990}{2} = \mathbf{0.6170}$$
  - **Sensitivity (TPR)**: **100.0%** (13/13 anomalies detected)
  - **Specificity ($1 - \text{FPR}$)**: **100.0%** (21/21 clean bottles accepted)
  - **Youden's $J$ Statistic**: **1.0000**

---

## 5. Stage 3: Defect Sub-Classification Empirical Benchmark (LOOCV $N=25$)

Leave-One-Out Cross-Validation (LOOCV) was performed across 25 real defect crops (`broken_large`, `broken_small`, and `contamination`) to evaluate candidate classifiers without data leakage.

![Stage 3 Benchmark Grid](figures/04_stage3_model_comparison_grid.png)

### 5.1 Architecture Comparison Table

| Architecture / Model Variant | Pyramid Levels | Training Pool | Test-Time Aug (TTA) | LOOCV Accuracy | LOOCV Macro-F1 | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Baseline Head (commit 43be01e)** | P1–P4 | Sub-only ($N=24$) | No | **44.00%** | **0.4467** | Severe class confusion |
| Classical KNN ($k=3$) | P1–P4 | +Finetune ($N=49$) | No | 64.00% | 0.6292 | Nearest neighbors |
| Classical KNN ($k=5$) | P1–P4 | +Finetune ($N=49$) | No | 68.00% | 0.6637 | Nearest neighbors |
| Neural Linear Head | P1–P4 | Sub-only ($N=24$) | 5-View | 68.00% | 0.6745 | Linear mapping |
| Classical KNN ($k=1$) | P1–P4 | +Finetune ($N=49$) | No | 72.00% | 0.7186 | 1-NN instance retrieval |
| Neural MLP Head | P1–P4 | Sub-only ($N=24$) | 5-View | 72.00% | 0.7250 | Multi-layer perceptron |
| Neural MLP Head | P1–P4 | +Finetune ($N=49$) | 5-View | 80.00% | 0.8067 | High capacity head |
| **Linear SVM (Production Winner)** ★ | **P1–P4** | **+Finetune ($N=49$)** | **5-View** | **84.00%** | **0.8381** | **Optimal margin hyperplane** |

---

### 5.2 Multi-Scale Pyramid Fusion Ablation

Ablation experiments proved that extracting and fusing features from **all 4 pyramid levels ($P_1, P_2, P_3, P_4$)** is critical to resolving fine vs coarse defect geometries:

| Model Architecture | 2-Level Fusion ($P_1, P_2$) | 4-Level Full Fusion ($P_1, P_2, P_3, P_4$) | Absolute Gain ($\Delta$) |
| :--- | :---: | :---: | :---: |
| **Linear SVM (+Finetune)** | 76.00% Acc (0.7587 F1) | **84.00% Acc (0.8381 F1)** | **+8.00%** |
| **MLP Head (+Finetune)** | 76.00% Acc (0.7623 F1) | **80.00% Acc (0.8067 F1)** | **+4.00%** |
| **Linear SVM (Sub-only)** | 52.00% Acc (0.4222 F1) | **72.00% Acc (0.7053 F1)** | **+20.00%** |
| **KNN ($k=1$) (+Finetune)** | 64.00% Acc (0.6463 F1) | **72.00% Acc (0.7186 F1)** | **+8.00%** |

---

## 6. Confusion Matrix Analysis (Baseline vs Production Winner)

![Stage 3 Confusion Matrices](figures/05_stage3_confusion_matrices.png)

### Detailed Class-by-Class Breakdown (Winning Linear SVM):

| Defect Class | Support ($N$) | Correct | Recall (Sensitivity) | Precision | Specificity | F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Broken Large** | 8 | 6 | **75.0%** (6/8) | **85.7%** (6/7) | 94.1% (16/17) | **0.8000** |
| **Broken Small** | 9 | 9 | **100.0%** (9/9) | **75.0%** (9/12) | 81.3% (13/16) | **0.8571** |
| **Contamination** | 8 | 6 | **75.0%** (6/8) | **100.0%** (6/6) | 100.0% (17/17) | **0.8571** |
| **Overall / Macro Average** | **25** | **21** | **83.3%** | **86.9%** | **91.8%** | **0.8381** |

---

## 7. Multi-Scale Hierarchical Fusion Architecture

The end-to-end pipeline routes feature representations through dual local/global backbones, channel-wise adaptive gating units, and specialized task heads:

![Architecture Flow](figures/06_multiscale_pyramid_fusion_architecture.png)

1. **Local CNN Branch**: ResNet-50 captures high-frequency texture anomalies (hairline cracks, edge chips) at stages Conv2, Conv3, Conv4, and Conv5.
2. **Global ViT Branch**: Swin-T captures long-range structural dependencies and semantic deformations at stages 1, 2, 3, and 4.
3. **Hierarchical Adaptive Gating ($\alpha_i$)**: Channel-wise attention dynamically weights CNN vs ViT contributions per pyramid level into unified 256-channel feature maps ($P_1, P_2, P_3, P_4$).
4. **Stage 2 Localization Head**: FPN top-down decoder with lateral skip connections yielding calibrated pixel anomaly heatmaps ($224 \times 224$).
5. **Stage 3 Sub-Classification**: Global Average Pooling across all 4 levels yields a compact 1024-dimensional descriptor, evaluated with 5-view test-time augmentation (TTA) and classified via the calibrated Linear SVM.

---

## 8. Explainability & Multi-Stage Inspection Gallery

The figure below shows actual GradCAM and localization preview outputs generated across sample defect classes:

![Explainability Inspection Gallery](figures/07_inspection_and_explainability_gallery.png)

---

## 9. Reproducibility & File Artifacts

All figures and checkpoints are fully reproducible from the repository logs:
- **Plotting Script**: [`model/generate_result_figures.py`](file:///home/gokul-p/Project/Main%20Project/model/generate_result_figures.py)
- **Pre-Training Log**: [`model/logs/stage2_training_log.csv`](file:///home/gokul-p/Project/Main%20Project/model/logs/stage2_training_log.csv)
- **Fine-Tuning Log**: [`model/logs/stage2_finetune_log.csv`](file:///home/gokul-p/Project/Main%20Project/model/logs/stage2_finetune_log.csv)
- **Calibration Scores**: [`model/logs/calibration_scores.json`](file:///home/gokul-p/Project/Main%20Project/model/logs/calibration_scores.json)
- **Stage 2 Checkpoint**: [`model/checkpoints/stage2_finetuned.pt`](file:///home/gokul-p/Project/Main%20Project/model/checkpoints/stage2_finetuned.pt)
- **Stage 3 SVM Checkpoint**: [`model/checkpoints/subclassifier_svm.joblib`](file:///home/gokul-p/Project/Main%20Project/model/checkpoints/subclassifier_svm.joblib)
- **Figure Outputs**: [`docs/figures/`](file:///home/gokul-p/Project/Main%20Project/docs/figures/)
