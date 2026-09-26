# Dataset & Evaluation Protocol Specification

## Overview

The Adaptive Vision Defect Detection project benchmarks on two industrial surface defect detection datasets:
1. **MVTec Anomaly Detection (MVTec AD)**
2. **MVTec AD 2**

Both datasets simulate real-world manufacturing line quality inspection scenarios under the **one-class anomaly detection** paradigm.

---

## Dataset Categories

### 1. MVTec AD (15 Categories)

- **Objects (10)**:
  - `bottle` *(Default target for initial phase)*
  - `cable`
  - `capsule`
  - `hazelnut`
  - `metal_nut`
  - `pill`
  - `screw`
  - `toothbrush`
  - `transistor`
  - `zipper`

- **Textures (5)**:
  - `carpet`
  - `grid`
  - `leather`
  - `tile`
  - `wood`

### 2. MVTec AD 2 (8 Categories)

- `can`
- `fabric`
- `fruit_jelly`
- `rice`
- `sheet_metal`
- `vial`
- `wallplugs`
- `walnuts`

---

## Environment Variables Configuration

The dataset archives and directories are large and machine-specific. Under no circumstances should absolute local paths or data directories be committed to version control.

Configure the paths via `.env` in the project root:

```bash
# Path to extracted MVTec AD root (containing bottle/, cable/, etc.)
MVTEC_AD_ROOT=/path/to/mvtec_anomaly_detection

# Path to extracted MVTec AD 2 root (containing can/, fabric/, etc.)
MVTEC_AD2_ROOT=/path/to/mvtec_ad_2

# Active target product category for training and inference
PRODUCT_CATEGORY=bottle
```

---

## One-Class Anomaly Detection Protocol

### 1. Unsupervised / One-Class Setup
- **Strict Nominal Training**: The training set $\mathcal{D}_{\text{train}}$ contains exclusively defect-free ("good") images. The model never observes real anomalies or defect labels during backbone feature learning or localization pretraining.
- **Test Evaluation**: The evaluation set $\mathcal{D}_{\text{test}}$ includes both nominal items and diverse unseen defect typologies (e.g. for `bottle`: *broken_large*, *broken_small*, *contamination*, *crack*, *scratch*) alongside ground truth binary defect masks.

### 2. Pseudo-Defect Generation
To supervise the localization decoder without exposing the network to real defect distributions:
- On-the-fly synthetic defect generation (CutPaste / DRAEM-style methods) generates pseudo-anomalous patches using Perlin noise masks, color jittering, and patch permutations on nominal training images.
- A binary pseudo-ground-truth mask is simultaneously generated to supervise the pixel-level anomaly localization head with Focal Loss and L1/SSIM reconstruction loss.

### 3. Key Evaluation Metrics
- **Image-level AUROC**: Area Under the Receiver Operating Characteristic curve for classifying whole images as nominal vs. defective.
- **Pixel-level AUROC**: Pixel-wise anomaly localization accuracy across full test images.
- **PRO (Per-Region Overlap)**: Evaluates anomaly localization with equal weight per connected anomaly component, up to an average false-positive rate of 0.3.
- **F1-max / Precision-Recall AUCPR**: Optimal threshold localization scores.
