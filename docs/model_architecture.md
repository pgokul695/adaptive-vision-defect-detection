# Model Architecture & Mathematical Formulation

This document specifies the exact frozen architecture of the **DefectLens `S0_58` detector**, the **`Q2_EQUAL_STATIC` localization reference**, the **`F2` defect-typing research model**, and the **negative adaptive-gate findings** that shaped the final system.

---

## 1. `S0_58` Frozen CNN–DINOv2 Detector

![S0_58 Architecture](assets/s058_architecture.svg)

### 1.1 Dual-Backbone Multi-Scale Feature Extraction

Given an RGB input resized/cropped to **`448 × 448`**, `S0_58` extracts four frozen feature maps (no fine-tuning):

| Scale | Backbone | Layer / Block | Role |
| :---: | :--- | :--- | :--- |
| **0** | WideResNet-50-2 (ImageNet-1K) | `layer1` | Fine local edge & texture cues |
| **1** | WideResNet-50-2 (ImageNet-1K) | `layer2` | Mid-level structural motifs |
| **2** | DINOv2 ViT-S/14 (non-register) | Block `5` (0-indexed) | Mid-resolution semantic/structural ViT tokens |
| **3** | DINOv2 ViT-S/14 (non-register) | Block `11` (0-indexed) | Global-context semantic ViT tokens |

> **Why DINOv2 replaced Swin-T at scales 2–3:** In Phase 8E/8G, replacing Swin-T with frozen DINOv2 ViT-S/14 raised macro image AUROC on `dev_5` from `0.9204` (`N2_G0_S1`) to `0.9803` (`G3_J3`).

### 1.2 Memory-Bank k-NN Scoring & `N2` Normal-Only Standardization

For each product $p \in \mathcal{P}_{14}$ and scale $s \in \{0, 1, 2, 3\}$:

1. **Reference Bank:** An FP32 coreset memory bank $\mathcal{B}_{p,s}$ (`16,384` references at scales `0–2`, `4,900` at scale `3`, built from `train_nominal` only with calibration normals strictly excluded).
2. **Patch Nearest-Neighbor Distance:** At each spatial location $(u, v)$, compute the L2 nearest-neighbor distance $d_{p,s}(u, v)$ to $\mathcal{B}_{p,s}$ (via the historical FP16 query-feature round trip preserved in `S058Adapter`), upsampled bilinearly to `448 × 448`.
3. **`N2` Normal-Only Standardization:** Using held-out nominal statistics $(\mu_{p,s}, \sigma_{p,s})$ fitted with source-level exclusion:
   $$\tilde{d}_{p,s}(u, v) = \frac{d_{p,s}(u, v) - \mu_{p,s}}{\sigma_{p,s}}$$
4. **Fixed Scale Fusion:** The 4 standardized scale maps are combined with fixed equal weighting across scales into a single `448 × 448` anomaly map $M(u, v)$.

### 1.3 `S1` Top-1% Image-Score Pooling & Rank-58/59 Threshold

- **Image Anomaly Score:** Mean of the top $k = 2{,}008$ (`1%` of `448 × 448 = 200,704` pixels) values of $M(u, v)$:
  $$S_{\text{img}}(x) = \frac{1}{2008} \sum_{i=1}^{2008} M_{(i)}(x)$$
- **Calibration Rule (`C1` Rank 58/59):** For each product $p$, `59` held-out `calib_nominal` images are scored; the threshold $\tau_p$ is the **58th ascending score**, applied with strict inequality:
  $$\hat{y}(x) = \mathbb{I}\!\left[S_{\text{img}}(x) > \tau_p\right]$$

---

## 2. `Q2_EQUAL_STATIC` Multi-Resolution Localization Reference

On `dev_5` (`Phase 8P`–`8Q.2`), combining the full-image `A_448` map with an overlapping `3 × 3` tiled `C_OVERLAP_896` (`448 × 448` tiles, stride `224` over `896 × 896`) via equal blend (`Q2_EQUAL_STATIC`) improved native per-defective-image Pixel AP on the `403` `A`-detected defects from `0.7296` (`Q0`) to **`0.786025`** (`Q2`), and **`0.771985`** across all `437` defects (Native Pixel AP `0.6737`, AUPRO@0.05 `0.8778`). Because `C_OVERLAP_896` adds `9×` tile cost, `Q2` is retained as the localization reference rather than deployed in the real-time `v3` detector.

---

## 3. Adaptive Gate Ablation Findings (Why Fixed Fusion Won)

Multiple adaptive-gating mechanisms were tested under matched protocols:
- **Phase 8B.2 (`D_RELIABILITY_BALANCED` vs `D_MEAN_S2` on `dev_5`):** Adaptive weighting underperformed matched mean fusion on mean per-image native Pixel AP (`-0.013660`, 95% CI `[-0.019807, -0.007775]`).
- **Phase 8H (`G2` spatial adaptive CNN–DINOv2 gate):** Failed advancement (`397/437` TP, `23/162` FP vs `G3` fixed `399/437` TP, `19/162` FP).
- **Phase 8K (`VisA` sealed external test):** `ADAPTIVE_SPATIAL` (`0.9163` Macro AUROC) underperformed `G3_J3` (`0.9286`) and `ADAPTIVE_SHUFFLED` (`0.9222`), failing to show spatial-adaptation transfer.
- **Phase 8Q.2 (`Q6` multi-resolution gate at `T=2`):** Did not outperform `Q2_EQUAL_STATIC`.

---

## 4. `F2` Defect-Typing Research Model (Offline Only)

In `Phase 9F`–`9G`, a 5-fold group-disjoint out-of-fold classifier (`F2`: `S0_58`-guided crop + full-image features) improved joint defect typing across `1,228` eligible defects from `736` (`F0`) to **`871/1,228` (`70.93%`**, `74.32%` conditional on correctly routed alarms, `+10.99 pp` over `F0`). However, nested CV margin-based selective abstention (`Phase 9G`) achieved **`273/317` (`86.12%`)** accuracy at `317/1,189` (`26.66%`) coverage—below the predeclared `>=90%` accuracy at `>=50%` coverage gate—so `typing_status` remains **`"not_run"`** in production.
