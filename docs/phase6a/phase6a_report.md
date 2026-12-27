# Phase 6A — Target Feasibility, Branch Complementarity & Design of Four-Scale Adaptive Normal-Reference Fusion

## 1. Research Targets & Existing Architecture Reconciliation

### 1.1 Existing Architecture Registry (`model/stage2/architectures.py`, `model/fusion/adaptive_fusion.py`)
- **Backbones:**
  - `CNNBackbone`: `resnet50`, `out_indices=(1, 2, 3, 4)` → 4 spatial scales (`56×56`, `28×28`, `14×14`, `7×7`), projected to `fusion_dim=256` via `ScaleProjection` (`1×1 Conv + BN + ReLU`).
  - `ViTBackbone`: `swin_tiny_patch4_window7_224`, `out_indices=(0, 1, 2, 3)` → 4 spatial scales (`56×56`, `28×28`, `14×14`, `7×7`), projected to `256` channels.
- **Fusion Variants (`A0–A8`):**
  - `A0_CNN_ONLY` (ResNet-50 only), `A1_SWIN_ONLY` (Swin-T only), `A2_STATIC_CONCAT` (`Conv2d(512→256, 1×1)`), `A3_FIXED_FUSION` (`0.5*CNN + 0.5*Swin`),
  - **Genuine input-dependent fusion:** `A4_ADAPTIVE_FUSION`, `A5_CATEGORY_GATE`, `A6_FILM`, `A7_CATEGORY_ADAPTER`, `A8_CATEGORY_HEAD` all use `AdaptiveGate` (or `CategoryConditionedGate` in `A5`), which computes a **per-image, per-channel** gate vector `alpha in [0, 1]^{B×256}` at each of the 4 scales from `GAP(cnn_proj) || GAP(vit_proj)` → `2-layer MLP + Sigmoid` (`fused = alpha * cnn_proj + (1 - alpha) * vit_proj`). Spatial variation inside a channel is uniform (not per-pixel).
- **Legacy vs. Strict One-Class:** Legacy `model/checkpoints/` bottle checkpoints (`stage2_finetuned.pt`) have known experimental contamination and remain isolated from all strict one-class (`P1_ONE_CLASS`, `8e12762a4c8f`) runs (`runs/phase3c2/`, `runs/phase3d/`, `runs/phase3f1/`).

### 1.2 Target Feasibility Table (AD1 vs. AD2 Kept Strictly Separate)

| Target | AD1 Best Current (`P0_percat_diag` / `P0_global`) | AD1 `A3_FIXED_FUSION` (3-seed) | AD2 `test_public` `P0` / `A3` (Exploratory) | Feasibility Assessment |
| --- | --- | --- | --- | --- |
| **Macro Image AUROC ≥ 0.90** | **0.9062** (already achieved by `P0`) | 0.8484 | 0.6546 / 0.5849 | **Achieved on AD1 by `P0`**; far below 0.90 on AD2 at `224×224` |
| **Pooled Recall ≥ 0.90 @ Pooled FPR ≤ 0.05** | `P0_global`: `0.5900` rec @ `0.0622` FPR; `P0_percat`: `0.7471` macro rec @ `0.1039` macro FPR; **Descriptive 5% ROC:** `0.6819` | `0.6608` rec @ `0.1356` FPR; **Descriptive 5% ROC:** `0.6642` | `P0` per-cat: `0.2411` @ `0.1135` FPR; `A3`: `0.4402` @ `0.3184` FPR | **Blocked** by both hard-category ranking (`screw`, `grid`, `cable`, `capsule`, `pill`) and threshold calibration |
| **Localization (Corrected Pixel AP / AUPRO)** | `P0`: `0.369` AP / `0.858` AUPRO@0.30 (224×224) | `A3`: `0.4142` AP / `0.5778` ref AUPRO@0.30 | `P0`: `0.1151` AP / `0.1857` AUPRO@0.05; `A3`: `0.0631` / `0.0683` | `P0` leads AUPRO@0.30 & AD2; `A3` leads AD1 Pixel AP |
| **90% Strict Joint Detection+Typing (`≥ 1,106 / 1,228`)** | `594 / 1,228` (`48.37%` Phase 5B live); **OOF typing ceiling:** `762 / 1,228` (`62.05%`) | `P0` det ceiling: `886 / 1,228` (`72.15%`); `A3_s42`: `846 / 1,228` | N/A | **Long-term target:** blocked by **both** detection (`886 < 1,106`) and typing (`762 < 1,106`) |

---

## 2. Where Performance Is Lost on AD1 (`docs/phase6a/per_product_bottlenecks.csv`)

### 2.1 Retrospective Ranking vs. Operating Point (`A0`, `A3`, `A4`, `A6`, `P0`)
- **Macro Summary (`phase6a_summary.json`):**
  - `A0_CNN_ONLY`: `AUROC=0.8475`, `AP=0.9367`, `frozen=0.7269 @ 0.1317 FPR`, `ROC@5%att=0.6688`
  - `A3_FIXED_FUSION`: `AUROC=0.8484`, `AP=0.9334`, `frozen=0.7135 @ 0.1276 FPR`, `ROC@5%att=0.6642`
  - `A4_ADAPTIVE_FUSION`: `AUROC=0.8422`, `AP=0.9304`, `frozen=0.7136 @ 0.1223 FPR`, `ROC@5%att=0.6545`
  - `A6_FILM`: `AUROC=0.8462`, `AP=0.9323`, `frozen=0.7095 @ 0.1291 FPR`, `ROC@5%att=0.6518`
  - `P0_global_frozen`: `AUROC=0.9062`, `AP=0.9555`, `frozen=0.5900 @ 0.0622 FPR`, `ROC@5%att=0.6819`
  - `P0_percat_diag`: `AUROC=0.9062`, `AP=0.9555`, `frozen=0.7471 @ 0.1039 FPR`, `ROC@5%att=0.6819`
  *(All test-derived ROC points are descriptive only, never deployable thresholds; only `transistor` (`n_norm=60`) hits `5.0%` exactly, while `toothbrush` (`n_norm=12`, resolution `0.0833`) cannot attain `<= 5%` non-zero FPR.)*
- **Misses by Defect Size (`1,258` AD1 defects):**
  - `tiny (<0.5% area, n=317)`: `P0` misses `134` (`42.3%`), `A3_s42` misses `197` (`62.1%`)
  - `small (0.5–2%, n=401)`: `P0` misses `116` (`28.9%`), `A3_s42` misses `135` (`33.7%`)
  - `medium (2–10%, n=418)`: `P0` misses `83` (`19.9%`), `A3_s42` misses `53` (`12.7%`)
  - `large (>=10%, n=122)`: `P0` misses `11` (`9.0%`), `A3_s42` misses `1` (`0.8%`)
- **Top Missed Defect Types (`P0` vs `A3_s42`):** `screw:manipulated_front` (`21/24` vs `24/24`), `pill:crack` (`20/26` vs `22/26`), `screw:thread_side` (`20/23` vs `22/23`), `screw:thread_top` (`19/23` vs `21/23`), whereas `cable:cable_swap` (`12/12` `P0` misses vs `4/12` `A3` misses!) and `cable:poke_insulation` (`10/10` `P0` misses vs `1/10` `A3` misses!) are caught by `A3` but missed by `P0`.

---

## 3. Branch Complementarity & Gate Behavior

- **Checkpoint Inventory:**
  - `runs/phase3c2/matrix/`: 15-category checkpoints for `A0_CNN_ONLY`, `A3_FIXED_FUSION`, `A4_ADAPTIVE_FUSION`, `A6_FILM` × seeds `42, 123, 456` (`12` runs).
  - `runs/phase3c1/matrix/`: 5-category pilot checkpoints for `A3`, `A6`, `A7` × seeds `42, 123, 456`.
  - `A1_SWIN_ONLY`: only trained in the 5-category synthetic pilot (`runs/phase3/`), **unavailable** on the 15-category real-defect benchmark.
- **Paired Branch Errors (`1,258` AD1 anomalies, seed 42):**
  - `A0 vs A3`: `789` both correct, `47` `A0`-only, `83` `A3`-only, `339` both wrong.
  - `A0 vs A4`: `782` both correct, `54` `A0`-only, `76` `A4`-only, `346` both wrong.
  - Complementarity is strongest across methods/categories: `A3` dominates `P0` on `grid` (`0.8850` vs `0.7402` AUROC), `tile` (`0.9965` vs `0.9437`), and `cable` structural swaps, while `P0` dominates `A3` on `screw` (`0.7713` vs `0.2273`), `wood` (`0.9956` vs `0.7749`), and `capsule` (`0.8089` vs `0.6901`).
- **Adaptive Gate Behavior on Disjoint `P1 val_nominal` (`362` images):**
  - `A4_ADAPTIVE_FUSION` gate `alpha` (CNN weight) shows a physically sensible scale hierarchy: `scale_0 (56×56) = 0.6494` → `scale_1 (28×28) = 0.5048` → `scale_2 (14×14) = 0.4505` → `scale_3 (7×7) = 0.4089` (`A6_FILM` is nearly identical: `0.6510 → 0.5020 → 0.4502 → 0.4086`).
  - **Limitation:** `mean_channel_std_across_images` is only `0.0140–0.0274`, and `20.1%` of `scale_0` channels saturate `> 0.95`. Thus, under synthetic-anomaly BCE training, `AdaptiveGate` learns a nearly static per-channel prior rather than genuinely input-adaptive weighting!

---

## 4. Proposed Phase 6B Architecture: Four-Scale Adaptive Normal-Reference Fusion

```mermaid
flowchart LR
  I["Input Image (224x224 or 448x448 / 2x2x224)"] --> C["Frozen ResNet-50 (Scales 1..4)"]
  I --> V["Frozen Swin-Tiny (Scales 0..3)"]
  C --> PC["1x1 Proj + L2-Norm"]
  V --> PV["1x1 Proj + L2-Norm"]
  PC --> DC["Per-Scale CNN 1-NN Distance Map D_cnn(s)"]
  PV --> DV["Per-Scale Swin 1-NN Distance Map D_swin(s)"]
  DC --> ZC["Train-Normal Z-Score (LOO on train_nominal)"]
  DV --> ZV["Train-Normal Z-Score (LOO on train_nominal)"]
  PC --> G["Per-Scale AdaptiveGate alpha_s(GAP_c, GAP_v)"]
  PV --> G
  ZC --> F["Fused Scale Map: alpha_s * Z_cnn(s) + (1 - alpha_s) * Z_swin(s)"]
  ZV --> F
  G --> F
  F --> M["4-Scale Upsampled Anomaly Map + Max/Top-k Score"]
```

- **Key Design Choices:**
  1. **Four-Scale Normal-Patch Evidence:** Maintain frozen category-specific normal-patch banks at each of the 4 aligned scales (`56×56`, `28×28`, `14×14`, `7×7`, subsampled to a fixed memory budget) for **both** ResNet-50 and Swin-Tiny.
  2. **Leave-One-Out (LOO) Training Distance Normalization:** To prevent a training patch from matching itself when generating normal-distance training features, compute `D_cnn(s)` and `D_swin(s)` on `train_nominal` by excluding the image's own patches from the bank, and standardize per-scale distances using `train_nominal` mean/std (keeping `calib_nominal` strictly out of representation fitting).
  3. **Gate Learning Signal:** Train lightweight per-scale `AdaptiveGate` MLPs (`alpha_s in [0, 1]`) on `train_nominal` + synthetic anomalies (or pseudo-anomalous normal-patch perturbations) over the normalized multi-scale distance maps `Z_cnn(s), Z_swin(s)` so gates directly optimize normal-vs-anomalous separation rather than raw decoder pixels.
  4. **Resolution Feasibility (`224×224` vs `448×448` on 15 `train_nominal` images):** `224×224` (`28×28` = `784` patches) takes `36.33 ms/img` (`79.32 MB` VRAM); `448×448` (`56×56` = `3,136` patches) takes `39.63 ms/img` (`138.31 MB` VRAM) and preserves `4×` more pixels on `4×4` tiny defects at `1024×1024`. For Swin-Tiny (`window7_224`), `2×2` tiling at `224×224` preserves exact pretrained window geometry without interpolating positional biases.

---

## 5. Controlled Ablation Matrix & Explainability Plan

| Variant | Backbone(s) | Normal-Patch Scoring | Weighting | Isolates |
| --- | --- | --- | --- | --- |
| **B0_CNN_NN** | ResNet-50 | 4-scale 1-NN | CNN only (`alpha=1`) | CNN normal-patch baseline |
| **B1_SWIN_NN** | Swin-Tiny | 4-scale 1-NN | Swin only (`alpha=0`) | Independent Swin normal-patch baseline |
| **B2_FIXED_EQ** | ResNet-50 + Swin-T | 4-scale 1-NN | Fixed `0.5 / 0.5` | Dual-branch gain without learned weights |
| **B3_STATIC_DEV** | ResNet-50 + Swin-T | 4-scale 1-NN | Dev-selected static `w_s` | Static per-scale weighting |
| **B4_ADAPTIVE** | ResNet-50 + Swin-T | 4-scale 1-NN | Learned `AdaptiveGate(x)` | Input-dependent adaptive fusion |
| **B4_MEAN_GATE / SHUFFLED** | ResNet-50 + Swin-T | 4-scale 1-NN | Gates replaced by `train_nominal` mean or shuffled across inputs | Causal proof that input-specific `alpha(x)` drives gains |

- **Explainability Plan:** Grad-CAM on ResNet-50 scales, Swin-Tiny attention/token-norm attribution on the winning scale, per-scale `alpha_s` branch-importance bars, branch-intervention checks (`alpha_s=1` vs `0` vs `alpha_s(x)`), and template/VLM natural-language summaries grounded strictly in `alpha_s`, `Z_cnn(s)`, `Z_swin(s)`, and spatial coordinates.
- **Unexposed Final Evaluation Source:** Because AD1 and AD2 `test_public` have already been observed, a genuinely unexposed final evaluation requires either MVTec AD2 `test_private` (single-shot locked submission) or a newly collected/unexposed external industrial benchmark (e.g. VisA or MVTec LOCO AD) held out from all Phase 6A/6B design decisions.

---

## 6. Compute Estimate & Smallest Informative Pilot

- **Smallest Informative Pilot:** Run `B0_CNN_NN`, `B1_SWIN_NN`, `B2_FIXED_EQ`, and `B4_ADAPTIVE` at `224×224` on the **5 hardest/most complementary AD1 categories** (`screw`, `cable`, `grid`, `capsule`, `wood`) using `P1 train_nominal` + `val_nominal` only (`~15–20` GPU minutes on GTX 1650, `< 1.5 GB` VRAM, `< 500 MB` disk).

---

## 7. Direct Answers to the 4 Phase 6A Questions

1. **Is the 90% operating target blocked mainly by ranking, calibration, resolution, classification, or more than one?**
   **More than one — all four contribute.** `P0` already reaches `0.9062` macro Image AUROC on AD1, but `90%` recall at `<= 5%` FPR is blocked by (a) **within-category ranking** on `screw`/`grid`/`capsule`/`cable` (`0.6819` descriptive ROC recall at `<= 5%` FPR), (b) **threshold calibration** (`0.5900` global vs `0.7471` per-cat at `0.1039` FPR), (c) **224×224 resolution** (`42.3%` miss rate on tiny `<0.5%` defects), and (d) **defect classification** (`762 / 1,228` = `62.05%` even with a perfect gate, far below `1,106 / 1,228`).
2. **What evidence suggests that CNN and Transformer features complement each other, and what is still unknown?**
   On AD1, `A0` vs `A3` shows `47` `A0`-only and `83` `A3`-only anomaly detections; `A3` beats `P0` on `grid` (`0.885` vs `0.740` AUROC), `tile` (`0.997` vs `0.944`), and `cable_swap`/`poke_insulation`, while `P0` beats `A3` on `screw` (`0.771` vs `0.227`), `wood` (`0.996` vs `0.775`), and tiny defects. **Still unknown:** standalone 15-category Swin-only (`A1_SWIN_ONLY` / `B1_SWIN_NN`) real-defect performance, since `A1` was never run on the 15-category benchmark.
3. **How will we demonstrate that adaptive weights change the outcome?**
   By running the matched intervention controls `B4_MEAN_GATE` (gates replaced by `train_nominal` channel means) and `B4_SHUFFLED` (gates permuted across inputs) while holding all other weights and banks fixed, and requiring `B4_ADAPTIVE` to beat `B2_FIXED_EQ`, `B3_STATIC_DEV`, `B4_MEAN_GATE`, and `B4_SHUFFLED` on disjoint validation/test splits.
4. **What should we actually train first, and how long will it take?**
   First build the 4-scale `B0_CNN_NN`, `B1_SWIN_NN`, and `B2_FIXED_EQ` normal-patch baselines (zero training, bank construction + LOO normalization only) and train `B4_ADAPTIVE`'s lightweight per-scale gates on the 5-category complementary pilot (`screw`, `cable`, `grid`, `capsule`, `wood`) at `224×224` — estimated **`~15–20` GPU minutes** on the local GTX 1650.

