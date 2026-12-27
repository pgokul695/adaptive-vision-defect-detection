# Phase 6B — Five-Product Pilot of Hierarchical Adaptive CNN–Transformer Normal-Patch Fusion

## 1. Protocol, Target Reconciliation & Exploratory Disclosure

- **Protocol Lock:** `docs/phase6b/phase6b_protocol.yaml` (`sha256: 9048a552d38c4447d1703b1fcb4f9e64f537850a8133ba4b3caaa06431f1617d`), `docs/phase6b/calibration_and_eval_lock.json`.
- **Exploratory Disclosure:** The 5 products (`screw`, `cable`, `grid`, `capsule`, `wood`) were selected after observing AD1 results in Phases 3D–6A. This is an exploratory single-seed (`42`) pilot, not independent validation.
- **Target Reconciliation (`0.6819` in Phase 6A):** `0.6819` was the unweighted 15-category macro mean of per-category retrospective ROC recalls at `<= 5%` per-category FPR, **not** a pooled ceiling (`P0`'s pooled ROC recall at `<= 5%` pooled FPR is `574 / 1,258 = 0.4563` at `23 / 467 = 0.0493` FPR).

## 2. Paired 4-Scale Architecture & Controls

- **Backbones:** Frozen `resnet50` (`out_indices=(1,2,3,4)`, channels `[256, 512, 1024, 2048]`) + frozen `swin_tiny_patch4_window7_224` (`out_indices=(0,1,2,3)`, channels `[96, 192, 384, 768]`) at `224×224`.
- **Paired Normal Memories (`docs/phase6b/bank_inventory.json`):** `4,096` paired patches per scale (`56×56`, `28×28`, `14×14`, `7×7`) from `P1 train_nominal` using deterministic PCG64 `SeedSequence([42, cat_id, scale])` (`82.71–82.72 MB` per category, `413.56 MB` total). Identical source patch IDs across all arms (`B0–B4`, `B4-mean`, `B4-shuffle`). LOO `train_nominal` squared-distance normalization with self-match exclusion.
- **Joint Distance & Aggregation:** `d = alpha_s * d_cnn_norm + (1 - alpha_s) * d_swin_norm` minimized over the **same** reference patch index; all 4 scales upsampled bilinearly to `224×224` and averaged equally (`0.25 * sum_s`).
- **Gate Training (`B3` & `B4`):** `5` epochs on `train_nominal` + `generate_cutpaste` synthetic anomalies (never real defects), self-matches excluded, FP32 `BCEWithLogitsLoss`. `B3` learned static alphas `[0.1403, 0.1656, 0.2823, 0.2083]` (`395.52 s`); `B4` trained in `391.27 s`.

## 3. Five-Category Results (`test_final`, 437 Anomalous / 162 Normal = 599 Images)

| Arm | Macro Img AUROC | Macro Img AP | Macro Pixel AP | Macro AUPRO@0.30 | Macro AUPRO@0.05 | TP / FP / TN / FN | Pooled Rec / FPR | Macro Rec / FPR |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| `B0_CNN_ONLY_NN` | 0.7690 | 0.8980 | 0.2032 | 0.7992 | 0.3854 | 211 / 22 / 140 / 226 | 0.4828 / 0.1358 | 0.5083 / 0.1196 |
| `B1_SWIN_ONLY_NN` | 0.8345 | 0.9250 | **0.3081** | 0.8665 | **0.5589** | 235 / 20 / 142 / 202 | 0.5378 / 0.1235 | 0.6186 / 0.1645 |
| `B2_FIXED_EQUAL_NN` | 0.8043 | 0.9189 | 0.2720 | 0.8560 | 0.5007 | 240 / 22 / 140 / 197 | 0.5492 / 0.1358 | 0.6083 / 0.1676 |
| `B3_STATIC_LEARNED_NN` | 0.8318 | 0.9268 | 0.3057 | 0.8686 | 0.5455 | **256** / 28 / 134 / 181 | **0.5858** / 0.1728 | **0.6568** / 0.1955 |
| `B4_ADAPTIVE_GATE_NN` | **0.8515** | **0.9328** | 0.2956 | **0.8708** | 0.5424 | 239 / **17** / **145** / 198 | 0.5469 / **0.1049** | 0.6274 / **0.1173** |
| `B4_MEAN_GATE_NN` | 0.8516 | 0.9329 | 0.2956 | 0.8708 | 0.5424 | 239 / 17 / 145 / 198 | 0.5469 / 0.1049 | 0.6274 / 0.1173 |
| `B4_SHUFFLED_GATE_NN` | 0.8516 | 0.9329 | 0.2956 | 0.8708 | 0.5424 | 239 / 17 / 145 / 198 | 0.5469 / 0.1049 | 0.6274 / 0.1173 |

### Per-Category Outcomes (`B0`, `B1`, `B3`, `B4`)

| Category | `n_norm` / `n_anom` | `B0` AUROC / Rec / FPR | `B1` AUROC / Rec / FPR | `B3` AUROC / Rec / FPR | `B4` AUROC / Rec / FPR |
| --- | --- | --- | --- | --- | --- |
| `screw` | 41 / 119 | 0.6536 / 0.345 / 0.122 | 0.6532 / 0.168 / 0.122 | **0.6790** / 0.244 / 0.122 | 0.6645 / 0.235 / 0.122 |
| `cable` | 58 / 92 | 0.7537 / 0.500 / 0.190 | **0.8371** / 0.424 / **0.000** | 0.8296 / 0.511 / 0.121 | 0.8231 / 0.457 / 0.052 |
| `grid` | 21 / 57 | 0.6466 / 0.246 / 0.190 | 0.9591 / 0.947 / 0.238 | 0.9390 / 0.930 / 0.238 | **0.9749** / **0.965** / **0.143** |
| `capsule` | 23 / 109 | 0.7930 / 0.468 / **0.043** | 0.7327 / 0.587 / 0.304 | 0.7192 / 0.633 / 0.391 | **0.8002** / 0.514 / 0.217 |
| `wood` | 19 / 60 | **0.9982** / **0.983** / 0.053 | 0.9904 / 0.967 / 0.158 | 0.9921 / 0.967 / 0.105 | 0.9947 / 0.967 / 0.053 |

## 4. Branch Complementarity & Gate Collapse Analysis (`docs/phase6b/phase6b_complementarity.json`)

- **`B0` vs `B1` (`437` anomalies):** `155` both detected, **`56` CNN-only**, **`80` Swin-only**, `146` both missed. `B4` recovers `16/56` CNN-only and `61/80` Swin-only detections.
- **Why `B4 == B4-mean == B4-shuffle`:** On `val_nominal` across all 5 categories, `B4` saturated its `Sigmoid` gates to **`[0.0, 0.0, 1.0, 0.0]`** (`std = 0.0`), selecting **100% Swin at scales 0, 1, 3 and 100% CNN at scale 2**. Thus `B4`'s improvement over `B3` (`0.8515` vs `0.8318` AUROC; `10.49%` vs `17.28%` pooled FPR) came from discovering a better **static per-scale branch assignment** (`[0, 0, 1, 0]`), **not** from input-dependent gating!
- **Compute & Storage:** Total pilot runtime **`27m25s`** (< 30 GPU-min cap), `69–70 s` eval per arm (`~115 ms/img`), peak host RSS `5,297.07 MB`, peak VRAM `644.08 MB`, bank disk `413.56 MB`. Visual examples saved in `docs/phase6b/figures/branch_fusion_{screw,cable,grid}.png`.

## 5. Direct Answers to the Four Phase 6B Decisions

1. **Does Swin catch meaningful defects the CNN misses?**
   **Yes.** `B1_SWIN_ONLY_NN` beats `B0_CNN_ONLY_NN` by `+0.0655` macro Image AUROC (`0.8345` vs `0.7690`), `+0.1049` pixel AP, and `+0.1735` AUPRO@0.05, catching **`80`** anomalies that `B0` misses (especially on `grid`: `94.7%` vs `24.6%` recall, and `cable`: `0.837` vs `0.754` AUROC). Meanwhile `B0` catches `56` anomalies `B1` misses (`capsule`, `screw` recall).
2. **Does `B4` beat the matched static model, and does disabling adaptation remove the advantage?**
   `B4` beats `B3` on `macro_image_auroc` (`0.8515` vs `0.8318`) and pooled FPR (`10.49%` vs `17.28%`), **but disabling adaptation (`B4_MEAN` and `B4_SHUFFLED`) does NOT remove the advantage** (`0.8516` AUROC, identical `239/17/145/198` confusion counts) because `B4` collapsed to the static binary scale selector `[0, 0, 1, 0]`.
3. **Which products remain below the recall/FPR target, and why?**
   - `screw` (`23.5%` recall @ `12.2%` FPR, `0.6645` AUROC): tiny scratches/thread defects at `224×224` and orientation variation across normal screws.
   - `cable` (`45.7%` recall @ `5.2%` FPR, `0.8231` AUROC): subtle `cable_swap` / `poke_insulation` differences and `4096`-patch bank subsampling at fine scales.
   - `capsule` (`51.4%` recall @ `21.7%` FPR, `0.8002` AUROC): small scratches + `calib_nominal` variance (`n=22`).
   - `grid` (`96.5%` recall @ `14.3%` FPR) and `wood` (`96.7%` recall @ `5.3%` FPR) exceed `90%` recall, though `grid` exceeds `5%` FPR.
4. **Is a three-seed confirmation justified, or is resolution or branch representation the next bottleneck?**
   **A 3-seed confirmation of the current `B4` gate is NOT justified** because `B4` collapsed to static `[0, 0, 1, 0]` (`B4 == B4_MEAN == B4_SHUFFLED`). The next bottleneck is **resolution (`224×224` → `448×448` / `2×2` tiled `224×224`) + larger/coreset normal-patch coverage + preventing sigmoid gate saturation** (e.g. entropy/diversity regularization or spatial patch-level gating) before scaling to 3 seeds or 15 categories.

