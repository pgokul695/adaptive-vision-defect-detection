# Phase 3F.1 Report — PatchCore-Inspired ResNet-50 1-NN Baseline (Exploratory AD1)

## 1. Protocol v2 & Backbone Parity
- Preserved `docs/phase3e1/phase3f_protocol.yaml` (`454cca85...`) and `phase3f_protocol_lock.json` (`2c5c8efa...`) untouched; froze `docs/phase3f1/phase3f1_protocol_v2.yaml` (`sha256: 96c897096e2f82aecd190e6e777f9d0135187d4110b889d4f52ce9bd7481021e`).
- Verified `CNNBackbone("resnet50", pretrained=True, out_indices=(2, 3))` (`timm/resnet50.a1_in1k`, `timm==1.0.28`) has **`max_abs_diff == 0.0`** across all `258` parameter & BatchNorm buffer tensors vs archived `A0` and `A3` checkpoints.

## 2. GTX 1650 Profiling & Resource Usage
- **Total Runtime (Profile + 15 Banks + Calib + 1,725 Eval)**: **`5.28 min`** (projected `5.69 min`; well within `30.0 min` cap).
- **Bank Storage (`15` categories, `10%` uniform FP32)**: **`1,361.9 MB` (`1.33 GB`)** total across `runs/phase3f1/banks/` (min `toothbrush` `22.1 MB`, max `hazelnut` `144.0 MB`).
- **Peak VRAM / Host RAM**: `486.38 MB` peak GPU VRAM, `4,770.61 MB` host max RSS.
- **Latency**: `B=1` resident (`hazelnut`): `73.54 ms` mean (`75.49 ms` P95); `B=8` per-image: `42.01 ms`; category bank switch: `49.01 ms`.

## 3. Exploratory AD1 Results (`P0_PATCH_NN` vs Archived `A3` & `A0`)
| Model | Macro Pixel AP | Macro AUPRO@0.30 | Macro AUPRO@0.05 | Macro Img AUROC | Pooled Recall | Pooled FPR | Macro FPR | TP / FP / TN / FN |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `A0_CNN_ONLY` (3-seed mean) | `0.4046` | `0.5661` | `0.3353` | `0.8475` | `0.6746` | `0.1363` | `0.1317` | — |
| `A3_FIXED_FUSION` (3-seed mean) | `0.4142` | `0.5778` | `0.3416` | `0.8484` | `0.6608` | `0.1356` | `0.1276` | — |
| **`P0_PATCH_NN` (max score)** | **`0.4740`** | **`0.8976`** | **`0.6363`** | **`0.9062`** | `0.5254` | **`0.0835`** | **`0.0622`** | `661 / 39 / 428 / 597` |
| `P0_PATCH_NN` (diag top-1%) | — | — | — | `0.9371` | `0.5477` | `0.1113` | — | — |

- **Screening Criteria vs Unrounded `A3` 3-Seed Mean**:
  - `Macro Pixel AP`: `+0.0598 >= 0.005` (**PASS**)
  - `Macro AUPRO@0.30`: `+0.3198 >= 0.005` (**PASS**)
  - `Macro FPR`: `0.0622 <= 0.1276` (**PASS**); `Pooled FPR`: `0.0835 <= 0.1356` (**PASS**)
  - `Pooled Recall`: **`-0.1354 < +0.03`** (**FAIL**) — **mixed outcome / operating-point tradeoff**, not an unconditional pass!
- **Why Recall Dropped**: Under a single **global** `95th-percentile` threshold (`57.887`) across unnormalized Euclidean distances, categories with lower normal distance scales (`pill` `9.2%`, `capsule` `16.5%`, `screw` `20.2%`, `zipper` `24.4%`) are suppressed despite having `0.92–0.93` `AUPRO@0.30`, while `wood` false alarms drop to **`0/19` (`0.0%`)** and `cable` stays at `19/58` (`32.8%`).
- **Miss & FP Recovery (`docs/phase3f1/miss_and_fp_recovery.csv`)**:
  - Vs `A3` seeds `42/123/456`: `P0` recovers `68 / 74 / 116` misses, introduces `279 / 277 / 213` new misses (net `-211 / -203 / -97`), and reduces FPs by `44 / 15 / 14`.
  - On `A3`'s `331` `3/3`-persistent misses, `P0` recovers **`51 / 331` (`15.4%`)**; on `A3`'s `19` `3/3`-persistent FPs, `P0` recovers **`16 / 19` (`84.2%`)**.

## 4. Decision Table
| Question | Answer | Evidence |
|---|---|---|
| 1. Does patch scoring improve localization over `A0` and `A3`? | **Yes (substantially)** | Pixel AP `0.4740` (`+0.0598` vs `A3`, `+0.0694` vs `A0`); `AUPRO@0.30` `0.8976` (`+0.3198` vs `A3`); Image AUROC `0.9062` (`0.9371` top-1%). |
| 2. Does it recover persistent misses without unacceptable false alarms? | **Mixed tradeoff** | Recovers `51/331` persistent `A3` misses and cuts FPR nearly in half (`0.0835` vs `0.1356`), **but** global thresholding drops pooled recall to `0.5254` (`-0.1354` vs `A3`), failing the `>= +0.03` recall criterion. |
| 3. Is it practical on the GTX 1650? | **Yes** | `5.28 min` total runtime, `486.4 MB` peak VRAM, `73.5 ms` B=1 resident latency, `1.33 GB` total bank storage. |
| 4. Is there a defensible data split for Phase 4 subclassification? | **Yes (exploratory P3)** | `72` multi-class defect labels across `14` categories (`toothbrush` single-class excluded), requiring stratified group-aware CV on `test_final` labeled post-exposure exploratory. |
| 5. Next step recommendation? | **Matched AD2 (Phase 3F.2) + per-category / normalized scoring before Phase 4A** | `P0`'s `0.8976` AUPRO & `0.9371` AUROC show frozen ResNet-50 features are strong, but global unnormalized distance thresholding bottlenecks recall (`52.5%`). Validating per-category calibration / score normalization on independent `mvtec_ad_2` (`Phase 3F.2`) is higher value than building Phase 4A on top of a `52.5%`-recall detector. |

