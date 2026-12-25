# Phase 3C.1 — Pilot Verification, Replay Sensitivity & Paired Conditioning Analysis

*(All V1/V2 findings are exploratory synthetic-validation results; no official `test_final` evaluations were performed.)*

## 1. Original Pilot Verification & Uninterrupted Replay (`A4 seed=123`)
- All 12 Phase 3B endpoint checkpoints verified at `epoch=15`, `successful_updates=1740`, `amp_skipped_steps=0`.
- **Uninterrupted Replay (`runs/phase3c1/replay_A4_seed123`) vs Original Resumed (`A4_ADAPTIVE_FUSION_seed123`)**:
  - Original Resumed: `V1 Pixel AUPR = 0.9575`, `V1 AUPRO = 0.9493`, `V2 Pixel AUPR = 0.9662`, `VN FPR = 0.1130`.
  - Uninterrupted Replay: `V1 Pixel AUPR = 0.9576`, `V1 AUPRO = 0.9494`, `V2 Pixel AUPR = 0.9663`, `VN FPR = 0.1043`.
  - First divergence: Epoch 1 (`train_loss_diff = 2e-5`, `val_dice_diff = 9e-5` from cuDNN backward atomicAdd), compounding to `V1_map_max_diff = 0.192` pixelwise while macro metrics match within `0.0001` (`50x` smaller than the `+0.005` screening threshold). Original Phase 3B comparisons remain valid.

## 2. Conditioning-Path Verification (`A5`, `A6`, `A7`)
- **`A5_CATEGORY_GATE`**: All 5 categories map to `[0, 1, 2, 3, 4]`; `cat_embedding` (`max_change=0.0282`) and `cat_gates.*.cat_proj` (`max_change=0.0290`) updated in all 3 seeds. Positive control yielded `gate_max_diff=0.5220`.
- **Interventions (`seed=42`)**:
  - `A5`: `correct_id=0.9610`, `wrong_id=0.9609`, `shuffled_ids=0.9610` (`map_max_diff=0.0021`).
  - `A6_FILM`: `correct_id=0.9613`, `wrong_id=0.9613`, `disabled_zero_emb=0.9613` (`map_max_diff=0.0164`).
  - `A7_CATEGORY_ADAPTER`: `correct_id=0.9614`, `wrong_id=0.9614`, `disabled_zero_emb=0.9614` (`map_max_diff=0.0007`).

## 3. Paired Comparisons (Endpoint `1,740` Updates, 3 Seeds)
| Comparison | V1 Pixel AUPR (`Mean ± SD`, Wins) | V2 Pixel AUPR (`Mean ± SD`, Wins) | V1 AUPRO (`Mean ± SD`, Wins) | VN FPR (`Mean ± SD`) |
| :--- | :---: | :---: | :---: | :---: |
| **`A4 - A3` (Learned vs Fixed)** | `-0.0006 ± 0.0009` (`1/3`) | `+0.0017 ± 0.0019` (`3/3`) | `+0.0003 ± 0.0006` (`2/3`) | `-0.0087 ± 0.0379` |
| **`A6 - A4` (FiLM vs Adaptive)** | `+0.0004 ± 0.0003` (`2/3`) | `+0.0001 ± 0.0004` (`1/3`) | `+0.0001 ± 0.0003` (`1/3`) | `+0.0058 ± 0.0100` |
| **`A7 - A4` (Adapter vs Adaptive)** | `+0.0002 ± 0.0004` (`2/3`) | `-0.0011 ± 0.0007` (`0/3`) | `0.0000 ± 0.0002` (`1/3`) | `+0.0174 ± 0.0301` |
| **`A5 - A4` (CatGate vs Adaptive)** | `+0.0002 ± 0.0002` (`2/3`) | `+0.0001 ± 0.0003` (`1/3`) | `+0.0002 ± 0.0001` (`3/3`) | `+0.0087 ± 0.0087` |

## 4. Recommended 15-Category Full-Scale Experiment
None of `A5`, `A6`, or `A7` exceeded the `+0.005` screening threshold on synthetic V1/V2 (`A6_FILM` was highest at `+0.0004`). Because synthetic anomalies saturate near `~0.96` Pixel AUPR, we recommend a compact 4-architecture 15-category `P1_ONE_CLASS` matrix (`2,905` train images, `epochs=15`, `batch_size=8`, 3 seeds = `12` trajectories):
- **`A0_CNN_ONLY`** (resource-efficient baseline: `23.28 ms` B=1, `807 MB` VRAM)
- **`A3_FIXED_FUSION`** (fixed equal-weight fusion baseline: `39.34 ms`, `1,026 MB` VRAM)
- **`A4_ADAPTIVE_FUSION`** (primary unconditioned adaptive fusion reference: `40.83 ms`, `1,033 MB` VRAM)
- **`A6_FILM`** (strongest conditioned representative to test on real defects: `40.27 ms`, `1,039 MB` VRAM)
- **Compute Estimate**: `12` trajectories × `~5,445` updates each = `65,340` updates total; **~3.5–4.5 GPU hours on Colab Pro (T4/L4)** (`bf16` on L4 / FP32 on T4) and **`~3.4 GB`** checkpoint storage.

