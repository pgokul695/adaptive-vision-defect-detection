# Phase 8B.1 — `P0_PATCH_NN` Historical Reconciliation

## Scope
Reconciles the five-category `P0_PATCH_NN` evaluation recorded in `docs/phase8b/model_comparison.csv` (and `runs/phase8br/stage_outputs/stage_de_*_P0_PATCH_NN.json`) against the archived Phase 3F.1 official evaluation (`docs/phase3f1/p0_per_category_results.csv`).

## Per-Category Exact Match (5 Categories: `cable`, `capsule`, `grid`, `screw`, `wood`)

| Category | `n_def` | `n_norm` | TP | FP | Test Recall | Test FPR | Image AUROC | Phase 3F.1 Match? |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `cable` | 92 | 58 | 75 | 19 | 0.815217 | 0.327586 | 0.828523 | Exact match |
| `capsule` | 109 | 23 | 18 | 0 | 0.165138 | 0.000000 | 0.808935 | Exact match |
| `grid` | 57 | 21 | 34 | 4 | 0.596491 | 0.190476 | 0.740184 | Exact match |
| `screw` | 119 | 41 | 24 | 2 | 0.201681 | 0.048780 | 0.771265 | Exact match |
| `wood` | 60 | 19 | 52 | 0 | 0.866667 | 0.000000 | 0.995614 | Exact match |
| **Pooled / Macro** | **437** | **162** | **203** | **25** | **0.464531** (macro `0.529039`) | **0.154321** (macro `0.113368`) | **macro `0.828904`** | **Exact match** |

## Operating-Point Provenance Note
- `P0_PATCH_NN` uses the frozen Phase 3F.1 shared global threshold `57.887163` (`calib_nominal` across all 15 MVTec AD1 categories), whereas the seven Phase 8B 448×448 arms use per-category 92.5th-percentile `calib_nominal` thresholds (`n_calib = 22..32` per product).
- On localization, `P0_PATCH_NN` has `224x224` native maps evaluated on the shared `448x448` scoring grid (`INTER_LINEAR` upsampling for maps, `INTER_NEAREST` downsampling for GT masks) in Phase 8B-R, yielding `macro_aupro_0_05 = 0.591371`, `macro_per_image_pixel_ap = 0.427532`, `macro_pooled_pixel_ap = 0.173933`.

