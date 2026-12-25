# Phase 3E Metric Reference Comparison & Versioned AUPRO Correction

## 1. Material Bug Confirmed in `model/metrics.py::pixel_level_aupro`
- **Root Cause**: `pixel_level_aupro` (`model/metrics.py:135`) evaluates `thresholds = np.linspace(min_th, max_th, max_step)` with `max_step=100`. Because Stage 2 `Sigmoid` anomaly maps concentrate >95% of background pixels near `0.0` (`< 1e-4`), `th[0] = 0.0` yields `FPR = 1.0` and `th[1] ≈ 0.0101` already yields `FPR ≈ 0.01–0.05`. This leaves almost no threshold samples in `FPR ∈ [0.05, 0.30]`, causing trapezoidal integration from `0` to `0.30` to severely underestimate `AUPRO@0.30` (and distort `A0` vs `A3` rankings).
- **Independent High-Resolution Correction (`independent_aupro_highres`)**: Implemented in `model/stage2/phase3e_audit.py` using `600` quantile thresholds + `200` linear thresholds (`~800` unique thresholds) and linear interpolation at exact `FPR = 0.30`. Original Phase 3D outputs in `docs/phase3d/` are preserved unchanged.

## 2. Before / After `AUPRO@0.30` Comparison Table (Mean over 3 Seeds, MVTec AD1 `test_final`)
| Architecture | Phase 3D `100-step` Linear (Original) | Phase 3E `High-Res Quantile` (Corrected) | Delta (`Corrected − Original`) | Rank (Original → Corrected) |
|---|---:|---:|---:|---|
| `A0_CNN_ONLY` | `0.2590` | `0.5660` | `+0.3070` | `1st → 4th` |
| `A3_FIXED_FUSION` | `0.2229` | `0.5778` | `+0.3549` | `2nd → 2nd` |
| `A4_ADAPTIVE_FUSION` | `0.2127` | `0.5734` | `+0.3607` | `4th → 3rd` |
| `A6_FILM` | `0.2165` | `0.5783` | `+0.3618` | `3rd → 1st` |

## 3. Pixel AP & Geometry Verification
- **Pixel AP**: Independently verified with `sklearn.metrics.average_precision_score` per category (all `1,725` images including clean normals, equal `1/15` macro weight). Matches `docs/phase3d/final_per_run_results.csv` within `< 2e-4` rounding.
- **Geometry**: All 15 MVTec AD1 categories have square original dimensions (`700×700`, `800×800`, `840×840`, `900×900`, `1000×1000`, `1024×1024`; `0` non-square images). `PairedTransform` resizes image (bilinear) and mask (nearest) identically to `224×224`.
- **PRO Curves**: Saved for all 15 categories (`A0` vs `A3`, seed 42) in `docs/phase3e/figures/pro_curves_a0_vs_a3.png`.

