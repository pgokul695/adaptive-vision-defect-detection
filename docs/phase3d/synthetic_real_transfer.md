# Synthetic-to-Real Anomaly Transfer Analysis (Phase 3D)

## 1. Positive-Pixel Prevalence Comparison
- **V1 Synthetic Dev Suite**: `5.3986%` anomalous pixels
- **V2 Synthetic Dev Suite**: `0.4741%` anomalous pixels
- **Official Real `test_final` (1,725 images)**: `3.2009%` anomalous pixels

## 2. Macro Pixel Average Precision (`pixel_aupr`) Transfer
| Architecture | V1 Synthetic | V2 Synthetic | Official Real `test_final` | Gap (Real − V1) |
|---|---:|---:|---:|---:|
| `A0_CNN_ONLY` | `0.9752` | `0.9827` | `0.4046` | `-0.5706` |
| `A3_FIXED_FUSION` | `0.9823` | `0.9858` | `0.4142` | `-0.5681` |
| `A4_ADAPTIVE_FUSION` | `0.9818` | `0.9868` | `0.4043` | `-0.5775` |
| `A6_FILM` | `0.9814` | `0.9866` | `0.4062` | `-0.5752` |
