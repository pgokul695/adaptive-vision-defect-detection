# Phase 3D Execution Report — Official Stage 2 Real-Defect Benchmark

## 1. Pre-Evaluation Gate & Frozen Protocol
- **Manifest**: `P1_ONE_CLASS` (`8e12762a4c8f9888fa3ce0f881851fbf4f9c2436e19bad56b6316ea8e5fcf2ef`), `2,905` train normals, `362` val normals, `362` calib normals, `1,725` official `test_final` images across all 15 MVTec AD1 categories.
- **Checkpoints**: All 12 `endpoint_5460` (`last.pt`) checkpoints verified against `phase3c2_checkpoint_checksums.json` (`5,460` updates, `0` AMP skips, `0` resumptions, frozen pretrained `resnet50` + `swin_tiny`, no legacy bottle initialization).
- **Witness Honesty**: `witness_head_sha256` (`ba8901f31d82bc22`) verified identical across all 4 `seed=42` runs; `seeds 123` and `456` used identical deterministic seed configuration (`witness_head_sha256: null`, full-trajectory per-step input witness not recorded).
- **Calibration**: Frozen from `362` `calib_nominal` images (`target_fpr=0.05`, `numpy.quantile` linear, `>=` operator) prior to `test_final` inference (`docs/phase3d/calibration_artifacts.json`).
- **Predictions**: Exactly `20,700` (`12 × 1,725`) lossless compressed FP32 records preserved in `runs/phase3d/predictions/` (`docs/phase3d/final_prediction_inventory.json`).

## 2. Aggregate Real-Defect Performance (Mean ± Std across 3 Seeds)
| Architecture | Macro Pixel AP | Macro AUPRO@0.30 | Macro Image AUROC | Macro Dice@0.5 | Macro Calib FPR | B=1 Latency (ms) | Peak VRAM (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `A0_CNN_ONLY` | `0.4046 ± 0.0051` | `0.2590 ± 0.0328` | `0.8475 ± 0.0059` | `0.2716 ± 0.0130` | `0.1317 ± 0.0210` | `22.44 ± 0.50` | `326.39` |
| `A3_FIXED_FUSION` | `0.4142 ± 0.0022` | `0.2229 ± 0.0219` | `0.8484 ± 0.0226` | `0.2713 ± 0.0193` | `0.1276 ± 0.0343` | `38.09 ± 0.70` | `555.58` |
| `A4_ADAPTIVE_FUSION` | `0.4043 ± 0.0104` | `0.2127 ± 0.0161` | `0.8421 ± 0.0079` | `0.2578 ± 0.0151` | `0.1223 ± 0.0243` | `38.42 ± 0.67` | `568.14` |
| `A6_FILM` | `0.4062 ± 0.0085` | `0.2165 ± 0.0206` | `0.8462 ± 0.0149` | `0.2550 ± 0.0128` | `0.1291 ± 0.0240` | `38.98 ± 0.72` | `571.76` |

### LaTeX Results Table
```latex
\begin{tabular}{lccccc}
\toprule
Architecture & Pixel AP & AUPRO@0.30 & Image AUROC & Calib FPR & Latency (ms) \\
\midrule
A0 (CNN-Only) & $0.4046 \pm 0.0051$ & $\mathbf{0.2590 \pm 0.0328}$ & $0.8475 \pm 0.0059$ & $0.1317 \pm 0.0210$ & $\mathbf{22.44}$ \\
A3 (Fixed Fusion) & $\mathbf{0.4142 \pm 0.0022}$ & $0.2229 \pm 0.0219$ & $\mathbf{0.8484 \pm 0.0226}$ & $0.1276 \pm 0.0343$ & $38.09$ \\
A4 (Adaptive Fusion) & $0.4043 \pm 0.0104$ & $0.2127 \pm 0.0161$ & $0.8421 \pm 0.0079$ & $\mathbf{0.1223 \pm 0.0243}$ & $38.42$ \\
A6 (FiLM) & $0.4062 \pm 0.0085$ & $0.2165 \pm 0.0206$ & $0.8462 \pm 0.0149$ & $0.1291 \pm 0.0240$ & $38.98$ \\
\bottomrule
\end{tabular}
```

## 3. Primary Paired Comparisons (`macro_pixel_aupr`)
| Comparison | Seed 42 | Seed 123 | Seed 456 | Mean ± Paired Std | Wins | Cats Improved/Worsened |
|---|---:|---:|---:|---:|---:|---|
| `A4 − A3` | `-0.0057` | `-0.0033` | `-0.0208` | `-0.0099 ± 0.0095` | `0/3` | `5 / 10` |
| `A6 − A4` | `+0.0014` | `+0.0001` | `+0.0042` | `+0.0019 ± 0.0021` | `3/3` | `8 / 7` |
| `A4 − A0` | `+0.0094` | `+0.0079` | `-0.0182` | `-0.0003 ± 0.0155` | `2/3` | `7 / 8` |
| `A3 − A0` | `+0.0151` | `+0.0112` | `+0.0026` | `+0.0096 ± 0.0064` | `3/3` | `9 / 6` |

## 4. Direct Answers to Research Questions
1. **Did adaptive fusion improve over fixed fusion?** No (`A4 − A3 = -0.0099 ± 0.0095`, `0/3` wins).
2. **Did FiLM improve over adaptive fusion?** Slightly on pixel AP (`A6 − A4 = +0.0019 ± 0.0021`, `3/3` wins), below the `+0.005` screening threshold and still below `A3`, with higher FPR (`0.1291` vs `0.1223`).
3. **Did dual-backbone fusion improve over CNN-only?** Fixed fusion (`A3 − A0 = +0.0096 ± 0.0064`, `3/3` wins) improved macro pixel AP (driven by object categories `+0.0171`), whereas `A4 − A0` was `-0.0003 ± 0.0155`, and `A0_CNN_ONLY` led on `AUPRO@0.30` (`0.2590` vs `0.2127–0.2229`).
4. **Were improvements larger than training-seed variation?** Only `A3 − A0` on `macro_pixel_aupr` (`+0.0096 ± 0.0064`) exceeded paired seed std; `A4 − A3`, `A6 − A4`, and `A4 − A0` were smaller than or comparable to seed variation.
5. **Did synthetic localization transfer to real defects?** No (`V1` `0.975–0.982` vs real `0.404–0.414`, a `-0.57` AP drop), and synthetic architecture rankings did not preserve on real defects.
6. **Recommended architectures**: `A0_CNN_ONLY` for resource-constrained deployment (`22.44 ms`, `326.39 MB` VRAM, best AUPRO); `A3_FIXED_FUSION` as the primary dual-backbone research baseline while improving the Stage 2 training signal.

