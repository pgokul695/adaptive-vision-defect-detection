# Model Recommendation (Phase 3D)

## Research Conclusions
- **Outcome B (Fixed vs Adaptive Fusion)**: Learned adaptive gating (`A4_ADAPTIVE_FUSION`: `0.4043 ± 0.0104` macro pixel AP) did **not** improve over fixed equal-weight fusion (`A3_FIXED_FUSION`: `0.4142 ± 0.0022`). Paired difference `A4 − A3 = -0.0099 ± 0.0095` (`0/3` wins).
- **Outcome C (FiLM Conditioning)**: `A6_FILM` (`0.4062 ± 0.0085`) improved slightly over `A4` (`+0.0019 ± 0.0021`, `3/3` wins), well below the `+0.005` screening threshold, and increased calibrated FPR (`0.1291` vs `0.1223`).
- **Outcome D (CNN-Only Competitiveness)**: `A0_CNN_ONLY` (`0.4046 ± 0.0051` pixel AP, `0.2590 ± 0.0328` AUPRO@0.30, `0.8475 ± 0.0059` image AUROC) achieved the **highest AUPRO@0.30** across all 4 architectures at **`22.44 ms` B=1 latency** and **`326.39 MB` VRAM** (`~1.7×` faster and `~42%` less VRAM than dual-backbone models).
- **Outcome E (Synthetic-to-Real Transfer)**: Synthetic development pixel AP (`0.975–0.987`) dropped by `-0.57` on official real defects (`0.404–0.414`).

## Recommendations
1. **Resource-Constrained Edge Deployment**: **`A0_CNN_ONLY`** is Pareto-optimal for latency and memory (`22.44 ms`, `326.39 MB` VRAM) with competitive image AUROC (`0.8475`) and best AUPRO@0.30 (`0.2590`).
2. **Primary Research Reference**: Retain **`A3_FIXED_FUSION`** (highest real macro pixel AP `0.4142`) alongside `A0_CNN_ONLY` and `A4_ADAPTIVE_FUSION`. Future Stage 2 improvements should focus on the **training signal / anomaly representation** (e.g., feature-space reconstruction or memory-bank/DRAEM-style objectives) rather than adding gating or conditioning complexity on top of CutPaste synthetic training.

