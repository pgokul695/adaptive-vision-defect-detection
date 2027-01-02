# Research Decision Tree

- **Q1: Does synthetic-supervised spatial gating (`D_RELIABILITY_BALANCED`, `G2`, `Q6`) beat static fusion on real defects?** -> **NO** (`8B.2`, `8H`, `8Q.2`) -> Retain fixed equal-weight multi-scale fusion as the detector (`G3`/`S0_58`) and localization (`Q2`) references.
- **Q2: Why did `D_MEAN_S2` (`ResNet-50 + Swin-T`) miss tiny/hard defects?** -> **Representation & `max`-pooling bottleneck (`8C`)** -> Adopt `N2` + `top-2,008` pooling (`8D`) and replace Swin scales 2–3 with `DINOv2 ViT-S/14` (`8E–8G`).
- **Q3: How to recover `<=5%` FPR without test-label leakage?** -> **Rank-58-of-59 strict `>` normal-only calibration (`8T–8W`)** -> `1,173/1,228` (`95.52%` recall) at `16/455` (`3.52%` FPR) on `eligible_14`; isolate `toothbrush` (`8X`).
- **Q4: Should Gemini VLM or deterministic XAI be shipped?** -> **Deterministic Phase 9B explainer** (`1,683/1,683` valid; Gemini failed `7B.1/7B.2` preflight).
- **Q5: Should `v3` enable automatic routing & Stage 3 defect typing?** -> **Enable opt-in closed-set routing (`/v3/predict/auto`, `99.94%` accuracy, `toothbrush` abstained)**, but **keep `typing_status="not_run"`** (`F2` failed `>=90%@50%` selective screen in `9G`).

