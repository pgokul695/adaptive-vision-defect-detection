# Phase 8D — Phase 8C Reconciliation

## 1. Phase 8C Chronology
- Disk `mtime` records show `docs/phase8c/score_aggregation_diagnostics.csv` (`1798624656`) was generated prior to `docs/phase8c/phase8c_protocol_lock.json` (`1798624762`) and `docs/phase8c/phase8c_protocol.yaml` (`1798624775`), although the five aggregation rules were predeclared in the Phase 8C user prompt. Accordingly, all Phase 8D real-defect evaluations are explicitly labeled exploratory on this previously exposed 5-product AD1 population.

## 2. Estimand Reconciliation (`0.5063` vs `0.5295`)
- `0.506327` (`docs/phase8c/continuous_branch_complementarity.csv`) is the **pooled (image-weighted) mean** of native-resolution per-image Pixel AP across all `n = 437` defective images (`screw=119`, `capsule=109`, `cable=92`, `wood=60`, `grid=57`).
- `0.529456` (`docs/phase8b2/corrected_eight_arm_results.csv`) is the **category-macro mean** (unweighted average of the 5 per-product means).

## 3. Matched Fusion vs `max(B0 AP, B1 AP)` (Native Resolution, `n = 437` Defects)
- **`D_MEAN_S2 - max(B0, B1)`:** `196` gains (`mean = +0.053145`), `241` shortfalls (`mean = -0.048132`), `0` ties, net pooled `-0.002708`.
- **`D_RELIABILITY_BALANCED - max(B0, B1)`:** `165` gains (`mean = +0.041955`), `272` shortfalls (`mean = -0.048979`), `0` ties, net pooled `-0.014645`.
- Low AP from both branches (`25.4%` with `max(AP_B0, AP_B1) < 0.25`) is a finding of the current frozen `ResNet-50 + Swin-Tiny` NN distance pipeline, not proof that backbone replacement is necessary before testing normalization and score aggregation.

## 4. Exact Arm Structure
- `B0_CNN_ONLY_NN`: 4-scale ResNet-50 NN distances (25% each scale).
- `B1_SWIN_ONLY_NN`: 4-scale Swin-Tiny NN distances (25% each scale).
- `FIXED_0010_NN`: Scales 0, 1, 3 Swin-only + scale 2 CNN-only (`alpha=1`).
- `STATIC_BALANCED`: Scales 0, 1, 3 Swin-only + scale 2 learned scalar `alpha`.
- `D_MEAN_S2` (`G0`): Scales 0, 1, 3 Swin-only + scale 2 constant `d_global_mean_full_precision = 0.720949...`.
- `D_RELIABILITY_BALANCED` (`G1`): Scales 0, 1, 3 Swin-only + scale 2 `PerPatchScale2Gate` spatial `alpha_2(y, x)`.
- `D_SHUFFLED_S2_LABEL_FREE`: Same as `G1` with label-free deranged `alpha_2` maps.
- `P0_PATCH_NN`: Frozen ResNet-50 layers 2+3 (`28x28` -> `224x224`) NN baseline (historical reference).

