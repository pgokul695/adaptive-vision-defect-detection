# Phase 8B.1 — Synthetic-to-Real Transfer Diagnosis

## Summary
On synthetic development fixtures (Phase 6J–7C), `D_RELIABILITY_BALANCED` increased scale-2 CNN weighting (`alpha_in`) without severely degrading image ranking, because synthetic `tiny_scar` / `medium_patch` defects had sharp local edge contrast favored by CNN scale-2 features. On real MVTec AD1 `test_final` defects across the 5 evaluated products (`437` defective, `162` normal), the learned gate fails to transfer and degrades both detection and localization relative to `D_MEAN_S2` and `FIXED_0010_NN`.

## Observed Branch & Gate Behavior on Real Defects (`docs/phase8b1/adaptive_gate_diagnosis.csv`)

1. **Over-selection of CNN on tiny real defects where Swin is stronger:**
   - `screw` (`tiny`): `alpha_in = 0.909472` (`dc2_in = 4.422943`, `dv2_in = 4.408871`)
   - `wood` (`tiny`): `alpha_in = 0.876716`, even though Swin distance is substantially larger (`dv2_in = 8.270283` vs `dc2_in = 6.679268`), causing `map_shift_in_mask = -0.111847` and `img_score_shift = -0.179656` relative to `D_MEAN_S2`.
   - `capsule` (`tiny`): `alpha_in = 0.872522`, while `dv2_in = 6.712881` > `dc2_in = 6.193593`.
   - `cable` (`tiny`): `alpha_in = 0.761925`, while `dv2_in = 3.164593` > `dc2_in = 2.701427`.
   - `grid` (`tiny`): `alpha_in = 0.619257`, while `dv2_in = 3.509786` > `dc2_in = 3.023673`.

2. **Elevated background & clean-image scores (false-alarm inflation):**
   - Across all 5 categories, `D_RELIABILITY_BALANCED` shifts normal-image scores upward (`img_score_shift` on `normal`: `grid = +0.664535`, `wood = +0.751742`, `capsule = +0.159109`, `cable = +0.088553`, `screw = -0.014740`) and raises clean background map values (`map_shift_bg = +0.007477` to `+0.042208`).
   - Consequently, `D_RELIABILITY_BALANCED` suffers `27/162` false alarms (`16.67%` pooled FPR) and `0.831626` macro image AUROC, underperforming `D_MEAN_S2` (`19/162 = 11.73%` FPR, `0.849226` AUROC) and `FIXED_0010_NN` (`18/162 = 11.11%` FPR, `0.851710` AUROC).

3. **Real-defect branch complementarity (`docs/phase8b1/real_branch_complementarity.json`):**
   - Of `437` real defects: `137` detected by both `B0` and `B1`, `31` detected by `B0` alone, `132` detected by `B1` alone, and `137` missed by both (`union_b0_b1_recall = 0.686499`, `union_b0_b1_fpr = 0.302469`).
   - Relative to `B0` and `B1`, `D_RELIABILITY_BALANCED` recovers `7` `B0`-only and `112` `B1`-only defects, but misses `8` defects detected by both `B0` and `B1` and adds `1` new false positive outside `B0 ∪ B1`.

