# Phase 3F.2A — AD1 Closure & Decision Note (v1.0)

## 1. Verified AD1 Baseline Counts (`docs/phase4c/oof_predictions_4c.csv`)
- **One-Class Anomaly Detection Benchmark (15 Categories, `test_final` N=1,725)**:
  - `A0_CNN_ONLY` (3-seed mean): `macro_pixel_ap = 0.4046`, `aupro_ref_0_30 = 0.5661`, `aupro_ref_0_05 = 0.3353`, `image_auroc = 0.8475`.
  - `A3_FIXED_FUSION` (3-seed mean): `macro_pixel_ap = 0.4142`, `aupro_ref_0_30 = 0.5778`, `aupro_ref_0_05 = 0.3416`, `image_auroc = 0.8484`.
  - `P0_PATCH_NN` (deterministic): `macro_pixel_ap = 0.4740`, `aupro_ref_0_30 = 0.8976`, `aupro_ref_0_05 = 0.6363`, `image_auroc = 0.9062` (`diag_top1pct`: `0.9371`).
- **Supervised Defect-Type Classification Subset (14 Multi-Class Categories, `N=1,228` defects, `72` classes; `toothbrush` excluded)**:
  - Under `P0_percat_diag` gate (`886` detected, `342` missed, `42/455` normal false alarms):
    - `A` (Full image): **`595 / 1,228`** (`48.45%` E2E, `67.16%` cond., `0.6268` ungated Macro F1)
    - `F` (Fixed `112×112` center crop): `504 / 1,228` (`41.04%` E2E, `56.88%` cond., `0.5368` ungated Macro F1)
    - `G` (`112×112` `P0` anomaly-guided crop): `594 / 1,228` (`48.37%` E2E, `67.04%` cond., `0.6150` ungated Macro F1)

## 2. Final AD1 Research Design Decision
- **Retain `A` (full-image linear classifier) with known product routing as the default research defect-type classifier, and keep `P0_PATCH_NN` localization maps as a separate output.**
- **Why `G` Beat `F` (`+90` E2E) but Failed the Screen vs `A` (`-1` E2E, target `>= +25`)**: `G` captures `82.61%` of GT defect pixels vs `55.55%` for `F`, proving `P0` maps locate defects well above a fixed center zoom. However, `G` loses global/surrounding-context cues on textures and multi-part objects (`carpet`, `leather`, `wood`, `capsule`) and `50` defects exceed `112×112`, resulting in `594` vs `595` (`95% CI [-33.0, +30.1]`; not claiming statistical equivalence).
- **Scope & Exposure Disclosures**:
  1. The 14-category supervised CV subset (`1,228` images) is distinct from the 15-category one-class benchmark (`1,725` images).
  2. AD1 `test_final` was previously observed across Phases 2, 3D, 3E, 3F.1, and 4A–4C.
  3. All Stage 2 and Stage 4 evaluations used ground-truth product routing; real-world Stage 1 routing errors (`99.94%` closed-set / `0.9977` open-set AUROC in Phase 2) have not yet been measured end-to-end with `P0` and `A`.

