# Phase 3E Audit Report — Real-Defect Localization & False Alarms

## 1. Benchmark Record & Paired Reconciliation
- All `20,700` predictions (`12 × 1,725` unique IDs) match `test_final_gt.npz` in exact order and reproduce Phase 3D metrics within `< 2e-4` rounding.
- **Correction to Phase 3D Paired SD Statement**: Using unrounded data (`docs/phase3e/reconciled_paired_metrics.csv`), **`A4 − A3` (`-0.009948`, `paired_std = 0.009511`, `|mean|/SD = 1.0459`) ALSO exceeded 1 paired SD in absolute magnitude** (in the negative direction), alongside `A3 − A0` (`+0.009614`, `paired_std = 0.006373`, `|mean|/SD = 1.5084`). (Descriptive ratio only; 3 seeds are not a significance test.)

## 2. Localization Metric Verification (`AUPRO@0.30` Bug Found)
- Confirmed a material bug in `model/metrics.py::pixel_level_aupro` (`100` linear thresholds between `min_th` and `max_th` skip the dense `[0, 1e-2]` background region).
- Under independent high-resolution quantile `AUPRO@0.30` (`docs/phase3e/metric_reference_comparison.md`), `A0` (`0.5660`) no longer beats `A3` (`0.5778`), `A4` (`0.5734`), or `A6` (`0.5783`) — aligning AUPRO with `pixel_aupr`.

## 3. False-Positive Gap Explanation
- `Stage2Calibrator` fit a **global** `0.95` quantile threshold (`1e-6` to `3e-5`, rounded to 6 decimals) on `362` `calib_nominal` images (`5.25%` empirical FPR).
- On `test_final` normals (`N=467`), pooled FPR rose to `9.64%–17.77%` (macro `9.99%–16.70%`), with anomalous recall `60.25%–69.32%` (`386–500` missed anomalies).
- **Drivers**: `wood` (`53.07%` mean FPR, `10.08/19`) and `cable` (`36.78%` mean FPR, `21.33/58`) account for over half of all false alarms, because a single global threshold near `1e-6` penalizes categories with higher normal texture/edge responses, while `test_final` normals also exhibit a heavy right tail (`p99 = 0.007–0.479`, `max = 0.998`).

## 4. Synthetic-to-Real Transfer & Failure Modes
- Per-category synthetic (`V1`) vs real (`test_final`) `pixel_aupr` and positive-pixel prevalence are recorded in `docs/phase3e/per_category_transfer.csv`.
- Five exploratory failure modes on matched `seed=42` images (`A0, A3, A4, A6`) are visualized in `docs/phase3e/figures/failure_modes_matched.png` and quantified in `docs/phase3e/extra_checks.json`.

## 5. Explicit Answers to Phase 3E Questions
1. **Are the Phase 3D scores reproducible from the stored predictions?** Yes — all `20,700` records match `1,725` unique IDs in identical order and reproduce all Phase 3D CSVs within rounding (`< 2e-4`).
2. **Why do A0 and A3 rank differently on pixel AP and region overlap, and what remains unexplained?** The apparent `A0 > A3` inversion on Phase 3D `AUPRO@0.30` (`0.2590` vs `0.2229`) was caused by the 100-step linear threshold spacing bug in `model/metrics.py`; under high-resolution quantile PRO integration, `A3` (`0.5778`) outperforms `A0` (`0.5660`), matching `pixel_aupr` (`0.4142` vs `0.4046`). What remains unexplained is why both synthetic-trained decoders lose `~0.57` AP from synthetic `V1` (`~0.98`) to real defects (`~0.41`).
3. **Is there enough evidence to begin defect subclassification, or should we first test a different anomaly-scoring method?** **Test a different anomaly-scoring method first** (specifically the proposed frozen ResNet-50 normal-patch nearest-neighbor baseline in `docs/phase3e/followup_protocol.md` evaluated on `mvtec_ad_2` `test_public`), because current Stage 2 anomaly recall (`60%–69%`) and localization (`~0.41` AP) are too weak for reliable downstream defect subclassification.

