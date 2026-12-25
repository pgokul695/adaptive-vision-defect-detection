# Phase 3E.1 Correction Note

1. **AUPRO@0.30 Threshold-Spacing Bug**: `model/metrics.py::pixel_level_aupro` (`max_step=100` linear thresholds) severely underestimated `AUPRO@0.30` (`0.2127–0.2590`) and inverted `A0` vs `A3` rankings because background sigmoid scores cluster below `1e-4`. Using the versioned all-distinct-score reference (`model/stage2/aupro_reference.py`, `v1.0.0`), `A3` (`0.5778`), `A4` (`0.5734`), and `A6` (`0.5783`) all exceed `A0` (`0.5660`).
2. **Paired SD Statement Correction**: Using unrounded Phase 3D `macro_pixel_aupr` deltas, `A4 − A3` (`-0.009948`, `paired_sd = 0.009511`, `|mean|/SD = 1.0459`) also exceeded 1 paired SD in absolute magnitude alongside `A3 − A0` (`+0.009614`, `paired_sd = 0.006373`, `|mean|/SD = 1.5084`).
3. **Phase 3E Quantile AUPRO Scope**: Phase 3E ran quantile AUPRO across all 12 runs (`audit_summary.json`), but only saved per-category CSV rows for `A0` and `A3` `seed=42` (`30` rows). Phase 3E.1 saves all `180` unique `arch × seed × category` rows in `docs/phase3e1/reconciled_180_rows.csv`.

