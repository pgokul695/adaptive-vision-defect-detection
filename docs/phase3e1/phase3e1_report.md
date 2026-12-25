# Phase 3E.1 Execution Report — Reference AUPRO Verification, False-Alarm Reconciliation & Phase 3F Protocol Freeze

## 1. Versioned Reference AUPRO & 180-Row Reconciliation
- Implemented `model/stage2/aupro_reference.py` (`v1.0.0`): exact all-distinct-score AUPRO (`4`- and `8`-connectivity, equal per-region weight, all valid negative pixels including clean images, no per-image normalization, exact tie grouping, origin `(0,0)`, vertical segments preserved, linear interpolation at `FPR = 0.30` and `0.05`).
- `mvtec_ad_evaluation` and `anomalib` are not installed locally; equivalence was verified against an independent brute-force implementation (`atol=1e-12`) across 4 unit tests in `tests/test_phase3e1_aupro_reference.py`.
- Reconciled all `180` (`4 × 3 × 15`) rows in `docs/phase3e1/reconciled_180_rows.csv`:
  - `A0_CNN_ONLY`: `pixel_aupr = 0.4046 ± 0.0051`, `aupro_100 = 0.2590`, `aupro_ref_0_30 = 0.5661 ± 0.0196`, `aupro_ref_0_05 = 0.3353 ± 0.0151`.
  - `A3_FIXED_FUSION`: `pixel_aupr = 0.4142 ± 0.0022`, `aupro_100 = 0.2229`, `aupro_ref_0_30 = 0.5778 ± 0.0315`, `aupro_ref_0_05 = 0.3416 ± 0.0109`.
  - `A4_ADAPTIVE_FUSION`: `pixel_aupr = 0.4043 ± 0.0104`, `aupro_100 = 0.2127`, `aupro_ref_0_30 = 0.5735 ± 0.0015`, `aupro_ref_0_05 = 0.3352 ± 0.0070`.
  - `A6_FILM`: `pixel_aupr = 0.4062 ± 0.0085`, `aupro_100 = 0.2165`, `aupro_ref_0_30 = 0.5783 ± 0.0153`, `aupro_ref_0_05 = 0.3368 ± 0.0046`.
- Connectivity (`4` vs `8`) changes `aupro_ref_0_30` by `< 0.0021`. The Phase 3D `A0 > A3` AUPRO inversion was caused **solely** by the 100-step linear threshold spacing in `model/metrics.py`.

## 2. False-Alarm & Failure Persistence Reconciliation
- Verified `467` normal + `1,258` anomalous images per run (`docs/phase3e1/false_alarm_reconciliation.csv`).
- Across all 12 runs (`738` total FP out of `5,604` normal predictions), `wood + cable` account for **`377 / 738 = 51.08%`** of all false alarms (`32.5%–62.2%` per run).
- Unique-image failure persistence (`docs/phase3e1/failure_persistence_unique_images.csv`): `19–25` of `467` normal images fail on all `3/3` seeds; `316–339` of `1,258` anomalous images are missed on all `3/3` seeds.

## 3. Regression Tests
- `PYTHONPATH=. pytest tests/test_phase3e1_aupro_reference.py tests/test_phase3c2_accumulation_and_runner.py tests/test_phase3a_stage2_infra.py tests/test_phase2_category_classifier.py tests/test_phase1_dataset_infra.py tests/test_phase0_regression.py -q`: **30 passed, 0 failed** in `37.67s` (exit code `0`).

## 4. Phase 3F Protocol Frozen (Not Executed)
- `docs/phase3e1/phase3f_protocol.yaml` (`sha256: 2c5c8efa4936b362d28ee03749cdb689917b1f001dc7cd912a48e391fe709272`) freezes both `3F.1` (exploratory AD1 PatchCore-inspired frozen ResNet-50 k-NN baseline vs `A0`/`A3`) and `3F.2` (matched in-domain AD2 across 8 categories with `AD2 AU-PRO@0.05` primary metric, `train=2,528`, `val=302`, `sheet_metal val=19`).

## 5. Explicit Answers
1. **Which published conclusions survive, change or remain unresolved?**
   - *Survive*: `A3` beats `A0` on real `macro_pixel_aupr` (`+0.0096 ± 0.0064`); `A4` does not improve over `A3` (`-0.0099 ± 0.0095`); `A6` adds only `+0.0019 ± 0.0021` over `A4`; synthetic-to-real AP transfer is poor (`~0.98 → ~0.41`).
   - *Change*: Under exact `aupro_ref_0_30`, `A0` (`0.5661`) no longer beats `A3` (`0.5778`), `A4` (`0.5735`), or `A6` (`0.5783`); also `|A4 − A3|` (`0.00995 > 0.00951`) exceeds 1 paired SD alongside `A3 − A0`.
   - *Unresolved*: Why synthetic-trained decoders lose `~0.57` AP on real defects, and whether non-parametric frozen-feature scoring (`P0_PATCH_NN`) closes the gap.
2. **Was the A0/A3 inversion explained by threshold spacing alone?** Yes — `4`- vs `8`-connectivity differs by `< 0.0021`, whereas replacing `100`-step linear thresholds with all-distinct-score thresholds flips `A3 − A0` from `-0.0361` to `+0.0117` (`AUPRO@0.30`).
3. **Do wood and cable really account for most false alarms?** Yes — `377 / 738` (`51.08%`) of all false alarms across the 12 runs (`>= 50%` in 10 of 12 runs).
4. **Is the AD1 baseline ready to run, and what would it cost?** Yes — `phase3f_protocol.yaml` is frozen and hashed; estimated GTX 1650 cost is `~10–15 min` and `~670 MB` bank storage across all 15 categories (requires brief profiling before full run).

