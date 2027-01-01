# Phase 8L — Provenance Addendum (Post-Hoc Exploratory Audit)

**Status:** Post-hoc exploratory audit of sealed Phase 8K Step B results. Zero new inference, training, calibration, threshold sweeps, or AD2 access.

## 1. Resolution of Step B Execution-Lock Deviation
- **Discrepancy:** `docs/phase8k/step_b_execution_lock_v2.json` (`locked_at: 2026-12-31T15:19:15+0530`) recorded `docs/phase8k/step_b_execution_addendum_v2.md` SHA-256 `f1f32245ac982de46905fb6504856c47f5e169dd1627dd288d4e45e87f0cbb84`, while the committed/on-disk file (`2026-12-31 15:19:27.674706842 +0530`) has SHA-256 `3e27891c8632c2e2066b66079060ee52d66feca9efe0b8060246b2cc882f68bb`.
- **Exact Byte Recovery & Line-Level Diff:** Stripping the single trailing extra newline (`b.rstrip(b"\n") + b"\n"`) reproduces `f1f32245ac982de46905fb6504856c47f5e169dd1627dd288d4e45e87f0cbb84` **byte-for-byte**. The change is solely `+1` trailing blank line (`\n`) at EOF, occurring 12.2 seconds after `step_b_execution_lock_v2.json` was written and 13.5 minutes before the first test image was decoded.
- **Impact:** Zero effect on approval gates, scoring, metrics, comparators, thresholds, seeds, exclusions, or resource rules.

## 2. Verified Sealed Chronology & Integrity
1. `2026-12-31 15:19:15` — `step_b_execution_lock_v2.json` written (`phase8k_stage_test.py`, `phase8k_predict_step_b.py`, `phase8k_score_step_b.py`, `step_a1_recovery_results.json` all match their locked hashes `True`).
2. `2026-12-31 15:19:27` — Trailing `\n` appended to `step_b_execution_addendum_v2.md`.
3. `2026-12-31 15:23:38` — Git commit `c95826f`.
4. `2026-12-31 15:33:01` — First test image decode (`staged_test_manifest.json`, `2,162` images, `0` masks).
5. `2026-12-31 15:59:07` — Complete prediction seal (`step_b_prediction_seal.json`, `8,648` outcomes, `2,162` IDs/arm).
6. `2026-12-31 17:26:10` — First label/mask release & scoring (`step_b_scores.json`).

## 3. Bootstrap & Unavailable Mechanism Artifacts
- **Bootstrap Audit (`stratified_bootstrap_ci` in `phase8k_score_step_b.py`):** Resamples paired per-defective-image native AP differences within each of the 12 categories (`n_boot=2000`, `PCG64(42)`), weighting each category equally (`1/12` macro). VisA `1cls.csv` has 1 image per source. Reported 95% CIs capture **within-category test-image sampling uncertainty conditional on the frozen banks, heads, and thresholds** — not retraining variation or unseen products.
- **Unavailable Mechanism Evidence:** Raw per-pixel `alpha` gate maps and individual `c0`/`d0` branch maps were not archived during Step B1 (only final `448x448` fused maps, scores, and decisions were saved). Per-pixel gate-value mechanism analysis on VisA test images is therefore marked **UNAVAILABLE** and was not regenerated.

