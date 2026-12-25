# Phase 3E Protocol-Change & Provenance Audit

## 1. Lock & Timestamp Reconciliation
- `docs/phase3d/evaluation_lock.json` locked at `2026-12-25T13:16:32Z` (`18:46:32+05:30`).
- `runs/phase3d/test_final_gt.npz` created at `18:50:31+05:30` after fixing a metadata `KeyError` (`orig_size` → `orig_height`/`orig_width`) in `model/stage2/phase3d_evaluate.py` prior to any inference.
- `docs/phase3d/final_prediction_inventory.json` completed at `19:17:30+05:30` (`20,700` records).
- `docs/phase3d/final_per_run_results.csv` created at `19:48:58+05:30` after fixing an import error (`get_stage2_transform` → `PairedTransform`) in `model/stage2/phase3d_analyze.py` prior to any metric computation.
- **Conclusion**: Both failed first attempts crashed before computing predictions or metrics; neither fix altered model inputs, score construction, mask geometry, or metric definitions.

## 2. Prediction ID & Input-Witness Audit
- Verified `1,725` unique `sample_id`s per run and exact 1:1 ordering alignment across all 12 `.npz` prediction files and `test_final_gt.npz`.
- **Input Matching Honesty**: `seed=42` has a recorded `witness_head_sha256` (`ba8901f31d82bc22`) matching across all 4 architectures. `seeds 123` and `456` have verified deterministic seed configurations, not recorded full-trajectory per-step witnesses (`witness_head_sha256: null`).

