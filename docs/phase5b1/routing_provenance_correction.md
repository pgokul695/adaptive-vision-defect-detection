# Phase 5B.1 — Phase 5A/5B Routing Provenance & Correction Note

## 1. Timeline & Discrepancy Explanation

1. **Phase 2 (`2026-12-23`, `docs/phase2/closed_set_results.json`):**
   `closed_set_router.joblib` (`sha256: a33d87203454ad7da782aaef590c19cca9d415d7fd90e4c998748f093c87a6b7`, `l2_norm=True`) achieved `1,724 / 1,725` on `test_final`, with row 1 (`cable`) confusion `{cable: 149, metal_nut: 1}`.
2. **Pre-fix Phase 5A replay (`2026-12-27`):**
   The initial `model/stage5/phase5a_replay.py` called `router["classifier"].predict(embs)` directly on raw un-normalized cached features (`runs/phase2/cache/mobilenetv3_small_final_gap_test_final_e43625ac0048.npz`), omitting `l2_norm=True`. On `mvtec_ad1:cable:test/missing_cable/006.png`, un-normalized `predict(e)` returned **`bottle`** (`P0 score = 78.6166 >= 45.2588`), while all other `1,724` routes remained correct. Those pre-fix `runs/phase5a/` and `docs/phase5a/` outputs were overwritten before commit `08fded5` and are unavailable as separate files on disk.
3. **Phase 5A/5B reconciliation (`2026-12-27`, commits `08fded5`, `1d867c4`):**
   - `model/stage5/ad1_live_pipeline.py` was updated to call `CategoryClassifier.load(...)` directly (which applies `l2_norm=True`).
   - `model/stage5/phase5a_replay.py` was updated to apply `l2_norm=True` before `predict(embs)`, `docs/phase5a/phase5a_protocol_lock.json` was refreshed (`67524d23eb7c9fef...`), and `phase5a_replay.py` was regenerated.
   - `runs/phase5b/live_vs_archive_parity.csv` compared `AD1LivePipeline` against the **corrected** `runs/phase5a/per_image_replay.csv` (`missing_cable/006.png -> metal_nut`).

## 2. Independent Verification of Current Behavior (`1,725` Images)

To separate two-path agreement from independent evidence, the live Phase 5B outputs (`runs/phase5b/live_vs_archive_parity.csv`) were verified directly against pre-Phase-5 independent archives:
- **Stage 1 Routes (`1,725 / 1,725`):** Exact match with `closed_set_router.joblib` applied to L2-normalized `mobilenetv3_small_final_gap_test_final_e43625ac0048.npz` (`1,724 / 1,725` correct; `missing_cable/006.png -> metal_nut`, matching `docs/phase2/closed_set_results.json`).
- **Stage 2 `P0` Scores (`1,724 / 1,724` correctly routed):** Match `runs/phase3f1/p0_patch_nn_test_final.npz` within `max_abs_diff = 9.16e-5`. *(The single wrong-route image `missing_cable/006.png` scored against `metal_nut_bank.pt` cannot be checked against `p0_patch_nn_test_final.npz` because that archive only stored true-category scores.)*
- **Stage 3 Held-Out Types (`885 / 885` correctly routed & detected eligible defects):** Exact per-image match with `docs/phase4a/oof_predictions.csv` (`pred_full_image`, `594` correct, `291` mistyped).

## 3. Conclusion

The frozen Phase 2 router (`l2_norm=True`) supports the live Phase 5B result (`missing_cable/006.png -> metal_nut`), the pre-fix `bottle` route is fully explained by omitted L2-normalization in the initial replay script, and there are zero unexplained decision or OOF mismatches.

