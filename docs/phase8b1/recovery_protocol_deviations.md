# Phase 8B.1 — Recovery Timeline & Protocol Deviations Audit

## 1. Chronological Integrity & Gate Verification
Timestamps on disk confirm that the bounded-memory `N=160` stress test completed **before** Stage C/DE evaluation ran:
- `docs/phase8b/phase8b_protocol_lock.json`: `2026-12-30T08:34:17` (`sha256=6281120d8ec8ab4a...`)
- `docs/phase8b/calibration_lock.json`: `2026-12-30T09:11:03` (`sha256=33446d8b38944744...`)
- `docs/phase8br/resource_stress_test.json`: `2026-12-30T10:44:07` (`sha256=eb13bd0946349629...`)
- `runs/phase8br/stage_outputs/stage_c_screw.json`: `2026-12-30T10:48:47` (`sha256=f82ddea74eed130c...`)
- `runs/phase8br/stage_outputs/stage_de_wood_P0_PATCH_NN.json`: `2026-12-30T11:50:03` (`sha256=98ad224ce73c2e99...`)
- `docs/phase8b/model_comparison.csv`: `2026-12-30T11:50:59` (`sha256=e234b2f696accbd0...`)

## 2. Protocol Deviations Identified During Phase 8B.1 Audit

### Deviation A — Scoring Geometry (`448x448` vs Native `1024x1024` / `1000x1000`)
- As recorded in `docs/phase8b1/metric_geometry_audit.csv`, all 40 `(category, arm)` Phase 8B-R evaluations resized ground-truth masks down to `448x448` (`INTER_NEAREST`) and scored maps at `448x448` (`INTER_LINEAR`), rather than upsampling maps to native image resolution (`1024x1024` for `screw`, `cable`, `grid`, `wood`; `1000x1000` for `capsule`).
- Image-level AUROC, AP, recall, and FPR are unaffected by spatial scoring geometry, but `macro_pooled_pixel_ap`, `macro_per_image_pixel_ap`, and `macro_aupro_0_05`/`0_30` reflect `448x448` downsampled GT geometry.

### Deviation B — Multi-Run External Merge Bug in `phase8br_bounded_metrics.py`
- In `model/stage2/phase8br_bounded_metrics.py`, `_merge_runs_to_one` originally wrote `arr[p:end]` sequentially across active runs whenever `safe_floor < cur_max` without interleaving/sorting the merged slice.
- When `RUN_CAP_PIXELS = 400` forced multiple runs on a synthetic 4-image (`4,096` pixel) tie-crossing fixture, `compute_bounded_pixel_ap_auroc` deviated by `ap_diff = 0.005593` and `auroc_diff = 0.016712`, whereas `compute_bounded_aupro` had `aupro_diff = 0.0`.
- **Affected Phase 8B-R runs:** All 5 categories have `15.65M–32.11M` pixels at `448x448`, exceeding `RUN_CAP_PIXELS = 2,000,000` (`8–17` sorted runs per category), so archived `pooled_pixel_ap` in `docs/phase8b/model_comparison.csv` was computed with the un-interleaved merge.
- **Fix applied & verified:** `_merge_runs_to_one` in `model/stage2/phase8br_bounded_metrics.py` now concatenates and merge-sorts (`np.argsort(-cat_s, kind="mergesort")`) active slices `>= safe_floor`. Re-running `phase8b1_audit.py` on the forced multi-run fixture confirms `ap_diff = 0.0`, `auroc_diff = 0.0`, `aupro_diff = 0.0` (`all_passed = True`).
- **Preservation rule:** Historical `docs/phase8b/` outputs are preserved untouched.

## 3. Proposed Separately Versioned CPU-Only Rescoring Protocol (Pending Approval)
Before modifying any historical Phase 8B localization table, we propose `Phase 8B.2 (CPU-only Rescoring)`:
1. Recompute `pooled_pixel_ap` and `pooled_pixel_auroc` from archived Phase 8B prediction `.npz` files using the fixed `_merge_runs_to_one` implementation (both at `448x448` to isolate the merge-bug impact and at native `1024x1024` / `1000x1000` GT geometry to match Phase 3E.1/3F.1).
2. Write outputs strictly to `docs/phase8b2/` without altering `docs/phase8b/` or `docs/phase8br/`.
3. Stop and await explicit user approval before executing `Phase 8B.2`.

