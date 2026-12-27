# Phase 3F.2D — Scoring Correction Addendum (MVTec AD2 `test_public`)

## 1. Chronology of Events

1. **Pre-exposure lock:** `docs/phase3f2b/phase3f2_final_eval_lock.json` (`sha256: efad7a598bbad98c6a338b6dd0872421a6e78e6486b253cc21aafc6d220954e6`) was frozen before any `test_public` access.
2. **Public inference (`2026-12-27 10:39:53` to `11:00:49` IST, `task-1200`):** `phase3f2c_eval_public.py --infer` ran once over all `1,084` `test_public` images for all 7 runs (`P0_PATCH_NN`, `A3_FIXED_FUSION` seeds `42/123/456`, `A0_CNN_ONLY` seeds `42/123/456`) and saved lossless `224×224` `float32` `.npz` files under `runs/phase3f2c/predictions/`, recorded in `docs/phase3f2c/prediction_inventory.json`.
3. **Initial scoring (`2026-12-27 11:00:50` to `12:16:02` IST, `task-1200`):** `phase3f2c_eval_public.py --score` upsampled `224×224` maps to native AD2 resolutions via `invert_map_to_original(maps_224[gi], meta, is_mask=False)` in `model/data/transforms.py`. Because `invert_map_to_original` contained `np.clip(pred_map, 0.0, 1.0)`, `P0_PATCH_NN` distance maps (`[0.4681, 84.3810]`) were clamped to `1.0`, yielding `AU-PRO@0.05 = 0.0250` on 7/8 categories (`0.025042` on `vial`) and `macro_aupro_0_05 = 0.025005`, `macro_pixel_ap = 0.007188`.
4. **Discovery & post-access implementation fix (`2026-12-27 ~13:20` IST):** Inspection of `P0_PATCH_NN.npz` (`fruit_jelly` `imgAUROC=0.9333` vs `AU-PRO@0.05=0.0250`) isolated the `np.clip(pred_map, 0.0, 1.0)` clamp in `model/data/transforms.py:74`. Added `clip_0_1: bool = True` (preserving legacy callers unchanged) and passed `clip_0_1=False` in `model/stage2/phase3f2c_eval_public.py:290`. Added regression test `test_invert_map_unclipped_preserves_distance_range` in `tests/test_phase3f2c_eval_public.py`.
5. **P0 rescoring (`2026-12-27 13:24` to `13:36:17` IST, `task-1262`):** Removed only the 8 `runs/phase3f2c/scores/P0_PATCH_NN_*.json` files and re-ran `phase3f2c_eval_public.py --score` on the **unchanged** saved `runs/phase3f2c/predictions/P0_PATCH_NN.npz` (`sha256: f195f1e0f281f0a1355b8474809a1a76ad43a3bbb143963f72d42751401ca46e`, mtime `2026-12-27 10:43:24`). The 48 `A0`/`A3` score JSONs were retained unchanged (`A0`/`A3` maps are strictly in `[6.72e-8, 0.99997]`).

## 2. Evidence That Raw Distance Maps Were Intended to Remain Unbounded

- `model/stage2/patch_nn.py:50-83` (`PatchNNDetector.predict_with_bank`) computes raw FP32 Euclidean 1-NN distances (`torch.cdist`, unbounded `[0, +inf)`), bilinearly interpolates to `224×224`, and takes `flat.max(dim=1).values` without sigmoid or `[0, 1]` normalization.
- `model/stage2/phase3f2b_calibrate_all7.py` and `docs/phase3f2b/calibration_summary_all7.csv` calibrated `P0_PATCH_NN` thresholds directly in raw distance units (`50.8440` to `78.6853` per category; `72.1253` global).
- Phase 3F.1 (`model/stage2/phase3f1_run.py`, `phase3f1_analyze.py`) evaluated `P0_PATCH_NN` on AD1 using raw unbounded `float32` distance maps without `[0, 1]` clipping.

## 3. Surviving vs. Unavailable Original Clipped Artifacts

- **Surviving:** The original clipped `P0_PATCH_NN` per-run and per-category stdout metrics (`task-1200` log) survive:
  - `macro_aupro_0_05 = 0.025005`, `macro_pixel_ap = 0.007188`
  - Per-category `AU-PRO@0.05` / `Pixel AP`: `can 0.0250 / 0.0000`, `fabric 0.0250 / 0.0072`, `fruit_jelly 0.0250 / 0.0100`, `rice 0.0250 / 0.0018`, `sheet_metal 0.0250 / 0.0046`, `vial 0.025042 / 0.0213`, `wallplugs 0.0250 / 0.0016`, `walnuts 0.0250 / 0.0110`.
  - Image-level metrics (`macro_image_auroc = 0.654598`, `pc_tp = 170`, `pc_fp = 43`, `gl_tp = 90`, `gl_fp = 35`) were **identical** before and after the fix.
- **Unavailable:** The 8 individual `runs/phase3f2c/scores/P0_PATCH_NN_*.json` files from `task-1200` were deleted prior to rescoring (`rm -f runs/phase3f2c/scores/P0_PATCH_NN_*.json`) and are marked unavailable as separate JSON files (not reconstructed).

## 4. Post-Access Status & Correction Lock

This correction is explicitly recorded as a **post-access implementation fix** restoring the intended unbounded distance representation for `P0_PATCH_NN` native-resolution localization metrics from unchanged saved `.npz` predictions. The original locks (`docs/phase3f2b/phase3f2_final_eval_lock.json` and `docs/phase3f2c/execution_lock.json`) are preserved untouched, and the corrected code and outputs are sealed in `docs/phase3f2d/scoring_correction_lock.json`.

