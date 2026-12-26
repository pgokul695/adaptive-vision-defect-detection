# Phase 3F.2A — AD2 Protocol v1 Change Note

## Deviations from Original `docs/phase3e1/phase3f_protocol.yaml` (`arm_3f2_matched_ad2`)
1. **P0 Backbone & Sampling**: Adopted Phase 3F.1 v2 verified `timm/resnet50.a1_in1k` (`out_indices=(2,3)`, `max_abs_diff=0.0` vs `A0`/`A3`) and deterministic `PCG64(SeedSequence([42, cat_id]))` `10%` uniform FP32 bank sampling instead of the ambiguous `torchvision` / `strided_or_coreset` wording in `phase3f_protocol.yaml`.
2. **Matched Train/Dev Split**: Split AD2 `train/good` (`2,528` images) deterministically `90%/10%` (`ad2_train_fit=2,276`, `ad2_dev_val=252`) so `P0` banks and `A0`/`A3` training share identical `2,276` normals while keeping `validation/good` (`302` images) strictly untouched for calibration (`ad2_calib_nominal`).
3. **Operating Point (AD1-Informed)**: Predeclared **per-category** 95th-percentile calibration as the primary operational comparison (with global pooled threshold as secondary control), directly informed by Phase 4A's finding that global thresholding suppresses `P0` recall across categories with different normal distance scales.
4. **Original-Resolution Evaluation**: Added explicit `invert_map_to_original` bilinear reconstruction from `224×224` back to each AD2 image's native `(H, W)` (`1400×1900` to `4224×1056`) for `AU-PRO@0.05` and `pixel_ap`, documenting the `224×224` downsampling risk on `sheet_metal` (`4224×1056`).

