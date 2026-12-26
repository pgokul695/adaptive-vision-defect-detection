# Phase 3F.2A Execution Report — AD1 Closure & Matched MVTec AD2 Preparation

## 1. AD1 Closure (`docs/phase3f2a/ad1_decision_note.md`)
- Verified `docs/phase4c/oof_predictions_4c.csv`: `1,228` eligible defects, `886` detected (`P0_percat`), `A = 595`, `F = 504`, `G = 594`.
- **Decision**: Retain `A` (full-image linear classifier) with known product routing as the default research defect-type classifier, and keep `P0_PATCH_NN` as a separate localization output.

## 2. AD2 Exposure Audit & Normal-Only Split Inventory
- **Prior Exposure (`docs/phase3f2a/ad2_exposure_audit.md`)**: Zero AD2 `test_public`, `test_private`, or `test_private_mixed` images, masks, or labels have ever been opened.
- **Normal-Only Manifest (`docs/phase3f2a/ad2_normal_manifest.json`, hash `b311eeaadad0ba0d...`)**:
  - `8` categories (`can`, `fabric`, `fruit_jelly`, `rice`, `sheet_metal`, `vial`, `wallplugs`, `walnuts`), `2,830` total normal images (`0` cross-train/val duplicates).
  - `ad2_train_fit` (`90%` of `train/good`): `2,276` images (identical fit pool for `P0` banks and `A0`/`A3` training).
  - `ad2_dev_val` (`10%` of `train/good`): `252` images (excluded from all fitting).
  - `ad2_calib_nominal` (`100%` of `validation/good`): `302` images (`19–48` per category; `sheet_metal` has `19`, min FPR resolution `1/19 = 0.0526`).
- **Resolution Risk**: All AD2 inputs are high-resolution non-square (`1400×1900` to `4224×1056` on `sheet_metal`, `4:1` aspect ratio). `224×224` preprocessing compresses `sheet_metal` `18.86×` horizontally, creating a risk of attenuating thin defects (fixed per protocol; predictions reconstructed to original `(H, W)` via `invert_map_to_original` for `AU-PRO@0.05`).

## 3. Frozen AD2 Protocol v1 & Guards
- `docs/phase3f2a/phase3f2_protocol_v1.yaml` locked (`sha256: 7cecd9a83b70d94b975d0bbc5d23f47fe03f721c5a5e464eab959f13d8d2d2c7`).
- `model/stage2/phase3f2_prepare.py` enforces split guards (`--dry-run` and `--profile` never instantiate test datasets or load masks) and `verify_ad2_eval_lock` refuses evaluation without an authorized lock.

## 4. GTX 1650 Profiling (`<= 10 min` cap; actual profile `35s`)
- **Measured**: `P0` `40`-image `can` bank build `3.51s` (`190.45 MB` VRAM); `A0` `0.185 s/microbatch` (`1,002.1 MB` VRAM); `A3` `0.247 s/microbatch` (`1,161.1 MB` VRAM); full-res `2448×2048` CPU `AU-PRO@0.05` on `10` images `13.03s` (`6.24 GB` host RSS).
- **Projected Full AD2**:
  - `P0` alone: **`~5.33 min`**, `1.02 GB` bank storage.
  - `A0` + `A3` (`3` seeds each = `6` training runs): `3.16 hr` GPU compute (`~6–8 hr` wall-clock including `2448×2048` PIL decode & CutPaste CPU augmentation), `~2.2 GB` checkpoints, plus `~20–30 min` CPU full-resolution `AU-PRO@0.05` evaluation.
  - **Lower-Cost Option**: Run `P0` (`~5.3 min`) + `1` seed each of `A3` and `A0` (`~2–2.5 hr` wall-clock) before committing to all `3` seeds.

## 5. Required Closing Statements
1. **What part of the AD1 finding will AD2 independently test?** Whether frozen ResNet-50 1-NN patch scoring (`P0`) outperforms synthetic-trained decoders (`A3` and `A0`) on real-defect localization (`AU-PRO@0.05` and `pixel_ap`) and whether per-category 95th-percentile calibration delivers strong recall without excessive normal false alarms on an unexposed 8-category industrial dataset.
2. **Are all comparators getting matched access to target-domain normals?** Yes — `P0`, `A3`, and `A0` all fit exclusively on the exact same `2,276` `ad2_train_fit` normals, use the exact same `302` `ad2_calib_nominal` normals for threshold calibration, and use the same `224×224` input preprocessing and ground-truth category routing.
3. **What is the projected local cost of `P0` alone and the full comparison?** `P0` alone is `~5.33 min` (`1.02 GB` bank storage, `190 MB` VRAM). The full comparison (`P0` + `3` seeds of `A3` + `3` seeds of `A0` + full-res `AU-PRO@0.05`) is `3.16 hr` GPU compute (`~6–8 hr` wall-clock with `2448×2048` I/O/CutPaste) and `~6.2 GB` peak host RAM.
4. **What remains unvalidated about Stage 1 routing and defect typing?** Stage 1 category identification (`R-CLOSED` / `R-OPEN`) was trained/evaluated only on AD1 (`15` categories) and has not been trained or tested on AD2's `8` categories or `test_private_mixed` conditions; AD1 defect subclassification (`Phase 4A–4C`) used ground-truth routing and remains unvalidated under real Stage 1 routing errors or on AD2 defect subclasses.

