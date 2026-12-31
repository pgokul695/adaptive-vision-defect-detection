# Phase 8K Step A.1 — FP32 Bank Recovery Addendum

**Status:** Step A.1 Recovery ONLY. **Step B remains CLOSED** (no VisA test staging, decoding, prediction, mask access, or scoring).

## 1. Preserved Failure Record
- Failed preflight log preserved at [failed_preflight_pcb1.log](file:///home/gokul-p/Project/Main%20Project/docs/phase8k/failed_preflight_pcb1.log).
- Boundary sample: `visa:pcb1:pcb1/Data/Images/Normal/0224.JPG` (`G3_J3` rank 57/59):
  - Step A (`float32` bank in GPU memory): `5.1599130630` (`== tau`, `decision = 0`)
  - FP16 bank reload (`step_a_cache/pcb1/banks.npz`): `5.1599287987` (`+1.5736e-05`, `decision = 1`, `exceedances = 3`)
- Original FP16 banks (`runs/phase8k/step_a_cache/*/banks.npz`), `n2_params.npz`, `calib_maps.npz`, `option_b_heads.pt`, `step_a_thresholds_lock.json`, `phase8k_visa_protocol_v2.yaml`, and `step_b_execution_lock.json` are preserved untouched.

## 2. Rebuild Procedure & Isolation
- Script: [phase8k_recover_fp32_banks.py](file:///home/gokul-p/Project/Main%20Project/model/stage2/phase8k_recover_fp32_banks.py)
- Reads ONLY `runs/phase8k/train_normals_manifest.json` (`rebuilt_fit` for bank construction; `calib_nominal` strictly excluded from bank construction and used only for replay), `runs/phase8k/step_a_cache/{cat}/` (`banks.npz` for `src` & FP16 round-trip check, `n2_params.npz`, `calib_maps.npz`), `option_b_heads.pt`, and `step_a_thresholds_lock.json`.
- Saves lossless `float32` banks to new path `runs/phase8k/step_a1_fp32_banks/{cat}/banks_fp32.npz`. Never upcasts FP16 files. Does not refit `N2`, regenerate training streams, retrain heads, or change thresholds.

## 3. Acceptance Criteria & Resource Limits
- Start with `pcb1`; stop immediately if `pcb1` fails.
- Require `src_img` equality and exact FP16 round-trip parity (`b32.astype(np.float16) == b16`) per category (reported as **calibration replay parity**, not independent bitwise FP32 proof).
- Require all `2,832` arm-image calibration scores (`708 × 4`) within `1e-5` of `step_a_thresholds_lock.json`, `0` decision mismatches, all `48` thresholds reproduced at `k = 57/59`, and `2` strict exceedances per arm-product pair.
- Resource limits: 1 product at a time, RSS `<= 6 GiB` target / `8 GiB` hard stop, `MemAvailable >= 6 GiB`, free disk `>= 15 GiB`.

