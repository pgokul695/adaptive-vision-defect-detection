# Phase 8K Step A.1 Report — FP32 Bank Recovery & Calibration Replay

**Status:** Step A.1 COMPLETE. **Step B remains CLOSED** (zero VisA test images staged, decoded, predicted on, or scored).

## 1. Preserved Failure & Root Cause
- Failed preflight log preserved at [failed_preflight_pcb1.log](file:///home/gokul-p/Project/Main%20Project/docs/phase8k/failed_preflight_pcb1.log).
- Boundary sample: `visa:pcb1:pcb1/Data/Images/Normal/0224.JPG` (`G3_J3` rank 57/59):
  - Step A (`float32` bank in GPU memory): `5.1599130630` (`== tau`, `decision = 0`)
  - FP16 bank reload (`step_a_cache/pcb1/banks.npz`): `5.1599287987` (`+1.5736e-05`, `decision = 1`, `exceedances = 3`)
- Original FP16 banks, `n2_params.npz`, `calib_maps.npz`, `option_b_heads.pt`, `step_a_thresholds_lock.json`, `phase8k_visa_protocol_v2.yaml`, and `step_b_execution_lock.json` remain untouched.

## 2. Recovery Scope & Parity Interpretation
- Locked addendum: [step_a1_recovery_addendum.md](file:///home/gokul-p/Project/Main%20Project/docs/phase8k/step_a1_recovery_addendum.md) ([step_a1_recovery_lock.json](file:///home/gokul-p/Project/Main%20Project/docs/phase8k/step_a1_recovery_lock.json)).
- Reconstructed ONLY the `16,384`-patch banks in `float32` at `runs/phase8k/step_a1_fp32_banks/{cat}/banks_fp32.npz` strictly from `rebuilt_fit` records (`708` `calib_nominal` sources excluded; `VisA_20220922.tar` and `1cls.csv` untouched).
- **Parity Interpretation:** Because the original pre-quantization FP32 bank bytes were not saved in Step A, independent bitwise FP32 proof is unavailable; instead, every category passed (a) exact `src_img` parity, (b) exact elementwise FP16 round-trip parity (`b32.astype(np.float16) == b16`), and (c) exact **`0.00e+00`** **calibration replay parity** across all `708` calibration normals (`2,832` arm-image scores) and all `48` thresholds.

## 3. Recovered FP32 Bank Inventory & Calibration Replay Summary

| Category | FP32 Bank Bytes | FP32 SHA-256 (prefix) | Max Map Diff | Max Score Diff | Max Tau Diff | Mismatches | Exceedances (4 arms) | Time (s) | Peak RSS (GiB) |
|---|---:|---|---:|---:|---:|---:|---|---:|---:|
| `pcb1` | 105,439,894 | `c16357f9db9cd46f` | `0.00e+00` | `0.00e+00` | `0.00e+00` | 0 | `[2, 2, 2, 2]` | 173.41 | 1.75 |
| `pcb2` | 105,491,338 | `298bdee8100df4d6` | `0.00e+00` | `0.00e+00` | `0.00e+00` | 0 | `[2, 2, 2, 2]` | 201.52 | 1.79 |
| `pcb3` | 105,863,329 | `e72da819258f3374` | `0.00e+00` | `0.00e+00` | `0.00e+00` | 0 | `[2, 2, 2, 2]` | 178.36 | 1.79 |
| `pcb4` | 105,620,656 | `d090708ca31c39b5` | `0.00e+00` | `0.00e+00` | `0.00e+00` | 0 | `[2, 2, 2, 2]` | 200.70 | 1.81 |
| `capsules` | 105,482,019 | `c17f9f960c0e5243` | `0.00e+00` | `0.00e+00` | `0.00e+00` | 0 | `[2, 2, 2, 2]` | 138.59 | 1.81 |
| `candle` | 106,014,011 | `cf4b458474cdb115` | `0.00e+00` | `0.00e+00` | `0.00e+00` | 0 | `[2, 2, 2, 2]` | 173.52 | 1.81 |
| `macaroni1` | 105,721,470 | `6bcf0cc21f1dad94` | `0.00e+00` | `0.00e+00` | `0.00e+00` | 0 | `[2, 2, 2, 2]` | 179.48 | 1.81 |
| `macaroni2` | 105,850,599 | `67539a8fd562c89e` | `0.00e+00` | `0.00e+00` | `0.00e+00` | 0 | `[2, 2, 2, 2]` | 181.70 | 1.81 |
| `cashew` | 105,415,328 | `366bc78cb18f84d5` | `0.00e+00` | `0.00e+00` | `0.00e+00` | 0 | `[2, 2, 2, 2]` | 124.82 | 1.81 |
| `chewinggum` | 105,562,454 | `8e4b85577ebe9d7a` | `0.00e+00` | `0.00e+00` | `0.00e+00` | 0 | `[2, 2, 2, 2]` | 122.15 | 1.81 |
| `fryum` | 105,524,609 | `0aff4583073ffcf2` | `0.00e+00` | `0.00e+00` | `0.00e+00` | 0 | `[2, 2, 2, 2]` | 122.75 | 1.81 |
| `pipe_fryum` | 106,098,577 | `68e15d66011b7c13` | `0.00e+00` | `0.00e+00` | `0.00e+00` | 0 | `[2, 2, 2, 2]` | 121.71 | 1.81 |

- Full per-arm-product JSON record: [step_a1_recovery_results.json](file:///home/gokul-p/Project/Main%20Project/docs/phase8k/step_a1_recovery_results.json).
- Disk free after recovery: `69,140,561,920` bytes (`~64.39 GiB`, `>= 15 GiB`).

## 4. Verification & Next Step
- `python -m pytest tests/test_phase8k_readiness.py tests/test_phase8k_step_a.py tests/test_phase8k_step_b.py tests/test_phase8k_step_a1.py -q`: **14 passed**.
- Future Step B binding documented in [step_b_execution_addendum_v2.md](file:///home/gokul-p/Project/Main%20Project/docs/phase8k/step_b_execution_addendum_v2.md) (`--banks-dir runs/phase8k/step_a1_fp32_banks`).
- **Stopped for review** before opening any VisA test image or mask.

