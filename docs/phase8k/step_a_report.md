# Phase 8K Step A Report — VisA Acquisition, Isolation, Fitting, and Nominal Calibration (Option B)

**Status:** Step A COMPLETE. **Step B remains CLOSED** (zero VisA test images extracted, decoded, predicted on, or scored).

## 1. Protocol v2 & Provenance

- **Protocol:** [phase8k_visa_protocol_v2.yaml](file:///home/gokul-p/Project/Main%20Project/docs/phase8k/phase8k_visa_protocol_v2.yaml) (SHA-256 `98dd373fdea206726f698a1c8053a9fd2ca79d0e770fbac90c64c533756042f0`), preserving [phase8k_visa_protocol_draft.yaml](file:///home/gokul-p/Project/Main%20Project/docs/phase8k/phase8k_visa_protocol_draft.yaml) untouched.
- **Lock:** [phase8k_visa_protocol_v2_lock.json](file:///home/gokul-p/Project/Main%20Project/docs/phase8k/phase8k_visa_protocol_v2_lock.json)
- **Dataset & License:** VisA (`amazon-science/spot-diff`), **CC BY 4.0**, pinned commit `2a692ab575001cbde74d402d897a7286086c6199`.
- **Holdout Scope:** Project-level holdout (VisA was never downloaded, inspected, or used in prior project experiments or reports; does not prove pretrained ImageNet-1k or LVD-142M backbones never encountered web images).
- **Verified Backbones:**
  - `resnet50.a1_in1k` (`out_indices=(1,)`, `s0: 112x112`, `256-dim`), HF snapshot `767268603ca0cb0bfe326fa87277f19c419566ef`, `model.safetensors` SHA-256 `773525d5821de224f8f30c33377b7a795d7863e08522698200d3217d3f2a41bb`.
  - `vit_small_patch14_dinov2.lvd142m` (`blocks [6, 11, 9]` primary + `b3` at `112x112` for Option B `s0` controls), HF snapshot `4610ca143709d58a633b6397a74412c2c3842454`, `model.safetensors` SHA-256 `04d27f3400d059fc0cfd7d17dd1909a75bf3ea8fb3eeb48b97cb99e57ee20081`.

## 2. Acquisition, Isolation & Exact Integer 90/5 Targets

Executed by [phase8k_acquire.py](file:///home/gokul-p/Project/Main%20Project/model/stage2/phase8k_acquire.py); audit saved to [visa_acquisition_audit.json](file:///home/gokul-p/Project/Main%20Project/docs/phase8k/visa_acquisition_audit.json).

- **Archive:** `VisA_20220922.tar` (`1,929,840,640` bytes, SHA-256 `2eb8690c803ab37de0324772964100169ec8ba1fa3f7e94291c9ca673f40f362`).
- **Split CSV:** `split_csv/1cls.csv` (SHA-256 `a48557e6033318cb90556f706196bc9d247a776a23ea51aecee5a80dd0332995`). Note: `1cls.csv` uses `candle` (singular), corrected in v2 before acquisition.
- **Train-Normal Manifest:** `runs/phase8k/train_normals_manifest.json` (SHA-256 `7fb16a526e2c670c502f610b64e5ffb614ed8955aaee52b1673ff9a25d7e1c6c`), `8,659` `train` normal images (`0` duplicate image SHA-256 groups), split deterministically by `sha256(sample_id)` into `59` `calib_nominal` (`708` total) and `7,951` `rebuilt_fit`.
- **Isolation Check:** `test_images_extracted = 0`, `test_masks_extracted = 0`, `test_images_decoded = 0`. `phase8k_fit_step_a.py` reads only `train_normals_manifest.json` and extracted train-normal images.

| Category | Train Normal | Rebuilt Fit | Calib | Test Normal | Test Anomaly | Min TP (>=90%) | Max FP (<=5%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `candle` | 900 | 841 | 59 | 100 | 100 | 90 | 5 |
| `capsules` | 542 | 483 | 59 | 60 | 100 | 90 | 3 |
| `cashew` | 450 | 391 | 59 | 50 | 100 | 90 | 2 |
| `chewinggum` | 453 | 394 | 59 | 50 | 100 | 90 | 2 |
| `fryum` | 450 | 391 | 59 | 50 | 100 | 90 | 2 |
| `macaroni1` | 900 | 841 | 59 | 100 | 100 | 90 | 5 |
| `macaroni2` | 900 | 841 | 59 | 100 | 100 | 90 | 5 |
| `pcb1` | 904 | 845 | 59 | 100 | 100 | 90 | 5 |
| `pcb2` | 901 | 842 | 59 | 100 | 100 | 90 | 5 |
| `pcb3` | 905 | 846 | 59 | 101 | 100 | 90 | 5 |
| `pcb4` | 904 | 845 | 59 | 101 | 100 | 90 | 5 |
| `pipe_fryum` | 450 | 391 | 59 | 50 | 100 | 90 | 2 |
| **Total** | **8,659** | **7,951** | **708** | **962** | **1,200** | **1,080** | **48** |

## 3. Resource Profile & Step A Execution

Executed by [phase8k_fit_step_a.py](file:///home/gokul-p/Project/Main%20Project/model/stage2/phase8k_fit_step_a.py) on local GTX 1650 + CPU.

- **Single-Category Profile (`cashew`):** [resource_profile.json](file:///home/gokul-p/Project/Main%20Project/docs/phase8k/resource_profile.json) — `520.47s`, peak RSS `1.977 GiB`, max VRAM `1,067.64 MB`, projected Step B `~22.69 min`.
- **Full 12-Category Fit:** Peak RSS `2.42 GiB` (`2,600,423,424` bytes, well under `6.0 GiB` target / `8.0 GiB` hard stop), max VRAM `1,069.52 MB`, `75.84 GB` (`~70.63 GiB`) free disk remaining (`>= 15 GiB`).
- **Option B Head Checkpoint:** `runs/phase8k/step_a_cache/option_b_heads.pt` (SHA-256 `eab279de95a6cb12dfc15348fdfa878ea3c6e5217b08c337f8fd53c7f7dd4872`, trained 15 epochs on `rebuilt_fit` clean + synthetic streams in `42,586.99s`).
- **Locked Thresholds:** [step_a_thresholds_lock.json](file:///home/gokul-p/Project/Main%20Project/docs/phase8k/step_a_thresholds_lock.json). All 48 arm-category pairs (`G3_J3`, `LEARNED_PRODUCT`, `ADAPTIVE_SPATIAL`, `ADAPTIVE_SHUFFLED` × 12 categories) verified `k = 57/59`, `calib_self_fp = 2`, `operator = strict_gt`, matching split-conformal `p <= 0.05`.

## 4. Verification & Step B Readiness Checklist

- `python -m pytest tests/test_phase8k_readiness.py tests/test_phase8k_step_a.py -q`: **5 passed**.
- Zero VisA test images extracted, decoded, predicted on, or scored (`test_images_decoded = 0`, `test_predictions_generated = 0`).
- **Ready for Step B** upon explicit user approval: sealed test inference on `VisA_20220922.tar` `test` split (`962` normal + `1,200` anomaly) -> hash sealed predictions -> read-only evaluation against `1cls.csv` labels and masks.

