# Phase 3C.2 Execution Report — Full 15-Category Strict One-Class Training

## 1. Initial State
- Completed Phases 0–3C.1 and Phase 3C.2 Sections 1–5 (pilot reconciliation, A6 extended interventions, metric reconciliation, full 15-category protocol freeze, compute profiling).
- Strict one-class manifest: `P1_ONE_CLASS` (`model/data/manifests/v1/p1_one_class_mvtec_ad1.json`, hash `8e12762a4c8f9888fa3ce0f881851fbf4f9c2436e19bad56b6316ea8e5fcf2ef`), comprising `2,905` normal training images, `362` validation normals, `362` calibration normals, and `1,725` official test images (untouched).
- Frozen 15-category development suites (`runs/phase3c2/full_15cat_val_suites.pt`): `V1`, `V2`, and `VN` (`362` clean normal validation images).

## 2. Design Decisions & Justification
- **Final-batch gradient accumulation normalization (`model/stage2/trainer.py`)**: With `2,905` training images, physical `batch_size=4`, `grad_accum_steps=2`, and `drop_last=False`, each epoch has `726` full microbatches + `1` singleton microbatch (`727` microbatches/epoch, `364` updates/epoch, `5,460` total updates across 15 epochs). Fixed the trainer to normalize each microbatch by `actual_window` (`1` on the singleton microbatch instead of `2`). The 5-category pilot had `232` batches/epoch (even), so this fix did not affect pilot comparisons.
- **Local GTX 1650 FP32 execution**: Executed all 12 trajectories locally in FP32 (`use_amp=false`) to avoid Turing FP16 overflow while conserving Colab credits.
- **Paired protocol & isolated evaluation**: Used ground-truth category IDs, frozen backbones in `eval()` mode (including BatchNorm buffers), matched sample ordering/synthetic masks (`witness_head_sha256: ba8901f31d82bc22` verified identical across all 4 `seed=42` architectures), and fixed `5,460`-update endpoints (`last.pt`) for primary comparisons with `best_val` (`best.pt`) reported separately.

## 3. Files Created and Modified
- `model/stage2/trainer.py`: Fixed final-batch gradient accumulation scaling to divide by `actual_window`.
- `model/stage2/phase3c2_runner.py`: Resumable 15-category matrix runner with `--seeds` filtering, atomic `done.json`, checkpoint integrity checks, and matched `A4` initialization.
- `model/stage2/phase3c2_analyze.py`: Full 15-category development evaluation, `calib_nominal` thresholding (`target_fpr=0.05`), paired comparisons, B=1 latency, and SHA-256 checkpoint inventory.
- `tests/test_phase3c2_accumulation_and_runner.py`: Regression tests for singleton-batch gradient accumulation parity and frozen backbone BN invariance.
- `docs/phase3c2/phase3c2_per_run_results.csv`, `docs/phase3c2/phase3c2_per_category_results.csv`, `docs/phase3c2/phase3c2_paired_comparisons.json`, `docs/phase3c2/phase3c2_checkpoint_checksums.json`, `docs/phase3c2/phase3c2_resource_summary.json`, `docs/phase3c2/reproduction.md`, `docs/phase3c2/phase3c2_report.md`.

## 4. Commands Executed
1. `PYTHONPATH=. python3 model/stage2/phase3c2_runner.py --seeds 42`
2. `PYTHONPATH=. python3 model/stage2/phase3c2_runner.py --seeds 123 456`
3. `PYTHONPATH=. python3 model/stage2/phase3c2_analyze.py`
4. `PYTHONPATH=. pytest tests/test_phase3c2_accumulation_and_runner.py tests/test_phase3a_stage2_infra.py tests/test_phase2_category_classifier.py tests/test_phase1_dataset_infra.py tests/test_phase0_regression.py -v`

## 5. Tests Executed & Actual Results
- **26 passed, 0 failed** in `65.72s` across all 5 regression suites:
  - `tests/test_phase3c2_accumulation_and_runner.py`: 2 passed
  - `tests/test_phase3a_stage2_infra.py`: 7 passed
  - `tests/test_phase2_category_classifier.py`: 6 passed
  - `tests/test_phase1_dataset_infra.py`: 7 passed
  - `tests/test_phase0_regression.py`: 4 passed

## 6. Development Metrics & Paired Comparisons (Synthetic Dev Suites Only)
> All values below are on frozen 15-category synthetic development suites (`V1`, `V2`, `VN`) calibrated on `P1 calib_nominal` (`target_fpr=0.05`). Official `test_final` was **not** accessed.

### 6.1 Per-Architecture Summary (Mean ± Std across seeds `42, 123, 456`)
| Checkpoint | Architecture | V1 Pixel AUPR | V1 AUPRO@0.30 | V1 Img AUROC | V1 Dice | V2 Pixel AUPR | V2 AUPRO@0.30 | VN Img FPR (Rejected/362) |
|---|---|---|---|---|---|---|---|---|
| `endpoint_5460` | `A3_FIXED_FUSION` | `0.9823 ± 0.0011` | `0.9758 ± 0.0030` | `0.9971 ± 0.0010` | `0.9602` | `0.9858 ± 0.0011` | `0.9879 ± 0.0003` | `0.0810 ± 0.0235` (`39, 26, 23`) |
| `endpoint_5460` | `A4_ADAPTIVE_FUSION` | `0.9818 ± 0.0026` | `0.9756 ± 0.0029` | `0.9983 ± 0.0010` | `0.9609` | `0.9868 ± 0.0008` | `0.9883 ± 0.0010` | `0.0737 ± 0.0194` (`34, 26, 20`) |
| `endpoint_5460` | `A6_FILM` | `0.9814 ± 0.0019` | `0.9754 ± 0.0034` | `0.9961 ± 0.0041` | `0.9608` | `0.9866 ± 0.0009` | `0.9884 ± 0.0011` | `0.0599 ± 0.0200` (`30, 18, 17`) |
| `endpoint_5460` | `A0_CNN_ONLY` | `0.9752 ± 0.0016` | `0.9719 ± 0.0022` | `0.9973 ± 0.0004` | `0.9487` | `0.9827 ± 0.0022` | `0.9854 ± 0.0018` | `0.0534 ± 0.0105` (`15, 22, 21`) |
| `best_val` | `A3_FIXED_FUSION` | `0.9822 ± 0.0009` | `0.9750 ± 0.0026` | `0.9975 ± 0.0013` | `0.9600` | `0.9864 ± 0.0004` | `0.9887 ± 0.0018` | `0.0718 ± 0.0319` (`39, 17, 22`) |
| `best_val` | `A4_ADAPTIVE_FUSION` | `0.9812 ± 0.0028` | `0.9739 ± 0.0021` | `0.9970 ± 0.0017` | `0.9604` | `0.9874 ± 0.0001` | `0.9891 ± 0.0029` | `0.0645 ± 0.0304` (`34, 12, 24`) |
| `best_val` | `A6_FILM` | `0.9811 ± 0.0020` | `0.9738 ± 0.0022` | `0.9941 ± 0.0051` | `0.9605` | `0.9872 ± 0.0003` | `0.9891 ± 0.0023` | `0.0543 ± 0.0277` (`30, 10, 19`) |
| `best_val` | `A0_CNN_ONLY` | `0.9741 ± 0.0019` | `0.9706 ± 0.0033` | `0.9973 ± 0.0004` | `0.9485` | `0.9833 ± 0.0023` | `0.9873 ± 0.0012` | `0.0562 ± 0.0211` (`12, 27, 22`) |

### 6.2 Paired Seed Comparisons (`endpoint_5460` Primary)
- **`A4 - A3` (Adaptive vs Fixed Fusion)**:
  - `V1` Pixel AUPR: `-0.0006 ± 0.0018` (wins `1/3`: `+0.0014, -0.0020, -0.0011`; Object `+0.0004`, Texture `-0.0024`), AUPRO `-0.0002 ± 0.0005`.
  - `V2` Pixel AUPR: `+0.0010 ± 0.0003` (wins `3/3`: `+0.0007, +0.0010, +0.0013`; Object `+0.0009`, Texture `+0.0011`), AUPRO `+0.0004 ± 0.0008`.
  - `VN` Img FPR: `-0.0074 ± 0.0070` (`-0.0138, 0.0000, -0.0083`).
- **`A6 - A4` (FiLM Conditioning vs Adaptive Fusion)**:
  - `V1` Pixel AUPR: `-0.0004 ± 0.0008` (wins `1/3`: `-0.0012, +0.0003, -0.0003`; Object `-0.0003`, Texture `-0.0005`), AUPRO `-0.0002 ± 0.0008`.
  - `V2` Pixel AUPR: `-0.0002 ± 0.0003` (wins `1/3`: `+0.0001, -0.0005, -0.0001`; Object `-0.0001`, Texture `-0.0002`), AUPRO `+0.0001 ± 0.0005`.
  - `VN` Img FPR: `-0.0138 ± 0.0073` (`-0.0111, -0.0221, -0.0083`) — consistent reduction in clean-normal false positives across all 3 seeds.
- **`A4 - A0` (Adaptive Fusion vs CNN-Only)**:
  - `V1` Pixel AUPR: `+0.0066 ± 0.0010` (wins `3/3`: `+0.0075, +0.0055, +0.0067`; Object `+0.0053`, Texture `+0.0090`), AUPRO `+0.0037 ± 0.0017`.
  - `V2` Pixel AUPR: `+0.0041 ± 0.0015` (wins `3/3`: `+0.0024, +0.0047, +0.0053`; Object `+0.0035`, Texture `+0.0054`), AUPRO `+0.0030 ± 0.0016`.
  - `VN` Img FPR: `+0.0203 ± 0.0288` (`+0.0525, +0.0111, -0.0028`).

### 6.3 Resource Consumption & Inference Latency
- **Total Training Runtime**: `13.209` GPU hours across 12 trajectories on GTX 1650 (FP32).
- **Failures / Resumptions / Skipped Updates**: `0` failures, `0` resumed runs, `0` AMP skipped updates (`5,460` successful updates on all 12 runs).
- **Total Matrix Storage**: `17.651` GB (`runs/phase3c2/matrix/`).
- **B=1 Inference Latency & Peak VRAM (`seed=42`, `224x224`, CUDA FP32)**:
  - `A0_CNN_ONLY`: `27,486,209` params, `23.23 ± 0.56 ms`, `336.45 MB` peak VRAM.
  - `A3_FIXED_FUSION`: `55,374,715` params, `37.62 ± 0.64 ms`, `555.87 MB` peak VRAM.
  - `A4_ADAPTIVE_FUSION`: `55,769,467` params, `39.10 ± 0.99 ms`, `564.33 MB` peak VRAM.
  - `A6_FILM`: `55,837,531` params, `39.26 ± 0.93 ms`, `572.01 MB` peak VRAM.

## 7. Endpoint Checkpoints Proposed for Phase 3D (`endpoint_5460` `last.pt`)
| Arch | Seed | Path | SHA-256 |
|---|---|---|---|
| `A3_FIXED_FUSION` | 42 | `runs/phase3c2/matrix/A3_FIXED_FUSION_seed42/checkpoints/last.pt` | `c8bb142a41dca527f018d96050b02f8ef9bdc75fa65845de71e090dbf7beeac4` |
| `A3_FIXED_FUSION` | 123 | `runs/phase3c2/matrix/A3_FIXED_FUSION_seed123/checkpoints/last.pt` | `b02e9c905134b764d50156016e43841ada335508fa50acf4ffb7ffb4de5bf953` |
| `A3_FIXED_FUSION` | 456 | `runs/phase3c2/matrix/A3_FIXED_FUSION_seed456/checkpoints/last.pt` | `e1e5c00579b331cc607653c53a23b9ef794e048f02805a9d31e8f43e652f859b` |
| `A4_ADAPTIVE_FUSION` | 42 | `runs/phase3c2/matrix/A4_ADAPTIVE_FUSION_seed42/checkpoints/last.pt` | `a62ecb6feb2de2386fdd56ed1426c86d17ae1ed102428c78cbae02b8f79db345` |
| `A4_ADAPTIVE_FUSION` | 123 | `runs/phase3c2/matrix/A4_ADAPTIVE_FUSION_seed123/checkpoints/last.pt` | `b021ab1d4d72d7c36df79f8734d9b8253ab1714cef9d8ea52eabd99bfac71bca` |
| `A4_ADAPTIVE_FUSION` | 456 | `runs/phase3c2/matrix/A4_ADAPTIVE_FUSION_seed456/checkpoints/last.pt` | `83cc9607412071d1218e3f7f71f7c9dc67088bad8013671766fa7bec7abee1c9` |
| `A6_FILM` | 42 | `runs/phase3c2/matrix/A6_FILM_seed42/checkpoints/last.pt` | `0ecbdaf12eb00dc50426c86d74a0d8dfe6233446fe7fb9177c1f56ddd540069e14e` |
| `A6_FILM` | 123 | `runs/phase3c2/matrix/A6_FILM_seed123/checkpoints/last.pt` | `b30b53a9e05aba765b25d59f6b9fcd856b9744cb362af10376481d566828a684` |
| `A6_FILM` | 456 | `runs/phase3c2/matrix/A6_FILM_seed456/checkpoints/last.pt` | `a72b03a82a0e66e3b5713a24758c8327f74c571d0a6a61669bc5886ff85db2a8` |
| `A0_CNN_ONLY` | 42 | `runs/phase3c2/matrix/A0_CNN_ONLY_seed42/checkpoints/last.pt` | `04b55eab7ab3a62be30561a03be6c7b8026ccd6ef22f138fd64350833a63d091` |
| `A0_CNN_ONLY` | 123 | `runs/phase3c2/matrix/A0_CNN_ONLY_seed123/checkpoints/last.pt` | `1aa5df70450a9157b19acd3a072e9b4acaa1432eeafbcccffe4e95422740f5d7` |
| `A0_CNN_ONLY` | 456 | `runs/phase3c2/matrix/A0_CNN_ONLY_seed456/checkpoints/last.pt` | `64302686eca79300bb1398ae6ef2a3acf7c77a056d1c33a6be45fa10633b1a97` |

## 8. Known Limitations & Remaining Issues
- All metrics in Phase 3C.2 are from synthetic development suites (`V1`, `V2`, `VN`); real-defect generalization on MVTec AD1 `test_final` (`1,725` images) has not been evaluated yet.
- Phase 3D official Stage 2 final evaluation remains pending approval.

## 9. Phase Acceptance Criteria
- **Met**: All 12 trajectories completed `5,460` updates with `0` failures and `0` skipped updates; singleton gradient accumulation verified; paired analysis, resource summary, and endpoint checksums saved; 26/26 regression tests pass; official `test_final` untouched; stopped before Phase 3D.
