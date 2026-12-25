# Phase 3D Reproduction Commands

All Phase 3D steps ran locally on an NVIDIA GeForce GTX 1650 (4 GB VRAM) in FP32 without modifying production checkpoints or retraining any models.

## 1. Pre-Evaluation Integrity Gate & Calibration Freeze
```bash
PYTHONPATH=. python3 model/stage2/phase3d_gate_and_calibrate.py
```

## 2. Official `test_final` Inference (`20,700` Prediction Records)
```bash
PYTHONPATH=. python3 model/stage2/phase3d_evaluate.py
```

## 3. Metrics, Uncertainty, Transfer & Resource Profiling
```bash
PYTHONPATH=. python3 model/stage2/phase3d_analyze.py
```

## 4. Figures & Failure Analysis
```bash
PYTHONPATH=. python3 model/stage2/phase3d_figures_and_failures.py
```

## 5. Regression Tests
```bash
PYTHONPATH=. pytest \
  tests/test_phase3c2_accumulation_and_runner.py \
  tests/test_phase3a_stage2_infra.py \
  tests/test_phase2_category_classifier.py \
  tests/test_phase1_dataset_infra.py \
  tests/test_phase0_regression.py -v
```

