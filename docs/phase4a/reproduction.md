# Phase 4A Reproduction Commands

```bash
# 1. Bounded P0 per-category calibration analysis
PYTHONPATH=. python3 model/stage2/phase4a_calib_analysis.py

# 2. Freeze 5-fold StratifiedGroupKFold CV manifest & protocol
PYTHONPATH=. python3 model/stage4/phase4a_manifest.py

# 3. Extract frozen ResNet-50 embeddings & evaluate Settings A/B/C/D
PYTHONPATH=. python3 model/stage4/phase4a_run.py

# 4. Run Phase 4A + full regression suite
PYTHONPATH=. pytest \
  tests/test_phase4a_subclassification.py \
  tests/test_phase3f1_patch_nn.py \
  tests/test_phase3e1_aupro_reference.py \
  tests/test_phase3c2_accumulation_and_runner.py \
  tests/test_phase3a_stage2_infra.py \
  tests/test_phase2_category_classifier.py \
  tests/test_phase1_dataset_infra.py \
  tests/test_phase0_regression.py -q
```

