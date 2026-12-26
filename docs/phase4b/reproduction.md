# Phase 4B Reproduction Commands

```bash
# 1. Full-image pipeline control (CPU, saved OOF predictions)
PYTHONPATH=. python3 model/stage4/phase4b_step2_full_control.py

# 2. Freeze Phase 4B protocol & lock
sha256sum docs/phase4b/phase4b_protocol.yaml

# 3. Train/evaluate D & E classifiers on cached embeddings + region-quality audit (CPU)
PYTHONPATH=. python3 model/stage4/phase4b_run.py

# 4. Run Phase 4B + full regression suite
PYTHONPATH=. pytest \
  tests/test_phase4b_subclassification.py \
  tests/test_phase4a_subclassification.py \
  tests/test_phase3f1_patch_nn.py \
  tests/test_phase3e1_aupro_reference.py \
  tests/test_phase3c2_accumulation_and_runner.py \
  tests/test_phase3a_stage2_infra.py \
  tests/test_phase2_category_classifier.py \
  tests/test_phase1_dataset_infra.py \
  tests/test_phase0_regression.py -q
```

