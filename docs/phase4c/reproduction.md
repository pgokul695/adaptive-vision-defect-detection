# Phase 4C Reproduction Commands

```bash
# 1. Verify Phase 4C protocol SHA-256
sha256sum docs/phase4c/phase4c_protocol.yaml

# 2. Run Phase 4C crop window unit tests
PYTHONPATH=. pytest tests/test_phase4c_crops.py -v

# 3. Profile, extract F & G embeddings, fit 5-fold classifiers, evaluate & audit coverage
PYTHONPATH=. python3 model/stage4/phase4c_run.py

# 4. Run full regression suite
PYTHONPATH=. pytest \
  tests/test_phase4c_crops.py \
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
