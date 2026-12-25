# Phase 3E.1 Reproduction Commands

```bash
# 1. Reference AUPRO unit tests
PYTHONPATH=. pytest tests/test_phase3e1_aupro_reference.py -v

# 2. Full 180-row & false-alarm reconciliation
PYTHONPATH=. python3 model/stage2/phase3e1_reconcile.py

# 3. Full regression suite
PYTHONPATH=. pytest \
  tests/test_phase3e1_aupro_reference.py \
  tests/test_phase3c2_accumulation_and_runner.py \
  tests/test_phase3a_stage2_infra.py \
  tests/test_phase2_category_classifier.py \
  tests/test_phase1_dataset_infra.py \
  tests/test_phase0_regression.py -q
```

