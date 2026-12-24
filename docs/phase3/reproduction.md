# Phase 3A — Reproduction Guide

```bash
# 1. Dry-run Phase 3B pilot matrix
python3 model/stage2/runner.py --matrix docs/phase3/phase3b_pilot_matrix.yaml --dry-run

# 2. Run all Phase 0, 1, 2, and 3A tests
PYTHONPATH=. pytest tests/test_phase3a_stage2_infra.py tests/test_phase2_category_classifier.py tests/test_phase1_dataset_infra.py tests/test_phase0_regression.py -v
```

