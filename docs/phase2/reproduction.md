# Phase 2 — Reproduction Guide

```bash
# 1. Run Phase 2 Stage 1 closed-set & open-set benchmarks (resumable cache in runs/phase2/cache)
python3 model/category_classifier/benchmark.py

# 2. Run all Phase 0, Phase 1, and Phase 2 tests
PYTHONPATH=. pytest tests/test_phase2_category_classifier.py tests/test_phase1_dataset_infra.py tests/test_phase0_regression.py -v
```

