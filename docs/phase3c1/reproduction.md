# Phase 3C.1 — Reproduction Commands

```bash
# 1. Run Phase 3C.1 9-trajectory matrix (resumable, atomic done.json)
python3 model/stage2/phase3c1_runner.py

# 2. Run paired analysis, A6/A7 interventions, and B=1 latency profiling
python3 model/stage2/phase3c1_analyze.py

# 3. Run all 24 regression tests across Phases 0, 1, 2, and 3A
PYTHONPATH=. pytest tests/test_phase3a_stage2_infra.py tests/test_phase2_category_classifier.py tests/test_phase1_dataset_infra.py tests/test_phase0_regression.py -v
```

