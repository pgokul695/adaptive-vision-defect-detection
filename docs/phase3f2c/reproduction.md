# Phase 3F.2C & 3F.2C-R Reproduction Guide

```bash
# 1. Run Phase 3F.2C-R stress & parity tests (O(1)-RAM external k-way merge)
PYTHONPATH=. python3 model/stage2/phase3f2cr_stress_test.py

# 2. Run locked AD2 test_public inference + bounded-memory native scoring
PYTHONPATH=. python3 model/stage2/phase3f2c_eval_public.py --infer --score

# 3. Run paired comparisons, LOCO sensitivity, post-eval lock check, and figures
PYTHONPATH=. python3 model/stage2/phase3f2c_analyze.py

# 4. Run regression tests
PYTHONPATH=. pytest tests/test_phase3f2b_aupro_bounded.py tests/test_phase3f2c_eval_public.py -q
```

