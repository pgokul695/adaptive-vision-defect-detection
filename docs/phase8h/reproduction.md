# Phase 8H — Reproduction Commands

```bash
# 1. Profile screw train_nominal clean+synthetic N2 extraction
PYTHONPATH=. python3 model/stage2/phase8h_train_and_eval.py --profile-only

# 2. Extract clean+synthetic N2 streams for all 5 categories
PYTHONPATH=. python3 model/stage2/phase8h_train_and_eval.py --extract-train

# 3. Train heads (seed 42), run dev screen, calibrate, and evaluate all 9 arms
PYTHONPATH=. python3 model/stage2/phase8h_fit_and_eval.py

# 4. Run Phase 8H regression tests
PYTHONPATH=. pytest tests/test_phase8h_adaptive.py -q
```

