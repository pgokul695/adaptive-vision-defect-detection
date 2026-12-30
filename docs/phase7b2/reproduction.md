# Phase 7B.2 Reproduction Steps (Offline Preparation)

```bash
# 1. Run Phase 7A, 7B, 7B.1, and 7B.2 offline regression tests (0 network calls)
PYTHONPATH=. pytest \
  tests/test_phase7a_xai.py \
  tests/test_phase7b_xai.py \
  tests/test_phase7b1_multimodel_xai.py \
  tests/test_phase7b2_low_reasoning.py -q

# 2. Build Phase 7B.2 immutable lock, dry-run preview, and blinded 3-way kit (0 API calls)
PYTHONPATH=. python3 model/stage2/phase7b2_runner.py
```

