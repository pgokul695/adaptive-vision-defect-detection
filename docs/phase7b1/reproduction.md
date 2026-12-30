# Phase 7B.1 Reproduction Steps

```bash
# 1. Run Phase 7A, 7B, and 7B.1 offline tests (zero network calls)
PYTHONPATH=. pytest tests/test_phase7a_xai.py tests/test_phase7b_xai.py tests/test_phase7b1_multimodel_xai.py -q

# 2. Build protocol lock, sanitized inputs, dry-run preview, and blinded 3-way kit (0 API calls)
PYTHONPATH=. python3 model/stage2/phase7b1_runner.py
```

