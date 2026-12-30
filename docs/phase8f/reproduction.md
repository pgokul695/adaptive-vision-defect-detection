# Phase 8F — Reproduction Commands

```bash
# 1. Run Phase 8F CPU diagnostic analysis and generate figures
PYTHONPATH=. python3 model/stage2/phase8f_analyze.py

# 2. Run Phase 8F regression tests
PYTHONPATH=. pytest tests/test_phase8f_audit.py -q
```

