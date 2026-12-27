# Phase 5A Reproduction Guide

```bash
# 1. Verify cross-study joins, leakage isolation, and 595/291/342/42 baseline
PYTHONPATH=. python3 model/stage5/phase5a_verify_join.py

# 2. Run archived AD1 end-to-end routing replay
PYTHONPATH=. python3 model/stage5/phase5a_replay.py

# 3. Run Phase 5A unit tests
PYTHONPATH=. pytest tests/test_phase5a_routing.py -q
```

