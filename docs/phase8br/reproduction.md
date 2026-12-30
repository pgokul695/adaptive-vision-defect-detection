# Phase 8B-R Reproduction Steps

```bash
PYTHONPATH=. pytest tests/test_phase8br_bounded_evaluation.py tests/test_phase8br_recovery.py -q
PYTHONPATH=. python3 model/stage2/phase8br_supervisor.py
PYTHONPATH=. python3 model/stage2/phase8br_aggregate.py
```

