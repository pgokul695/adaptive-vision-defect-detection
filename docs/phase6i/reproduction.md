# Phase 6I Reproduction

1. Run Phase 6I unit tests:
```bash
PYTHONPATH=. pytest tests/test_phase6i_reliability.py -q
```

2. Profile `screw` on GTX 1650:
```bash
PYTHONPATH=. python3 model/stage2/phase6i_run.py --profile-only
```

3. Run matched `CONTROL` vs `RELIABILITY_S2` experiment:
```bash
PYTHONPATH=. python3 model/stage2/phase6i_run.py
```

