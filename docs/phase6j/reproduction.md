# Phase 6J Reproduction

1. Run Phase 6J unit tests:
```bash
PYTHONPATH=. pytest tests/test_phase6j_size_balanced.py -q
```

2. Profile `screw` on GTX 1650:
```bash
PYTHONPATH=. python3 model/stage2/phase6j_run.py --profile-only
```

3. Run full 5-category Phase 6J 2×2 experiment:
```bash
PYTHONPATH=. python3 model/stage2/phase6j_run.py
```

