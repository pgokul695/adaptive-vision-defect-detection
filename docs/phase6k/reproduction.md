# Phase 6K Reproduction

1. Run Phase 6K unit, geometry, capacity-parity, and gradient tests:
```bash
PYTHONPATH=. pytest tests/test_phase6k_context.py -q
```

2. Profile `screw` on GTX 1650:
```bash
PYTHONPATH=. python3 model/stage2/phase6k_run.py --profile-only
```

3. Run full 5-category Phase 6K experiment (`K_LOCAL` vs `K_HIER` + interventions):
```bash
PYTHONPATH=. python3 model/stage2/phase6k_run.py
```

