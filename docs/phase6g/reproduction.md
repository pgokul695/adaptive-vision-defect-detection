# Phase 6G Reproduction

1. Run unit, endpoint, gradient, pairing, and intervention tests:
```bash
PYTHONPATH=. pytest tests/test_phase6g_scale2_fusion.py -q
```

2. Profile `screw` on GTX 1650:
```bash
PYTHONPATH=. python3 model/stage2/phase6g_run.py --profile-only
```

3. Run full 5-category Phase 6G training, controls, and evaluation:
```bash
PYTHONPATH=. python3 model/stage2/phase6g_run.py
```

