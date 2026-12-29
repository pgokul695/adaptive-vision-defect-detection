# Phase 6M Reproduction

1. Run Phase 6M unit, geometry, padding-mask, and gradient tests:
```bash
PYTHONPATH=. pytest tests/test_phase6m_cross_attn.py -q
```

2. Profile `screw` on GTX 1650:
```bash
PYTHONPATH=. python3 model/stage2/phase6m_run.py --profile-only
```

3. Run full 5-category Phase 6M training and evaluation (or resume evaluation from saved checkpoints):
```bash
PYTHONPATH=. python3 model/stage2/phase6m_run.py
# Or resume evaluation using /dev/shm scratch:
PYTHONPATH=. python3 model/stage2/phase6m_eval_resume.py
```

