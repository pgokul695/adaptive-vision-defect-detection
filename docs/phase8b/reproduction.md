# Phase 8B & 8B-R Reproduction Steps

```bash
# 1. Profile screw (train_nominal + calib_nominal)
PYTHONPATH=. python3 model/stage2/phase8b_run.py --profile-only

# 2. Run frozen calibration & test_final inference (resumable per category)
PYTHONPATH=. python3 model/stage2/phase8b_run.py --run

# 3. Run bounded-memory isolated CPU workers (Stage C + Stage DE)
PYTHONPATH=. python3 model/stage2/phase8br_supervisor.py

# 4. Aggregate tables, bootstrap, figures, and lazy explainability gallery
PYTHONPATH=. python3 model/stage2/phase8br_aggregate.py

# 5. Run Phase 8B-R numerical parity & recovery tests
PYTHONPATH=. pytest tests/test_phase8br_bounded_evaluation.py tests/test_phase8br_recovery.py -q
```

