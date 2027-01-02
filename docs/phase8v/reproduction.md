# Phase 8V Reproduction

```bash
python -m pytest tests/test_phase8v_run.py -q
python -m model.stage2.phase8v_run --profile-bottle
python -m model.stage2.phase8v_run --calibrate-all
python -m model.stage2.phase8v_run --predict-test
python -m model.stage2.phase8v_run --evaluate
```

