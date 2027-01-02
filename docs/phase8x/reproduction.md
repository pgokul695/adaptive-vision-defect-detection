# Phase 8X Reproduction

```bash
python -m pytest tests/test_phase8x_run.py -q
python -m model.stage2.phase8x_run --fit-and-calibrate
python -m model.stage2.phase8x_run --predict-test
python -m model.stage2.phase8x_run --evaluate
```

