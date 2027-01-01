# Phase 8N Reproduction Steps

1. Run unit & regression tests:
   `python -m pytest tests/test_phase8n_tiled.py -q`
2. Profile `screw` nominal extraction & FP32 bank replay:
   `python -m model.stage2.phase8n_run --profile-only`
3. Run full 5-category fit, FP32 bank replay, test prediction, and bounded evaluation:
   `python -m model.stage2.phase8n_run --run-all --evaluate`

