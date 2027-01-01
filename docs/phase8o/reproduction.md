# Phase 8O Reproduction Steps

1. Run Phase 8K–8O unit & regression tests:
   `python -m pytest tests/test_phase8o_overlap.py tests/test_phase8n_tiled.py tests/test_phase8m_aggregation.py tests/test_phase8l_audit.py tests/test_phase8k*.py -q`
2. Profile `screw` nominal extraction & FP32 bank replay:
   `python -m model.stage2.phase8o_run --profile-only`
3. Run full 5-category fit, FP32 bank replay, test prediction, and bounded evaluation:
   `python -m model.stage2.phase8o_run --run-all --evaluate`

