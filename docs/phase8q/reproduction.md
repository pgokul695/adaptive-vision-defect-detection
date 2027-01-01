# Phase 8Q Reproduction Steps

1. Run Phase 8K–8Q unit & regression tests:
   `python -m pytest tests/test_phase8q_fusion.py tests/test_phase8p_audit.py tests/test_phase8o_overlap.py tests/test_phase8n_tiled.py tests/test_phase8m_aggregation.py tests/test_phase8l_audit.py tests/test_phase8k*.py -q`
2. Profile `screw` paired `A` + `C` `rebuilt_fit` stream extraction:
   `python -m model.stage2.phase8q_run --profile-only`
3. Extract remaining 4 products' `rebuilt_fit` streams, train `Q3..Q6` (`seed=42`), and run the frozen `dev_val` screen:
   `python -m model.stage2.phase8q_run --extract-all --train-and-dev`

