# Phase 8Q.2 Reproduction Steps

1. Run Phase 8K–8Q.2 unit & regression tests:
   `python -m pytest tests/test_phase8q2_eval.py tests/test_phase8q1_audit.py tests/test_phase8q_fusion.py tests/test_phase8p_audit.py tests/test_phase8o_overlap.py tests/test_phase8n_tiled.py tests/test_phase8m_aggregation.py tests/test_phase8l_audit.py tests/test_phase8k*.py -q`
2. Run frozen `T=2.0` real-defect localization evaluation on archived AD1 `test_final` maps:
   `python -m model.stage2.phase8q2_eval`

