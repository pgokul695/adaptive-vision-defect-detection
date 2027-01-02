# Phase 8Q.1 Reproduction Steps

1. Run Phase 8K–8Q.1 unit & regression tests:
   `python -m pytest tests/test_phase8q1_audit.py tests/test_phase8q_fusion.py tests/test_phase8p_audit.py tests/test_phase8o_overlap.py tests/test_phase8n_tiled.py tests/test_phase8m_aggregation.py tests/test_phase8l_audit.py tests/test_phase8k*.py -q`
2. Run offline `T1` vs `T2` saturation and utility audit on cached `dev_val` streams:
   `python -m model.stage2.phase8q1_audit`

