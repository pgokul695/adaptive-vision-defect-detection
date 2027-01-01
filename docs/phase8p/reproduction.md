# Phase 8P Reproduction Steps

1. Run Phase 8K–8P unit & regression tests:
   `python -m pytest tests/test_phase8p_audit.py tests/test_phase8o_overlap.py tests/test_phase8n_tiled.py tests/test_phase8m_aggregation.py tests/test_phase8l_audit.py tests/test_phase8k*.py -q`
2. Run CPU-only paired `P1 vs P0` audit:
   `python -m model.stage2.phase8p_audit`

