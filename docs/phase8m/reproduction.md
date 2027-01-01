# Phase 8M Reproduction Steps

1. Run regression tests:
   `python -m pytest tests/test_phase8m_aggregation.py -q`
2. Profile single-product extraction & verify Phase 8J parity on `screw`:
   `python -m model.stage2.phase8m_run --profile-only`
3. Extract remaining 4 AD1 products (`cable`, `grid`, `capsule`, `wood`) and run S1–S4 calibration, evaluation, mechanism analysis, and 2,000-replicate paired bootstrap:
   `python -m model.stage2.phase8m_run --extract-all --analyze-all`

