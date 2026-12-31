# Phase 8I — Reproduction Commands

```bash
# 1. Run Phase 8I CPU-only audit (provenance, C0/C1/C2/C3, shift, adaptive transfer)
PYTHONPATH=. python3 model/stage2/phase8i_audit.py

# 2. Run Phase 8I regression tests
PYTHONPATH=. pytest tests/test_phase8i_calibration.py -q
```

