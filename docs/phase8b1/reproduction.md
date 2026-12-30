# Phase 8B.1 — Reproduction Commands

All Phase 8B.1 checks are CPU-only and offline:

```bash
# 1. Run Phase 8B.1 audit (generates CSV/JSON outputs and parity check)
PYTHONPATH=. python3 model/stage2/phase8b1_audit.py

# 2. Run Phase 8B.1 regression tests
PYTHONPATH=. pytest tests/test_phase8b1_audit.py -q
```

