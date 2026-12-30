# Phase 8C — Reproduction Commands

All Phase 8C analyses are CPU-only and offline on archived Phase 8B/8B.2 outputs:

```bash
# 1. Run offline score-aggregation, branch-tail, and continuous complementarity diagnostics
PYTHONPATH=. python3 model/stage2/phase8c_analyze.py

# 2. Run Phase 8C regression tests & verify all prior locks
PYTHONPATH=. pytest tests/test_phase8c_analysis.py -q
```

