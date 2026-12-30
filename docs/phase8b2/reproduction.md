# Phase 8B.2 — Reproduction Commands

```bash
# 1. Verify inputs, freeze protocol lock, and run bounded-merge stress tests
PYTHONPATH=. python3 model/stage2/phase8b2_prepare.py

# 2. Run sequential isolated CPU rescoring workers (40 pairs + 5 stage_c_native)
PYTHONPATH=. python3 model/stage2/phase8b2_supervisor.py

# 3. Aggregate results, verify image-level invariance, and compute paired bootstrap CIs
PYTHONPATH=. python3 model/stage2/phase8b2_aggregate.py

# 4. Run Phase 8B.2 regression tests
PYTHONPATH=. pytest tests/test_phase8b2_rescoring.py -q
```

