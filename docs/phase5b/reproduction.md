# Phase 5B Reproduction Guide

```bash
# 1. Run live AD1 parity benchmark (1,725 images) + export 14-product demo bundle
PYTHONPATH=. python3 model/stage5/phase5b_parity_and_export.py

# 2. Run latency & resource benchmark (cold, warm, LRU=4 switching)
PYTHONPATH=. python3 model/stage5/phase5b_latency_benchmark.py

# 3. Run Phase 5B unit/API tests and full pytest suite
PYTHONPATH=. pytest tests/test_phase5b_live_and_v2.py -q
PYTHONPATH=. pytest -q --tb=short
```

