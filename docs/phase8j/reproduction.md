# Phase 8J — Reproduction Commands

```bash
# 1. CPU audit of G3 C0/C1 transitions, 32 combos, and nominal source inventory
PYTHONPATH=. python3 model/stage2/phase8j_audit_and_plan.py

# 2. Profile screw matched-bank G3
PYTHONPATH=. python3 model/stage2/phase8j_run.py --profile-only

# 3. Build matched-bank G3 and extract scores across all 5 categories
PYTHONPATH=. python3 model/stage2/phase8j_run.py --run-all

# 4. Fit J2/J3 nominal thresholds and evaluate J0, J1, J2, J3
PYTHONPATH=. python3 model/stage2/phase8j_evaluate.py

# 5. Run Phase 8J regression tests
PYTHONPATH=. pytest tests/test_phase8j_matched_calibration.py -q
```

