# Phase 8D — Reproduction Commands

```bash
# 1. Profile screw train_nominal + calib_nominal on GTX 1650
PYTHONPATH=. python3 model/stage2/phase8d_profile_and_fit.py --profile-only

# 2. Fit train_nominal N1/N2 normalizers & extract calib_nominal maps (all 5 categories)
PYTHONPATH=. python3 model/stage2/phase8d_profile_and_fit.py --run-all

# 3. Verify N0/S0 parity, calibrate thresholds, and evaluate all 12 configs (CPU-only)
PYTHONPATH=. python3 model/stage2/phase8d_evaluate.py

# 4. Run Phase 8D regression tests
PYTHONPATH=. pytest tests/test_phase8d_experiment.py -q
```

