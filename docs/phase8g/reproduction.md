# Phase 8G — Reproduction Commands

```bash
# 1. Profile screw train_nominal multi-block DINOv2 + CNN scale-0 extraction
PYTHONPATH=. python3 model/stage2/phase8g_extract.py --profile-only

# 2. Extract N2 maps for all 5 categories (G1, G2, G3)
PYTHONPATH=. python3 model/stage2/phase8g_extract.py --run-all

# 3. Calibrate and evaluate G0, G1, G2, G3 with native localization & paired bootstrap
PYTHONPATH=. python3 model/stage2/phase8g_evaluate.py

# 4. Run Phase 8G regression tests
PYTHONPATH=. pytest tests/test_phase8g_multidepth.py -q
```

