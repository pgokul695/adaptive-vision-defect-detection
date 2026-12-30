# Phase 8E — Reproduction Commands

```bash
# 1. Profile DINOv2 ViT-S/14 extraction & spatial alignment on screw train_nominal
PYTHONPATH=. python3 model/stage2/phase8e_dinov2.py --profile-only

# 2. Build all 5 DINOv2 scale-2 banks, fit N2, and extract calib_nominal + test_final
PYTHONPATH=. python3 model/stage2/phase8e_dinov2.py --run-all

# 3. Calibrate S-T/S-M/V-T/V-M and evaluate native localization & complementarity
PYTHONPATH=. python3 model/stage2/phase8e_evaluate.py

# 4. Run Phase 8E regression tests
PYTHONPATH=. pytest tests/test_phase8e_scale2_dino.py -q
```

