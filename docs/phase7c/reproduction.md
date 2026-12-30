# Phase 7C Reproduction Steps (CPU-Only, Offline)

```bash
# 1. Run quantitative analysis (5A-5D), 762-case 3-level renderer, and 8 figures
PYTHONPATH=. python3 model/stage2/phase7c_analysis.py

# 2. Build 24-case blinded human review kit and offline HTML interface
PYTHONPATH=. python3 -c "from model.stage2.phase7c_human_study import build_human_study_kit; build_human_study_kit()"

# 3. Run Phase 7A-7C offline regression suite
PYTHONPATH=. pytest \
  tests/test_phase7a_xai.py \
  tests/test_phase7b_xai.py \
  tests/test_phase7b1_multimodel_xai.py \
  tests/test_phase7b2_low_reasoning.py \
  tests/test_phase7b2a_validator.py \
  tests/test_phase7b2b_semantics.py \
  tests/test_phase7b2c_hybrid.py \
  tests/test_phase7c_xai.py -q
```

