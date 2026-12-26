# Phase 3F.1 Reproduction Commands

```bash
# 1. Verify Protocol v2 SHA-256
sha256sum docs/phase3e1/phase3f_protocol.yaml docs/phase3f1/phase3f1_protocol_v2.yaml

# 2. Run PatchNN unit tests
PYTHONPATH=. pytest tests/test_phase3f1_patch_nn.py -v

# 3. Profile, build 15 banks, calibrate on calib_nominal, and evaluate AD1 test_final
PYTHONPATH=. python3 model/stage2/phase3f1_run.py

# 4. Compare against archived A0/A3, miss/FP recovery, and Phase 4 readiness
PYTHONPATH=. python3 model/stage2/phase3f1_analyze.py

# 5. Full regression suite
PYTHONPATH=. pytest \
  tests/test_phase3f1_patch_nn.py \
  tests/test_phase3e1_aupro_reference.py \
  tests/test_phase3c2_accumulation_and_runner.py \
  tests/test_phase3a_stage2_infra.py \
  tests/test_phase2_category_classifier.py \
  tests/test_phase1_dataset_infra.py \
  tests/test_phase0_regression.py -q
```
