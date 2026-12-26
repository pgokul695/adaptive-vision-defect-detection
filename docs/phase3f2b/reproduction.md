# Phase 3F.2B Reproduction Commands

```bash
# 1. Verify Phase 3F.2A protocol & normal manifest hashes
sha256sum docs/phase3f2a/phase3f2_protocol_v1.yaml docs/phase3f2a/ad2_normal_manifest.json

# 2. Validate bounded-memory exact AUPRO@0.05
PYTHONPATH=. pytest tests/test_phase3f2b_aupro_bounded.py -v

# 3. Build & hash all 8 AD2 P0_PATCH_NN banks
PYTHONPATH=. python3 model/stage2/phase3f2b_build_banks.py

# 4. Train A3 & A0 seed 42 block (paused before seeds 123 & 456 per 10h cap)
PYTHONPATH=. python3 model/stage2/phase3f2b_train_runner.py --seeds 42

# 5. Calibrate completed runs on 302 ad2_calib_nominal normals
PYTHONPATH=. python3 model/stage2/phase3f2b_calibrate_completed.py

# 6. Full 47-test regression suite
PYTHONPATH=. pytest \
  tests/test_phase3f2b_aupro_bounded.py \
  tests/test_phase3f2a_protocol_and_geometry.py \
  tests/test_phase4c_crops.py \
  tests/test_phase4b_subclassification.py \
  tests/test_phase4a_subclassification.py \
  tests/test_phase3f1_patch_nn.py \
  tests/test_phase3e1_aupro_reference.py \
  tests/test_phase3c2_accumulation_and_runner.py \
  tests/test_phase3a_stage2_infra.py \
  tests/test_phase2_category_classifier.py \
  tests/test_phase1_dataset_infra.py \
  tests/test_phase0_regression.py -q
```

