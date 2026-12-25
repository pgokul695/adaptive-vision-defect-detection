# Phase 3C.2 Reproduction Commands

All Phase 3C.2 artifacts were produced on a local NVIDIA GeForce GTX 1650 (4 GB VRAM) in FP32 (`use_amp: false`, `batch_size: 4`, `grad_accum_steps: 2`, `epochs: 15`, `5,460` successful updates per trajectory).

## 1. Regression & Accumulation Verification
```bash
PYTHONPATH=. pytest \
  tests/test_phase3c2_accumulation_and_runner.py \
  tests/test_phase3a_stage2_infra.py \
  tests/test_phase2_category_classifier.py \
  tests/test_phase1_dataset_infra.py \
  tests/test_phase0_regression.py -v
```

## 2. Full 15-Category Matrix Training
```bash
# Block 1: Seed 42 (verified before launching remaining seeds)
PYTHONPATH=. python3 model/stage2/phase3c2_runner.py --seeds 42

# Block 2: Seeds 123 and 456
PYTHONPATH=. python3 model/stage2/phase3c2_runner.py --seeds 123 456
```

## 3. Development Evaluation & Paired Analysis
```bash
PYTHONPATH=. python3 model/stage2/phase3c2_analyze.py
```

## 4. Key Frozen Inputs & Outputs
- Matrix config: `docs/phase3c2/phase3c2_matrix.yaml`
- Protocol & update budget: `docs/phase3c2/full_protocol_budget.json`
- P1 manifest (`8e12762a4c8f...`): `model/data/manifests/v1/p1_one_class_mvtec_ad1.json`
- Frozen 15-cat dev suites: `runs/phase3c2/full_15cat_val_suites.pt`
- Phase 3D frozen evaluation plan: `docs/phase3c2/phase3d_evaluation_plan.md`
- Per-run metrics: `docs/phase3c2/phase3c2_per_run_results.csv`
- Per-category metrics: `docs/phase3c2/phase3c2_per_category_results.csv`
- Paired comparisons: `docs/phase3c2/phase3c2_paired_comparisons.json`
- Endpoint checksums: `docs/phase3c2/phase3c2_checkpoint_checksums.json`
- Resource summary: `docs/phase3c2/phase3c2_resource_summary.json`

