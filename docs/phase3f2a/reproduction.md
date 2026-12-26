# Phase 3F.2A Reproduction Commands

```bash
# 1. Verify Phase 4C OOF baseline counts
PYTHONPATH=. python3 -c "import csv; oof=list(csv.DictReader(open('docs/phase4c/oof_predictions_4c.csv'))); det=[r for r in oof if int(r['det_P0_percat'])==1]; print(len(oof), len(det), sum(r['pred_A_full']==r['true_class'] for r in det), sum(r['pred_F_center112']==r['true_class'] for r in det), sum(r['pred_G_anom112']==r['true_class'] for r in det))"

# 2. Strictly normal-only AD2 inventory & split manifest
PYTHONPATH=. python3 model/stage2/phase3f2a_inventory.py

# 3. Verify AD2 protocol lock, dry-run matrix, and bounded GTX 1650 profile (<= 10 GPU min)
sha256sum docs/phase3f2a/phase3f2_protocol_v1.yaml
PYTHONPATH=. python3 model/stage2/phase3f2_prepare.py --dry-run
PYTHONPATH=. python3 model/stage2/phase3f2_prepare.py --profile

# 4. Run Phase 3F.2A + full regression suite
PYTHONPATH=. pytest \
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

