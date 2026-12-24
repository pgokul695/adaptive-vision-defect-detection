# Dataset & Experimental Protocol Audit (Phase 0)

## 1. Available Datasets & Licensing

- **MVTec AD 1** (`./mvtec_anomaly_detection/`): All 15 categories present (`bottle`, `cable`, `capsule`, `carpet`, `grid`, `hazelnut`, `leather`, `metal_nut`, `pill`, `screw`, `tile`, `toothbrush`, `transistor`, `wood`, `zipper`).
- **MVTec AD 2**: Not present locally (`MVTEC_AD2_ROOT` unset).
- **License (`mvtec_anomaly_detection/*/license.txt`)**: **Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0)**.
  - **Commercial Deployment Restriction**: MVTec AD cannot be used for commercial purposes or distributed commercially without obtaining a separate commercial license from MVTec Software GmbH, and ShareAlike applies to adapted/derived dataset artifacts.

---

## 2. Bottle Category Split Accounting (Verified)

Total `bottle` images in MVTec AD 1: **292 images** (`209` `train/good`, `20` `test/good`, `20` `test/broken_large`, `22` `test/broken_small`, `21` `test/contamination`).

| Pool / Split | Source | Count | Used In | Protocol Classification |
| :--- | :--- | :---: | :--- | :--- |
| `train_pool` | `train/good` (90%, seed=42) | 188 | `train.py` synthetic pretraining (gradient updates) | One-class nominal train |
| `val_pool` | `train/good` (10%, seed=42) | 21 | `train.py` val Dice selection (`best.pt`), `evaluate.py` Pool B, `calibrate_threshold.py` | **Note**: `light_aug=True` inherited from `split="train"` |
| `finetune` anomalies | `model/data/splits/bottle_real_anomaly_split.json` (40%) | 25 | `finetune.py` (20 train, 5 val early stop) + `train_subclassifier.py` (`--use-finetune-extra`) | Supervised real-defect |
| `test/good` | `test/good` (100%) | 20 | `finetune.py` negatives (gradient updates!) + `evaluate.py` Pool A | **Contaminated negative pool** |
| `subclassifier` anomalies | `bottle_real_anomaly_split.json` (40%) | 25 | `train_subclassifier.py` 25-fold LOOCV | Supervised subclassification |
| `benchmark` anomalies | `bottle_real_anomaly_split.json` (20%) | 13 | `evaluate.py` + `calibrate_threshold.py` | **Threshold-fit / evaluation overlap** |

---

## 3. Protocol Integrity & Leakage Findings

1. **Threshold Calibration on Final Benchmark Split (Confirmed)**:
   `model/calibrate_threshold.py` fits the decision threshold (`0.617`) and computes `AUROC = 1.0` directly on `bm_subset` (13 benchmark anomalies) vs `val_subset` (21 `val_pool` normals). There is no separate untouched test set after threshold calibration.
2. **Negative Pool Contamination in Fine-Tuning (Confirmed)**:
   `model/finetune.py` uses all 20 `test/good` images as negative training samples. `model/evaluate.py` explicitly documents this and compares Run A (`test/good`, contaminated) vs Run B (`val_pool`, zero gradient updates).
3. **Random Augmentation Leakage in `val_pool` (Confirmed)**:
   `get_pretraining_pools()` calls `load_category_dataset(category, split="train")` without `light_aug=False`. Thus `val_pool` applies random horizontal/vertical flips on every `__getitem__`, causing `max_normal_score` on `val_pool` to vary across runs (`0.3349` in `calibration_scores.json` vs `0.4774` in Phase 0 reproduction).
4. **Stage 3 LOOCV Model Selection & Finetune Overlap (Confirmed)**:
   - `train_subclassifier.py` evaluates a grid of 12+ configurations on the same 25-sample LOOCV set and selects the winning model (`Linear SVM + Finetune + 5-view TTA`, 84%).
   - Adding `--use-finetune-extra` (25 samples) introduces samples that `stage2_finetuned.pt`'s fusion module was already fine-tuned on (though `subclassifier` split's 25 samples were not).
5. **Diagnostic Eval Leakage Check**:
   `train.py` runs `evaluate_diagnostic_split` every 5 epochs on `test/good` + `finetune` anomalies (not `benchmark`).
6. **Strict One-Class vs Supervised Separation**:
   - Strict one-class protocol: `train.py` (`pretrained.pt` / `best.pt`, zero real anomalies seen in training).
   - Supervised fine-tuning protocol: `finetune.py` (`stage2_finetuned.pt`, uses 25 real anomalies + 20 `test/good` negatives) + `train_subclassifier.py` (`subclassifier_svm.joblib`).

