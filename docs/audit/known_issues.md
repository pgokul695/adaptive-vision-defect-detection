# Known Issues & Technical Debt (Phase 0)

## 1. Experimental & Data Protocol Issues
1. **Threshold Calibration on Benchmark Split**: `calibrate_threshold.py` fits `0.617` on the 13 `benchmark` anomalies, leaving no untouched post-calibration test set.
2. **Fine-Tuning Negative Contamination**: `finetune.py` trains on all 20 `test/good` images.
3. **`val_pool` Augmentation Non-Determinism**: `get_pretraining_pools()` inherits `light_aug=True` from `split="train"`, causing `val_pool` scores to vary (`0.3349` vs `0.4774` max normal score).
4. **LOOCV Grid Selection Bias**: Stage 3 winner (84%) was selected by maximizing LOOCV accuracy over 12+ variants on $N=25$.
5. **Dataset Licensing**: MVTec AD 1 is CC BY-NC-SA 4.0 (non-commercial). Commercial deployment requires a separate license or commercially-permissive datasets.

## 2. Model & Pipeline Issues
1. **Single-Category Hardcoding**: `CategoryClassifier` (`model/category_classifier/classifier.py`) is an unimplemented stub; `predict.py` rejects any category other than `bottle`.
2. **Unknown Category / Unknown Defect Handling**: No out-of-distribution / unknown-category or unknown-defect rejection exists.
3. **HF Hub Network Call at Model Init**: `Stage2Model.from_config()` passes `pretrained=True` to `timm.create_model`, triggering unauthenticated HF Hub checks even when loading a full local checkpoint.
4. **Reasoning Provider Coupling**: Only Gemini (`google-genai`) and template fallback exist; no local VLM interface or domain-tuned VLM exists yet.

## 3. Backend, Testing & Infrastructure Issues
1. **PostgreSQL-Only ORM Types (`JSONB`)**: `Inspection.fusion_importance` uses PostgreSQL `JSONB`, preventing SQLite in-memory/file test DB fallback.
2. **Test DB Isolation**: Local DB user lacks `CREATEDB` privilege (`InsufficientPrivilegeError`), blocking automated creation of `adaptive_vision_test_db` for `backend/tests/`.
3. **Credit Deduction Ordering in `predict.py`**: `consume_credits()` is called before `run_inference()`; if `run_inference()` raises an unexpected exception after `consume_credits()` commits, credits could be consumed on a failed inference.
4. **Legacy Stub Routes**: `inspect.py`, `history.py`, `metrics.py` remain as unused 5–7 line stubs.
5. **Environment Warnings**: `pandas` emits `numexpr` (2.8.4 < 2.10.2) and `bottleneck` (1.3.5 < 1.4.2) version warnings on import.

