# Implementation Roadmap (Post-Phase 0)

## Phase 1: Dataset Standardization & Leakage-Safe Experimental Protocols (Next)
1. **Fix `val_pool` Augmentation Leakage**: Ensure `val_pool` (and all validation/calibration/test splits) strictly use `light_aug=False` and deterministic transforms.
2. **Unified Deterministic Manifests**: Generate immutable JSON/Parquet manifests for all 15 MVTec AD categories (and any added industrial datasets) with image SHA-256, source path, category, defect type, split (`train_nominal`, `val_nominal`, `calib_nominal`, `calib_anomaly`, `finetune_train`, `finetune_val`, `subclassifier`, `test_final`), and license metadata.
3. **Separate Experimental Protocols**:
   - **Protocol A (Strict One-Class)**: Train solely on `train_nominal` + synthetic anomalies; calibrate threshold strictly on `calib_nominal` + `val_nominal` (or `calib_anomaly` separate from `test_final`); evaluate on untouched `test_final`.
   - **Protocol B (Few-Shot / Supervised Fine-Tuning)**: Train/fine-tune on `finetune_train` + `train_nominal` (never `test/good`), early stop on `finetune_val`, calibrate on `calib_*`, evaluate on untouched `test_final`.
   - **Protocol C (Supervised Defect Subclassification)**: Train/evaluate on disjoint splits without grid-search selection bias on the final test set.
   - **Protocol D/E (Zero-Shot & Few-Shot Unseen Category)**: Category-disjoint splits for cross-category generalization and few-shot SKU onboarding.
4. **Preserve Legacy Bottle Baseline**: Keep `bottle_real_anomaly_split.json` and `stage2_finetuned.pt` / `subclassifier_svm.joblib` untouched as the legacy reference.
5. **Test Infrastructure**: Add dialect-agnostic `JSON().with_variant(JSONB(), "postgresql")` (or isolated schema fixtures) so `backend/tests/` can run in CI without requiring `CREATEDB` privileges.

## Subsequent Phases (Pending Phase-by-Phase Approval)
- **Phase 2**: Product category identification (Stage 1) and open-set recognition.
- **Phase 3**: Shared multi-category anomaly detection & category-conditioned adaptive fusion (embeddings, FiLM, adapters, heads).
- **Phase 4**: Multi-category defect subclassification with unknown-defect handling.
- **Phase 5**: Few-shot SKU onboarding & zero-shot adaptation.
- **Phase 6**: Explainability validation, baselines & ablation studies.
- **Phase 7**: Industrial multimodal reasoning dataset.
- **Phase 8**: Local VLM benchmarking, SFT & GRPO.
- **Phase 9**: Backend, frontend & SDK integration.
- **Phase 10**: Human-in-the-loop feedback & controlled retraining.
- **Phase 11**: Edge optimization, streaming & industrial camera support.
- **Phase 12**: Final benchmarking, deployment & research documentation.

