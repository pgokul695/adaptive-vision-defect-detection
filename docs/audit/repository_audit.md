# Repository Audit (Phase 0)

**Repository**: `https://github.com/pgokul695/adaptive-vision-defect-detection`  
**Audit Commit**: `395b9ce` (`main`, `origin/main`, `origin/V1`)  
**Audit Date**: 2026-12-23  
**Working Tree Note**: `sdk/python/smoke_test.py` has a minor trailing-whitespace diff (`try:    `).

---

## 1. Component Inventory

### Fully Implemented Components
- **ML Core (`model/`)**:
  - Backbones: `CNNBackbone` (`resnet50`, `timm` `features_only=True`, `out_indices=(1,2,3,4)`) and `ViTBackbone` (`swin_tiny_patch4_window7_224`, `out_indices=(0,1,2,3)`, auto-permute NHWC→NCHW).
  - Fusion: `HierarchicalAdaptiveFusion` (`ScaleProjection`, `AdaptiveGate`, `FPNMerge`).
  - Localization: `Stage2Model`, `LocalizationHead` (top-k 1% pixel mean score), `SegmentationLoss` (Focal + Soft Dice).
  - Subclassification: `SubClassifierHead`, `SubClassifierModel`, `baselines_subclassifier.py` (KNN, Linear SVM + `StandardScaler` + 5-view TTA).
  - Data & Training: `datasets.py` (MVTec AD1/AD2 loaders, deterministic splitters), `synthetic_anomaly.py`, `subclassifier_crops.py`, `train.py`, `finetune.py`, `evaluate.py`, `calibrate_threshold.py`, `train_subclassifier.py`.
  - Explainability: `gradcam.py`, `attention_rollout.py` (`final_block` default + `rollout`), `fusion_importance.py`.
  - Reasoning: `iad_r1_reasoning.py`, `gemini_client.py`, `template_fallback.py`, `consistency.py`, `evidence.py`, `schema.py`.
- **Backend (`backend/`)**:
  - FastAPI application (`backend/app/main.py`, 33 routes), PostgreSQL + `asyncpg` + Alembic migrations (`backend/alembic/versions/`).
  - Session auth (Argon2id + CSRF), RBAC (`admin`/`user`), API keys, credit ledger, Stripe Checkout/webhooks, Resend transactional email.
  - Real ML inference service (`backend/app/services/inference_service.py`) wired into `POST /v1/predict` (`backend/app/api/routes/predict.py`) and `GET /inspections` (`backend/app/api/routes/inspections.py`).
- **Frontend (`frontend/`)**:
  - Next.js 16.3.7 (App Router, Turbopack, Tailwind v4, shadcn/ui, Motion) DefectLens dashboard: `/`, `/pricing`, `/login`, `/signup`, `/verify`, `/reset-password`, `/inspect`, `/history`, `/account/*`, `/admin`. Builds cleanly (`npm run build`).
- **Python SDK (`sdk/python/`)**:
  - `avdd_client` (`AVDDClient`, typed response models, exception hierarchy, `smoke_test.py`).
- **Deployment (`deploy/`)**:
  - `start-backend.sh` (`--workers 1` on `127.0.0.1:4018`), `start-frontend.sh` (`127.0.0.1:4017`), systemd units in `deploy/systemd/`.

### Stubs, TODOs & Legacy/Unused Files
- **Stage 1 Product Classifier**: `model/category_classifier/classifier.py` raises `NotImplementedError` (single-category `bottle` only).
- **Legacy Backend Route Stubs**: `backend/app/api/routes/inspect.py` (7 lines), `history.py` (5 lines), `metrics.py` (5 lines) are unreferenced placeholders superseded by `predict.py` and `inspections.py`.
- **Package `__init__.py` TODOs**: `model/__init__.py`, `model/category_classifier/__init__.py`, `backend/app/__init__.py`, `backend/app/api/__init__.py`, `backend/app/api/routes/__init__.py`, `backend/app/db/__init__.py`, `backend/app/services/__init__.py` contain placeholder TODO comments.
- **Unused Neural Subclassifier Checkpoints**: `subclassifier_head.pt` and `subclassifier_head_v1_baseline.pt` are archived neural heads; production inference uses `subclassifier_svm.joblib`.
- **Mock Mode**: `model/reasoning/gemini_client.py` includes `_generate_mock` gated behind `config.reasoning.mock` (currently `false`).

### Missing Artifacts
- **MVTec AD 2**: `MVTEC_AD2_ROOT` is unset in `.env` and MVTec AD 2 data is not present locally. MVTec AD 1 (all 15 categories) is present in `./mvtec_anomaly_detection/`.

### Documentation Inconsistencies
1. `README.md` directory tree still marks implemented files in `backend/` and `model/` as `(stub)`.
2. `docs/architecture.md` describes the backend DB as `SQLite/SQLAlchemy` and the frontend as `Vite + React + Tailwind CSS`, whereas the actual codebase uses `PostgreSQL + asyncpg + Alembic` and `Next.js 16 (App Router) + shadcn/ui`.
3. `docs/dataset.md` lists `bottle` defect types as `broken_large`, `broken_small`, `contamination`, `crack`, `scratch`, whereas MVTec AD `bottle/test/` actually has only `broken_large`, `broken_small`, `contamination`, `good`.
4. `deploy/README.md` refers to `models._lock`, whereas `backend/app/services/inference_service.py` uses `inference_lock = asyncio.Lock()`.

