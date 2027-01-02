# DefectLens — Adaptive Vision Defect Detection

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)](model/requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](model/requirements.txt)
[![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white)](backend/README.md)
[![Next.js 16](https://img.shields.io/badge/Next.js-16-000000?logo=nextdotjs&logoColor=white)](frontend/README.md)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-defectlens.gokulp.tech-0072B2)](https://defectlens.gokulp.tech)

**DefectLens** is an industrial visual surface anomaly detection, localization, and deterministic explainability system built on frozen multi-scale **ResNet-50** and self-supervised **DINOv2 ViT-S/14** representations, normal-only empirical tail-rank calibration (**`S0_58`**), and a full-stack **FastAPI + Next.js** inspection platform.

**Navigation:** [Live Demo](https://defectlens.gokulp.tech) · [Benchmarks](docs/benchmarks.md) · [Architecture](docs/architecture.md) · [Model (`S0_58`)](docs/model_architecture.md) · [API Reference](docs/api.md) · [Quick Start](#quick-start) · [Deployment](docs/deployment.md) · [Reproduction](docs/reproducibility.md) · [Master Knowledge Base](docs/phase10a_master_base/MASTER_PROJECT_KNOWLEDGE_BASE.md)

---

## Key Verified Results

> **Evaluation Scope:** MVTec AD1 results reflect exposed-data replay on frozen artifacts; VisA (`G3_J3`, rank 57/59) is a sealed external project-level holdout; MVTec AD2 remains closed. **Human evaluation = NOT CONDUCTED.**

| Benchmark / Capability | Population & Scope | Model / Recipe | Key Verified Result |
|---|---|---|---|
| **Primary Detection (`S0_58`)** | MVTec AD1 `eligible_14` (`1,683` images: `1,228` def, `455` norm) | `ResNet-50 + DINOv2 ViT-S/14`, `448×448`, `N2`, `k=2,008`, rank `58/59` | **`1,173 TP / 55 FN / 16 FP / 439 TN`** · **Recall `95.52%`** · **FPR `3.52%`** · **Macro AUROC `0.992170`** · `10/14` meet `90/5` |
| **Transfer vs. Dev Subsets** | `additional_9` (`1,084`) / `dev_5` (`599`) | `S0_58` | `additional_9`: **`98.48%` recall (`779/791`), `3.07%` FPR (`9/293`), `0.998761` AUROC** · `dev_5`: `90.16%` recall (`394/437`), `4.32%` FPR (`7/162`) |
| **`toothbrush` (Separate Recipe)** | MVTec AD1 `toothbrush` (`42` images: `30` def, `12` norm) | `S0_TOOTHBRUSH_ALT_29_25` (`25` fit / `29` cal, rank `29/29`) | **`30/30` TP (`100.00%`)**, **`2/12` FP (`16.67%` FPR)**, AUROC `1.0000` (excluded from `S0_58` & `/v3`) |
| **External Validation** | VisA (`12` categories, `2,162` images: `1,200` def, `962` norm) | Earlier `G3_J3` (rank `57/59`) | **`773/1,200` TP (`64.42%` recall)**, **`47/962` FP (`4.89%` FPR)**, **Macro AUROC `0.9286`** |
| **Multi-Res Localization** | `dev_5` (`403` `A`-detected / `437` all defects) | `Q2_EQUAL_STATIC` (`0.5·A_448 + 0.5·C_896`) | **Macro Def-Img AP `0.786025` (`403`) / `0.771985` (`437`)**, Native Pixel AP `0.6737`, AUPRO@0.05 `0.8778` |
| **Automatic Product Routing** | MVTec AD1 `eligible_14` (`1,683` images) | `closed_set_router.joblib` (`MobileNetV3-Small`, `l2_norm=True`) | **`1,682/1,683` (`99.94%`)**, `0` alarm flips, **`1,172/1,228` joint product+detection** |
| **Explainability** | `eligible_14` (`1,683` sealed cases) | Phase 9B deterministic additive top-`2,008` | **`1,683/1,683` (`100%`)** numerical & schema validity (`scale_attribution_status=UNAVAILABLE`) |
| **Defect Typing (Research Only)** | `eligible_14` (`1,228` defects, 5-fold OOF CV) | `F2` (`[full, S0_58-crop]`) vs `F0` (`full`) vs `P0` | `P0`: `594/1,228` · `F0`: `736/1,228` · **`F2`: `871/1,228` (`70.93%`, `+10.99 pp`)** · Selective `86.12%` at `26.66%` cov -> **disabled (`typing_status="not_run"`)** |
| **Latency & VRAM** | Single `GTX 1650` (`4 GB`), `Phase 9A.2` | `S0_58` warmed single-image detector | **`p50 = 339.39 ms`**, **`p95 = 376.74 ms`**, **Peak VRAM `532.64 MB`** |

---

## Visual Demonstration

| Live `v3` Auto Dashboard (`Anomaly detected`) | `S0_58` Per-Product Recall & FPR (`eligible_14`) | AD1 (`S0_58`) vs. VisA (`G3_J3`) Confusion |
|:---:|:---:|:---:|
| ![DefectLens v3 Auto Dashboard](docs/assets/dashboard_v3_auto_anomaly.png) | ![Eligible-14 Recall and FPR](docs/assets/eligible14_per_product_recall_fpr.png) | ![Confusion Matrices](docs/assets/confusion_matrices.png) |

---

## System Architecture

```mermaid
flowchart LR
    U[User / API Client] --> FE[Next.js Dashboard]
    FE --> BE[FastAPI Backend]
    BE --> AUTH[Auth & Idempotent Credit Check]
    AUTH --> VAL[Bounded Upload & EXIF-RGB Decode]
    VAL --> MODE{Endpoint Mode}

    MODE -->|"/v3/predict/auto (S0_58 Auto)"| RT[Stage 1 Closed-Set Router<br/>MobileNetV3-Small + L2 LogReg]
    MODE -->|"/v3/predict (S0_58 Manual)"| MAN[User-Supplied product_id<br/>14 Eligible Products]
    MODE -->|"/v2/predict (Legacy P0)"| P0[AD1LivePipeline P0<br/>224x224 + Linear SVM]

    RT -->|toothbrush / unsupported| ABS[Abstain: No Verdict<br/>0 Net Credits]
    RT -->|supported product| BANK[Product FP32 Bank & N2<br/>16,384 Patches / 4-Bank LRU]
    MAN --> BANK

    BANK --> FEAT[ResNet-50 Stage-0 + DINOv2 ViT-S/14<br/>Blocks 6, 11, 9 at 448x448]
    FEAT --> NN[Chunked 1-NN + Scalar & N2 Norm<br/>Fixed 0.25 Multi-Scale Fusion]
    NN --> POOL[Top-2,008 Mean Score<br/>Strict score > rank-58 tau]
    POOL --> DEC[Anomaly / Normal Decision<br/>typing_status = not_run]
    DEC --> OV[EXIF-Aligned Overlay &<br/>Deterministic Phase 9B XAI]
    OV --> FE
```

### How `S0_58` Works
- **Accessible overview:** For each supported product, `S0_58` memorizes `16,384` normal surface patches at four visual scales (`1` fine CNN edge scale + `3` self-supervised DINOv2 semantic scales). When inspecting a part, it measures how unusual each patch is compared to normal references, averages the top `1%` (`2,008` pixels), and raises an alarm only if the score strictly exceeds the `58`th-worst score from `59` held-out normal calibration parts (`<= 5%` nominal exceedance).
- **Model provenance:** Early experiments tested learned spatial gates between `ResNet-50` and `Swin-Tiny` (`Phases 6G–6M`, `8B.2`, `8H`, `8Q.2`), which consistently trailed matched static fusion on real defects. Replacing scale-2–3 Swin features with `DINOv2 ViT-S/14` blocks `[6, 11, 9]` and adding `N2` empirical tail-rank normalization produced `S0_58`.
- **Production vs. Research:** When flags are OFF, the codebase defaults to `/v2/predict` (`P0`); when the four `v3` flags are enabled in production (`Phase 10A.1`, live at `https://defectlens.gokulp.tech`), `S0_58 Auto` (`/v3/predict/auto`) is the default dashboard inspection mode with manual `Change product` correction and explicit `v2` fallback.

---

## Technology Stack
- **ML & Vision:** Python `3.11+`, PyTorch, `timm` (`resnet50`, `vit_small_patch14_dinov2.lvd142m`), `scikit-learn`, `OpenCV`, `NumPy`, `Pillow`.
- **Backend & Persistence:** FastAPI, Uvicorn (`--workers 1`), SQLAlchemy Async (`asyncpg` / `aiosqlite`), PostgreSQL 16, Alembic, `fcntl.flock` GPU ownership.
- **Frontend:** Next.js 16 (App Router), React 19, TypeScript, Tailwind CSS v4, `shadcn/ui`.
- **Infrastructure & Testing:** Cloudflare Tunnel (`cloudflared`), `systemd` user/system services, `pytest`, Playwright.

---

## Quick Start

> **Important:** A fresh clone **cannot** run `S0_58` inference by installing `pip` packages alone. You must provision the precomputed `FP32` memory banks (`runs/phase8v/banks/` and `runs/phase9a1/banks/`), locked thresholds (`docs/phase8t/`, `docs/phase8v/`), and Stage 1 router (`runs/phase2/artifacts/closed_set_router.joblib`), or generate them from MVTec AD1 using [reproducibility.md](docs/reproducibility.md).

```bash
# 1. Clone and configure Python environment
git clone https://github.com/pgokul695/adaptive-vision-defect-detection.git
cd adaptive-vision-defect-detection
pip install -r backend/requirements.txt
pip install -r model/requirements.txt

# 2. Configure environment & database (PostgreSQL)
cp .env.example .env
# Edit .env with DATABASE_URL, ENABLE_V3_PREDICT=true, ENABLE_V3_AUTO_ROUTE=true
alembic -c backend/alembic.ini upgrade head

# 3. Start single-worker backend (GPU ownership requires --workers 1)
PYTHONPATH=. uvicorn backend.app.main:app --host 127.0.0.1 --port 4018 --workers 1

# 4. Build and start Next.js production frontend
cd frontend
cp .env.example .env.production
# Set NEXT_PUBLIC_API_URL, NEXT_PUBLIC_ENABLE_V3_PREVIEW=true, NEXT_PUBLIC_ENABLE_V3_AUTO_PREVIEW=true
npm install && npm run build
npx next start -H 127.0.0.1 -p 4017

# 5. Run isolated verification tests (no GPU or live DB required)
cd ..
python -m pytest backend/tests/test_predict_v3_isolated.py backend/tests/test_predict_v3_auto_isolated.py tests/test_phase9b_explainer.py -q
```

---

## Repository Structure

```text
├── backend/              # FastAPI app (/v1, /v2, /v3, /v3/predict/auto), auth, credit ledger, tests
├── frontend/             # Next.js 16 DefectLens dashboard (Inspect, History, Account, Admin)
├── model/                # S0_58 adapter, Stage 1 router, Phase 9B explainer, Phase 1-9G research scripts
├── sdk/python/           # Python client SDK (`avdd_client`, currently targets /v1/predict)
├── deploy/               # Loopback start scripts & systemd service units
├── scripts/              # Local S0_58 Auto demo server
├── tests/                # Phase 8-9G unit & contract regression tests
└── docs/
    ├── assets/           # Curated figures and dashboard screenshots
    ├── phase10a_master_base/  # Complete consolidated academic knowledge base & portable ZIP
    ├── phase10b/         # Repository documentation audit & verification artifacts
    └── ...               # Developer guides (architecture, benchmarks, api, deployment, reproducibility)
```

---

## Research Contributions & Limitations

**Contributions:** Controlled falsification of synthetic-supervised spatial gating against static controls; `ResNet-50 + DINOv2 ViT-S/14` multi-depth memory banks with `N2` normalization and `top-2,008` pooling (`95.52%` recall / `3.52%` FPR on `eligible_14`); strict normal-only rank-58 calibration; exact additive top-`k` explainability (`1,683/1,683` valid); `S0_58`-guided crop typing (`F2`: `70.93%` OOF); and bounded single-GPU production serving.

**Honest Limitations:**
- `eligible_14` is an exposed MVTec AD1 replay (`4/14` products miss individual `90/5` limits); external `VisA` (`G3_J3`) recall is `64.42%`.
- `closed_set_router.joblib` has `rejection_threshold = None` and cannot reject unfamiliar out-of-domain objects.
- `typing_status` remains `"not_run"` (`F2` failed `>=90%` precision at `>=50%` coverage in Phase 9G nested CV).
- **Human evaluation = NOT CONDUCTED**; hard `SIGKILL` mid-inference has no background ledger-reconciliation sweep.

---

## Further Reading & Citation

- **Developer & Operator Guides:** [docs/README.md](docs/README.md) · [Architecture](docs/architecture.md) · [Benchmarks](docs/benchmarks.md) · [API](docs/api.md) · [Deployment](docs/deployment.md) · [Limitations](docs/limitations.md)
- **Master Academic Knowledge Base:** [MASTER_PROJECT_KNOWLEDGE_BASE.md](docs/phase10a_master_base/MASTER_PROJECT_KNOWLEDGE_BASE.md) · [EXECUTIVE_SUMMARY.md](docs/phase10a_master_base/EXECUTIVE_SUMMARY.md) · [VERIFIED_RESULTS.json](docs/phase10a_master_base/VERIFIED_RESULTS.json)
- **License & Authors:** No explicit OSI license file is currently declared in the repository; all code and experimental records belong to the repository authors (`pgokul695/adaptive-vision-defect-detection`).
