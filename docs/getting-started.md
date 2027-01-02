# Getting Started with DefectLens

This guide covers setting up a local development environment, running the offline verification suite, and launching the DefectLens `v3` Auto + `v2` web application locally.

---

## 1. Prerequisites

- **OS:** Linux (tested on Ubuntu with NVIDIA GPU; CPU-only mode works for offline audits and unit tests)
- **Python:** 3.11+ (Conda recommended)
- **Node.js:** 18+ and `npm` (for the Next.js frontend)
- **Git:** With SSH or HTTPS access to the repository

---

## 2. Clone & Environment Setup

```bash
git clone git@github.com:pgokul695/adaptive-vision-defect-detection.git
cd adaptive-vision-defect-detection
```

Create or activate a Python environment and install backend/model dependencies:

```bash
pip install -r backend/requirements.txt
```

Install frontend dependencies:

```bash
cd frontend
npm install
cd ..
```

---

## 3. Configuration (`.env`)

Copy `.env.example` (if present) or configure environment variables without committing secrets or local dataset paths:

```bash
# Dataset roots (only required for full dataset replay/extraction)
MVTEC_AD_ROOT=/path/to/mvtec_anomaly_detection

# Local v3 Auto demo flags (all four default to false in code)
ENABLE_V3_S058_ENDPOINT=true
ENABLE_V3_S058_AUTO_ENDPOINT=true
NEXT_PUBLIC_ENABLE_V3_PREVIEW=true
NEXT_PUBLIC_ENABLE_V3_AUTO_PREVIEW=true
```

> **Note:** In production and local demo mode, the backend must run with **`--workers 1`** so a single process owns the GPU model and four-product bank cache.

---

## 4. Run Verification Tests

Run the core offline and isolated API test suites (no external API calls, no dataset downloads required for isolated tests):

```bash
python -m pytest \
  backend/tests/test_predict_v3_isolated.py \
  tests/test_phase9b_explainer.py \
  tests/test_phase9a2_replay.py \
  tests/test_phase9a1_recovery.py \
  tests/test_phase9a_s0_58_adapter.py \
  backend/tests/test_real_inference_pipeline.py \
  -q
```

Frontend build/type check:

```bash
cd frontend && npm run build
```

---

## 5. Run Locally

Start the single-worker FastAPI backend on `127.0.0.1:8000` (or `4018` for production-parity):

```bash
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --workers 1
```

Start the Next.js frontend:

```bash
cd frontend
npm run dev
```

Open `http://localhost:3000` in your browser. See [API Reference](api.md) for endpoint details and [Deployment Guide](deployment.md) for the live `gokulp.tech` production setup.
