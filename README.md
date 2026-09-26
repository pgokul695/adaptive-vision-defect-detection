# Adaptive Vision Defect Detection

Adaptive Vision Defect Detection is a college major project implementing a hierarchical CNN + Vision Transformer (Swin) fusion model for explainable industrial surface defect detection and localization. Designed around a three-stage quality inspection pipeline (optional multi-product category identification, category-conditioned one-class anomaly localization with learned per-scale gating, and localized defect-type subclassification), the system pairs high-precision visual anomaly detection with a multi-angle explainability suite featuring Grad-CAM, Attention Rollout, Fusion Gate Importance maps, and natural-language multimodal diagnostic reasoning powered by the Google Gemini API (flash / flash-lite), all surfaced through an interactive "DefectLens" React inspection dashboard and a FastAPI backend.

---

## Repository Structure

```
adaptive-vision-defect-detection/
├── README.md
├── .gitignore
├── .env.example
├── docs/
│   ├── architecture.md                # 3-stage pipeline & fusion mechanism specification
│   └── dataset.md                     # MVTec AD / AD2 category lists, env vars & one-class protocol
├── backend/
│   ├── requirements.txt               # FastAPI, Uvicorn, SQLAlchemy dependencies
│   └── app/
│       ├── main.py                    # FastAPI app entrypoint (stub)
│       ├── core/
│       │   └── config.py              # Environment settings (dataset paths, API key, etc.) (stub)
│       ├── api/
│       │   └── routes/
│       │       ├── inspect.py         # POST /inspect endpoint (stub)
│       │       ├── history.py         # GET /history endpoint (stub)
│       │       └── metrics.py         # GET /metrics endpoint (stub)
│       ├── services/
│       │   └── inference_service.py   # Model pipeline inference orchestrator (stub)
│       └── db/
│           └── models.py              # SQLAlchemy inspection log schema (stub)
├── model/
│   ├── requirements.txt               # PyTorch, timm, albumentations, google-genai dependencies
│   ├── config.yaml                    # Product category, model backbones, & hyperparam config
│   ├── train.py                       # Training entrypoint (stub)
│   ├── evaluate.py                    # Benchmark & evaluation entrypoint (stub)
│   ├── data/
│   │   ├── datasets.py                # MVTec AD / AD2 dataset loader (stub)
│   │   └── synthetic_anomaly.py       # CutPaste / DRAEM pseudo-defect generator (stub)
│   ├── backbones/
│   │   ├── cnn_backbone.py            # ResNet-50 / EfficientNet-B4 via timm (stub)
│   │   └── vit_backbone.py            # Swin Transformer via timm (stub)
│   ├── fusion/
│   │   └── adaptive_fusion.py         # Learned per-scale gate + FPN merge (stub)
│   ├── heads/
│   │   ├── localization_head.py       # Pixel-level anomaly segmentation head (stub)
│   │   └── subclassifier_head.py      # RoI defect-type subclassifier head (stub)
│   ├── category_classifier/
│   │   └── classifier.py              # Stage 1 multi-product line router (stub, NotImplementedError)
│   ├── explainability/
│   │   ├── gradcam.py                 # Grad-CAM on CNN feature maps (stub)
│   │   ├── attention_rollout.py       # Attention Rollout on Swin self-attention (stub)
│   │   └── fusion_importance.py       # Learned fusion gate importance extractor (stub)
│   └── reasoning/
│       └── iad_r1_reasoning.py        # Gemini API multimodal diagnostic reasoning (stub)
└── frontend/                          # "DefectLens" inspection dashboard (Vite + React + Tailwind CSS)
    ├── package.json
    ├── vite.config.js
    ├── index.html
    └── src/
        ├── App.jsx                    # DefectLens placeholder landing page (stub)
        ├── index.css                  # Tailwind CSS configuration & base styling
        └── main.jsx                   # React 19 entrypoint
```

---

## Setup Instructions

### 1. Clone Repository & Environment Configuration

```bash
git clone https://github.com/pgokul695/adaptive-vision-defect-detection.git
cd adaptive-vision-defect-detection

# Copy template environment file
cp .env.example .env
```

Open `.env` in your text editor and set your local machine paths and credentials:

```bash
# Path to your local extracted MVTec Anomaly Detection dataset directory
MVTEC_AD_ROOT=/absolute/path/to/mvtec_anomaly_detection

# Path to your local extracted MVTec AD 2 dataset directory
MVTEC_AD2_ROOT=/absolute/path/to/mvtec_ad_2

# Google Gemini API key for multimodal reasoning explanations
GEMINI_API_KEY=your_gemini_api_key_here

# Target product category (default: bottle)
PRODUCT_CATEGORY=bottle
```

> **Note**: Never commit `.env` or hardcode dataset directories into tracked repository files.

---

### 2. Python Environment Setup

Create and activate a virtual environment for the backend and model training:

```bash
# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install backend dependencies
pip install -r backend/requirements.txt

# Install model & training dependencies
pip install -r model/requirements.txt
```

---

### 3. Frontend Dashboard Setup

Navigate to the `frontend/` directory and install JavaScript dependencies:

```bash
cd frontend
npm install

# Start Vite development server
npm run dev
```

The placeholder dashboard will be accessible at `http://localhost:5173`.

---

## Project Status

- [x] Initial repository skeleton and directory hierarchy
- [x] Clean stub definitions with explicit `# TODO` milestones
- [x] Architecture and dataset evaluation specifications
- [x] Frontend scaffold with Vite, React 19, and Tailwind CSS
- [ ] Module 1: MVTec dataset loading and synthetic defect generation
- [ ] Module 2: CNN & Swin Transformer backbones with hierarchical adaptive fusion
- [ ] Module 3: Localization head and one-class training pipeline
- [ ] Module 4: Explainability suite (Grad-CAM, Rollout, Gate Weights)
- [ ] Module 5: Gemini API multimodal reasoning integration
- [ ] Module 6: Defect-type RoI subclassifier
- [ ] Module 7: FastAPI inference services & endpoints
- [ ] Module 8: Full DefectLens React dashboard
