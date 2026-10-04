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
└── frontend/                          # "DefectLens" inspection dashboard (Next.js 16 + Tailwind CSS + shadcn/ui)
    ├── package.json
    ├── next.config.ts
    ├── app/                           # Next.js App Router (Inspect, History, Account, Admin)
    ├── components/                    # UI primitives & dashboard components
    └── lib/                           # Typed API client & utilities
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

# Start Next.js development server
npm run dev
```

The dashboard will be accessible at `http://localhost:3000`.

---

## Project Status

- [x] **Backend**
  - [x] FastAPI REST API with asyncpg and PostgreSQL persistence
  - [x] Session-based cookie authentication & CSRF protection
  - [x] Role-based access control (Admin & User roles)
  - [x] API key generation, hashing, and usage metering ledger
  - [x] Stripe Checkout billing integration & test-mode webhook credit provisioning
  - [x] Transactional email dispatch via Resend (verification & password resets)
  - [x] Production systemd deployment behind Cloudflare Tunnel (`127.0.0.1:4018`)

- [x] **Frontend**
  - [x] "DefectLens" industrial inspection dashboard with Next.js (App Router), Tailwind CSS, shadcn/ui, and Motion
  - [x] Complete Auth flows: Signup, Email Verification, Login, Password Reset
  - [x] Live Inspector: Drag-and-drop image upload, dual-threshold sliders, overlay toggles, RoI bounding boxes, and Gemini diagnostic reasoning
  - [x] Defect History: Paginated inspection logs with thumbnail previews and drill-down views
  - [x] Account & Billing: API key management, usage ledger, and Stripe credit package purchases
  - [x] Admin Analytics: Platform-wide telemetry, user management, and manual credit grants
  - [x] Production systemd deployment behind Cloudflare Tunnel (`127.0.0.1:4017`)

- [x] **Model (Single product — `bottle`)**
  - [x] Hierarchical CNN (ResNet-50) & Swin Transformer (Swin-T) backbones
  - [x] Learned multi-scale adaptive gate fusion across 4 pyramid levels
  - [x] Stage 2 Pixel-level localization head (one-class surface anomaly detection)
  - [x] Stage 3 Linear SVM defect-type subclassifier with 5-view Test-Time Augmentation (TTA, 84% LOOCV)
  - [x] Multi-angle explainability suite (Grad-CAM, Attention Rollout, Fusion Gate Importance maps)
  - [x] Gemini API multimodal diagnostic reasoning (`iad_r1_reasoning`) with structured fallback
  - [x] Single-worker GPU memory safety and in-process concurrency locking

- [ ] **Model (Multi product line)** *(in development — see [Future Work](#future-work))*
  - [ ] Multi-category routing classifier (Stage 1 router across product categories)
  - [ ] Zero-shot and few-shot cross-category expansion across full MVTec AD / AD 2 suites
  - [ ] Dynamic category-conditioned feature adapters

---

## Future Work

### 1. Multi-Product Line Architecture (Stage 1 Routing & Expansion)
- **Automatic Product Routing**: Implement an open-world / multi-class product router (Stage 1) to dynamically identify incoming product types (e.g., across the full 15+ MVTec AD and MVTec AD 2 categories) without requiring manual operator selection.
- **Universal Multi-Category Backbones**: Train shared feature extractors with category-conditioned adapters (e.g., FiLM, LoRA, or prompt tuning) to localize defects across diverse industrial textures and objects in a single unified model.
- **Few-Shot SKU Onboarding**: Support rapid onboarding of new factory SKUs using as few as 5–10 reference normal samples, minimizing setup downtime on active manufacturing lines.

### 2. Custom GRPO-Tuned Vision-Language Reasoning Model
- **Self-Hosted Industrial Reasoning**: Transition from proprietary cloud LLM APIs (Google Gemini) to an on-premise, fine-tuned Vision-Language Model (e.g., Qwen2-VL or Llama-3.2-Vision) for zero-latency, air-gapped factory deployments.
- **Group Relative Policy Optimization (GRPO)**: Fine-tune the reasoning policy with GRPO reinforcement learning against structured verification rewards:
  - Exact defect-type prediction matching Stage 3 subclassifier outputs.
  - Spatial grounding accuracy aligning bounding boxes and mask coordinates.
  - Verifiable step-by-step diagnostic chains (root-cause analysis, mechanical defect origin, severity scoring).
- **Domain-Specific Corrective Actions**: Generate standardized 8D / CAPA (Corrective and Preventive Actions) root-cause reports tailored to industrial quality management standards.

### 3. Edge Optimization & Real-Time Production Line Telemetry
- **Hardware Acceleration**: Quantize and export CNN and Transformer backbones to TensorRT and ONNX Runtime for 60+ FPS inference on edge hardware (NVIDIA Jetson / Orin).
- **RTSP / GigE Industrial Camera Ingestion**: Direct integration with industrial camera protocols (GigE Vision, GenICam, RTSP streams) for automated inline sorting and PLC pneumatic rejection triggers.
- **Human-in-the-Loop Active Learning**: Continuously ingest operator overrides from the DefectLens dashboard to incrementally retrain Stage 3 subclassifier decision boundaries.


