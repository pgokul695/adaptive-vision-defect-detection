# System Architecture

DefectLens is a full-stack industrial surface defect inspection system combining a **Next.js** web dashboard, a **FastAPI** inference backend with bounded GPU queueing, and the frozen **`S0_58` CNN–DINOv2 k-NN** anomaly detector with deterministic **Phase 9B** evidence-backed explanations.

> **Historical Note:** An earlier architectural draft in this file (Phase 0, Sept 2026) described a stubbed Stage 1 router and an end-to-end trained ResNet-50 + Swin-T + FPN adaptive-gate localization model (`P0`, `stage2_finetuned.pt`). That legacy `P0` path remains available behind `POST /v2/predict` as the flags-off fallback, while the production system (**DefectLens v3**) runs **Stage 1 ResNet-50 product routing + `S0_58` frozen CNN–DINOv2 detection + Phase 9B deterministic XAI**.

---

## High-Level System Diagram

![DefectLens System Architecture](assets/system_architecture.svg)

---

## End-to-End Request Flow (`v3` Auto)

```mermaid
flowchart LR
    UI["Next.js Dashboard<br/>(frontend/)"] -->|"POST /v3/predict-auto<br/>(or manual /v3/predict)"| API["FastAPI Backend<br/>(--workers 1)"]
    API -->|"Auth + Upload &<br/>Dimension Bounds"| QUEUE["Bounded GPU Queue<br/>(1 active + max 2 waiting)"]
    QUEUE -->|"Stage 1 Router"| R["ResNet-50 Product Classifier<br/>(14 eligible products)"]
    R -->|"Known or Routed<br/>product_id"| S058["S0_58 Adapter<br/>(model/stage2/s0_58_adapter.py)"]
    S058 -->|"448x448 Map +<br/>Top-1% S1 Score"| DEC["Rank-58/59 Threshold<br/>(strict >)"]
    DEC -->|"Score, Margin, Top-2008"| XAI["Phase 9B Explainer<br/>(Deterministic Evidence)"]
    XAI -->|"JSON + Heatmap Overlay<br/>typing_status = not_run"| UI
```

---

## Core Subsystems

1. **Frontend (`frontend/`):**
   - Next.js App Router dashboard supporting `v3` Auto inspection (default in production), manual product correction, stale-result clearing, and `v2` fallback.
   - Displays the selected/routed product, anomaly decision, raw score vs. product threshold, signed margin, heatmap overlay, and deterministic explanation.
   - Keeps `typing_status = "not_run"` because selective defect typing (`F2`) did not meet deployment reliability gates.

2. **Backend (`backend/app/`):**
   - **Endpoints:** `POST /v3/predict-auto`, `POST /v3/predict`, `POST /v2/predict` (legacy `P0`), `POST /v1/predict` (SDK-compatible), plus `/health` and auth/billing routes.
   - **Concurrency & GPU Safety:** Single worker (`--workers 1`), bounded queue (1 active inference + at most 2 waiting jobs; excess requests receive `503` with `Retry-After`), cancellation-safe slot ownership, and a 4-product LRU bank cache (`S0_58`).
   - **Billing Integrity:** Unsupported-route abstention and rejected/failed requests incur zero net credit charge.

3. **Model & Explainability (`model/`):**
   - **Stage 1 Router:** Frozen ResNet-50 product classifier achieving `1,682/1,683` (`99.94%`) accuracy across the 14 eligible MVTec AD1 products with `0` alarm flips (`Phase 9D`).
   - **Stage 2 Detector (`S0_58`):** Frozen WideResNet-50-2 + DINOv2 ViT-S/14 multi-scale patch memory-bank k-NN with `N2` normal-only standardization and `S1` top-1% (`k=2,008`) pooling (`Phase 8T/8V/9A.2`).
   - **Explainability (`Phase 9B`):** Deterministic spatial attribution and template-free evidence contract grounded in the exact `448×448` anomaly map and `2,008` top-scoring locations.

4. **Production Serving (`deploy/`):**
   - Frontend on `127.0.0.1:4017` → `https://defectlens.gokulp.tech`
   - Backend on `127.0.0.1:4018` → `https://defectlens-api.gokulp.tech`
   - Routed via Cloudflare Tunnel (`81c27ddd-2b3f-436e-b89e-e7c968c695e6`).
