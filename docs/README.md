# DefectLens Documentation Hub

Welcome to the modernized documentation for **DefectLens** (*Hierarchical Adaptive CNN–Vision Transformer Fusion for Explainable Industrial Surface Defect Detection*).

> **Authoritative Research Archive:** Complete phase-by-phase logs, locked protocols, and raw verification tables are preserved in the [Phase 10A Master Knowledge Base](phase10a_master_base/README.md). Historical phase folders (`docs/phase1/` through `docs/phase10a_master_base/`) remain untouched as an immutable research record.

---

## Documentation Index

| Guide | Audience | Contents |
| :--- | :--- | :--- |
| [Getting Started](getting-started.md) | Developers & Evaluators | Local setup, Conda/Python environment, tests, and running the `v3` Auto demo |
| [System Architecture](architecture.md) | Engineers & Architects | Production `v3` Auto + `v2` fallback architecture, routing, GPU worker ownership, and frontend |
| [Model Architecture](model_architecture.md) | Researchers & ML Engineers | `S0_58` frozen CNN–DINOv2 k-NN detector, `N2` normalization, `S1` pooling, `Q2` localization, and `F2` typing |
| [Dataset & Splits](dataset.md) | Researchers & Reproducers | MVTec AD (14 eligible + `toothbrush`), VisA external holdout, leak-free split conventions |
| [Benchmarks](benchmarks.md) | Evaluators & Reviewers | `S0_58` MVTec AD1 (`1,173/1,228` TP, `16/455` FP), VisA (`G3_J3`), `Q2` localization, `F2` typing |
| [API Reference](api.md) | Backend & SDK Developers | `POST /v3/predict`, `POST /v3/predict-auto`, `POST /v2/predict`, `POST /v1/predict`, auth, and schemas |
| [Deployment Guide](deployment.md) | DevOps & Self-Hosters | Production deployment on `defectlens.gokulp.tech` / `defectlens-api.gokulp.tech`, `cloudflared`, systemd/cron |
| [Reproducibility](reproducibility.md) | Researchers & Reviewers | Frozen protocol locks, SHA-256 verification, offline replay, and test suites |
| [Experimental Results](experimental_results.md) | Researchers | Historical progression from Phase 0 (`bottle` PoC) through Phase 8–9 (`S0_58`, `Q2`, `F2`, `VisA`) |
| [Implementation Roadmap](implementation_roadmap.md) | Contributors | Completed Phase 0–10A milestones and open future work |
| [Limitations & Honesty](limitations.md) | Reviewers & Paper Authors | What worked, what failed (adaptive gates, `90/5` on VisA, selective `F2`), and `NOT CONDUCTED` human study |

---

## Subpackage READMEs

- [Root Overview](../README.md)
- [Backend (`backend/`)](../backend/README.md)
- [Frontend (`frontend/`)](../frontend/README.md)
- [Model & Research (`model/`)](../model/README.md)
- [Deployment (`deploy/`)](../deploy/README.md)
- [Python SDK (`sdk/python/`)](../sdk/python/README.md)
- [Scripts (`scripts/`)](../scripts/README.md)
