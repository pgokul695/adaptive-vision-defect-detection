# Implementation Roadmap & Project Status

This document tracks what has been completed through **Phase 10B** and what remains explicitly open or out of scope.

> **Historical Note:** The original Phase 0 roadmap outlined 12 prospective phases (leak-free manifests, Stage 1 product routing, multi-category anomaly detection, adaptive fusion ablations, explainability, full-stack integration, and deployment). All core engineering and research phases through **Phase 10B** are now complete; only the items explicitly marked **Open / Not Conducted** below remain unexecuted.

---

## Completed Milestones (Phases 1–10B)

- **Leak-Free Dataset & Manifests (`Phases 1–6`):** Deterministic source-disjoint manifests for MVTec AD (`14` eligible + `toothbrush`) and `VisA` (`12` products), strict nominal-only bank construction, and `N2` source exclusion.
- **Representation & Adaptive Gate Ablations (`Phases 8A–8T`):** Replaced Swin-T at scales `2–3` with frozen DINOv2 ViT-S/14 (`G3`), established negative results for adaptive spatial gates (`8B.2`, `8H`, `8K`, `8Q.2`), and froze `S0_58` (rank `58/59` calibration).
- **14-Product MVTec AD Transfer & Sealed VisA Audit (`Phases 8K, 8V–8X`):** Verified `S0_58` on `eligible_14` (`95.52%` recall, `3.52%` FPR) and executed one sealed external `VisA` test (`G3_J3`: `64.42%` recall, `4.89%` FPR, `0.9286` Macro AUROC).
- **Standalone Adapter, Deterministic XAI, Routing & Typing (`Phases 9A–9G`):** Built `S058Adapter`, `Phase 9B` deterministic XAI (`1,683/1,683` valid), `Phase 9D` ResNet-50 Stage 1 router (`99.94%`), and `Phase 9F–9G` `F2` defect-typing audit (`typing_status = "not_run"`).
- **Full-Stack Production Deployment (`Phases 9C–9D.1, 10A.1`):** Deployed DefectLens `v3` Auto (`defectlens.gokulp.tech` / `defectlens-api.gokulp.tech`) with `--workers 1`, bounded queueing, and `v2` fallback.
- **Master Knowledge Base & Documentation Refresh (`Phases 10A–10B`):** Consolidated authoritative records in [docs/phase10a_master_base/](phase10a_master_base/README.md) and modernized repository documentation.

---

## Explicitly Open / Not Conducted

- **Human Explainability Study (`NOT CONDUCTED`):** Isolated blinded reviewer packages (`R1`, `R2`, `R3`) and IRB/faculty review packets were prepared (`Phases 7C.1–8Z`), but human evaluation was never executed.
- **Selective Defect Typing Deployment:** `F2` selective abstention (`86.12%` at `26.66%` coverage) did not pass the `>=90%@50%` gate; remains offline research only.
- **MVTec AD2 Private Splits:** Reserved and unopened.
- **Tiny-Defect Recall on `VisA` / Hard Categories:** Improving tiny-defect sensitivity (`<=5%` FPR) without `9×` `C_OVERLAP_896` latency remains an open research direction.
