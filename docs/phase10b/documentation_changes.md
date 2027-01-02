# Phase 10B Documentation Changes Summary

Branch: `docs/phase10b-repository-refresh`

## 1. Curated Visual Assets (`docs/assets/` — 15 files)

Copied curated, non-sensitive figures from `docs/phase10a_master_base/figures/`, `docs/phase9d1/figures/`, and `docs/phase9b/figures/` into `docs/assets/`:
- `system_architecture.svg`, `s058_architecture.svg`
- `detection_model_comparison.png`, `eligible14_per_product_recall_fpr.png`, `mvtec_vs_visa.png`
- `adaptive_fusion_ablations.png`, `confusion_matrices.png`, `tiny_vs_nontiny_results.png`
- `defect_typing_progression.png`, `runtime_resource_comparison.png`
- `dashboard_v3_auto_anomaly.png`, `dashboard_v3_auto_normal.png`
- `gallery_TP.png`, `gallery_FP.png`, `gallery_FN.png`

## 2. Root & Subpackage READMEs (7 files)

- `README.md` — Rewritten as DefectLens flagship landing page with verified `S0_58`, `VisA`, `Q2`, `F2`, `9B` results, Mermaid diagram, visuals, Quick Start, and honest limitations.
- `frontend/README.md` — Replaced `create-next-app` boilerplate with Next.js dashboard & `v3` Auto documentation.
- `backend/README.md` — Created FastAPI `v3`/`v2`/`v1` service, `--workers 1`, bounded GPU queue, and test documentation.
- `model/README.md` — Created `S058Adapter`, `Phase 9B` XAI, `Phase 9D` router, and research directory documentation.
- `deploy/README.md` — Rewritten for `defectlens.gokulp.tech` (`127.0.0.1:4017`) / `defectlens-api.gokulp.tech` (`127.0.0.1:4018`) and `cloudflared`.
- `sdk/python/README.md` — Updated to document `AVDDClient`'s `/v1/predict`-only scope and `defectlens-api.gokulp.tech` base URL.
- `scripts/README.md` — Created operational and research script directory guide.

## 3. Root `docs/` Guides (12 files)

- `docs/README.md` (created)
- `docs/getting-started.md` (created)
- `docs/architecture.md` (updated, preserving Phase 0 historical note)
- `docs/model_architecture.md` (created)
- `docs/dataset.md` (updated, preserving Phase 0 historical note)
- `docs/benchmarks.md` (created)
- `docs/api.md` (created)
- `docs/deployment.md` (created)
- `docs/reproducibility.md` (created)
- `docs/experimental_results.md` (updated, preserving Phase 0 historical note)
- `docs/implementation_roadmap.md` (updated, preserving Phase 0 historical note)
- `docs/limitations.md` (created)

## 4. Phase 10B Audit Artifacts (`docs/phase10b/`)

- `documentation_audit.csv`, `claims_verification.csv`, `link_validation.json`, `documentation_changes.md`, `github_metadata.md`, `phase10b_report.md`.
