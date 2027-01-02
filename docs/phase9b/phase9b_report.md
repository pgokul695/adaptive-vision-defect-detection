# Phase 9B Report — Evidence-Backed Deterministic Explanations for Verified `S0_58`

**Status:** COMPLETE (`1,683 / 1,683` sealed Phase 9A.2 cases validated with **`0` validation failures**). **Human evaluation: `NOT CONDUCTED`**. Zero new backbone inference, training, threshold changes, Gemini calls, or backend/dashboard/production edits.

## 1. Evidence Contract & Model-Specific Explanation Module ([s0_58_explainer.py](file:///home/gokul-p/Project/Main%20Project/model/explainability/s0_58_explainer.py))
- **Exact Score Reconstruction:** Every explanation computes each selected location's additive contribution (`map_448[i] / 2,008` over the top `2,008` of `200,704` pixels) and verifies `|sum - raw_score| <= 1e-5` under `strict >` (`raw_score > threshold`).
- **Ties & Non-Segmentation Guardrails:** Ties crossing the `2,008`th cutoff are explicitly disclosed (`tie_ambiguity_disclosed = True`). Top-`2,008` scoring support is kept distinct from the `>= 0.85 * peak` connected-component display region, and neither is labeled a defect segmentation mask or percentage of image damaged.
- **Scale Attribution Status:** **UNAVAILABLE** — Phase 9A.2 archived fused `448×448` maps only (`runs/phase9a2/predictions/{cat}_replay.npz`), with no per-scale pre-fusion maps. No branch weights, legacy Swin gate evidence, Grad-CAM, or attention rollout are invented.
- **Leakage-Free Deterministic Renderer:** Generated strictly from inference fields (no ground truth, mask area, defect names, paths, `TP/FP/TN/FN`, `"confidence"`, `"defect probability"`, or `"defect-free"`), with dynamic decimal precision so `strict >` never renders as equality.

## 2. `1,683`-Case Audit & Gallery ([audit_by_product.csv](file:///home/gokul-p/Project/Main%20Project/docs/phase9b/audit_by_product.csv), [audit_by_confusion_group.json](file:///home/gokul-p/Project/Main%20Project/docs/phase9b/audit_by_confusion_group.json), [explanations_seal.json](file:///home/gokul-p/Project/Main%20Project/docs/phase9b/explanations_seal.json))
- **Coverage:** **`1,683 / 1,683` (`100%`) valid**, `0` validation failures across all `14` products (`dev_5` + `additional_9`).
- **By Confusion Group:**
  - `TP`: `1,173 / 1,173` valid (`984` concentrated = `83.89%`, `3` `k`-th tie cases)
  - `FP`: `16 / 16` valid (`9` concentrated = `56.25%`, `0` `k`-th tie cases)
  - `FN`: `55 / 55` valid (`32` concentrated = `58.18%`, `1` `k`-th tie case)
  - `TN`: `439 / 439` valid (`103` concentrated = `23.46%`, `13` `k`-th tie cases)
- **Gallery (`docs/phase9b/figures/`):** Reproducible panels for `gallery_TP.png`, `gallery_FP.png`, `gallery_FN.png`, and `gallery_TN.png` (retrospective ground-truth group labeled separately from inspector-facing text).

## 3. Resources & Latency ([resource_log.json](file:///home/gokul-p/Project/Main%20Project/docs/phase9b/resource_log.json))
- Explanation-only CPU latency: **`p50 = 15.221 ms`**, **`p95 = 17.404 ms`**
- Total JSONL output (`1,683` cases): **`3.097 MB`** | Peak RSS: **`1.275 GiB`** (`<= 8.0 GiB`) | Free disk: **`42.74 GiB`** (`>= 15.0 GiB`).
- **Reproduction:** See [reproduction.md](file:///home/gokul-p/Project/Main%20Project/docs/phase9b/reproduction.md). Stopping before API integration, new inference, or Phase 9C.

