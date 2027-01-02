# 08. Explainability and Interpretability

## 1. Evolution of Explainability in DefectLens
- **Historical XAI (`v1`):** Grad-CAM on CNN, Attention Rollout on Swin, Fusion Gate Importance (`alpha`), and Google Gemini multimodal reasoning.
- **Gemini XAI Pilot (`Phases 7B–7B.2C`):** In `Phase 7B.1`, `0/16` Gemini requests succeeded (`MAX_TOKENS` truncation and service errors); in `Phase 7B.2`, Flash-Lite produced `1` schema-valid response rejected by the grounding validator (`"above 85 percent"` ambiguity) and Helium returned `503`. External LLM generation was halted and replaced by deterministic evidence-backed explanations.
- **Human Evaluation Status:** Reviewer kits (Phases 7C–8Z) were packaged and audited, but **`Human evaluation = NOT CONDUCTED`**.

## 2. Phase 9B Deterministic `S0_58` Explainer (`model/explainability/s0_58_explainer.py`)
- **Additive Top-k Score Decomposition:** Exact reconstruction $S(I) = \frac{1}{2008} \sum_{p \in \text{Top-}2008} A_{448}(p)$ (`max_abs_reconstruction_diff <= 1e-6`).
- **Scoring Support vs. Display Region:** Explicitly separates the `2,008` highest-scoring `448×448` pixels (that determine `score`) from the `>= 0.85 * peak` connected component (a visual localization guide, **not** a defect segmentation mask or calibrated probability).
- **Cutoff Ties & Strict `>`:** Reports `kth_cutoff_value`, `ties_at_kth_cutoff`, `tie_ambiguity_disclosed`, and `signed_margin = score - threshold`.
- **Unavailable Scale Attribution:** `scale_attribution_status = "UNAVAILABLE"` — because `S0_58` archives only `map_448` and single-request inference aggregates scales online without exposing per-scale weights in the API contract, scale attribution is never fabricated.
- **Phase 9B Audit (`1,683` cases):** **`1,683 / 1,683` (`100%`)** automated schema and numerical grounding validity. *Caveat:* `100%` numerical validity proves arithmetic faithfulness to the detector, **not** `100%` model accuracy or established human usefulness (`Human evaluation = NOT CONDUCTED`).

