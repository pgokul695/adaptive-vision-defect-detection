# Phase 7C — Quantitative Explainability Faithfulness, Adaptive Fusion Interpretability & Human Evaluation Preparation

**Status:** Offline CPU-only analysis and 24-case blinded human-review preparation complete (`0` external Gemini calls, `0` unused attempts consumed, `0` closed-dataset/production changes). This is a **development-stage retrospective explainability investigation** (`n = 127` unique MVTec AD1 `val_nominal` sources across `5` products, `762` fixtures), not an untouched final benchmark.

---

## 1. Summary of Quantitative Faithfulness (Sections 5A–5D)

- **5A Spatial Gate Behavior ([spatial_gate_analysis.csv](file:///home/gokul-p/Project/Main%20Project/docs/phase7c/spatial_gate_analysis.csv)):**
  - Clean-to-corrupt `alpha_2` spatial correlation remains `0.920–0.986`, showing clean product-specific spatial priors dominate the global map.
  - Inside `tiny_scar` masks, `D_RELIABILITY_BALANCED` shifts *toward Swin* (`alpha_in = 0.2967–0.6427` vs `0.6083–0.7469` outside, `shift_vs_clean = -0.1356` to `-0.2919`). Inside `medium_patch` masks, it shifts *toward CNN* on `screw`, `cable`, `grid`, `capsule` (`+0.0649` to `+0.0890` vs clean) and slightly toward Swin on `wood` (`-0.0342`).
- **5B Intervention Faithfulness ([intervention_faithfulness.csv](file:///home/gokul-p/Project/Main%20Project/docs/phase7c/intervention_faithfulness.csv), 2,000-rep source-grouped bootstrap):**
  - Replacing `D_RELIABILITY_BALANCED` with `D_MEAN_S2` or `D_SHUFFLED_S2` significantly **changes raw anomaly scores** (`D - D_MEAN_S2` macro `+0.5108 [0.4276, 0.5976]` on `primary_2026`, `+0.6010 [0.5130, 0.6922]` on `secondary_7777`), **but does NOT improve pixel-level localization** (`pix_ap` macro diff `-0.0077 [-0.0169, +0.0017]` on `primary_2026`, `-0.0074 [-0.0158, +0.0009]` on `secondary_7777`).
- **5C Branch Reliability ([branch_reliability_analysis.csv](file:///home/gokul-p/Project/Main%20Project/docs/phase7c/branch_reliability_analysis.csv)):**
  - `D_RELIABILITY_BALANCED` achieves `57.7%` (`primary_2026`) / `60.5%` (`secondary_7777`) balanced accuracy on `medium_patch` (regret `0.0263` / `0.0245`), **but only `40.6%` / `44.2%` on `tiny_scar`** (worse than `50%` chance, regret `0.0811` / `0.0785`, worse than `C_CONTROL_BALANCED` `0.0298` / `0.0418`).
- **5D Attention Sensitivity ([attention_sensitivity.csv](file:///home/gokul-p/Project/Main%20Project/docs/phase7c/attention_sensitivity.csv)):**
  - `M_ATTN` vs `M_ATTN_UNIFORM` / `M_ATTN_TRANSFERRED` yields negligible differences (`max|score_diff| = 0.004827`, `mean_diff = -0.000070`, `max|pix_ap_diff| = 0.000502`), confirming local 4×4 cross-attention is **not** an informative explanation mechanism in this implementation.

---

## 2. Full 762-Case 3-Level Deterministic Coverage & Figures

- **Coverage ([evidence_coverage_summary.json](file:///home/gokul-p/Project/Main%20Project/docs/phase7c/evidence_coverage_summary.json)):** `762/762` eligible fixtures (`381` `primary_2026` + `381` `secondary_7777`) rendered across Level 1 (40–70w Inspector), Level 2 (100–180w Technical), and Level 3 (Research JSON), cross-checked against archived `.npz` maps (`0` failures; peak RSS `1,258.2 MB`, `18.91s`).
- **Figures (`docs/phase7c/figures/`):** `fig_01_gate_across_categories.png` through `fig_08_validation_coverage.png`.
- **Blinded Human Study (`runs/phase7c/review_kit/review_interface.html`):** `24` stratified cases (`seed = 700724`), blank [blank_rating_sheet.csv](file:///home/gokul-p/Project/Main%20Project/docs/phase7c/blank_rating_sheet.csv), and isolated private answer key in `runs/phase7c/private_answer_key/human_study_answer_key.json`.

---

## 3. Section 14 Final Answers

1. **Does adaptive fusion exhibit meaningful input-dependent behavior?**  
   **Partially:** Gate weights shift systematically inside `tiny_scar` (toward Swin) and `medium_patch` (mostly toward CNN) relative to clean images, and replacing `alpha_2` with `D_MEAN_S2` or `D_SHUFFLED_S2` significantly shifts raw image scores (`+0.51` macro). However, clean spatial priors still dominate global maps (`corr = 0.920–0.986`).
2. **Does input-dependent weighting improve localization or merely change the anomaly score?**  
   On Pixel AP, adaptive weighting **merely changes the anomaly score** without improving overall localization (`D - D_MEAN_S2` `pix_ap` macro diff `-0.0077 [-0.0169, +0.0017]` on `primary_2026`).
3. **Under which conditions does adaptive fusion help or hurt?**  
   It helps on `medium_patch` (`57.7%–60.5%` branch-choice balanced accuracy, regret `0.0245–0.0263`) and `image_auroc` (`0.9067`/`0.9254`), **but hurts on `tiny_scar`** (`40.6%–44.2%` balanced accuracy, regret `0.0811` vs `0.0298` for `C_CONTROL_BALANCED`, `0.2050` tiny Pixel AP vs `0.2410` for `FIXED_0010_NN`).
4. **Can the gate be interpreted as a reliable branch selector?**  
   **No.** A higher gate weight cannot be equated with branch accuracy, especially on small defects (`40.6%` balanced accuracy on `tiny_scar`).
5. **Does attention provide measurable explanatory value?**  
   **No.** `M_ATTN` vs `M_ATTN_UNIFORM` differs by at most `0.0048` in score and `0.0005` in Pixel AP.
6. **Which original project XAI objectives are satisfied?**  
   Anomaly heatmaps (`map448`), scale-2 fusion-weight heatmaps (`d_alpha_28x28`), branch-specific distance maps (`d_cnn_s2`, `d_swin_s2`), counterfactual/intervention comparisons, and grounded 3-level deterministic natural-language explanations ([xai_proposal_reconciliation.md](file:///home/gokul-p/Project/Main%20Project/docs/phase7c/xai_proposal_reconciliation.md)).
7. **Which proposed XAI components remain incomplete?**  
   CNN Grad-CAM and Swin Attention Rollout are incompatible with the paired-patch nearest-neighbor architecture without new differentiable/instrumented validation; the `24`-case human interpretability ratings remain pending reviewer submission.
8. **What percentage of archived cases can be explained faithfully by the deterministic system?**  
   **`100%` (`762/762`)** of eligible Phase 6J development fixtures rendered and cross-checked with `0` validation failures.
9. **Is Gemini necessary for explanation generation?**  
   **No.** Deterministic 3-level rendering achieves `100%` (`762/762`) factual grounding offline with `0` latency/quota/hallucination risk, whereas Gemini pilots suffered `503`s, `MAX_TOKENS`, and boundary-wording mismatches.
10. **What human evaluation remains pending?**  
    Submission of [blank_rating_sheet.csv](file:///home/gokul-p/Project/Main%20Project/docs/phase7c/blank_rating_sheet.csv) / HTML responses across the `24` blinded cases by the internal convenience sample (Gokul P, Keerthana Vinod, Raniya Nazrine).
11. **Is the explanation pipeline ready for research dashboard integration?**  
    **Yes for the deterministic 3-level explainer on `D_RELIABILITY_BALANCED` research views**, provided strict separation from deployed `P0` inspections is enforced; **no** for unreviewed LLM explanations or live `P0` gate attribution.
12. **What must be verified before deploying an adaptive fusion model instead of the existing P0 model?**  
    (a) Full 15-category MVTec AD1 & MVTec AD2 `calib_nominal` + `test_final` evaluation under frozen thresholds, (b) resolving `tiny_scar` branch-selection degradation (`0.2050` vs `0.2410` `FIXED_0010_NN`), (c) Stage 1 routing error propagation, and (d) completing human interpretability validation.

