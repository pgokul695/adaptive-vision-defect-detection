# Phase 7C Blinded Human Interpretability Evaluation Protocol

- **Arms:** `X0_NUMERICAL_REPORT`, `X1_DETERMINISTIC_BASELINE`, `X2_HYBRID_GROUNDED` (equal image + `D_REL` heatmap across arms; no Gemini outputs).
- **Sample:** `24` stratified cases from `primary_2026` (`seed = 700724`), excluding the `8` previously unblinded Phase 7A/7B cases, spanning all `5` products, `clean`, `tiny_scar`, `medium_patch`, strong/negligible interventions, and harmful adaptive cases.
- **Reviewers:** Gokul P, Keerthana Vinod, Raniya Nazrine (treated explicitly as an **internal convenience sample**, not independent industrial experts).
- **Blinding & Isolation:** Arm order randomized per case; answer key stored separately in `runs/phase7c/private_answer_key/human_study_answer_key.json` (never in client-side `review_interface.html`). Blank rating sheet in [blank_rating_sheet.csv](file:///home/gokul-p/Project/Main%20Project/docs/phase7c/blank_rating_sheet.csv).
- **Limitations:** `24` cases across internal team reviewers is a feasibility study, not statistically conclusive proof of general industrial usability.

