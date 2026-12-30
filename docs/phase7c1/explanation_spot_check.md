# Phase 7C.1 Explanation Spot-Check Audit

**Audited Sets:** All `8` original Phase 7B.2C cases ([hybrid_explanations_8cases.json](file:///home/gokul-p/Project/Main%20Project/docs/phase7b2c/hybrid_explanations_8cases.json)) + `10` sampled cases from the expanded 762-case renderer ([explanation_examples.json](file:///home/gokul-p/Project/Main%20Project/docs/phase7c/explanation_examples.json)).

1. **Exact Values, Signs & Scale:** All anomaly scores, scale-2 CNN/Swin peak/mean distances, `alpha_2` weights (`1.0=CNN, 0.0=Swin`), and intervention deltas (`+`/`-`) match archived `.npz`/`.csv` records within rounding tolerance.
2. **Spatial Scope & Localization Cutoff vs Decision Threshold:**
   - All audited explanations explicitly distinguish the `>= 85%` of peak localization cutoff from the absence of any image-level pass/fail decision threshold (`"no image-level pass/fail decision threshold is available"`).
   - Clean/normal images (e.g., `case_9b7c55a9` `screw`, `case_1467d4f0` `wood`) can still have a highlighted peak-containing region because `_strongest_region` always extracts `>= 0.85 * map.max()`.
3. **No Leakage or Uncalibrated Judgment Terms:**
   - Zero synthetic labels (`tiny_scar`, `medium_patch`, `clean`), zero filenames/masks, and zero retrospective correctness claims appear in reviewer-facing prose.
   - Phrases like `"helped"` / `"hurt"` / `"neutral"` do **not** appear in the inspector-facing prose (`E5_INTERVENTIONS` reports only the measured signed score change `"changed the raw score by -2.9889 (decreased)"` without judging correctness).
4. **Coordinate Note (Expanded Renderer):** In `phase7c_analysis.py` (the 762-case batch), `_strongest_region` was evaluated on `448×448` (`map448_D_RELIABILITY_BALANCED`) for uniform cross-category storage, whereas the 8-case Phase 7A/7B.2C and 24-case human-study builders use original `(ow, oh)` or `448×448` consistently with their displayed image.

