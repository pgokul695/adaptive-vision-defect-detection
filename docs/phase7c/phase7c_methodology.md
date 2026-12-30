# Phase 7C Methodology — Quantitative Faithfulness & 3-Level Design

1. **Development-Stage Scope:** Retrospective analysis over `127` unique MVTec AD1 `val_nominal` sources across `5` products (`381` `primary_2026` + `381` `secondary_7777` = `762` fixtures). Not an untouched final benchmark.
2. **Statistical Unit:** `n = 127` unique source images (preserving clean/tiny_scar/medium_patch variants together via 2,000-replicate source-grouped paired bootstrap, conditioning on observed training and bank seed `42`).
3. **Three-Level Explanation Design:**
   - **Level 1 (Inspector, 40–70w):** Plain language, no technical rule IDs, clear localization & uncertainty.
   - **Level 2 (Technical, 100–180w):** Score, localization, CNN/Swin branch distances, scale-2 gate weights, additional-pass interventions, P0 separation.
   - **Level 3 (Research):** Full structured evidence JSON.

