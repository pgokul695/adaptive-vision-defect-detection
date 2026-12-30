# Phase 7C.1 Human-Review Kit Readiness & `v2` Change Note

## 1. Audit of Original Phase 7C Kit (`runs/phase7c/review_kit/`)
- **Preserved unchanged.**
- Two design gaps were identified:
  1. It used `22` unique source images across `24` cases (2 sources repeated across `tiny_scar`/`medium_patch`).
  2. Each reviewer saw all `3` options per case simultaneously, rather than a balanced `3×8` Latin-square assignment (`8 X0`, `8 X1`, `8 X2` per reviewer).

## 2. Separately Versioned `v2` Kit (`runs/phase7c1/review_kit_v2/`)
- **24 Distinct Underlying Sources:** Verified `n_unique_sources = 24` (`5` clean, `5` strong-intervention, `4` harmful-adaptive, `5` tiny_scar, `5` medium_patch), excluding the `8` previously unblinded Phase 7A/7B cases.
- **Balanced 3×8 Latin Square ([reviewer_assignment_audit.csv](file:///home/gokul-p/Project/Main%20Project/docs/phase7c1/reviewer_assignment_audit.csv)):**
  - `R1`, `R2`, `R3` each see all `24` cases **once** in independently randomized order (`8 X0`, `8 X1`, `8 X2` per reviewer).
  - Across `R1–R3`, each case is shown once under each arm (`1` rating per case-arm pair → **inter-rater agreement cannot be claimed per case-arm pair**; if a 4th reviewer joins, assign a repeated 6-case subset separately).
- **Information Availability by Arm (Separate from Comprehension):**
  - `X0_NUMERICAL_REPORT` shows `Product`, `Score`, `Peak`, `Box`, `Alpha_reg`, and `Delta_mean` — it **omits** `pass/fail availability` and `scale-2 CNN/Swin distances`, so missing-information questions on `X0` must be scored as *not supplied in X0* rather than reviewer misunderstanding.
  - `X1_DETERMINISTIC_BASELINE` and `X2_HYBRID_GROUNDED` contain all facts needed for all 6 comprehension questions.
- **Zero-Leakage & Offline UI:** `review_interface.html` embeds no answer key, no arm labels (`X0`/`X1`/`X2`), no filenames, and no synthetic labels; autosaves to `localStorage` and exports JSON.

## 3. Decision: **GO (using `v2` kit)**
- **Files each reviewer receives:** `runs/phase7c1/review_kit_v2/` (`review_interface.html`, `review_cases_v2.json`, `images/`) + their anonymous reviewer ID (`R1`, `R2`, or `R3`) + [blank_rating_sheet_v2.csv](file:///home/gokul-p/Project/Main%20Project/docs/phase7c1/blank_rating_sheet_v2.csv).
- **Collection steps:** Each reviewer opens `review_interface.html` locally offline, selects their anonymous ID (`R1`/`R2`/`R3`), completes all 24 cases, and exports `phase7c1_reviewer_responses.json` (or submits their filled CSV) for offline analysis via `phase7c_human_analysis.py`.

