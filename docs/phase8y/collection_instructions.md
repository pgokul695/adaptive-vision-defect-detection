# Offline Collection & Analysis Instructions

1. **Reviewer Steps:**
   - Unzip only your assigned package (`R1`, `R2`, or `R3`).
   - Open `review_interface_<ID>.html` locally in a browser (no internet or server required).
   - Complete all `24` cases and click **Export JSON** to save `phase8a_responses_<ID>.json`.
2. **Coordinator Intake & Validation:**
   - Place submitted files in a dedicated intake directory (separate from any test fixtures) and run `analyze_phase8a_responses({"R1": ..., "R2": ..., "R3": ...})` from `model/stage2/phase8y_readiness.py`.
   - The validator rejects `reviewer_id` mismatches, duplicate `(reviewer_id, case_id)` entries, or incomplete `<24`-case submissions, and scores `q_greater_scale2_branch` / `q_pass_fail_available` as `not_supplied_in_X0` for `X0_NUMERICAL_REPORT`.
   - Report median Likert scores and comprehension accuracy by arm without claiming inter-rater agreement (1 rating per case-arm pair).

