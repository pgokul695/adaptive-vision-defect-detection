# Phase 8Y Report — Human Explainability Study Readiness & Final Research-Claims Audit

**Status:** COMPLETE (Offline preparation only; zero inference, training, test-image/mask reads, Gemini calls, or reviewer contact).

## 1. Benchmark Closure ([benchmark_closure.json](file:///home/gokul-p/Project/Main%20Project/docs/phase8y/benchmark_closure.json), [thesis_claims.csv](file:///home/gokul-p/Project/Main%20Project/docs/phase8y/thesis_claims.csv))
- **`additional_9` (`S0_58`, primary):** `779/791` TP (`98.48%`), `9/293` FP (`3.07%`), `0.998761` macro AUROC, `7/9` indiv `90/5`.
- **`dev_5` (`S0_58`):** `394/437` TP (`90.16%`), `7/162` FP (`4.32%`), `0.980307` macro AUROC, `3/5` indiv `90/5`.
- **`eligible_14` (`S0_58`):** `1173/1228` TP (`95.52%`), `16/455` FP (`3.52%`), `0.992170` macro AUROC, `10/14` indiv `90/5`.
- **`toothbrush` (`S0_TOOTHBRUSH_ALT_29_25`, separate):** `30/30` TP (`100%`), `2/12` FP (`16.67%`), `1.0000` AUROC, `0.5761` native Pixel AP (not pooled into `S0_58`).
- **Separated Claims:** Fixed `G3` detection (`394` `S0_58`-detected on `dev_5`), equal-blend `Q2` localization (`0.7860` on `403` `A_448`-detected `dev_5` defects only), learned adaptive spatial controls (`Q6 T=2.0` `-0.0204` vs `Q2`), and sealed `VisA` (`G3_J3` `773/1200 TP, 47/962 FP`) are kept strictly separate, with the Phase 8T 3-file provenance caveat and prior `P0` exposure preserved.

## 2. What the Human Study Measures ([package_hashes.json](file:///home/gokul-p/Project/Main%20Project/docs/phase8y/package_hashes.json))
- **Underlying Model & Data:** Evaluates explanations of **`D_RELIABILITY_BALANCED`** (`448×448` Phase 6J Swin+ResNet-50 reliability-trained spatial gate) on `24` distinct synthetic development sources (`primary_2026` across `screw, cable, grid, capsule, wood`: `clean`, `tiny_scar`, `medium_patch`, `strong_intervention`, `harmful_adaptive`). Conclusions about explanation clarity/faithfulness apply to this `D_RELIABILITY_BALANCED` synthetic-fixture setting and **cannot** transfer as performance claims for `S0_58` or `Q2_EQUAL_STATIC`.
- **Design & Blinding Caveat:** `3` internal reviewers (`R1, R2, R3`), `24` distinct sources, `8` presentations per arm (`X0_NUMERICAL_REPORT`, `X1_DETERMINISTIC_BASELINE`, `X2_HYBRID_GROUNDED`) per reviewer, `1` rating per `(case_id, arm)` pair. Isolated HTML packages contain zero answer keys, arm IDs, ground-truth/synthetic labels, filenames, or other reviewers' assignments; however, surface presentation styles (`X0` terse key-value vs `X1` structured template vs `X2` fluent prose) remain distinguishable across trials, so blinding is **partial** (arm-label blinded, not style-blinded).

## 3. Synthetic Collection & Analysis Dry-Run ([analysis_dry_run_report.json](file:///home/gokul-p/Project/Main%20Project/docs/phase8y/analysis_dry_run_report.json))
- Verified in `tempfile.TemporaryDirectory()` only (zero simulated ratings in real directories): round-trip import of `72` ratings (`3 × 24`), `reviewer_id` mismatch rejection, duplicate/incomplete rejection, `not_supplied_in_X0` distinction for `q_greater_scale2_branch` and `q_pass_fail_available`, Latin-square arm mapping, and `inter_rater_agreement_computable = False` (singly rated case-arm pairs).
- **What 3 Reviewers Can / Cannot Establish:** Can establish feasibility, comprehension differences, and subjective clarity/usefulness among internal team members; **cannot** establish inter-rater agreement per case-arm pair, industrial operator generalizability, or statistical significance on small differences.
- **Institutional / Consent Prerequisite:** No IRB/ethics/consent record exists in `docs/phase7c/`, `docs/phase7c1/`, or `docs/phase8a/` (must be confirmed/documented before distribution).

## 4. Recommendation: **CONDITIONAL GO**
- **CONDITIONAL GO** for distributing the existing `runs/phase8a/reviewer_packages/{R1,R2,R3}/` packages **once** the internal consent/approval prerequisite is confirmed and documented. Technical packaging, isolation, and validated Latin-square analysis are ready; see [distribution_checklist.md](file:///home/gokul-p/Project/Main%20Project/docs/phase8y/distribution_checklist.md), [reviewer_invitation.md](file:///home/gokul-p/Project/Main%20Project/docs/phase8y/reviewer_invitation.md), [collection_instructions.md](file:///home/gokul-p/Project/Main%20Project/docs/phase8y/collection_instructions.md), and [reproduction.md](file:///home/gokul-p/Project/Main%20Project/docs/phase8y/reproduction.md).

