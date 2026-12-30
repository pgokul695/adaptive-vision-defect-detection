# Phase 7C.1 — Offline Results Reconciliation & Human-Review Readiness Report

**Status:** Complete (CPU-only, offline; Phase 7C protocol, lock, and `v1` review kit preserved untouched). **Decision: GO for human review using the versioned `v2` kit (`runs/phase7c1/review_kit_v2/`).**

---

## 1. Phase 6J vs. Phase 7C Localization Reconciliation ([phase6j_vs_7c_reconciliation.csv](file:///home/gokul-p/Project/Main%20Project/docs/phase7c1/phase6j_vs_7c_reconciliation.csv))

Why Phase 6J (`0.204988` vs `0.243787` tiny Pixel AP; `0.607755` vs `0.580813` medium Pixel AP) differs from Phase 7C (`-0.0077 [-0.0169, +0.0017]` overall macro Pixel AP diff):
1. **Pooled-Pixel AP (including clean images) vs. Per-Image AP (defective images only):** Phase 6J pooled all pixels across `clean + tiny_scar` (or `clean + medium_patch`) within each product before computing `average_precision_score`. Phase 7C averaged per-image `pix_ap_*` values from `phase6j_per_image_results.csv` on `kind != "clean"` only.
2. **Opposite-sign cancellation when combining `tiny_scar` and `medium_patch`:** On `primary_2026`, `tiny_only_def_per_image` is `-0.0323 [-0.0480, -0.0161]` (`0.4114` vs `0.4437`), while `medium_only_def_per_image` is `+0.0169 [+0.0075, +0.0269]` (`0.7009` vs `0.6839`). Combining them yields `-0.0077 [-0.0169, +0.0017]`. (Same pattern on `secondary_7777`: `-0.0407` tiny, `+0.0258` medium, `-0.0074` combined.)

---

## 2. Paired Score & Discrimination Effects ([paired_detection_effects.csv](file:///home/gokul-p/Project/Main%20Project/docs/phase7c1/paired_detection_effects.csv))

- **Clean images:** `D_RELIABILITY_BALANCED` raises raw scores slightly vs `D_MEAN_S2` (`+0.1270 [+0.0615, +0.1991]` macro) and `D_SHUFFLED_S2` (`+0.1316 [+0.0618, +0.2073]` macro) — **not** improved detection.
- **Corrupt-minus-clean separation & AUROC:** On `primary_2026`, `corrupt - matched_clean` separation increases by `+0.7348 [+0.5352, +0.9432]` (`tiny_scar`) and `+0.4166 [+0.2564, +0.5927]` (`medium_patch`) vs `D_MEAN_S2`, yielding within-product macro image AUROC differences of `+0.0146` (`tiny_scar`), `+0.0415` (`medium_patch`), and `+0.0281` overall (`secondary_7777`: `-0.0038` tiny, `+0.0553` medium, `+0.0257` overall).

---

## 3. Spot-Check, Readiness & Regression Verification

- **Explanation Spot-Check:** [explanation_spot_check.md](file:///home/gokul-p/Project/Main%20Project/docs/phase7c1/explanation_spot_check.md).
- **Review-Kit Readiness & GO Decision:** [review_kit_readiness.md](file:///home/gokul-p/Project/Main%20Project/docs/phase7c1/review_kit_readiness.md).
- **Regression & Hash Verification:** Tested in [test_phase7c1_readiness.py](file:///home/gokul-p/Project/Main%20Project/tests/test_phase7c1_readiness.py) (including dummy-fixture save/resume/export outside real ratings, Latin-square balance, 24 distinct sources, and preserved Phase 7C lock hash `da0cf1a8...`).

