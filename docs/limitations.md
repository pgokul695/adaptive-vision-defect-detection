# Limitations, Negative Results & Scientific Honesty

DefectLens reports both successes and negative findings transparently so evaluators, reviewers, and future contributors do not overclaim beyond the locked evidence.

---

## 1. Adaptive Fusion Did Not Beat Static Controls

Although the project's original thesis hypothesis explored input-dependent adaptive CNN–Transformer gating, **four controlled experiments** showed that learned adaptive gates did not outperform matched fixed/mean fusion:
- **Phase 8B.2 (`dev_5`):** `D_RELIABILITY_BALANCED` underperformed `D_MEAN_S2` on native per-image Pixel AP (`-0.013660`, 95% CI `[-0.019807, -0.007775]`).
- **Phase 8H (`dev_5`):** Spatial adaptive CNN–DINOv2 gate `G2` (`397/437` TP, `23/162` FP) failed advancement against fixed `G3` (`399/437` TP, `19/162` FP).
- **Phase 8K (`VisA` sealed):** `ADAPTIVE_SPATIAL` (`0.9163` Macro AUROC) underperformed both `G3_J3` (`0.9286`) and `ADAPTIVE_SHUFFLED` (`0.9222`).
- **Phase 8Q.2 (`dev_5`):** Multi-resolution adaptive gate `Q6` (`T=2`) did not surpass `Q2_EQUAL_STATIC`.

Accordingly, the production detector **`S0_58` uses fixed multi-scale fusion**, not a learned adaptive gate.

---

## 2. Generalization & Tiny-Defect Gaps

- **VisA External Benchmark (`Phase 8K`):** `G3_J3` (rank `57/59`) achieved `0.9286` Macro AUROC and kept FPR at `4.89%` (`47/962`), but recall dropped to **`64.42%` (`773/1,200`)**—missing `420/920` tiny defects. Neither MVTec AD1 (`dev_5` or `eligible_14`) nor `VisA` should be conflated: `S0_58` (rank `58/59`) was not re-run on `VisA`.
- **Per-Product `90/5` Attainment:** `S0_58` meets `>=90%` recall and `<=5%` FPR pooled across `eligible_14` (`95.52%` / `3.52%`), and individually on **`10/14`** products (`4` products miss one or both per-product thresholds).
- **`toothbrush` Small-Sample Caveat:** `toothbrush` has only `60` official training normals, requiring a separate `29/25` recipe (`S0_TOOTHBRUSH_ALT_29_25`: `30/30` TP, `2/12` FP = `16.67%` FPR) and is disabled in `v3` production.

---

## 3. Defect Typing & Explainability Scope

- **Defect Typing Disabled in Production (`typing_status = "not_run"`):** `F2` improved 5-fold OOF accuracy to `70.93%` (`871/1,228`), but selective abstention (`86.12%` at `26.66%` coverage) failed the `>=90%@50%` gate.
- **Human Evaluation `NOT CONDUCTED`:** Phase `9B` deterministic explanations passed `1,683/1,683` automated grounding/schema checks, but blinded human evaluation (`Phases 7C.1–8Z`) was **never conducted**.
- **Open-Set Routing Limitation:** Stage 1 ResNet-50 routing (`99.94%` on the 14 known MVTec AD products) cannot reliably reject arbitrary out-of-distribution objects.

---

## 4. Historical Provenance Caveat (`Phase 8T`)

Three authored files from `Phase 8T` differ from their historical lock hashes and could not be recovered bitwise (`Phase 8V/8W`). All remaining locks, recovered FP32 banks (`Phase 9A.1`), and single-image replay parity (`Phase 9A.2`) are preserved and documented without rewriting historical records.
