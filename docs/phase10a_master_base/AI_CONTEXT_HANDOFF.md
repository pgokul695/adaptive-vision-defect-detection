# AI Context Handoff — DefectLens Knowledge Base

Use this file to generate reports, slides, papers, or explanations without re-reading the entire repository. All metrics below are verified in `VERIFIED_RESULTS.json` and `evidence/claim_evidence_registry.csv`.

## 1. System Identity & Defaults
- **Production default:** `POST /v2/predict` (`P0` 224×224 PatchNN + Linear SVM).
- **Opt-in `v3` (`S0_58`):** `POST /v3/predict` (manual `product_id` in `ELIGIBLE_14`) and `POST /v3/predict/auto` (`closed_set_router.joblib` abstaining on `toothbrush`/unsupported). Flags `ENABLE_V3_PREDICT`, `ENABLE_V3_AUTO_ROUTE`, `NEXT_PUBLIC_ENABLE_V3_PREVIEW`, `NEXT_PUBLIC_ENABLE_V3_AUTO_PREVIEW` are all `false` by default.
- **`S0_58` Recipe:** `ResNet-50` stage 0 (`112×112×256`) + `DINOv2 ViT-S/14` blocks `[6, 11, 9]` (`56×56`, `28×28`, `14×14`, `384`-d) at `448×448`; `16,384` FP32 patches (`4,900` at scale 3); `N2` empirical tail-rank norm; `0.25` equal blend; `top-2,008` (1%) mean pooling; rank-58-of-59 strict `>` thresholding.

## 2. Canonical Verified Numbers & Exact Denominators
- **AD1 `eligible_14` (`14` products, `1,683` images = `1,228` def + `455` norm):** `1,173 TP / 55 FN / 16 FP / 439 TN`; Recall `95.52%`, FPR `3.52%`, Precision `98.65%`, Spec `96.48%`, F1 `97.06%`, Acc `95.78%`, Macro AUROC `0.992170`, Macro pAUROC@0.05 `0.974024`, `10/14` meet `90/5`.
- **AD1 `additional_9` (`1,084`):** `779/791 TP` (`98.48%`), `9/293 FP` (`3.07%`), Macro AUROC `0.998761`, `7/9` meet `90/5`.
- **AD1 `dev_5` (`599`):** `394/437 TP` (`90.16%`), `7/162 FP` (`4.32%`), Macro AUROC `0.979267`, `3/5` meet `90/5`.
- **AD1 `toothbrush` (`S0_TOOTHBRUSH_ALT_29_25`, `42`):** `30/30 TP`, `2/12 FP` (`16.67%` FPR).
- **External VisA (`G3_J3` rank 57/59, `2,162`):** `773/1,200 TP` (`64.42%`), `47/962 FP` (`4.89%`), Macro AUROC `0.9286`.
- **Localization (`Q2_EQUAL_STATIC`, `dev_5` only):** `0.786025` Def-Img AP on `403` `A`-detected (`0.771985` on all `437`); `Q6 T=2` trailed `Q2` by `-0.020395`.
- **Routing (`Phase 9D`):** `1,682/1,683` (`99.94%`), `0` alarm flips, `1,172/1,228` joint detection.
- **XAI (`Phase 9B`):** `1,683/1,683` (`100%`) additive top-`2,008` validity; `scale_attribution_status = "UNAVAILABLE"`; **`Human evaluation = NOT CONDUCTED`**.
- **Typing (`Phases 9E–9G`, 5-fold OOF on `1,228` defects):** `P0 = 594`, `F0 = 736`, `F1 = 649`, `F2 = 871` (`70.93%`), `E0 = 762`; selective `F2` = `273/317` (`86.12%`) at `317/1,189` (`26.66%` cov) — failed `>=90%@50%` screen; `typing_status = "not_run"`.

## 3. Prohibited Claims
- NEVER claim `S0_58` is a learned adaptive gate (it is fixed equal-weight fusion).
- NEVER merge `toothbrush` into `S0_58` or call `eligible_14` independent validation (it is exposed AD1 replay).
- NEVER present `VisA` (`G3_J3`, rank 57) as an evaluation of `S0_58` (rank 58), or attribute `Q2` `dev_5` AP to `eligible_14`.
- NEVER claim `100%` XAI validity establishes human usefulness (`NOT CONDUCTED`) or claim `v3` defect typing is enabled.

