# Phase 8W Report — MVTec AD1 Results Consolidation & `toothbrush` Feasibility

**Status:** COMPLETE (CPU-only audit and planning; zero new inference, fitting, test-image/mask reads, VisA/AD2/Gemini access, or production edits).

## 1. Consolidated `S0_58` Detection Tables ([population_tables.json](file:///home/gokul-p/Project/Main%20Project/docs/phase8w/population_tables.json), [per_product_14.csv](file:///home/gokul-p/Project/Main%20Project/docs/phase8w/per_product_14.csv))
All source-level confusion counts were verified directly from `runs/phase8v/predictions/{cat}_test_preds.npz` (with SHA-256 seal verification) and Phase 8T `per_product_comparison.csv`.

| Population | Cats | TP / FN / FP / TN | Pooled Rec / FPR | Prec / Spec / F1 / Acc | Macro Rec / FPR | Macro AUROC / pAUROC@0.05 | Tiny / Non-Tiny | Indiv `90/5` | Target Met? |
|---|---:|---|---|---|---|---|---|---|---|---|
| **`additional_9`** (primary) | **9** | **`779 / 12 / 9 / 284`** | **`98.48%` / `3.07%`** | `0.9886 / 0.9693 / 0.9867 / 0.9806` | **`98.76% / 3.11%`** | **`0.998761 / 0.991341`** | `113/120` / `666/671` | **`7/9`** | **True** (`>=712, <=14`) |
| `dev_5` | 5 | `394 / 43 / 7 / 155` | `90.16%` / `4.32%` | `0.9825 / 0.9568 / 0.9403 / 0.9165` | `92.43% / 5.96%` | `0.980307 / 0.942853` | `152/188` / `242/249` | `3/5` | **True** (`>=394, <=8`) |
| **`eligible_14`** (combined) | **14** | **`1173 / 55 / 16 / 439`** | **`95.52%` / `3.52%`** | `0.9865 / 0.9648 / 0.9706 / 0.9578` | **`96.50% / 4.13%`** | **`0.992170 / 0.974024`** | `265/308` / `908/920` | **`10/14`** | **True** (`>=1106, <=22`) |

- **Wilson 95% CIs:** `additional_9` Rec `[0.9737, 0.9913]`, FPR `[0.0162, 0.0573]`; `dev_5` Rec `[0.8701, 0.9261]`, FPR `[0.0211, 0.0865]`; `eligible_14` Rec `[0.9422, 0.9654]`, FPR `[0.0218, 0.0564]`.

## 2. Recipe Parity & Provenance ([recipe_parity_and_provenance.json](file:///home/gokul-p/Project/Main%20Project/docs/phase8w/recipe_parity_and_provenance.json))
- All `14` eligible products use identical `resnet50.a1_in1k` (`s0` `112×112`), `vit_small_patch14_dinov2.lvd142m` (`blocks [6, 11, 9]`), `16,384`-patch FP32 banks (`PCG64(42)`), source-level LOSO `N2`, `S1` (`k=2008`), and `C1` (`rank 58 of 59, strict >`) preserving `val_nominal`.
- **Historical vs Present-Day Cache Evidence:** Historical weight hashes in `docs/phase8k/step_a_report.md` match present-day local HuggingFace `safetensors` hashes (`773525d5...` and `04d27f34...`).
- **Phase 8T Provenance Limitation:** Pre-`11:44:57` bytes for `phase8t_protocol.yaml`, `phase8t_eval.py`, and `test_phase8t_eval.py` are unrecoverable from Git (`0767064` initial commit); prior locks are preserved unmodified.

## 3. Thesis Claims Table ([thesis_claims.csv](file:///home/gokul-p/Project/Main%20Project/docs/phase8w/thesis_claims.csv))
- Separates: (1) Fixed `G3` (`S0_58`) detection (`additional_9`, `dev_5`, `eligible_14`), (2) `Q2_EQUAL_STATIC` localization (`dev_5` only: `0.786025` on `403` `A`-detected vs `0.771985` on `437` all-defect; `additional_9` `S0_58` localization is not attached to `Q2` or `14`-product `S0_58`), (3) Learned adaptive spatial gate (`Q6 T=2.0` loses `-0.0204` vs `Q2` and `-0.0205` vs `Q6_T2_IMAGE_MEAN`), and (4) Sealed external VisA (`G3_J3` `773/1200 TP, 47/962 FP`; `ADAPTIVE_SPATIAL` beats `LEARNED_PRODUCT` `+0.00541` & `ADAPTIVE_SHUFFLED` `+0.01113` but trails `G3_J3` `-0.01675`).

## 4. `toothbrush` Feasibility Audit ([toothbrush_feasibility.json](file:///home/gokul-p/Project/Main%20Project/docs/phase8w/toothbrush_feasibility.json))
- **Proposed Split (`6` `val_nominal` + `29` `calib` + `25` `fit` = `60` official `train/good`):**
  - Strict `>` vs `max(29)` has nominal conformal exceedance `1/30 = 3.33%` under exchangeability, and **does not reproduce rank `58` of `59`**.
  - **Patch Capacity Check (`16,384` target, `replace=False` via `min(16384, total_p)`):**
    - `s0_cnn` (`112×112`): `313,600` before / `301,056` after 1-query exclusion (`>= 16,384`).
    - `s1_b6` (`56×56`): `78,400` before / `75,264` after exclusion (`>= 16,384`).
    - `s2_b11` (`28×28`): `19,600` before / `18,816` after exclusion (`>= 16,384`).
    - **`s3_b9` (`14×14`, `196` px/img) — INFEASIBLE FOR `16,384`:** **`4,900`** distinct positions before exclusion (`4,704` after 1-query exclusion). The sampler silently shrinks `s3_b9` to `4,900` (`min(16384, 4900)`), and `ceil(16384 / 196) = 84 > 60` fit sources would be required.
- **Decision:** **Exact `S0_58` is INFEASIBLE on `toothbrush`.** Smallest necessary recipe change if ever evaluated separately (never labeled `S0_58` or pooled into `S0_58`): `S0_TOOTHBRUSH_ALT_29_25` explicitly predeclaring `s3_b9` bank size `4,900` (`4,704` per LOSO query) and `29`-normal strict `>` `max` calibration (`1/30 = 3.33%`).
- **Reproduction:** See [reproduction.md](file:///home/gokul-p/Project/Main%20Project/docs/phase8w/reproduction.md). Stopping for review.

