# Phase 8Q.2 Report — Frozen Real-Defect Localization Evaluation of `Q6` (`T=2.0`) on AD1

**Status:** COMPLETE (`advancement_screen_passed = false`). Exploratory evaluation on previously exposed MVTec AD1 (`599` images; NOT a fresh independent test). Zero VisA, AD2, Gemini, retraining, or production changes.

## 1. Development Reconciliation (Pre-Test Gate)
- **8Q (`0.584624`) vs 8Q.1 (`0.610296`) Reconciled:** In Phase 8Q, `dev_syn_ap` averaged pooled `sklearn` AP over all `167` synthetic items, including `7` `thin_scratch` masks (`1` `screw`, `2` `cable`, `1` `grid`, `3` `wood`) that were non-empty at `896×896` (`w=2–4 px`) but vanished (`mask.sum() == 0`) under `4×` `INTER_NEAREST` resampling to `224×224`, scoring `0.0` (`160/167 × 0.610201 = 0.584624`). Phase 8Q.1 excluded those `7` empty masks (`n=160`) and reported product-macro AP (`0.610296`).
- **Original & 8Q.1 Screens for `T2`:** `T2` passed both the original 8Q screen (`0.5845 > 0.5176` shuffled & `> 0.5514` image_mean on all 167, `sat = 0.1800 <= 0.50`, `mean = 0.5372`, `std = 0.3297`) and 8Q.1 safeguards (`T2 - T1 = -0.0005 >= -0.005`, tiny `T2 - T1 = +0.0004 >= -0.005`). `dev_val` participated in shared `rebuilt_fit` banks/N2 (`source != i` per query), so it is not fully independent validation.
- **`Q5` Status:** Marked **UNAVAILABLE** (no frozen dev eligibility rule in `phase8q_protocol.yaml`; direct comparison with learned image-level adaptation is missing).

## 2. Frozen Real-Defect Results ([arm_comparison.csv](file:///home/gokul-p/Project/Main%20Project/docs/phase8q2/arm_comparison.csv), [paired_bootstrap.json](file:///home/gokul-p/Project/Main%20Project/docs/phase8q2/paired_bootstrap.json))
All 10 arms share `A_448`'s exact frozen image detections (`403 TP, 34 FN, 17 FP, 145 TN`).

| Arm | Macro AP (`403`) | Macro AP (`437`) | Tiny AP (`161`) | LSO (`403`) | Cable (`403`) | Native Px AP | AUPRO@0.05 | Custom Util (`437`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Q0_GLOBAL` (`A`) | 0.7296 | 0.7169 | 0.7167 | 0.7728 | 0.7988 | 0.6292 | 0.8567 | 0.6918 |
| `Q1_FINE` (`C` / `P1`) | 0.7608 | 0.7444 | 0.7224 | 0.7971 | 0.7094 | 0.6511 | 0.8620 | 0.7210 |
| **`Q2_EQUAL_STATIC`** (`0.5A+0.5C`) | **0.7860** | **0.7720** | 0.7519 | **0.8185** | 0.7915 | **0.6737** | 0.8778 | **0.7437** |
| `Q3_LEARNED_GLOBAL` | 0.7816 | 0.7681 | **0.7557** | 0.8160 | 0.7987 | 0.6702 | 0.8765 | 0.7397 |
| `Q4_LEARNED_PRODUCT` | 0.7806 | 0.7671 | 0.7472 | 0.8135 | 0.7954 | 0.6716 | 0.8773 | 0.7387 |
| `Q6_T2_SPATIAL` | 0.7656 | 0.7532 | 0.7280 | 0.8093 | **0.8008** | 0.6577 | 0.8745 | 0.7259 |
| `Q6_T2_PRODUCT_MEAN` | 0.7844 | 0.7700 | 0.7468 | 0.8153 | 0.7830 | 0.6727 | 0.8767 | 0.7420 |
| `Q6_T2_IMAGE_MEAN` | **0.7861** | 0.7715 | 0.7494 | 0.8172 | 0.7809 | 0.6729 | **0.8785** | 0.7436 |
| `Q6_T2_SHUFFLED` | 0.7693 | 0.7558 | 0.7231 | 0.8048 | 0.7696 | 0.6600 | 0.8683 | 0.7285 |
| `Q6_T2_SPATIAL_PERM` | 0.7745 | 0.7595 | 0.7388 | 0.8078 | 0.7706 | 0.6654 | 0.8723 | 0.7331 |

- **Paired Bootstrap (`Q6_T2_SPATIAL` minus comparators on `403` `A`-detected defects, 2,000 replicates):**
  - vs `Q0_GLOBAL`: **`+0.0360`** `[+0.0305, +0.0419]`
  - vs `Q1_FINE`: `+0.0049` `[-0.0050, +0.0148]` (crosses 0; `< +0.010`)
  - vs `Q2_EQUAL_STATIC`: **`-0.0204`** `[-0.0248, -0.0163]`
  - vs `Q3_LEARNED_GLOBAL`: **`-0.0159`** `[-0.0192, -0.0127]`
  - vs `Q4_LEARNED_PRODUCT`: **`-0.0149`** `[-0.0189, -0.0109]`
  - vs `Q6_T2_PRODUCT_MEAN`: **`-0.0188`** `[-0.0236, -0.0140]`
  - vs `Q6_T2_IMAGE_MEAN`: **`-0.0205`** `[-0.0259, -0.0152]`
  - vs `Q6_T2_SHUFFLED`: `-0.0037` `[-0.0095, +0.0020]`
  - vs `Q6_T2_SPATIAL_PERM`: **`-0.0088`** `[-0.0139, -0.0039]`
- **Resources & Figures:** Peak RSS `3.881 GiB` (`<= 6 GiB`), incremental gate latency `1.98 s/img` (`8ch` `224×224` gate + resize), visual panels in `docs/phase8q2/figures/` (`q6_helps.png`, `q6_hurts.png`, `q6_neutral.png`).

## 3. Explicit Answers
1. **Does `Q6` beat the fine-only `P1` (`Q1`) reference?** No (`+0.0049`, `95% CI [-0.0050, +0.0148]`, `< +0.010`).
2. **Does it beat `Q4_LEARNED_PRODUCT` and the best static control?** No — it loses to `Q4` by **`-0.0149`** (`[-0.0189, -0.0109]`) and to **`Q2_EQUAL_STATIC` (`0.5A + 0.5C`)** by **`-0.0204`** (`[-0.0248, -0.0163]`).
3. **Does replacing or moving the spatial weights remove the gain?** Replacing `Q6`'s spatial map with its own image mean (`Q6_T2_IMAGE_MEAN = 0.7861`) or product mean (`0.7844`) **improves** localization by `+0.0188` to `+0.0205`, and even shuffling (`0.7693`) or permuting (`0.7745`) outperforms `Q6` (`0.7656`). Spatial placement trained on synthetic defects actively hurt real-defect localization.
4. **Leave-screw-out, `cable`, and tiny defects:** Leave-screw-out `Q6` (`0.8093`) beats `Q1` (`0.7971`) but loses to `Q2_EQUAL_STATIC` (`0.8185`). On `cable`, `Q6` (`0.8008`) *did* recover `C`'s `-0.0893` loss (`+0.0913` over `Q1`), and `Q2_EQUAL_STATIC` also recovered almost all of it (`0.7915`, `+0.0820` over `Q1`). On `161` tiny defects, `Q6` (`0.7280`) loses to `Q2` (`0.7519`) and `Q3` (`0.7557`).
5. **Unresolved claims due to `Q5` unavailability:** Whether *image-level* input-dependent adaptation (`Q5`) adds value over `Q2_EQUAL_STATIC` / `Q6_T2_IMAGE_MEAN` (`0.7860–0.7861`) remains unassessed on `test_final`.
6. **Defensible thesis claims (including negative findings):**
   - Multi-resolution `0.5 * A_448 + 0.5 * C_OVERLAP_896` (`Q2_EQUAL_STATIC`) is a strong, training-free two-output localization upgrade over both single-scale `A` (`+0.0564` macro AP) and fine-only `C` (`+0.0253` macro AP), reaching `0.7860` macro AP, `0.6737` native Pixel AP, and `0.8778` AUPRO@0.05 while preserving `A`'s `403 TP / 17 FP` detection pipeline.
   - Synthetic-supervised spatial gating (`Q6`, `T=2.0`) transfers well to synthetic `dev_val` (`+0.0368` over `Q4`, `+0.0721` over shuffled) and recovers `cable` (`0.8008`), **but fails on real AD1 defects overall** (`-0.0204` vs `Q2_EQUAL_STATIC`, `-0.0205` vs `Q6_T2_IMAGE_MEAN`), establishing a clear **synthetic-to-real spatial gate transfer gap**.
- **Tests:** `python -m pytest tests/test_phase8q2_eval.py ... -q` — **35 passed**. Stopped for review.

