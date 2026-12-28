# Phase 6I — Direct Branch-Reliability Supervision at Scale 2 (`448×448`, `B_16384`)

**Scope & Constraints:** Controlled objective comparison on `screw`, `cable`, `grid`, `capsule`, and `wood` using `train_nominal` and `val_nominal` + synthetic fixtures only. Zero access to `calib_nominal`, `test_final`, or MVTec AD2. Zero threshold tuning, model promotion, dashboard changes, paid compute, or LLM calls.

---

## 1. Branch-Choice Baselines & Phase 6H Addendum

- **Phase 6H Addendum:** [phase6h_addendum.md](file:///home/gokul-p/Project/Main%20Project/docs/phase6h/phase6h_addendum.md) and [phase6i_6h_confusion_baselines.csv](file:///home/gokul-p/Project/Main%20Project/docs/phase6i/phase6i_6h_confusion_baselines.csv) document the exact per-product/corruption counts, the category-demeaned pooled correlation check, and the confusion table vs. `always-CNN` (`66.07%` tiny / `70.97%` medium on `primary_2026`), `always-Swin` (`33.93%` / `29.03%`), and the training-only product-constant preference (`CNN` for all 5 products from `train_nominal` `generate_cutpaste`).

---

## 2. Training-Only Reliability Target & Matched Protocol (`docs/phase6i/phase6i_protocol.yaml`)

- **Protocol Lock:** SHA-256 `dc29fa7d253b2b0119e84c9f22bf457fcbf7042fb3a33a85dc2c16fb5aa4572f` ([phase6i_protocol_lock.json](file:///home/gokul-p/Project/Main%20Project/docs/phase6i/phase6i_protocol_lock.json)).
- **Target Formula (`model/stage2/phase6i_reliability.py`):** On paired clean/corrupted `train_nominal` images (self-match excluded via `source_img_idx != ex_i`), standardize both branches using training-normal std (`sigma_cnn2`, `sigma_swin2`): `z = (d_cor - d_cln) / (sigma + 1e-4)`, `p* = sigmoid((z_cnn - z_swin) / 1.0)`, weighted by `w_cov * w_useful * w_margin` on `28×28` fractional `avg_pool2d(mask_448, 16, 16)` (`w = 0` on clean patches). Frozen auxiliary weight `lambda_rel = 0.5`.
- **Matched Training:** Identical initialization (`copy.deepcopy(ctrl_h)`), identical 5-epoch `seed=42` `generate_cutpaste` stream, identical `AdamW(lr=1e-3, wd=1e-4)`:
  - `CONTROL` final epoch loss: `0.14584` (matches Phase 6G `ADAPTIVE_S2` to 5 decimals).
  - `RELIABILITY_S2` final epoch: `rel_bce_loss = 0.15298`, `rel_aux_loss = 0.15494`.

---

## 3. Macro Results Across Both Fixture Sets (`docs/phase6i/phase6i_macro_summary.csv`)

### Primary Dev Fixtures (`primary_2026`, `n=381` = `127` sources × 3)
| Arm | Image AUROC | All Pixel AP | **All AUPRO@0.05** | **Tiny Pixel AP (Primary)** | Tiny AUPRO@0.05 | **Med Pixel AP** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `B1_SWIN_ONLY_NN` | 0.903211 | 0.364800 | 0.869395 | 0.199685 | 0.940440 | 0.534694 |
| `FIXED_0010_NN` | 0.865326 | **0.449120** | 0.883875 | 0.240984 | 0.936466 | 0.578693 |
| `STATIC_S2` (`alpha=0.4489`) | 0.892800 | 0.409468 | 0.885902 | 0.228990 | **0.941825** | 0.573473 |
| `CONTROL` | 0.870724 | 0.429864 | 0.877292 | 0.242454 | 0.941801 | 0.558669 |
| **`RELIABILITY_S2`** | **0.905420** | 0.437440 | **0.898149** | **0.202766** | 0.939762 | **0.609532** |
| `RELIABILITY_MEAN_S2` (`alpha=0.8149`) | 0.871387 | 0.437506 | 0.890118 | **0.247443** | 0.940610 | 0.582035 |
| `RELIABILITY_SHUFFLED_S2` *(within-kind)* | 0.881793 | 0.439087 | 0.890083 | 0.232036 | 0.939848 | 0.585295 |
| `RELIABILITY_SHUFFLED_6G_STYLE` | 0.881992 | 0.440286 | 0.891530 | 0.232719 | 0.939938 | 0.587190 |

### Secondary Fixtures (`secondary_7777`, `n=381` on same `127` sources — *not independent validation*)
| Arm | Image AUROC | All Pixel AP | **All AUPRO@0.05** | **Tiny Pixel AP** | Tiny AUPRO@0.05 | **Med Pixel AP** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `B1_SWIN_ONLY_NN` | 0.906380 | 0.362682 | 0.880337 | 0.203132 | 0.963426 | 0.542692 |
| `FIXED_0010_NN` | 0.879731 | **0.436643** | 0.892653 | 0.246913 | 0.955807 | 0.576467 |
| `STATIC_S2` | 0.906725 | 0.403657 | 0.897726 | 0.232060 | **0.964575** | 0.580744 |
| `CONTROL` | 0.883204 | 0.422128 | 0.883672 | 0.247041 | 0.958482 | 0.561227 |
| **`RELIABILITY_S2`** | **0.924724** | **0.436744** | **0.909749** | **0.201128** | 0.961939 | **0.623476** |
| `RELIABILITY_MEAN_S2` | 0.892931 | 0.427999 | 0.900645 | **0.254685** | 0.961627 | 0.584950 |
| `RELIABILITY_SHUFFLED_S2` *(within-kind)* | 0.895935 | 0.430990 | 0.900247 | 0.246957 | 0.960535 | 0.589653 |

---

## 4. Branch-Choice Metrics, Advancement Screen & Bootstrap (`docs/phase6i/phase6i_bootstrap.json`)

- **Advancement Screen: FAILED (`advancement_screen_passed = false`).**
  - `RELIABILITY_S2` failed the primary endpoint (`tiny_pixel_ap = 0.202766` vs `0.240984` `FIXED_0010`, `0.228990` `STATIC_S2`, `0.247443` `RELIABILITY_MEAN_S2`, and `0.232036` `RELIABILITY_SHUFFLED_S2`), even though it passed `AUPRO@0.05` (`0.898149 > 0.883875`) and achieved the highest `image_auroc` (`0.905420` / `0.924724`) and `med_pixel_ap` (`0.609532` / `0.623476`) of all 8 arms!
- **Why did `RELIABILITY_S2` fail on `tiny_scar` while excelling on `medium_patch` and `image_auroc`?**
  From [phase6i_branch_choice_metrics.csv](file:///home/gokul-p/Project/Main%20Project/docs/phase6i/phase6i_branch_choice_metrics.csv):
  - **`medium_patch` (`primary_2026`, `n=124`):** `RELIABILITY_S2` raised `alpha_in_mask` from `0.4573` (`CONTROL`) to **`0.7860`**, increasing branch-choice agreement from `45.97%` to **`73.39%`** (`balanced_acc = 0.5745` vs `0.4798`) and cutting mean regret from `0.0633` to **`0.0248`**. Per-source `med_pixel_ap` gained **`+0.0256 [+0.0096, +0.0432]`** over `FIXED_0010` and **`+0.0438 [+0.0289, +0.0607]`** over `CONTROL`.
  - **`tiny_scar` (`primary_2026`, `n=112`):** Because training used only `generate_cutpaste` (medium-to-large patches), `RELIABILITY_S2` had no tiny-scar supervision and dropped `alpha_in_mask` from `0.6744` (`CONTROL`) to **`0.5458`**, reducing `tiny_scar` agreement from `66.96%` to **`41.96%`** (`balanced_acc = 0.4136`, mean regret `0.0758` vs `0.0253`) and losing **`−0.0324 [−0.0543, −0.0109]`** per-source `tiny_pixel_ap` vs `FIXED_0010`.

---

## 5. Saved Evidence, Resource Breakdown & Stop Decision

- **Saved Lossless Evidence:** Raw scale-2 branch distances (`d_cnn_s2_28x28`, `d_swin_s2_28x28`), `m013_448`, `control_alpha_28x28`, `rel_alpha_28x28`, `rel_ref_idx_28x28`, and all 8 `448×448` `float32` maps archived per category under `runs/phase6i/maps/{primary_2026,secondary_7777}/{cat}_maps.npz` (all 10 SHA-256 hashes in `phase6i_summary.json`).
- **Explanation Schema v2:** [explanation_evidence_schema_v2.json](file:///home/gokul-p/Project/Main%20Project/docs/phase6i/explanation_evidence_schema_v2.json) and [example_explanation_records_v2.json](file:///home/gokul-p/Project/Main%20Project/docs/phase6i/example_explanation_records_v2.json).
- **Compute Breakdown (`docs/phase6i/phase6i_summary.json`):** Profile `26.99 min` projected GPU (`790.44 MB` VRAM). Actual total `5,187.68 s` = `2,797.78 s` GPU+I/O (`46.6 min`, including `2` evaluation sets + `.npz` compression) + `2,389.90 s` CPU `compute_bounded_aupro` (`39.8 min`). Peak VRAM `863.37 MB`, peak RSS `19,455.88 MB`.
- **Stop Decision:** Stopping here per protocol. Direct branch-reliability supervision fixed the `medium_patch` regression (`+0.0509` over `CONTROL`, `+0.0308` over `FIXED_0010`) and boosted `image_auroc` (`0.9054` / `0.9247`) and `AUPRO@0.05` (`0.8981` / `0.9097`), but failed `tiny_pixel_ap` (`0.2028`) because training used `generate_cutpaste` only without tiny-defect supervision.

