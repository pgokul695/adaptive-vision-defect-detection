# Phase 6F — CPU-Only Synthesis of Phase 6D & 6E (`448×448` Resolution & Bank Density)

**Scope & Constraints:** CPU-only analysis of existing `val_nominal` + synthetic development artifacts from Phases 6D and 6E (`screw`, `cable`, `grid`, `capsule`, `wood`). Zero GPU inference, zero bank rebuilds, zero `B5` training, and zero access to `calib_nominal`, `test_final`, or MVTec AD2.

---

## 1. Protocol & Implementation Verification (6D → 6E)

- **Arm Names & Scale Order:** Verified in `docs/phase6d/phase6d_protocol.yaml`, `docs/phase6e/phase6e_protocol.yaml`, and `model/stage2/phase6e_density_study.py:32,182`. All three arms (`B0_CNN_ONLY_NN`, `B1_SWIN_ONLY_NN`, `FIXED_0010_NN`) share `out_indices=(1,2,3,4)` on ResNet-50 and 4 Swin-T stages `[(112,112), (56,56), (28,28), (14,14)]` at `448×448`. `FIXED_0010_NN` assigns `Swin` to scales `0, 1, 3` (`dv_ups[0], dv_ups[1], dv_ups[3]`) and `CNN` to scale `2` (`dc_ups[2]`) with equal `0.25` weighting.
- **Fixture IDs & Exact `A_4096` Parity:** `runs/phase6d/per_image_resolution_results.csv` and `runs/phase6e/per_image_density_results.csv` have identical `381` rows (`127` unique `val_nominal` source images: `screw=32, cable=22, grid=26, capsule=22, wood=25` × `3` variants: `clean`, `tiny_scar`, `medium_patch`). Maximum absolute image-score difference between `score_448_*` (6D) and `score_A_4096_*` (6E) is **`0.0`** across all three arms.
- **Masks, Normalization & AUPRO:** Synthetic corruptions and masks are generated once at source resolution and evaluated at native resolution. Per-scale branch normalization (`norm_cnn = mean(c_mins) + 1e-6`, `norm_swin = mean(v_mins) + 1e-6` on disjoint normal queries, `phase6e_density_study.py:140`) is applied before bilinear upsampling to `(448, 448)` and native-resolution `cv2.INTER_LINEAR` resize. Localization uses `compute_bounded_aupro(..., max_fpr=0.05, compute_ap=True)` (`phase6e_density_study.py:299-301`) with category-level external sorting, atomic tie groups, and equal region weighting.
- **Missing Artifacts on Disk:** `phase6e_density_study.py` freed `preds_store` after each category to stay within the 32 GB host RAM budget, so **2D per-image prediction maps (`.npz`) at `B_16384` and `C_4096_rand` are not on disk**. Consequently, source-level bootstrap CIs on **pooled** pixel AP / `AUPRO@0.05` and **visual** 2D disagreement map renders cannot be produced CPU-only without GPU inference (forbidden in Phase 6F). All 381 per-image scalar scores and per-image `pix_ap_*` values are present in `runs/phase6e/per_image_density_results.csv`, and all category-level pooled `tiny_pixel_ap`, `med_pixel_ap`, and `all_aupro_0_05` point estimates are present in `docs/phase6e/phase6e_per_category_results.csv`.

---

## 2. Decomposition: `B − C` (4× Density) vs. `C − A` (De-Aliasing at 4,096) Image AUROC

All 95% confidence intervals below use **2,000 paired source-ID bootstrap replicates within category**, keeping all 3 variants of each sampled source together, and **condition on the observed bank seed** (`SeedSequence([42, stable_category_id])` and `SeedSequence(605)`).

### `B0_CNN_ONLY_NN`
| Contrast | Subset | Macro Δ [95% CI] | `screw` | `cable` | `grid` | `capsule` | `wood` | LOCO Range (Min / Max Point) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `B − C` | `all` | **`+0.0310`** `[+0.0188, +0.0460]` | +0.0642 | +0.0217 | +0.0178 | +0.0418 | +0.0096 | +0.0227 (`-screw`) / +0.0364 (`-wood`) |
| `B − C` | `clean+tiny` | **`+0.0216`** `[+0.0099, +0.0362]` | +0.0757 | 0.0000 | +0.0007 | +0.0269 | +0.0048 | +0.0081 `[-0.0044, +0.0207]` (`-screw`) / +0.0270 |
| `B − C` | `clean+medium` | **`+0.0404`** `[+0.0205, +0.0630]` | +0.0527 | +0.0434 | +0.0348 | +0.0568 | +0.0144 | +0.0363 (`-capsule`) / +0.0469 (`-wood`) |
| `C − A` | `all` | **`+0.1177`** `[+0.0925, +0.1447]` | +0.1084 | -0.0232 | +0.0055 | **+0.3900** | +0.1076 | +0.0496 (`-capsule`) / +0.1529 (`-cable`) |
| `C − A` | `clean+tiny` | **`+0.1052`** `[+0.0785, +0.1327]` | +0.0313 | -0.0072 | +0.0007 | **+0.4143** | +0.0872 | +0.0280 (`-capsule`) / +0.1334 (`-cable`) |
| `C − A` | `clean+medium` | **`+0.1301`** `[+0.0972, +0.1665]` | +0.1855 | -0.0393 | +0.0104 | **+0.3657** | +0.1280 | +0.0712 (`-capsule`) / +0.1724 (`-cable`) |

### `B1_SWIN_ONLY_NN`
| Contrast | Subset | Macro Δ [95% CI] | `screw` | `cable` | `grid` | `capsule` | `wood` | LOCO Range (Min / Max Point) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `B − C` | `all` | **`+0.0356`** `[+0.0174, +0.0520]` | +0.0117 | +0.0537 | +0.0325 | +0.0671 | +0.0128 | +0.0277 (`-capsule`) / +0.0416 (`-screw`) |
| `B − C` | `clean+tiny` | **`+0.0057`** `[-0.0144, +0.0269]` | -0.0420 | +0.0227 | +0.0355 | +0.0186 | -0.0064 | -0.0018 (`-grid`) / +0.0176 (`-screw`) |
| `B − C` | `clean+medium` | **`+0.0655`** `[+0.0331, +0.0931]` | +0.0654 | +0.0847 | +0.0296 | +0.1157 | +0.0320 | +0.0529 (`-capsule`) / +0.0745 (`-grid`) |
| `C − A` | `all` | **`+0.0056`** `[-0.0093, +0.0208]` | +0.0020 | +0.0382 | +0.0052 | -0.0155 | -0.0020 | -0.0026 (`-cable`) / +0.0108 (`-capsule`) |
| `C − A` | `clean+tiny` | **`+0.0141`** `[-0.0060, +0.0337]` | +0.0244 | +0.0475 | +0.0118 | -0.0124 | -0.0008 | +0.0058 (`-cable`) / +0.0207 (`-capsule`) |
| `C − A` | `clean+medium` | **`-0.0030`** `[-0.0238, +0.0198]` | -0.0205 | +0.0289 | -0.0015 | -0.0186 | -0.0032 | -0.0109 (`-cable`) / +0.0014 (`-screw`) |

### `FIXED_0010_NN`
| Contrast | Subset | Macro Δ [95% CI] | `screw` | `cable` | `grid` | `capsule` | `wood` | LOCO Range (Min / Max Point) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `B − C` | `all` | **`+0.0333`** `[+0.0170, +0.0493]` | +0.0112 | +0.0527 | +0.0303 | +0.0465 | +0.0256 | +0.0284 (`-cable`) / +0.0388 (`-screw`) |
| `B − C` | `clean+tiny` | **`+0.0169`** `[-0.0054, +0.0395]` | -0.0283 | +0.0331 | +0.0577 | +0.0207 | +0.0016 | +0.0068 (`-grid`) / +0.0283 (`-screw`) |
| `B − C` | `clean+medium` | **`+0.0496`** `[+0.0237, +0.0763]` | +0.0508 | +0.0723 | +0.0030 | +0.0723 | +0.0496 | +0.0439 (`-cable/-capsule`) / +0.0613 (`-grid`) |
| `C − A` | `all` | **`+0.0080`** `[-0.0055, +0.0247]` | -0.0049 | +0.0527 | +0.0185 | -0.0207 | -0.0056 | -0.0032 (`-cable`) / +0.0152 (`-capsule`) |
| `C − A` | `clean+tiny` | **`+0.0233`** `[+0.0025, +0.0480]` | +0.0156 | +0.1012 | +0.0311 | -0.0248 | -0.0064 | +0.0039 (`-cable`) / +0.0354 (`-capsule`) |
| `C − A` | `clean+medium` | **`-0.0073`** `[-0.0273, +0.0165]` | -0.0254 | +0.0041 | +0.0059 | -0.0165 | -0.0048 | -0.0106 (`-grid`) / -0.0028 (`-screw`) |

**Key takeaway:** For `B0_CNN_ONLY_NN`, **79% of the `B − A` gain (`+0.1177` of `+0.1487`) comes from `C − A` (eliminating even-coordinate grid aliasing)**, whereas for `B1_SWIN_ONLY_NN` and `FIXED_0010_NN`, `C − A` is near zero (`+0.0056` and `+0.0080`) and **almost the entire gain comes from 4× denser coverage (`B − C`: `+0.0356` and `+0.0333`)**, concentrated on `clean+medium`.

---

## 3. `FIXED_0010_NN` vs. `B1_SWIN_ONLY_NN` at `B_16384` (and `C_4096_rand` Sensitivity)

| Metric (`FIXED_0010 − B1`) | `B_16384` (Primary) | `C_4096_rand` (Sensitivity) | Notes |
| --- | ---: | ---: | --- |
| **Category-macro pooled `clean+tiny` Pixel AP Δ** | **`+0.0413`** | **`+0.0369`** | Point estimate (`0.2410 − 0.1997` at `B`); pooled CI unavailable (no 2D maps) |
| Per-source `tiny_scar` Pixel AP Δ [95% CI] | `+0.0442 [+0.0220, +0.0674]` | `+0.0363 [+0.0132, +0.0599]` | 2,000-replicate paired source bootstrap |
| **Image AUROC Δ (`all`) [95% CI]** | **`−0.0379 [−0.0581, −0.0153]`** | **`−0.0356 [−0.0608, −0.0108]`** | Driven by `cable` (`−0.1240`) and `wood` (`−0.0776`) |
| **Category-macro pooled `clean+medium` Pixel AP Δ** | **`+0.0440`** | **`+0.0608`** | Point estimate (`0.5787 − 0.5347` at `B`) |
| Per-source `medium_patch` Pixel AP Δ [95% CI] | `+0.0376 [+0.0143, +0.0604]` | `+0.0405 [+0.0161, +0.0646]` | 2,000-replicate paired source bootstrap |
| **Category-macro `AUPRO@0.05` Δ (`all`)** | **`+0.0145`** | **`+0.0122`** | Point estimate (`0.8839 − 0.8694` at `B`) |

`FIXED_0010` consistently outperforms `B1` on pixel localization (`tiny` and `medium` Pixel AP, `AUPRO@0.05`), while `B1` consistently outperforms `FIXED_0010` on image-level AUROC (`+0.0379` at `B_16384`).

---

## 4. Per-Source AP Wins/Losses/Ties (`±1e-4`) & Label-Aware Oracle-Choice Diagnostic (`B_16384`)

| Kind | Category | `n` | `FIXED_0010` Wins | `B1` Wins | Ties | Mean `FIXED_0010` AP | Mean `B1` AP | Mean Oracle AP |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tiny_scar` | `screw` | 32 | 21 | 11 | 0 | 0.4944 | 0.4506 | 0.5086 |
| `tiny_scar` | `cable` | 22 | 12 | 9 | 1 | 0.2896 | 0.3051 | 0.3471 |
| `tiny_scar` | `grid` | 26 | 16 | 10 | 0 | 0.3823 | 0.3352 | 0.4212 |
| `tiny_scar` | `capsule` | 22 | 14 | 8 | 0 | 0.5586 | 0.5048 | 0.5793 |
| `tiny_scar` | `wood` | 25 | 19 | 6 | 0 | 0.4940 | 0.4018 | 0.4992 |
| **Total `tiny_scar`** | **All 5** | **127** | **82** | **44** | **1** | **0.4470** | **0.4015** | **0.4731** |
| `medium_patch` | `screw` | 32 | 19 | 13 | 0 | 0.6878 | 0.6646 | 0.7290 |
| `medium_patch` | `cable` | 22 | 16 | 6 | 0 | 0.3646 | 0.3639 | 0.4151 |
| `medium_patch` | `grid` | 26 | 24 | 2 | 0 | 0.8788 | 0.7859 | 0.8819 |
| `medium_patch` | `capsule` | 22 | 19 | 3 | 0 | 0.8490 | 0.7833 | 0.8588 |
| `medium_patch` | `wood` | 25 | 12 | 13 | 0 | 0.6047 | 0.5960 | 0.6594 |
| **Total `medium_patch`** | **All 5** | **127** | **90** | **37** | **0** | **0.6825** | **0.6444** | **0.7147** |

- **Label-Aware Oracle-Choice Diagnostic (per-image better arm vs. best single arm):**
  - `tiny_scar`: `0.473129 − 0.447003 =` **`+0.026126`**
  - `medium_patch`: `0.714714 − 0.682465 =` **`+0.032249`**
  - *Note:* This is a **label-aware diagnostic** for choosing one arm per image—**not** a deployable result and **not** an upper bound on spatial/scale-wise fusion.

---

## 5. No-Training Two-Output Baseline & Recommendation on Rerunning `B5`

- **Two-Output Baseline (`B_16384`):** Use **`B1_SWIN_ONLY_NN` image score** for image-level anomaly detection (`0.9032` dev macro AUROC) and **`FIXED_0010_NN` anomaly map** for pixel-level localization (`0.8839` `AUPRO@0.05`, `0.4491` `all_pixel_ap`, `0.2410` `tiny_pixel_ap`). **This is explicitly two separate outputs; no single fused scalar score achieved both results.**
- **Clean False-Positive Risk (`B1` top 5 clean scores at `B_16384`):** All 5 are `capsule`:
  - `mvtec_ad1:capsule:train/good/174.png`: `B1=10.5895` (`FIXED_0010=8.5483`)
  - `mvtec_ad1:capsule:train/good/000.png`: `B1=10.0197` (`FIXED_0010=9.2791`)
  - `mvtec_ad1:capsule:train/good/139.png`: `B1=8.8456` (`FIXED_0010=6.7725`)
  - `mvtec_ad1:capsule:train/good/162.png`: `B1=8.1153` (`FIXED_0010=7.0852`)
  - `mvtec_ad1:capsule:train/good/024.png`: `B1=7.2923` (`FIXED_0010=5.1098`)
- **Paired Defect AP Disagreements (Prespecified Top-3 Extremes; 2D renders omitted due to missing `.npz` maps):**
  - Largest `FIXED_0010 > B1` gaps (all `tiny_scar`): `capsule/101.png` (`0.8355 vs 0.3754`, `+0.4601`), `wood/000.png` (`0.6398 vs 0.1948`, `+0.4450`), `wood/142.png` (`0.6347 vs 0.2366`, `+0.3981`).
  - Largest `B1 > FIXED_0010` gaps (all `medium_patch`): `cable/117.png` (`0.2020 vs 0.6919`, `−0.4898`), `cable/041.png` (`0.3194 vs 0.7340`, `−0.4146`), `wood/102.png` (`0.4529 vs 0.7925`, `−0.3396`).

### Recommendation: Should We Rerun `B5` and Its Controls?

- **Recommendation:** **Yes — run a single bounded `B5` (+ `mean`, `shuffled`, `FIXED_0010` controls) experiment at `448×448` with `B_16384` banks ONLY IF a single unified scalar/map model is required** for the adaptive-fusion research claim. Why:
  1. `FIXED_0010` beats `B1` on localization (`+0.0413` pooled tiny AP, `+0.0440` pooled medium AP, `+0.0145` `AUPRO@0.05`) and wins on `82/127` tiny and `90/127` medium sources, but trails `B1` by `−0.0379` image AUROC (notably `−0.1240` on `cable` and `−0.0776` on `wood`).
  2. The oracle-choice diagnostic (`+0.0261` tiny AP, `+0.0322` medium AP) and extreme per-image disagreements (`±0.46–0.49` AP) show genuine per-image complementarity that a static `FIXED_0010` gate cannot capture.
  3. If, however, **two separate outputs (`B1` image score + `FIXED_0010` map) are acceptable**, rerunning `B5` is unnecessary—the no-training two-output baseline already achieves `0.9032` dev AUROC and `0.8839` `AUPRO@0.05`.

