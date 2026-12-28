# Phase 6G — Controlled Scale-2 Adaptive Fusion at `448×448` with `B_16384` Paired Banks

**Scope & Constraints:** Exploratory mechanism study on `screw`, `cable`, `grid`, `capsule`, and `wood` using `train_nominal` (fitting/banks) and `val_nominal` + synthetic fixtures only. Zero access to `calib_nominal`, `test_final`, or MVTec AD2. Zero threshold tuning, dashboard changes, paid compute, or LLM calls. Phase 6C `B5` results remain intact.

---

## 1. Matched Comparison & Bank Reconstruction Verification

- **Protocol & Lock:** [phase6g_protocol.yaml](file:///home/gokul-p/Project/Main%20Project/docs/phase6g/phase6g_protocol.yaml), SHA-256 `71a86d64c1f5917fea3da028b017e21d72f566f84207ab0d013c1cc2655ebdba` ([phase6g_protocol_lock.json](file:///home/gokul-p/Project/Main%20Project/docs/phase6g/phase6g_protocol_lock.json)).
- **`B1` vs. `FIXED_0010` Isolation:** Verified in `phase6e_density_study.py` and `phase6g_run.py` that `B1_SWIN_ONLY_NN` and `FIXED_0010_NN` share identical frozen `AlignedBackbonesRes(img_size=448)` weights, `B_16384` paired banks, per-scale normalization (`norm_cnn`, `norm_swin`), scales `0, 1, 3` (`Swin-only`, `alpha=0`), equal `0.25` scale aggregation, bilinear upsampling, and `max` image scoring. They differ **only at scale 2 (`28×28`)**: `alpha_2 = 0` (`B1`) vs. `alpha_2 = 1` (`FIXED_0010`).
- **Bank Reconstruction & Exact Parity:** Phase 6E did not persist `B_16384` `.pt` files on disk, so `B_16384` was deterministically reconstructed per category from `runs/phase6d/banks_448/{cat}_paired_bank_448.pt` via `expand_2x2_nested_indices`. On all `381` `primary_2026` fixtures, `B1_SWIN_ONLY_NN` and `FIXED_0010_NN` reproduced `runs/phase6e/per_image_density_results.csv` within `1e-4` on every image score.
- **Self-Match Exclusion:** During `train_nominal` fitting (5 epochs, batch size 2, `AdamW lr=1e-3`, `50% generate_cutpaste / 50% clean`, `seed=42`) and `MEAN_S2` computation, all bank entries with `source_img_idx == query_idx` were masked out.

---

## 2. Macro Results Across Both Fixture Sets (`docs/phase6g/phase6g_macro_summary.csv`)

### Primary Dev Fixtures (`primary_2026`: 381 images = 127 `val_nominal` sources × 3, `seed=2026`)
| Arm | Image AUROC (own map) | All Pixel AP | **All AUPRO@0.05** | **Tiny Pixel AP (Primary)** | Tiny AUPRO@0.05 | Med Pixel AP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `B1_SWIN_ONLY_NN` *(separate detection baseline)* | **0.903211** | 0.364800 | 0.869395 | 0.199685 | 0.940440 | 0.534694 |
| `FIXED_0010_NN` | 0.865326 | **0.449120** | 0.883875 | 0.240984 | 0.936466 | **0.578693** |
| `STATIC_S2` (`alpha_2 = 0.448867`) | 0.892800 | 0.409468 | **0.885902** | 0.228990 | 0.941825 | 0.573473 |
| `ADAPTIVE_S2` | 0.870982 | 0.430081 | 0.877352 | **0.242405** | 0.941782 | 0.558881 |
| `MEAN_S2` (`global alpha_2 = 0.064974`) | 0.902074 | 0.372150 | 0.872598 | 0.203715 | 0.940935 | 0.542290 |
| `SHUFFLED_S2` | 0.906931 | 0.378898 | 0.874054 | 0.200582 | **0.941999** | 0.550092 |

### Secondary Fixtures (`secondary_7777`: 381 images on same 127 `val_nominal` sources, `seed=7777` — *not independent validation*)
| Arm | Image AUROC (own map) | All Pixel AP | **All AUPRO@0.05** | **Tiny Pixel AP** | Tiny AUPRO@0.05 | Med Pixel AP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `B1_SWIN_ONLY_NN` | 0.906380 | 0.362682 | 0.880337 | 0.203132 | 0.963426 | 0.542692 |
| `FIXED_0010_NN` | 0.879731 | **0.436643** | 0.892653 | 0.246913 | 0.955807 | 0.576467 |
| `STATIC_S2` | 0.906725 | 0.403657 | **0.897726** | 0.232060 | **0.964575** | **0.580744** |
| `ADAPTIVE_S2` | 0.883204 | 0.422309 | 0.883684 | **0.247038** | 0.958422 | 0.561411 |
| `MEAN_S2` | 0.905147 | 0.369658 | 0.883628 | 0.207026 | 0.963857 | 0.550399 |
| `SHUFFLED_S2` | **0.908952** | 0.374918 | 0.884329 | 0.207049 | 0.964033 | 0.555514 |

- **Separate Detection Baseline:** `B1_SWIN_ONLY_NN` achieves `0.903211` (`primary_2026`) and `0.906380` (`secondary_7777`) image AUROC. This is a separate fixed image-level output and is not credited to `ADAPTIVE_S2`.
- **`MEAN_S2` Per-Product `train_nominal` Means:** `screw=0.045339`, `cable=0.031469`, `grid=0.154015`, `capsule=0.061896`, `wood=0.028015` (global mean `0.064974`).

---

## 3. Advancement Screen & Source-Grouped Paired Bootstrap (`docs/phase6g/phase6g_bootstrap.json`)

All 95% CIs use 2,000 paired source-ID replicates within category and **condition on the observed bank seed**.

### Advancement Screen on `primary_2026`: **FAILED (`advancement_screen_passed = false`)**
1. `ADAPTIVE_S2 − FIXED_0010_NN` pooled `tiny_pixel_ap`: **`+0.001421`** (`0.242405 − 0.240984`) — **fails `>= +0.005`** (`secondary_7777`: `+0.000125`).
2. `ADAPTIVE_S2 − STATIC_S2` pooled `tiny_pixel_ap`: **`+0.013415`** (`0.242405 − 0.228990`) — passes `>= +0.005`.
3. `ADAPTIVE_S2` vs. `MEAN_S2` & `SHUFFLED_S2` pooled `tiny_pixel_ap`: **`+0.038690`** and **`+0.041823`** — passes.
4. `ADAPTIVE_S2 − FIXED_0010_NN` `all_aupro_0_05`: **`−0.006523`** (`0.877352 − 0.883875`) — **fails `>= −0.005`** (`secondary_7777`: `−0.008969`).

### Source-Grouped Paired Bootstrap Deltas (`primary_2026`, `ADAPTIVE_S2 − Comparator`)
| Comparison | Per-Source Tiny AP Δ [95% CI] | Per-Source Med AP Δ [95% CI] | Image AUROC Δ [95% CI] |
| --- | ---: | ---: | ---: |
| `ADAPTIVE_S2 − FIXED_0010_NN` | `+0.002360 [-0.005107, +0.009905]` | **`−0.018078 [-0.030708, -0.004304]`** | `+0.005656 [-0.006842, +0.018272]` |
| `ADAPTIVE_S2 − STATIC_S2` | `+0.015799 [-0.001241, +0.032658]` | **`−0.017153 [-0.028048, -0.006076]`** | **`−0.021818 [-0.037100, -0.006670]`** |
| `ADAPTIVE_S2 − MEAN_S2` | **`+0.041117 [+0.020013, +0.063292]`** | `+0.013441 [-0.001296, +0.028087]` | **`−0.031093 [-0.049821, -0.011525]`** |
| `ADAPTIVE_S2 − SHUFFLED_S2` | **`+0.042880 [+0.021356, +0.065084]`** | `+0.006515 [-0.007262, +0.020042]` | **`−0.035949 [-0.054871, -0.016030]`** |
| `ADAPTIVE_S2 − B1_SWIN_ONLY_NN` | **`+0.046641 [+0.024765, +0.069635]`** | **`+0.020138 [+0.004369, +0.035753]`** | **`−0.032229 [-0.051886, -0.011223]`** |

---

## 4. Saved Maps, Resource Usage & Representative Evidence (`docs/phase6g/phase6g_summary.json`)

- **Saved Maps & Hashes:** Compressed `float32` `448×448` maps for all 6 arms, `28×28` `ADAPTIVE_S2` weights, and selected reference patch indices saved per category under `runs/phase6g/maps/{primary_2026,secondary_7777}/{cat}_maps.npz` (`~1.5 GB` per set, `~3.0 GB` total; all 10 SHA-256 hashes recorded in `phase6g_summary.json`).
- **Measured Compute & Memory:**
  - Profile (`screw`): `82.51 s` bank build, `8.99 s` 40-image train (`27.25 min` projected; `839.64 MB` VRAM; `6,730.59 MB` RSS).
  - Full run (`total_runtime_sec = 4,284.67 s` = `71.4 min`, dominated by CPU `compute_bounded_aupro` + `np.savez_compressed` across `2 × 5 × 18` evaluations; GPU training itself finished in ~21 min). Peak VRAM `918.08 MB`, peak host RSS `18,358.55 MB`.
- **Representative Evidence Examples (`primary_2026`, `ADAPTIVE_S2` vs. `FIXED_0010`):**
  - *Helped:* `screw/286.png` (`medium_patch`: `0.6700 → 0.9461`), `grid/205.png` (`tiny_scar`: `0.4021 → 0.6894`), `cable/117.png` (`medium_patch`: `0.2020 → 0.5032`).
  - *Hurt:* `screw/311.png` (`tiny_scar`: `0.5166 → 0.2804`), `wood/232.png` (`medium_patch`: `0.4761 → 0.1921`), `capsule/101.png` (`tiny_scar`: `0.8355 → 0.6952`).
  - *Unchanged:* `screw/113.png` (`0.9846 → 0.9816`), `grid/076.png` (`0.9370 → 0.9371`), `wood/082.png` (`0.3779 → 0.3686`).

---

## 5. Conclusions

1. **Does image-dependent adaptation beat static selection?**
   **On tiny defects, yes (`+0.0134` pooled tiny AP over `STATIC_S2`); on medium defects, `all_pixel_ap`, `AUPRO@0.05`, and image AUROC, no** (`ADAPTIVE_S2` trails `STATIC_S2` by `−0.0146` `med_pixel_ap`, `−0.0086` `all_aupro_0_05`, and `−0.0218` image AUROC).
2. **Does that advantage survive the controls?**
   **Yes, against `MEAN_S2` (`+0.0387` pooled tiny AP) and `SHUFFLED_S2` (`+0.0418` pooled tiny AP).** Unlike Phase 6C's `B4`, the scale-2 spatial gate is genuinely input-dependent: it keeps normal background patches near Swin (`alpha_2 ≈ 0.065`) and shifts anomalous patches toward CNN, which `MEAN_S2` and `SHUFFLED_S2` destroy. **However, it does NOT beat `FIXED_0010` (`alpha_2 = 1.0`) by the required `+0.005` (`+0.0014` on primary, `+0.0001` on secondary) and loses `−0.0065` `all_aupro_0_05` vs `FIXED_0010`.**
3. **Does the result justify a multi-seed confirmation?**
   **No.** Because `ADAPTIVE_S2` failed the predeclared advancement screen against `FIXED_0010` on both tiny Pixel AP margin (`+0.0014 < +0.005`) and `AUPRO@0.05` retention (`−0.0065 < −0.005`), a multi-seed confirmation of this exact gate/recipe is **not** justified. The no-training two-output baseline (`B1_SWIN_ONLY_NN` image score + `FIXED_0010_NN` localization map) remains stronger and simpler.

