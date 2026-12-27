# Phase 6D — Matched 224×224 vs. 448×448 Resolution Study at Fixed 4,096 Bank Size (Dev Only)

## 1. Phase 6C Reconciliation

- **Unique Source Images & Variants:** Phase 6C's `val_nominal` dev set used **`127` unique source images** (`cable=22, capsule=22, grid=26, screw=32, wood=25`), with 1 variant per source (`65` synthetic corrupted + `62` clean = `127`).
- **Shuffled Control (`B5_SHUFFLED_GATE_NN`):** `phase6c_repair.py:251-258` permuted **whole spatial gate maps between images within the same product**, preserving within-product gate distributions and per-map spatial layout while breaking image-to-gate correspondence.
- **`B4` Saturation:** Observed empirically (`[0, 0, 1, 0]` on `val_nominal`). Loss of local information via `GAP` is a plausible explanation (not a proven sole cause without an isolated pooling ablation, as `B5` also added local distance features).

## 2. Geometry, Alignment & Fixed-Bank Coverage (`docs/phase6d/phase6d_protocol.yaml`)

- **Protocol Lock:** `sha256: f94e216ae097c0b737bed0113f2964b09cd81e20c2bd5bff22f296548289b0f0` (`docs/phase6d/phase6d_protocol_lock.json`).
- **Swin-T at `448×448`:** Verified bit-for-bit weight identity (`169/169` tensors, `max_diff = 0.0`) between `swin_tiny_patch4_window7_224` at `224` and `img_size=448`. Output grids `[(112,112), (56,56), (28,28), (14,14)]` align 1:1 with `ResNet-50` `out_indices=(1,2,3,4)` and are exact multiples of `window_size=7` (zero window padding).
- **Matched 448 Banks:** Fixed at `4,096` paired patches per scale (`2×` exact spatial coordinates `(2*y_224, 2*x_224)` from identical source images, zero rounding duplicates). Because the query grid is `4×` denser at `448`, bank coverage drops `4×` (e.g., `screw`: `scale_0` `0.005102 → 0.001276`, `scale_1` `0.020408 → 0.005102`, `scale_2` `0.081633 → 0.020408`, `scale_3` `0.326531 → 0.081633`).
- **Source-Resolution Fixtures:** Generated `3` matched variants per unique `val_nominal` source (`clean`, `tiny_scar`, `medium_patch` = `381` total evaluations) at source resolution; `0 / 127` tiny defects disappeared at either `224` or `448`.

## 3. Matched 224 vs. 448 Results (`docs/phase6d/phase6d_macro_summary.csv`, `phase6d_per_category_results.csv`)

| Arm | Res | Img AUROC | All Pixel AP | All AUPRO@0.30 | All AUPRO@0.05 | **Tiny Pixel AP** | **Tiny AUPRO@0.05** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `B0_CNN_ONLY_NN` | 224 | 0.6972 | 0.1939 | 0.7754 | 0.4700 | 0.0199 | 0.4562 |
| `B0_CNN_ONLY_NN` | 448 | 0.5795 | 0.0938 | 0.8591 | 0.4658 | 0.0087 | 0.5431 |
| `B1_SWIN_ONLY_NN` | 224 | 0.8437 | **0.4010** | 0.9114 | 0.6967 | 0.0714 | 0.7130 |
| `B1_SWIN_ONLY_NN` | 448 | **0.8621** | 0.2778 | 0.9583 | 0.8255 | 0.2127 | **0.9304** |
| `FIXED_0010_NN` | 224 | 0.8083 | 0.3778 | 0.9018 | 0.6630 | 0.0854 | 0.6917 |
| `FIXED_0010_NN` | 448 | 0.8241 | 0.3534 | **0.9640** | **0.8357** | **0.2472** | 0.9210 |

- **Primary Diagnostic (`FIXED_0010` Tiny-Defect Pixel AP, `448 − 224`):**
  - Category-macro `tiny_pixel_ap` nearly tripled: **`0.0854 → 0.2472`** (`tiny_aupro_0_05`: **`0.6917 → 0.9210`**).
  - Source-grouped paired delta (`n = 127` unique sources): **`+0.2213 ± 0.0179` SE** (`SD = 0.2014`), helping **`116 / 127`** sources and harming `10 / 127`.
- **Normal-Score Tail Behavior (`norm_p99`):** With bank size fixed at `4,096` (`4×` sparser coverage at `448`), `B0` suffers severe normal-score tail spikes (`capsule` `norm_p99`: `8.85 → 22.80`, `screw`: `7.29 → 16.89`), degrading `B0` image AUROC (`0.6972 → 0.5795`). `B1` and `FIXED_0010` avoid this collapse and gain in image AUROC (`0.8437 → 0.8621` and `0.8083 → 0.8241`).
- **Compute & Memory:** Total runtime **`26m29s`** (< 30 GPU-min cap; `screw` 448 bank `67.10 s`), peak host RSS **`14,808.79 MB`** (under 32 GB), peak VRAM **`1,351.40 MB`**. Visuals saved in `docs/phase6d/figures/res_224_vs_448_{screw,cable}.png`.

## 4. Direct Answers to the Four Phase 6D Questions

1. **Does `448` improve tiny-defect localization at fixed bank size?**
   **Yes, dramatically.** Under `FIXED_0010`, macro `tiny_pixel_ap` jumps from **`0.0854` to `0.2472`** (`+0.2213 ± 0.0179` SE source-paired, helping `116/127` sources) and `tiny_aupro_0_05` jumps from **`0.6917` to `0.9210`**.
2. **Does it also improve image ranking, or mainly pixel localization?**
   **Mainly pixel localization (`AU-PRO@0.05` & tiny Pixel AP), with modest image-AUROC gains for Swin/FIXED_0010 (`+0.016–0.018`) and a sharp drop for CNN-only (`−0.118`)** because the fixed `4,096` bank becomes `4×` sparser at `448`, causing isolated normal-background false-positive spikes (`norm_p99` doubling on `B0`).
3. **Do the two branches become more complementary?**
   **Mixed:** Swin-T (`B1`) scales far better than CNN (`B0`) at fixed `4,096` density (`0.8621` vs `0.5795` AUROC), yet `FIXED_0010` (which uses CNN at `scale_2`) beats both `B0` and `B1` at `448` on `tiny_pixel_ap` (`0.2472` vs `0.2127`), `all_pixel_ap` (`0.3534` vs `0.2778`), and `all_aupro_0_05` (`0.8357` vs `0.8255`), showing CNN `scale_2` still adds value when Swin provides `scales 0, 1, 3`.
4. **Is the next justified experiment bank density, adaptive fusion at the better-supported resolution, or better branch representations?**
   **Bank density (coreset/proportional bank scaling at `448×448`) first**, before adaptive fusion at `448`: the `4×` coverage drop at fixed `4,096` caused `B0`'s `norm_p99` tail spikes and clipped `all_pixel_ap` gains. Once `448` normal-patch coverage is properly supported, test adaptive fusion at `448`.

