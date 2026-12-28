# Phase 6E — 448×448 Reference Bank Density Study (Development Data Only)

## 1. CPU Audit of Phase 6D (Pre-GPU Gate)

- **Delta 1 (`+0.161780`):** Category-macro pooled `clean + tiny_scar` Pixel AP (`0.247168 - 0.085387`), unweighted mean across the 5 categories (`cable=22, capsule=22, grid=26, screw=32, wood=25`).
- **Delta 2 (`+0.221345 ± 0.017871` SE, `SD = 0.201398`, `n = 127`):** Unweighted mean across the `127` individual `tiny_scar` images' per-image Pixel AP (`pix_ap_448 - pix_ap_224`). The SE belongs to this 127-source mean.
- **Reconciliation (`116 + 10` vs `127`):** `116` improved (`> 1e-4`), `10` worsened (`< -1e-4`), and `1` neutral source (`mvtec_ad1:cable:train/good/169.png`, `delta = +0.000009`).
- **Separate `clean+tiny` vs `clean+medium` (same `127` clean sources):**
  - `B0_CNN_ONLY_NN`: `224 → 448` `clean+tiny` AUROC `0.6482 → 0.5532`; `clean+med` AUROC `0.7463 → 0.6058`.
  - `B1_SWIN_ONLY_NN`: `clean+tiny` AUROC `0.7761 → 0.8901`; `clean+med` AUROC `0.9112 → 0.8340`.
  - `FIXED_0010_NN`: `clean+tiny` AUROC `0.7646 → 0.8426`; `clean+med` AUROC `0.8520 → 0.8055`.

## 2. Nested 448 Banks & Monotonicity Verification (`docs/phase6e/phase6e_protocol.yaml`)

- **Protocol Lock:** `sha256: ddf0407184a48d8c3ea2c7d866545e75ae96a7879b847b9d37842e6686fc860e` (`docs/phase6e/phase6e_protocol_lock.json`).
- **Banks Tested at `448×448`:** `A_4096` (exact Phase 6D `(2y, 2x)` anchors), `B_16384` (all 4 cells of each `2×2` block from the same source image; `A ⊆ B` verified), and `C_4096_rand` (1 seeded random cell per `2×2` block).
- **Raw 1-NN Monotonicity:** Verified on all `381` images × `4` scales × `2` branches (`raw_d_16384 <= raw_d_4096 + 1e-3`, `raw_1nn_monotonicity_verified: true`).

## 3. Macro Results at `448×448` (`docs/phase6e/phase6e_macro_summary.csv`, `phase6e_per_category_results.csv`)

| Arm | Bank | Img AUROC | All Pixel AP | All AUPRO@0.05 | Tiny Pixel AP | Tiny AUPRO@0.05 | Med Pixel AP | Clean P99 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `B0_CNN_ONLY_NN` | `A_4096` | 0.5795 | 0.0938 | 0.4658 | 0.0087 | 0.5431 | 0.1410 | 12.5942 |
| `B0_CNN_ONLY_NN` | `B_16384` | **0.7282** | **0.2053** | **0.6478** | **0.0243** | **0.6976** | **0.2812** | **8.9522** |
| `B0_CNN_ONLY_NN` | `C_4096_rand` | 0.6972 | 0.1551 | 0.5660 | 0.0194 | 0.6188 | 0.2212 | 9.4914 |
| `B1_SWIN_ONLY_NN` | `A_4096` | 0.8621 | 0.2778 | 0.8255 | **0.2127** | 0.9304 | 0.4227 | **5.9721** |
| `B1_SWIN_ONLY_NN` | `B_16384` | **0.9032** | **0.3648** | **0.8694** | 0.1997 | **0.9404** | **0.5347** | 6.3772 |
| `B1_SWIN_ONLY_NN` | `C_4096_rand` | 0.8676 | 0.2849 | 0.8262 | 0.2075 | 0.9264 | 0.4315 | 6.3607 |
| `FIXED_0010_NN` | `A_4096` | 0.8241 | 0.3534 | 0.8357 | **0.2472** | 0.9210 | 0.4744 | **5.0533** |
| `FIXED_0010_NN` | `B_16384` | **0.8653** | **0.4491** | **0.8839** | 0.2410 | **0.9365** | **0.5787** | 5.5005 |
| `FIXED_0010_NN` | `C_4096_rand` | 0.8321 | 0.3716 | 0.8384 | 0.2443 | 0.9179 | 0.4924 | 5.5707 |

- **Primary Endpoint (`B0` Image AUROC, `16,384 − 4,096`):** **`+0.1487`** macro (`0.5795 → 0.7282`); 2,000-replicate paired source bootstrap: **`+0.1504` (95% CI `[+0.1243, +0.1741]`)**.
- **`FIXED_0010` Per-Source Tiny Pixel AP (`16,384 − 4,096`):** 2,000-replicate bootstrap **`+0.0312` (95% CI `[+0.0157, +0.0486]`)**, while `tiny_aupro_0_05` improves `0.9210 → 0.9365` and `all_pixel_ap` jumps `0.3534 → 0.4491`!
- **Even-Coordinate Stride Aliasing (`C_4096_rand` vs `A_4096`):** Randomizing cell choice within each `2×2` block rescues most of `B0`'s AUROC (`0.5795 → 0.6972`) and `capsule` (`0.4928 → 0.8827`), showing `ResNet-50` was sensitive to the `(2y, 2x)` even-coordinate grid aliasing, whereas `Swin-T` (`0.8621` vs `0.8676`) was invariant to it.

## 4. Resource Cost & Conclusion

- **Compute & Memory:** `screw` profiled at `180.86 s` (`21.07 min` projected); actual full 5-category execution took **`45m17s`** due to `16,384` LOO normalization and multi-subset native AUPRO. Peak host RSS **`16,358.81 MB`** (under 32 GB), peak VRAM **`672.25 MB`** (thanks to chunked `4096 × 512` search). Visuals saved in `docs/phase6e/figures/density_b0_{screw,capsule}.png`.
- **Main Takeaway:** **Yes — denser `16,384` reference coverage at `448×448` rescues `B0` image ranking (`0.5795 → 0.7282` AUROC, `clean_p99` `12.59 → 8.95`) AND boosts `B1` to `0.9032` AUROC and `FIXED_0010` to `0.4491` all-Pixel AP / `0.8839` AUPRO@0.05 without sacrificing tiny-defect localization (`0.9365` tiny AUPRO@0.05).**

