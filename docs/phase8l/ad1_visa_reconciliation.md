# Phase 8L — Phase 8H (MVTec AD1) vs Phase 8K (VisA) Reconciliation

This table separates matched methodological invariants from cross-dataset protocol differences without inferring a unique cause for the sign reversal between AD1 and VisA.

| Dimension | Phase 8H (MVTec AD1) | Phase 8K Step B (VisA `1cls.csv`) |
|---|---|---|
| **Population** | 5 selected AD1 products (`437` defect, `162` normal) | 12 VisA products (`1,200` defect, `962` normal) |
| **Backbones & Scales** | `resnet50.a1_in1k` `s0` + `DINOv2` `b3, b6, b11, b9`, `448×448` | Identical |
| **Normalization & Scoring** | `N2` (`source_img_idx != i`) + `S1` (`top 2,008 px`) | Identical |
| **Gate Architecture & Inputs** | `Scale0SpatialGate` 6-ch (`log1p(c0), log1p(d0), c0-d0, upsample(log1p(s1..s3))`) | Identical |
| **Gate Supervision** | Synthetic `thin_scar` + `medium_patch` + clean, `seed=42`, `15` epochs | Identical (`100%` `rebuilt_fit` vs `80%` `train_nominal`) |
| **Calibration Rule** | `calib_nominal` (`18–40`/cat), `numpy.quantile(0.95, linear)`, `>=` | `C1` split-conformal (`59`/cat), `k=57`, `strict >` |
| **Shuffled-Gate Seed** | Fixed `8842` | `int(sha256(sample_id)[:8], 16) ^ 8842` (`PCG64`) |
| **Native GT Mask & AP** | Native `(H, W)`, `> 0` binary, `average_precision_score` per defective image | Identical |
| **`ADAPTIVE_SPATIAL - LEARNED_PRODUCT`** | **`-0.0041`** (`[-0.0060, -0.0022]`) | **`+0.0054`** (`[+0.0026, +0.0084]`) |
| **`ADAPTIVE_SPATIAL - ADAPTIVE_SHUFFLED`** | **`-0.0067`** (`[-0.0090, -0.0045]`) | **`+0.0111`** (`[+0.0075, +0.0147]`) |
| **`ADAPTIVE_SPATIAL - G3`** | **`-0.0111`** (per-img `0.7019` vs `0.7130`) | **`-0.0167`** (`[-0.0227, -0.0109]`) |
| **Strongest Overall Baseline** | **`G3`** (`0.9756` AUROC, `0.8514` AUPRO@0.05) | **`G3_J3`** (`0.9286` AUROC, `0.7459` AUPRO@0.05) |

