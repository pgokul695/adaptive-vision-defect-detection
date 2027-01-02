# Phase 8U Report — Phase 8T Closure & Full MVTec AD1 Transfer-Readiness Audit

**Status:** COMPLETE (Planning and CPU-only verification only; zero GPU extraction, bank fitting, test scoring, VisA/AD2/Gemini access, or production changes).

## 1. Phase 8T Closure ([phase8t_closure.json](file:///home/gokul-p/Project/Main%20Project/docs/phase8u/phase8t_closure.json))
- **Locks & Integrity:** `calibration_thresholds_lock.json` (`sha256` verified `True`), `p1_one_class_mvtec_ad1.json`, `nominal_source_inventory.json`, and `docs/phase8s/calibration_threshold_lock.json` all match. Note: `phase8t_protocol_lock.json` reports `False` on the 3 Phase 8T authored files (`phase8t_protocol.yaml`, `phase8t_eval.py`, `test_phase8t_eval.py`) relative to the pre-commit lock; preserved without modifying historical files.
- **Verified Confusion Matrices & Metrics (`599` IDs: `437` defects, `162` normals):**

| Arm | TP / FN / FP / TN | Pooled Rec [95% Wilson CI] | Pooled FPR [95% Wilson CI] | Macro Rec / FPR | Prec / Spec / F1 | Tiny (`188`) / Non-Tiny (`249`) | `90/5` Pooled |
|---|---|---|---|---|---|---|---|
| `S0_57` | `403 / 34 / 17 / 145` | `92.22%` `[0.8932, 0.9438]` | `10.49%` `[0.0666, 0.1616]` | `93.96% / 13.74%` | `0.9595 / 0.8951 / 0.9405` | `85.64%` (`161`) / `97.19%` (`242`) | False |
| **`S0_58`** | **`394 / 43 / 7 / 155`** | **`90.16%`** `[0.8701, 0.9261]` | **`4.32%`** `[0.0211, 0.0865]` | `92.43% / 5.96%` | `0.9825 / 0.9568 / 0.9403` | `80.85%` (`152`) / `97.19%` (`242`) | **True** |
| `S3_57` | `407 / 30 / 18 / 144` | `93.14%` `[0.9037, 0.9515]` | `11.11%` `[0.0714, 0.1688]` | `94.39% / 16.20%` | `0.9576 / 0.8889 / 0.9443` | `90.43%` (`170`) / `95.18%` (`237`) | False |
| `S3_58` | `403 / 34 / 9 / 153` | `92.22%` `[0.8932, 0.9438]` | `5.56%` `[0.0295, 0.1022]` | `93.68% / 7.30%` | `0.9782 / 0.9444 / 0.9494` | `88.30%` (`166`) / `95.18%` (`237`) | False |

- **Lost Detections (`S0_57 -> S0_58`):** All `9` lost detections (`161 -> 152`) were **tiny**; non-tiny recall remained `242/249` (`97.19%`).
- **Individual Product `90/5` Attainment:**
  - `S0_58`: **`3/5`** products (`cable`, `grid`, `capsule`). `screw` fails recall (`73.11%`), `wood` fails FPR (`15.79%`).
  - `S3_58`: **`1/5`** (`capsule`).
- **Attainment Distinction:** `S0_58` achieves **observed pooled** `90/5` (`394/437`, `7/162`) on the 5 exposed development products, does **not** achieve product-macro `90/5` (`macro_fpr = 5.96% > 5%`) or universal individual-product `90/5` (`3/5`), and is **not** independent validation.
- **Frozen References:** `S0_58` is recorded as the frozen research detection reference; `Q2_EQUAL_STATIC` remains the localization reference (Phase 8Q.2's `403`-image AP is not attributed to `S0_58`'s `394`-image subset).

## 2. 15-Category MVTec AD1 Inventory & Exposure ([ad1_15_inventory.csv](file:///home/gokul-p/Project/Main%20Project/docs/phase8u/ad1_15_inventory.csv), [ad1_15_inventory.json](file:///home/gokul-p/Project/Main%20Project/docs/phase8u/ad1_15_inventory.json))
- **Backbones & Preprocessing Available Locally:** `ResNet-50` (`~/.cache/torch/hub/checkpoints/resnet50-11ad3fa6.pth`), `DINOv2 ViT-S/14` (`~/.cache/huggingface/hub/models--timm--vit_small_patch14_dinov2.lvd142m`), and `PairedTransform` (`448×448`).
- **14 Eligible Categories (`S0_58` Exact Recipe Feasible):**
  - `dev_5` (`screw, cable, grid, capsule, wood`): `138–229` fit sources after preserving `val_nominal` and reserving `59` calib normals; `437` defects, `162` normals (`TP >= 394, FP <= 8`). **Development-exposed (Phases 3D–8T)**.
  - `remaining_9` (`bottle, carpet, hazelnut, leather, metal_nut, pill, tile, transistor, zipper`): `129–293` fit sources after preserving `val_nominal` and reserving `59` calib normals; `791` defects, `293` normals (`TP >= 712, FP <= 14`). **Previously exposed to `P0`/Stage 1–5B; unexposed to `G3`/`S0_58`** (not untouched independent validation).
  - `eligible_14` aggregate: `1,228` defects, `455` normals (`TP >= 1,106, FP <= 22`).
- **Small-Category Blocker — `toothbrush`:**
  - Only **`60`** unique `train/good` sources (`48` `train_nominal`, `6` `calib_nominal`, `6` `val_nominal`). Preserving `val_nominal` leaves `54 < 59` normals; even repurposing all `60` leaves **`1` fit source**, making source-level LOSO `N2` impossible.
  - **Proposed Separate Alternative (Not Implemented):** `S0_TOOTHBRUSH_ALT_C1_SMALL` (`48` `train_nominal` fit sources for LOSO `N2` + `12` calib normals from `calib_nominal + val_nominal`, rank `12/12` strict `>`, `30` defects / `12` normals, target `TP >= 27, FP <= 0`), reported **separately** and never pooled under `S0_58`.

## 3. Draft Protocol & Resource Estimate ([draft_15product_protocol.yaml](file:///home/gokul-p/Project/Main%20Project/docs/phase8u/draft_15product_protocol.yaml), [resource_estimate.json](file:///home/gokul-p/Project/Main%20Project/docs/phase8u/resource_estimate.json))
- **From Phase 8J Profiles (`140.15 s` GPU/cat):** `~23.4 min` GPU / `~26.9 min` wall for the `10` new categories, `~191.5 MB` peak VRAM, `~5.44 GiB` peak RSS (`<= 6.0 GiB` target, `< 8.0 GiB` hard stop), `~1.2 GiB` storage (`46.46 GiB` currently free `>= 15.0 GiB`), resumable 1-category-at-a-time batches.

## 4. Recommendation: **CONDITIONAL GO**
- **CONDITIONAL GO** for executing `S0_58` on the **14 eligible categories** (reporting `remaining_9` separately before any `14`-product aggregate, with `toothbrush` evaluated separately under `S0_TOOTHBRUSH_ALT_C1_SMALL` only if approved). **Stopping for approval before any execution.**
- **Reproduction:** See [reproduction.md](file:///home/gokul-p/Project/Main%20Project/docs/phase8u/reproduction.md).

