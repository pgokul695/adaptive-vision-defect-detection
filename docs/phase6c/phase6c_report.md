# Phase 6C — Gate Collapse Diagnosis & Controlled Spatial Patch-Gate Repair (Development Data Only)

## 1. Pilot Reconciliation & Gate Convention (`docs/phase6c/phase6c_diagnosis.json`)

- **Gate Convention:** `alpha = 1` selects CNN (`ResNet-50`) and `alpha = 0` selects Swin (`Swin-Tiny`).
- **3-Way `B0 / B1 / B4` Intersection (`runs/phase6b/per_image_results.csv`, `437` anomalies / `162` normals):**
  - **Anomalous (`437`):** `b0=1,b1=1,b4=1: 151` | `b0=0,b1=1,b4=1: 61` | `b0=1,b1=0,b4=1: 16` | `b0=0,b1=0,b4=1: 11` (11 anomalies detected by `B4` that both `B0` and `B1` missed!) | `b0=1,b1=0,b4=0: 40` | `b0=0,b1=1,b4=0: 19` | `b0=1,b1=1,b4=0: 4` | `b0=0,b1=0,b4=0: 135`.
  - **Normal (`162`):** `122` all-TN, `4` all-FP, `B4` FPs: `3` (`b0=0,b1=0,b4=1`) + `8` (`b0=0,b1=1,b4=1`) + `2` (`b0=1,b1=0,b4=1`) + `4` (`b0=1,b1=1,b4=1`) = `17` total.
- **Intervention Verification:** `tests/test_phase6c_repair.py::test_nonconstant_gate_interventions_change_outputs` verified on a non-constant fixture that `B4_MEAN` and `B4_SHUFFLE` actually alter the fused distance map.

## 2. Root Cause of `B4` Collapse (`[0, 0, 1, 0]`)

- **Not a Gradient/Code Bug:** Finite-difference gradient checks pass (`< 2e-3`), and the retrospective 25-step replay on `screw` showed clean, finite gradients (`0.0023–0.0474`) with `alphas_mean` drifting smoothly from `[0.5345, 0.4764, 0.5163, 0.5109]` to `[0.4781, 0.2892, 0.6161, 0.4080]` by step 24.
- **Exact Unrounded `B4` State on `val_nominal`:** Pre-sigmoid logits saturated to `[-16.07..-12.68]` (`scale_0`, `alpha <= 3.1e-6`), `[-16.89..-15.42]` (`scale_1`, `alpha <= 2.0e-7`), `[+16.47..+18.36]` (`scale_2`, `alpha >= 0.9999999`), and `[-15.78..-9.28]` (`scale_3`, `alpha <= 9.3e-5`).
- **Literal `[0, 0, 1, 0]` Control:** Matched `B4` on synthetic dev data (`AUROC = 0.853125` vs `0.853125`, `max_score_abs_diff = 0.000298`).
- **Why It Happened:** `PerScaleAdaptiveGate` received only **globally pooled** descriptors (`GAP(cnn) || GAP(swin)`), which discard local defect evidence. Unable to distinguish local defects from normal background per image, the MLP minimized BCE loss by pushing its global bias to the best static per-scale branch (`[0, 0, 1, 0]`). Yet `docs/phase6c/dev_branch_preference.csv` shows genuine local preference variation across categories and scales (e.g., `scale_1` favors Swin on `grid` `-0.0454` vs CNN on `screw` `+0.0581`).

## 3. Controlled Repair: Spatial Patch-Level Gate (`B5_PATCH_GATE_NN`, Dev Data Only)

- **Protocol Lock:** `docs/phase6c/phase6c_repair_protocol.yaml` (`sha256: 5483f1d39331b673faca3f14d34333d8fabae07274b394ff4c4eb58c1f600199`).
- **Change:** Replaced `GAP` with `PerPatchAdaptiveGate` (`Linear(C_cnn + C_swin + 2 -> 32) -> ReLU -> Linear(32 -> 1) -> Sigmoid`) taking aligned local L2-normalized patch descriptors + `[log1p(d_cnn_min), log1p(d_swin_min)]`. Trained under the exact Phase 6B synthetic budget (`5` epochs, `batch_size=2`, `lr=1e-3`, `seed=42`, self-match masked).

| Arm (Held-Out Synthetic Dev Suite) | Dev Image AUROC | Dev Pixel AUROC | Dev Pixel AP |
| --- | ---: | ---: | ---: |
| `FIXED_0010_NN` | **0.971901** | **0.966946** | **0.532159** |
| `B1_SWIN_ONLY_NN` | 0.971901 | 0.957154 | 0.465387 |
| `B3_STATIC_LEARNED_NN` | 0.953719 | 0.957582 | 0.465116 |
| `B5_PATCH_GATE_NN` | 0.966942 | 0.962926 | 0.517844 |
| `B5_MEAN_GATE_NN` | **0.978512** | 0.952431 | 0.440924 |
| `B5_SHUFFLED_GATE_NN` | 0.966942 | 0.959049 | 0.458683 |

- **Advancement Rule Outcome:** **`B5_PATCH_GATE_NN` did NOT pass the predeclared advancement rule.** Although `B5` genuinely restored spatial and category-dependent adaptation at scales 2–3 (`grid` `scale_2 mean = 0.0011` vs `wood` `0.5993`, `std = 0.423`; disabling adaptation via `B5_MEAN`/`B5_SHUFFLED` drops `dev_pixel_ap` from `0.5178` to `0.4409`/`0.4587`), `B5` still trailed `FIXED_0010_NN` on `dev_image_auroc` (`0.9669` vs `0.9719`) and `dev_pixel_ap` (`0.5178` vs `0.5322`).

## 4. Compute, Tests & Recommendation

- **GPU Compute Used:** `45 s` (`phase6c_diagnose.py`) + `8m41s` (`phase6c_repair.py`) = **`9m26s`** total (under the 20 GPU-minute cap).
- **Tests:** `tests/test_phase6b_paired_fusion.py` (`2 passed`) + `tests/test_phase6c_repair.py` (`3 passed`) = **`5 passed`**.
- **Recommendation:** Do **not** launch a 15-category or `test_final` run with `B5`. Because `FIXED_0010_NN` (`224×224`) already achieves `0.9719` dev image AUROC while tiny real defects (`< 0.5%` area on `screw`/`capsule`/`cable`) are lost at `224×224`, the next experiment should be a **matched higher-resolution (`448×448` / `2×2` tiled `224×224`) + denser normal-patch bank** study rather than further `224×224` gate tuning.

