# Phase 8B.2 — Affected Claims, Figures & Correction Table

| Historical Claim / Metric (Phase 8B / 8B-R / 8B.1) | Status After Phase 8B.2 | Exact Evidence & Impact |
|---|---|---|
| All image-level metrics (`score`, `threshold`, `TP/FP/TN/FN`, `recall`, `FPR`, `image AUROC`, `image AP`) | **Survives unchanged** | `image_metric_invariance.json`: `4,792/4,792` outcomes checked, `max_image_score_diff = 0.0`, `decision_mismatches = 0`. |
| `P0_PATCH_NN` leads `macro_pooled_pixel_ap` (`0.1739` vs `0.1245–0.1662`) | **Overturned (Merge Bug)** | Caused by `_merge_runs_to_one` in `phase8br_bounded_metrics.py` not interleaving runs when `safe_floor < cur_max`. Corrected `448x448` (`0.3453`) and native (`0.3400`) place `P0_PATCH_NN` **7th** of 8 arms; `STATIC_BALANCED` (`0.3642` native) and `D_MEAN_S2` (`0.3627` native) lead. |
| `macro_pooled_pixel_ap` magnitudes (`0.1245–0.1739`) | **Corrected (+0.07 to +0.20)** | Corrected values are `0.1980–0.3633` at `448x448` and `0.1952–0.3642` at native resolution. |
| `macro_aupro_0_05` and `macro_aupro_0_30` rankings | **Survives (slight native gain)** | Native resolution raises `macro_aupro_0_05` by `+0.009` to `+0.017` (`STATIC_BALANCED`: `0.6499 -> 0.6663`, `D_MEAN_S2`: `0.6484 -> 0.6650`, `B1`: `0.6464 -> 0.6620`). |
| `D_RELIABILITY_BALANCED` vs `D_MEAN_S2` | **Survives** | `D_RELIABILITY_BALANCED - D_MEAN_S2`: native per-image Pixel AP `-0.013660` (95% CI `[-0.019807, -0.007775]`), native pooled Pixel AP `-0.000247`, native AUPRO@0.05 `-0.003820`, image AUROC `-0.017600`. |
| Original pre-8B.1 `phase8br_bounded_metrics.py` source code | **Unresolved (historical code not in git)** | `phase8br_bounded_metrics.py` was untracked prior to Phase 8B.1; exact historical source bytes cannot be recovered from git. |
| Decision F (preserve adaptive fusion as ablation; carry stronger primary detector) | **Survives** | Frozen NN arms reach `0.7565–0.8517` macro AUROC (`0.5698–0.6156` pooled recall at `0.1111–0.2160` FPR), well below `90/5`, and static fusion beats adaptive fusion. |

