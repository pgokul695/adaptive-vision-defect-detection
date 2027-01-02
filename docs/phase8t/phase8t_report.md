# Phase 8T Report — One-Step Stricter Normal-Only Calibration (Rank 58/59) for `S0` and `S3`

**Status:** COMPLETE. CPU-only exploratory evaluation on the five previously exposed MVTec AD1 products (`599` test images; `59` held-out calibration normals per product). Zero VisA, AD2, Gemini, retraining, rank 59, or production changes.

## 1. Phase 8S Reconciliation & Latency Addendum
- **Verified Archives & Disjointness:** All `599` test source IDs and `59` calibration normals per product match across `runs/phase8m/maps/{cat}/g3_j3_maps.npz` and `runs/phase8o/maps/{cat}/c_overlap_896_maps.npz`, and are 100% disjoint from `rebuilt_fit_ids`.
- **Reproduced `57/59` Baselines:** `S0_57 = 403 TP / 17 FP` (`161/188` tiny) and `S3_57 = 407 TP / 18 FP` (`170/188` tiny), including `9` recovered tiny `screw` defects and `5` new `cable` misses.
- **Fused-Map Pooling Verified:** `S3` pools `0.5 * upsampled_A + 0.5 * C` before top-1% (`k=8029`) pooling, differing from `0.5 * (S1 + S2)` by up to `0.4215` (calibration) and `0.4372` (test).
- **Latency Accounting Addendum:** Written separately in [latency_accounting_addendum.md](file:///home/gokul-p/Project/Main%20Project/docs/phase8s/latency_accounting_addendum.md) (total `C` cost `2.9464 s/img`, alarm-only `P1` `2.0659 s/img` at `70.12%` alarms or `0.3092 s/img` on normals, incremental always-on `+0.8805 s/img` at benchmark prevalence or `+2.6372 s/img` on normals).

## 2. Frozen Thresholds & Paired Results ([calibration_thresholds.json](file:///home/gokul-p/Project/Main%20Project/docs/phase8t/calibration_thresholds.json), [arm_comparison.csv](file:///home/gokul-p/Project/Main%20Project/docs/phase8t/arm_comparison.csv))

| Arm | TP/437 | FN | FP/162 | TN | Pooled Rec | Macro Rec | Pooled FPR | Macro FPR | Macro AUROC | Macro pAUROC (0–5%) | Tiny TP/188 | Non-Tiny TP/249 | LSO TP / FP | Meets `90/5`? |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `S0_57` | 403 | 34 | 17 | 145 | 92.22% | 93.96% | 10.49% | 13.74% | 0.980307 | 0.942853 | 161 | 242 | 308 / 13 | False |
| **`S0_58`** | **394** | 43 | **7** | **155** | **90.16%** | 92.43% | **4.32%** | **5.96%** | 0.980307 | 0.942853 | 152 | 242 | **307 / 5** | **True** |
| `S3_57` | **407** | **30** | 18 | 144 | **93.14%** | **94.39%** | 11.11% | 16.20% | **0.983842** | **0.956461** | **170** | 237 | 303 / 14 | False |
| `S3_58` | 403 | 34 | 9 | 153 | 92.22% | 93.68% | 5.56% | 7.30% | **0.983842** | **0.956461** | 166 | 237 | 301 / 6 | False |

- **Per-Product (`S0_58` vs `S3_58`, [per_product_comparison.csv](file:///home/gokul-p/Project/Main%20Project/docs/phase8t/per_product_comparison.csv)):**
  - `screw`: `S0_58` `87/119` (`73.11%`), `2/41` FP | `S3_58` `102/119` (`85.71%`), `3/41` FP
  - `cable`: `S0_58` `87/92` (`94.57%`), `0/58` FP | `S3_58` `82/92` (`89.13%`), `0/58` FP
  - `grid`: `S0_58` `57/57` (`100%`), `1/21` FP | `S3_58` `57/57` (`100%`), `3/21` FP
  - `capsule`: `S0_58` `103/109` (`94.50%`), `1/23` FP | `S3_58` `102/109` (`93.58%`), `1/23` FP
  - `wood`: `S0_58` `60/60` (`100%`), `3/19` FP | `S3_58` `60/60` (`100%`), `2/19` FP

## 3. Rank `57 -> 58` & `S3_58` vs `S0_58` Transitions ([paired_transitions.json](file:///home/gokul-p/Project/Main%20Project/docs/phase8t/paired_transitions.json), [paired_bootstrap.json](file:///home/gokul-p/Project/Main%20Project/docs/phase8t/paired_bootstrap.json))
- **Monotonicity Verified:** Moving `57 -> 58` introduced **`0` new alarms** (`b_only_tp = 0, b_only_fp = 0`) and left all scores and AUROC/pAUROC unchanged.
  - `S0_57 -> S0_58`: `-9` TPs (`8 screw, 1 capsule`), `-10` FPs (`2 screw, 2 cable, 2 grid, 4 wood`); pooled recall `-0.020595` `[-0.034325, -0.009153]`, pooled FPR `-0.061728` `[-0.098765, -0.030864]`.
  - `S3_57 -> S3_58`: `-4` TPs (`2 screw, 2 capsule`), `-9` FPs (`1 screw, 8 wood`); pooled recall `-0.009153` `[-0.018307, -0.002288]`, pooled FPR `-0.055555` `[-0.086420, -0.030864]`.
- **`S3_58` vs `S0_58`:** `S3_58` recovers `+16` TPs (`15 screw, 1 capsule`; all `16` tiny) and loses `-7` TPs (`5 cable, 2 capsule`; `2` tiny), net `+9` TP (`+0.020595` pooled recall, `95% CI [+0.002288, +0.041190]`). On normals, `S3_58` removes `2` FPs (`1 capsule, 1 wood`) and adds `4` FPs (`1 screw, 2 grid, 1 capsule`), net `+2` FP (`+0.012346` pooled FPR, `[-0.012346, +0.043210]`).
- **`9` Shared `A` & `C` FP Normals:** `S0_58` clears `4/9` (`2 grid, 2 wood`; `5` remain FP); `S3_58` clears `3/9` (`3 wood`; `6` remain FP).

## 4. Assurance, Uncertainty & Decision ([resource_and_summary.json](file:///home/gokul-p/Project/Main%20Project/docs/phase8t/resource_and_summary.json))
- **Nominal Conformal Bound vs Observed Test FPR:** Under exchangeability with `59` calibration normals, rank `58` (`strict >`) gives a nominal expected FPR of `2 / 60 = 3.33%`. Observed test FPRs (`4.32%` for `S0_58`, `5.56%` for `S3_58`) reflect finite-sample variance from only `162` test normals (1 FP = `0.62%`), calibration-set sampling across `59` normals, and `wood` distribution shift (`3/19` and `2/19` FP). The `2,000`-rep bootstrap CIs condition on the frozen calibration samples.
- **Decision:** **`S0_58` meets `>= 394/437` TP (`394`) and `<= 8/162` FP (`7`)** on these five exposed AD1 products, whereas **`S3_58` fails `<= 8` FP (`9` FP, missing by `1` FP)**. Because `S0_58` passes at lower cost (`A_448` only, avoiding `+2.95 s/img` always-on `C`), **`S0_58` is preferred**; this exploratory result on exposed AD1 products is **not** production readiness or evidence of VisA improvement.
- **Resources & Reproduction:** `1370.83 s` CPU, peak RSS `2.096 GiB <= 8.0 GiB`, free disk `46.54 GiB >= 15.0 GiB`. See [reproduction.md](file:///home/gokul-p/Project/Main%20Project/docs/phase8t/reproduction.md).

