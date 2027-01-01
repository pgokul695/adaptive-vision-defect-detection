# Phase 8M Report — Controlled Small-Defect Image-Score Aggregation Study

**Status:** COMPLETE. Zero VisA re-evaluation, AD2 access, new gate training, or threshold tuning.

## 1. Phase 8L Reconciliation & Protocol Lock
- **Reconciled Phase 8L Counts:** `773/1,200` TP, `427/1,200` FN, `47/962` FP, `420/920` tiny defects missed, `7/280` non-tiny missed, `156/427` misses with native Pixel AP `>= 0.50`, `254/427` near-threshold misses. Intersections between tiny × well-localized × near-threshold were not cross-tabulated in archived 8L tables (VisA maps not reopened).
- **8L LOPO Range Verification:** The Phase 8L report ranges (`[+0.00367, +0.00710]` and `[+0.00807, +0.01297]`) are **point-estimate** ranges across the 12 excluded products; full 95% CI endpoint ranges are `[+0.000777, +0.010461]` and `[+0.004221, +0.016827]`.
- **Protocol & Lock:** [phase8m_protocol.yaml](file:///home/gokul-p/Project/Main%20Project/docs/phase8m/phase8m_protocol.yaml), [phase8m_protocol_lock.json](file:///home/gokul-p/Project/Main%20Project/docs/phase8m/phase8m_protocol_lock.json).

## 2. Phase 8J Baseline Provenance & Exact Extraction
- Archived `runs/phase8j/cache/{cat}/rebuilt_scores.npz` stored scalar scores only, not 448×448 maps.
- Regenerated exact Phase 8J `G3 + J3` maps under `runs/phase8m/maps/{cat}/g3_j3_maps.npz` (`599 MB` total, `<= 4 GiB`), achieving **`0.00e+00`** nominal `exp_sc` difference and **`matches_8j_test_map_sha256 = True`** on all 5 products (`screw` profiled first: `187.01s`, `RSS 5.434 GiB`).
- **Baseline Verified ([baseline_reconciliation.json](file:///home/gokul-p/Project/Main%20Project/docs/phase8m/baseline_reconciliation.json)):** `S1` reproduces `TP=403/437`, `FP=17/162`, `FN=34`, `TN=145`, `Macro Image AUROC = 0.980307`.

## 3. Matched S1–S4 Results ([aggregation_comparison.csv](file:///home/gokul-p/Project/Main%20Project/docs/phase8m/aggregation_comparison.csv), [paired_bootstrap.json](file:///home/gokul-p/Project/Main%20Project/docs/phase8m/paired_bootstrap.json))

| Arm (k) | TP/437 | FP/162 | Pooled Recall | Pooled FPR | Macro AUROC | Macro pAUROC (0–5%) | Macro Retro Rec@5% | Tiny Recall (188) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `S1` (`2008`) | **403** | 17 | **92.22%** | 10.49% | **0.9803** | **0.9429** | **93.01%** | **85.64%** (`161`) |
| `S2` (`502`) | 387 | **9** | 88.56% | **5.56%** | 0.9780 | 0.9355 | 92.14% | 81.91% (`154`) |
| `S3` (`251`) | 373 | 11 | 85.35% | 6.79% | 0.9743 | 0.9238 | 89.79% | 75.53% (`142`) |
| `S4` (`1`) | 364 | 12 | 83.30% | 7.41% | 0.9651 | 0.9055 | 84.89% | 73.40% (`138`) |

- **Operational Target (`TP >= 394` & `FP <= 8`):** Not met by any arm.
- **Advancement Screen (`S2 vs S1`):** **FAILED** (`s2_advancement_screen_passed = false`).
  - `S2 - S1` Overall Recall: **`-0.0366`** (`95% CI [-0.0572, -0.0160]`)
  - `S2 - S1` Tiny Recall: **`-0.0372`** (`95% CI [-0.0753, 0.0000]`)
  - `S2 - S1` Pooled FPR: **`-0.0494`** (`95% CI [-0.0926, -0.0123]`)
  - Leave-one-product-out `S2 - S1` recall diff is negative in all 5 exclusions (`-0.0261` to `-0.0424`), including leave-screw-out (`-0.0346`).
- **Mechanism & Localization Invariance:** All 4 arms share identical `test_map_sha256` ([localization_invariance.json](file:///home/gokul-p/Project/Main%20Project/docs/phase8m/localization_invariance.json)). Of `34` `S1` FNs (`15` with `AP >= 0.50`, `24` tiny `screw`), `S2` recovers only `3` (`2` tiny `screw`, `1` `capsule`) while losing `19` previously detected `TP`s because nominal calibration noise spikes push `C1` thresholds higher as `k` shrinks.

## 4. Answers to the 8 Final Questions
1. **Does smaller top-k recover tiny defects without disproportionate FPs?** No — under `C1`, shrinking `k` raises nominal calibration thresholds faster than tiny-defect scores, dropping tiny recall (`85.64% -> 81.91% -> 75.53% -> 73.40%`) even though pooled FPR drops (`10.49% -> 5.56%`).
2. **Does it help `screw` specifically?** `screw` `pAUROC(0–5%)` ticks up slightly under `S2` (`0.8103 -> 0.8399`, retro recall `78.99% -> 80.67%`), but `C1` recall drops (`79.83% -> 75.63%`, `95 -> 90` TP; only `2/24` tiny `screw` FNs recovered vs `7` newly missed).
3. **Does it improve low-FPR ranking or just shift the operating point?** Macro `pAUROC(0–5%)` decreases monotonically (`0.9429 -> 0.9355 -> 0.9238 -> 0.9055`), so smaller `k` does not improve overall low-FPR ranking; it shifts `C1` to a more conservative operating point.
4. **Fraction of well-localized misses recovered?** `15/34` `S1` FNs have `AP >= 0.50`; `S2` recovers `3/34` total (`2/24` tiny `screw`).
5. **Is the current representation sufficient for calibration/aggregation work alone?** No — `screw` tiny defects (`24` misses) and `wood` normal shift (`6–7` FPs under `S1/S2`) reflect representation/resolution limits alongside `C1` calibration variance.
6. **Is a higher-resolution representation experiment justified?** **Yes (Option C)** — native fine-resolution features or tiled inference in a controlled Phase 8N is justified to separate tiny defects from nominal noise spikes.
7. **Strongest defensible adaptive fusion claim after 8K & 8L?** On VisA, `ADAPTIVE_SPATIAL` beat `LEARNED_PRODUCT` (`+0.00541` AP) and `ADAPTIVE_SHUFFLED` (`+0.01113` AP) across all 12 LOPO subsets, showing input-dependent scale-0 routing can help relative to static/shuffled `s0` blends, but still underperformed pure CNN `s0` (`G3_J3`: `-0.01675`) on tiny defects; on AD1 it lost to both controls (`-0.0041`, `-0.0067`).
8. **Next experiment:** Retain `S1` (`k=2008`) as the frozen baseline (**A**) and evaluate **Option C (Phase 8N: controlled native fine-resolution / tiled `G3` inference on AD1)** before revisiting adaptive fusion with matched static controls (**D**).

