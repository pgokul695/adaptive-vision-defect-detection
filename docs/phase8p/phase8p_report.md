# Phase 8P Report — Paired Audit of Two-Output Pipeline `P1` (`A_448` Decision + `C_OVERLAP_896` Map)

**Status:** COMPLETE (CPU-only exploratory audit on archived Phase 8M/8N/8O AD1 predictions).

## 1. Reconciliation & Protocol Lock
- **Protocol & Lock:** [phase8p_protocol.yaml](file:///home/gokul-p/Project/Main%20Project/docs/phase8p/phase8p_protocol.yaml), [phase8p_protocol_lock.json](file:///home/gokul-p/Project/Main%20Project/docs/phase8p/phase8p_protocol_lock.json).
- **Reconciled Counts ([reconciliation.json](file:///home/gokul-p/Project/Main%20Project/docs/phase8p/reconciliation.json)):**
  - `A_448`: `403 TP, 17 FP, 34 FN, 145 TN, 161/188 tiny TP`
  - `B_TILED_896`: `391 TP, 22 FP, 46 FN, 140 TN, 158/188 tiny TP`
  - `C_OVERLAP_896`: `378 TP, 18 FP, 59 FN, 144 TN, 150/188 tiny TP`
  - `screw` (`A -> C`): total TP `95 -> 99`, tiny TP `76 -> 81`, non-tiny TP `19 -> 18`.
  - `P0` and `P1` share identical `A_448` image scores, decisions, and confusion matrix (`403 TP, 17 FP`).

## 2. Primary Comparison: `P1` vs `P0` ([p1_vs_p0_primary.csv](file:///home/gokul-p/Project/Main%20Project/docs/phase8p/p1_vs_p0_primary.csv))

| Subgroup (N) | Macro P0 | Macro P1 | Macro Diff (95% CI) | Pooled Diff (95% CI) | W / L / T (`±1e-4`) |
|---|---:|---:|---:|---:|---:|
| `A`-detected all (`403`) | 0.7294 | **0.7608** | **`+0.0313`** `[+0.0183, +0.0440]` | **`+0.0294`** `[+0.0144, +0.0438]` | `252 / 151 / 0` |
| `A`-detected tiny (`161`) | 0.7164 | **0.7224** | `+0.0060` `[-0.0198, +0.0323]` | **`+0.0813`** `[+0.0550, +0.1091]` | `116 / 45 / 0` |
| `A`-detected non-tiny (`242`) | 0.7527 | **0.7614** | `+0.0087` `[-0.0105, +0.0270]` | `-0.0051` `[-0.0212, +0.0104]` | `136 / 106 / 0` |
| `A`-detected seam (`260`) | 0.7521 | **0.7802** | **`+0.0281`** `[+0.0117, +0.0439]` | `+0.0142` `[-0.0023, +0.0305]` | `156 / 104 / 0` |
| `A`-detected interior (`143`) | 0.7069 | **0.7302** | `+0.0233` `[-0.0080, +0.0535]` | **`+0.0569`** `[+0.0294, +0.0857]` | `96 / 47 / 0` |
| Leave-screw-out (`308`) | 0.7726 | **0.7971** | **`+0.0245`** `[+0.0117, +0.0380]` | **`+0.0204`** `[+0.0054, +0.0360]` | `190 / 118 / 0` |
| All defects (`437`) | 0.7167 | **0.7444** | **`+0.0276`** `[+0.0146, +0.0401]` | **`+0.0254`** `[+0.0109, +0.0400]` | `269 / 168 / 0` |

- **Per-product `A`-detected `P1 - P0`:** `screw` `+0.0586` `[+0.0207, +0.0953]`, `grid` `+0.0697` `[+0.0510, +0.0893]`, `capsule` `+0.0684` `[+0.0387, +0.1017]`, `wood` `+0.0492` `[+0.0315, +0.0682]`, **`cable` `-0.0893`** `[-0.1262, -0.0555]`.
- **Custom Detection-Weighted Localization Utility (`AP if alarm else 0`, all `437` defects, [oracle_and_utility.json](file:///home/gokul-p/Project/Main%20Project/docs/phase8p/oracle_and_utility.json)):** `P0` `0.6917` macro (`0.6623` pooled), **`P1` `0.7210` macro (`0.6894` pooled)**, `P2` `0.6961` macro (`0.6608` pooled).

## 3. Branch Complementarity & Diagnostics ([branch_complementarity.json](file:///home/gokul-p/Project/Main%20Project/docs/phase8p/branch_complementarity.json))
- **Defects (`437`):** `both_tp = 370`, `a_only_tp = 33`, `c_only_tp = 8`, `both_fn = 26` (descriptive `A OR C` = `411 TP`, `A AND C` = `370 TP`).
- **Normals (`162`):** `both_fp = 9`, `a_only_fp = 8`, `c_only_fp = 9`, `both_tn = 136` (descriptive `A OR C` = `26 FP`, `A AND C` = `9 FP`).
- **`A` Misses with Good `C` Localization (`AP_c >= 0.50`):** `13 / 34` (`4` detected by `C`, `9` missed by `C`).
- **`9` `B` Seam-Associated FPs:** Under `A`: `2` FPs (`screw/good/014`, `024`), `7` TNs; under `C`: `2` FPs (`screw/good/010`, `022`), `7` TNs.
- **Label-Aware Oracle (`403` `A`-detected):** `macro_a = 0.7294`, `macro_c = 0.7608`, `macro_better_fixed_per_product = 0.7786`, `macro_per_image_oracle = 0.7969` (`+0.0362` above `C`).

## 4. Compute Estimate & Decisions ([compute_estimate.json](file:///home/gokul-p/Project/Main%20Project/docs/phase8p/compute_estimate.json))
- **Estimated Extra Latency of Running `C` Only on `A` Alarms (`2.9464 s` per `C` call):**
  - Benchmark prevalence (`420/599 = 70.12%` alarms): `+2.0659 s/img` mean.
  - Normal-only stream (`17/162 = 10.49%` false alarms): `+0.3092 s/img` mean.
- **Advancement Screen for `P1`:** **PASSED** (`+0.0313 >= +0.010`, 95% CI lower bound `+0.0183 > 0`, tiny macro diff `+0.0060 >= -0.005`).
- **Operational `90/5` Target:** **NOT MET** (`P1` inherits `A`'s `403 TP, 17 FP` by construction).
- **Tests & Resources:** `28 passed`, peak RSS `1.511 GiB`.

## 5. Recommended Next Experiment (Not Launched)
- **Adaptive resolution fusion (`A_448` + `C_OVERLAP_896`) with matched static and shuffled controls**, because `P1` already beats `P0` by `+0.0313` macro AP while leaving `+0.0362` per-image oracle headroom (`0.7969` vs `0.7608`) driven by `cable` (`A` wins by `+0.0893`) vs `screw/grid/capsule/wood` (`C` wins by `+0.0492` to `+0.0697`).

