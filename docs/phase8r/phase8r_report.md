# Phase 8R Report — Image-Specific Resolution Weighting vs Matched Within-Product Reassignment

**Status:** COMPLETE (CPU-only post-hoc exploratory audit on archived MVTec AD1 maps and Phase 8Q checkpoint; zero GPU inference, retraining, `Q5` test evaluation, threshold changes, VisA/AD2 access, or Gemini calls).

## 1. Phase 8P vs Phase 8Q.2 Reconciliation ([reconciliation_8p_8q2.json](file:///home/gokul-p/Project/Main%20Project/docs/phase8r/reconciliation_8p_8q2.json))
- **`Q0_GLOBAL` (`0.72940635` in 8P vs `0.729616` in 8Q.2):** Exactly explained (`+0.00021010`) by bilinear resampling geometry:
  - Phase 8P (`phase8p_audit.py`) resizes `A_448` (`448×448 float32`) to native `(w, h)` in **one step** (`0.72940635`).
  - Phase 8Q.2 (`phase8q2_eval.py`) first upsamples `A_448` to `896×896 float32` (`cv2.INTER_LINEAR`) to align with `C_OVERLAP_896`, then resizes `896×896` to native `(w, h)` in **two steps** (`0.72961645`). Per-category `2-step − 1-step` shifts: `screw +0.000344`, `cable +0.000098`, `grid +0.000364`, `capsule +0.000155`, `wood +0.000090`.
- **8Q.2 Lock Parity Tolerance:** Neither `phase8q2_protocol.yaml` nor `phase8q2_protocol_lock.json` specified a parity tolerance for `Q0`/`Q1` against 8P; no lock rule was violated, though the 2-step resampling difference was undocumented.
- **`Q1_FINE` Parity & Impact:** `C_OVERLAP_896` is already `896×896 float32` and undergoes 1-step `896→native` in both phases, matching to `0.00e+00` (`0.76075068`). The `+0.000210` `Q0` shift does not affect any paired conclusions (`Q6` vs `Q0` is `+0.0360` vs `+0.0362`; all blended arms operate on the `896×896` grid).
- **Archive Inventory:** `A` maps (`runs/phase8m/maps/{cat}/g3_j3_maps.npz`), `C` maps (`runs/phase8o/maps/{cat}/c_overlap_896_maps.npz`), `phase8q_gates.pt`, and `train_streams.npz` are saved. Per-image `Q6` gate maps, scalars, and shuffle assignments were not persisted to disk in 8Q.2 (`runs/phase8q2/scratch/` empty), but are deterministically reproducible on CPU from the saved checkpoint and maps.

## 2. Reassignment Control & Scalar Variation ([scalar_variation.json](file:///home/gokul-p/Project/Main%20Project/docs/phase8r/scalar_variation.json))
- **Source Universe & Derangements:** `100` predeclared, seeded (`PCG64(80000 + d*100 + cat_idx)`) strict within-product derangements (`pi[i] != i`) over all `599` test images (`160 screw, 150 cable, 78 grid, 132 capsule, 79 wood`), using zero labels, masks, or defect sizes.
- **Detection Invariance Verified:** `403 TP, 34 FN, 17 FP, 145 TN` across all pipelines.
- **Within-Product Scalar Variation (`w_i = mean(alpha_q6_t2)` on `403` detected defects) & Map Change vs `0.5/0.5`:**
  - `screw`: `0.6131 ± 0.0486` (`[0.4916, 0.7072]`), relative map L1 vs `50/50`: `4.63%`
  - `cable`: `0.6196 ± 0.0528` (`[0.5298, 0.7953]`), relative map L1 vs `50/50`: `4.22%`
  - `grid`: `0.6742 ± 0.0778` (`[0.5196, 0.8201]`), relative map L1 vs `50/50`: `7.52%`
  - `capsule`: `0.5471 ± 0.0600` (`[0.4272, 0.7513]`), relative map L1 vs `50/50`: `2.04%`
  - `wood`: `0.5822 ± 0.0867` (`[0.4023, 0.7519]`), relative map L1 vs `50/50`: `3.16%`
  - **Macro Map Change vs `50/50`:** Mean absolute map difference `0.0716` (`4.31%` relative L1).

## 3. Primary Results ([arm_comparison.csv](file:///home/gokul-p/Project/Main%20Project/docs/phase8r/arm_comparison.csv), [paired_bootstrap.json](file:///home/gokul-p/Project/Main%20Project/docs/phase8r/paired_bootstrap.json), [derangement_distribution.json](file:///home/gokul-p/Project/Main%20Project/docs/phase8r/derangement_distribution.json))

| Arm | Macro (`403`) | Tiny (`161`) | LSO (`308`) | `screw` | `cable` | `grid` | `capsule` | `wood` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Q2_EQUAL_STATIC` | 0.786025 | 0.751917 | **0.818452** | 0.656318 | 0.791472 | 0.809628 | 0.794381 | 0.878325 |
| `Q3_LEARNED_GLOBAL` | 0.781551 | **0.755747** | 0.815951 | 0.643950 | **0.798702** | 0.804670 | 0.787116 | 0.873315 |
| `Q4_LEARNED_PRODUCT` | 0.780550 | 0.747207 | 0.813488 | 0.648799 | 0.795353 | 0.806816 | 0.770854 | 0.880927 |
| `Q6_T2_PRODUCT_MEAN` | 0.784388 | 0.746807 | 0.815347 | 0.660555 | 0.782969 | 0.809437 | 0.793796 | 0.875185 |
| `Q6_T2_IMAGE_MEAN` | **0.786106** | 0.749384 | 0.817230 | **0.661610** | 0.780944 | **0.812142** | 0.794136 | **0.881700** |
| `Q6_T2_IMAGE_MEAN_REASSIGNED` (100-perm mean) | 0.785212 | 0.747575 | 0.816478 | 0.660147 | 0.779539 | 0.810472 | **0.795453** | 0.880450 |

- **Primary Comparison (`Q6_T2_IMAGE_MEAN` minus `Q6_T2_IMAGE_MEAN_REASSIGNED`):**
  - Macro (`403`): **`+0.000894`**, 95% source bootstrap CI `[+0.000135, +0.001706]`.
  - Derangement-to-derangement variation (`100` permutations): reassigned macro AP `0.785212 ± 0.000439` (range `[0.784067, 0.786599]`); `Q6_T2_IMAGE_MEAN − Reassigned` range `[-0.000492, +0.002040]` (some individual derangements exceed the matched image mean).
  - Subgroups: `tiny_161` `+0.001809` `[+0.000544, +0.002948]`; `lso_308` `+0.000752` `[-0.000028, +0.001552]`; `cable_87` `+0.001405` `[-0.000492, +0.003567]`.
- **Vs Baselines (`Q6_T2_IMAGE_MEAN` minus comparator, `403` macro / `cable_87`):**
  - vs `Q2_EQUAL_STATIC`: **`+0.000082`** `[-0.001556, +0.001815]` (`cable`: **`-0.010528`** `[-0.014497, -0.006939]`)
  - vs `Q3_LEARNED_GLOBAL`: `+0.004556` `[+0.001404, +0.007602]` (`cable`: `-0.017758` `[-0.025563, -0.010419]`)
  - vs `Q4_LEARNED_PRODUCT`: `+0.005557` `[+0.002432, +0.009242]` (`cable`: `-0.014409` `[-0.020031, -0.009271]`)
  - vs `Q6_T2_PRODUCT_MEAN`: `+0.001718` `[+0.000513, +0.002850]` (`cable`: `-0.002025` `[-0.003500, -0.000505]`)

## 4. Explicit Answers
1. **Does matching the scalar to the right image help?** Barely: it yields a statistically positive but practically negligible **`+0.000894`** macro AP edge (`95% CI [+0.000135, +0.001706]`) over the 100-derangement mean, and falls inside the single-derangement range (`[-0.000492, +0.002040]`).
2. **Does it beat the equal blend by a practically useful amount?** No — **`+0.000082`** macro AP (`[-0.001556, +0.001815]`) is indistinguishable from `Q2_EQUAL_STATIC` (`0.5A + 0.5C`), and it loses on `cable` (`-0.010528`) and `tiny_161` (`-0.002534`).
3. **Is the additional computation justified?** No. Running the `224×224` 8-channel gate adds `~1.98 s/img` (`1,977.33 ms/img` in Phase 8Q.2) for `+0.000082` AP over zero-cost `0.5A + 0.5C`.
4. **What remains unknown because `Q5` was unavailable?** Whether a gate explicitly trained for *image-level* scalar prediction (`ResolutionImageGate`) can outperform `Q2_EQUAL_STATIC` (`0.7860`) — particularly on `cable` where `Q6_T2_IMAGE_MEAN` (`0.7809`) underperformed `Q2` (`0.7915`).

## 5. Resources & Tests
- **Resources ([resource_log.json](file:///home/gokul-p/Project/Main%20Project/docs/phase8r/resource_log.json)):** CPU-only, `4` workers, duration `4642.57 s`, peak RSS `1.689 GiB` (parent) / `1.297 GiB` (child) `<= 8.0 GiB`, free disk `46.95 GiB >= 15.0 GiB`.
- **Reproduction:** See [reproduction.md](file:///home/gokul-p/Project/Main%20Project/docs/phase8r/reproduction.md).

