# Phase 6J — Size-Balanced CutPaste Training for Scale-2 Adaptive Fusion (`2×2` Objective × Size)

**Scope & Constraints:** Controlled `2×2` development study on `screw`, `cable`, `grid`, `capsule`, and `wood` (`448×448`, `B_16384` paired banks, frozen backbones, scale-2 gate). Zero access to `calib_nominal`, `test_final`, or MVTec AD2. Zero threshold tuning, model promotion, dashboard changes, paid compute, or LLM calls.

---

## 1. Phase 6I Reconciliation & Loss Audit on Small Defects

- **Lock & Protocol History:** In Phase 6I, `task-2096` failed on `assert sha256 == lock["protocol_sha256"]` before any training or evaluation ran; `task-2101` re-locked `phase6i_protocol.yaml` (`dc29fa7d253b2b0119e84c9f22bf457fcbf7042fb3a33a85dc2c16fb5aa4572f`) before running. Zero development results were seen prior to the final lock.
- **Missing Phase 6I AUROC & AUPRO@0.05 Comparisons (`RELIABILITY_S2` vs. Controls):**
  - `primary_2026`: `REL − MEAN`: AUROC **`+0.034033`**, `AUPRO@0.05` **`+0.008031`**; `REL − SHUF`: AUROC **`+0.023627`**, `AUPRO@0.05` **`+0.008066`**.
  - `secondary_7777`: `REL − MEAN`: AUROC **`+0.031793`**, `AUPRO@0.05` **`+0.009104`**; `REL − SHUF`: AUROC **`+0.028789`**, `AUPRO@0.05` **`+0.009502`**.
  - Input-dependent weighting itself improved image ranking and `AUPRO@0.05` beyond the global mean `0.81488`.
- **Clean vs. Corrupted `alpha_2` Shifts (`primary_2026`):** `clean_val_alpha_mean = 0.8126`; `medium_patch`: `in=0.7860`, `out=0.8138` (`Δ_in = −0.0180`); `tiny_scar`: `in=0.5458`, `out=0.8095` (`Δ_in = −0.2568`).
- **Training-Only Loss Audit (`screw` `train_nominal`, `n=30`):**
  - `orig (0.03, 0.18)`: `area = 21,576.2 px`, `cov_28 = 0.8062`, `nz_patches = 100.13`, `zero_sup_frac = 0.000`, `w_sum = 83.538`, `grad_norm = 0.1007` | `CNN=30, Swin=0, Tied=0, Neither=0`.
  - `small (0.0015, 0.01)`: `area = 1,148.4 px`, `cov_28 = 0.4870`, `nz_patches = 9.27`, `zero_sup_frac = 0.000`, `w_sum = 7.329`, `grad_norm = 0.1472` | `CNN=13, Swin=13, Tied=4, Neither=0`.
  - Thin-mask fixtures (`1×10` and `2×2` at `448×448`) survived `avg_pool2d(16, 16)` with nonzero weight (`> 0.2`) and nonzero gradients (`tests/test_phase6j_size_balanced.py`, `2 passed`).

---

## 2. Locked `2×2` Protocol & Realized Training Stream (`docs/phase6j/phase6j_protocol.yaml`)

- **Protocol Lock:** SHA-256 `88f9a84cc5846329a486da715a71f361bbd61d6be0ff2676b7dd2bcb5fe676c9` (`docs/phase6j/phase6j_protocol_lock.json`).
- **2×2 Design:** Reused Phase 6I `A` (`CONTROL`) and `B` (`RELIABILITY_S2`); trained `STATIC_BALANCED`, `C_CONTROL_BALANCED`, and `D_RELIABILITY_BALANCED` identically (`seed=42`, 5 epochs, `batch_size=2`, `AdamW lr=1e-3`).
- **Realized CutPaste Sizes:** `1,264` small (`mean = 1,150.6 px`, `0.573%` of `448×448`) and `1,263` original (`mean = 20,902.1 px`, `10.414%`).
- **Predeclared Medium-AP Safeguard:** Unrounded Phase 6I `FIXED_0010` (`0.578693`) and `RELIABILITY_S2` (`0.609532`) yield exact 50%-retention cutoff **`0.594113`**.

---

## 3. Macro Results & `2×2` Interaction (`docs/phase6j/phase6j_macro_summary.csv`)

### Primary Dev Fixtures (`primary_2026`, `n=381`)
| Arm | Image AUROC | All Pixel AP | **All AUPRO@0.05** | **Tiny Pixel AP (Primary)** | Tiny AUPRO@0.05 | **Med Pixel AP** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `B1_SWIN_ONLY_NN` *(6I ref)* | 0.903211 | 0.364800 | 0.869395 | 0.199685 | 0.940440 | 0.534694 |
| `FIXED_0010_NN` *(6I ref)* | 0.865326 | **0.449120** | 0.883875 | 0.240984 | 0.936466 | 0.578693 |
| `STATIC_BALANCED` (`alpha=0.4852`) | 0.890918 | 0.412395 | 0.886720 | 0.232059 | **0.941815** | 0.575057 |
| `A: CONTROL (orig)` *(6I)* | 0.870724 | 0.429864 | 0.877292 | 0.242454 | 0.941801 | 0.558669 |
| `B: RELIABILITY (orig)` *(6I)* | 0.905420 | 0.437440 | **0.898149** | 0.202766 | 0.939762 | **0.609532** |
| `C: CONTROL_BALANCED` | 0.863642 | 0.408916 | 0.871583 | 0.240092 | 0.939624 | 0.538674 |
| **`D: RELIABILITY_BALANCED`** | **0.906652** | 0.436521 | 0.897230 | **0.204988** | 0.938903 | **0.607755** |
| `D_MEAN_S2` (`alpha=0.6755`) | 0.878581 | 0.427233 | 0.889819 | **0.243787** | 0.941617 | 0.580813 |
| `D_SHUFFLED_S2` *(within-kind)* | 0.880657 | 0.427453 | 0.888498 | 0.223023 | 0.938815 | 0.581825 |

### `2×2` Interaction (`primary_2026`, `docs/phase6j/phase6j_summary.json`)
- **`tiny_pixel_ap`:** `D − B = +0.002222` (per-source Δ `+0.000046 [-0.001317, +0.001465]`), `C − A = −0.002362`, **Interaction `(D − B) − (C − A) = +0.004584`**.
- **`med_pixel_ap`:** `D − B = −0.001777`, `C − A = −0.019995`, **Interaction = `+0.018218`**.
- **`image_auroc`:** `D − B = +0.001232`, `C − A = −0.007082`, **Interaction = `+0.008314`**.
- **`secondary_7777` (`n=381`, shared 127 sources):** `D_RELIABILITY_BALANCED` achieves `image_auroc = 0.925355`, `all_aupro_0_05 = 0.909779`, `med_pixel_ap = 0.621477`, `tiny_pixel_ap = 0.203554` (vs. `FIXED_0010` `0.246913`, `D_MEAN_S2` `0.248322`, `D_SHUFFLED_S2` `0.242991`).

---

## 4. Advancement Screen, Branch Choice & Conclusions

- **Advancement Screen: FAILED (`advancement_screen_passed = false`).**
  - `D` passed the **medium-AP safeguard** (`0.607755 >= 0.594113`) and **`AUPRO@0.05` safeguard** (`0.897230 >= 0.878875`), and achieved the highest `image_auroc` (`0.906652` / `0.925355`).
  - **However**, `D` failed the **primary tiny-AP screen** (`0.204988` vs. `0.240984` `FIXED_0010`, `0.232059` `STATIC_BALANCED`, `0.243787` `D_MEAN_S2`, `0.223023` `D_SHUFFLED_S2`).
- **Branch-Choice Metrics (`docs/phase6j/phase6j_branch_choice_metrics.csv`):** On `tiny_scar`, `D` remained at `alpha_in_mean = 0.5001` (`agreement = 39.29%`, `bacc = 0.4061`, `regret = 0.0811`), whereas on `medium_patch`, `D` achieved `72.58%` agreement (`bacc = 0.5770`, `regret = 0.0263`).
- **Compute & Storage (`docs/phase6j/phase6j_summary.json`):** Profile `28.53 min` projected GPU (`790.44 MB` VRAM). Total runtime `4,027.82 s` (`2,488.68 s` GPU+I/O + `1,539.14 s` CPU `compute_bounded_aupro`), peak VRAM `863.36 MB`, peak RSS `18,404.31 MB`. Lossless `.npz` archives saved under `runs/phase6j/maps/` with verified SHA-256 hashes.
- **Stop Decision:** Exposure to small CutPaste patches (`0.15%–1.0%` area, `~1,150 px`) did **not** repair `tiny_scar` branch selection (`D − B = +0.0022` pooled, `+0.00005` per-source). Stopping here before multi-seed training or real-defect evaluation.

