# Phase 6K — Aligned Cross-Scale Information for Scale-2 Adaptive Fusion (`448×448`, `B_16384`)

**Scope & Constraints:** Controlled hierarchy study on `screw`, `cable`, `grid`, `capsule`, and `wood` (`448×448`, `B_16384`, frozen backbones, size-balanced CutPaste stream, reliability objective, 5 epochs, `seed=42`). Zero access to `calib_nominal`, `test_final`, or MVTec AD2. Zero threshold tuning, dashboard changes, paid compute, or LLM calls.

---

## 1. Phase 6J Reconciliation & Mask Shape Audit

- **Phase 6J Lock & Replay History:** `task-2178` failed on `protocol_sha256` before any training or evaluation ran; `task-2181` re-locked `phase6j_protocol.yaml` (`88f9a84cc5846329a486da715a71f361bbd61d6be0ff2676b7dd2bcb5fe676c9`) before running. Zero development outcomes were seen prior to the final lock. All 10 Phase 6J `.npz` SHA-256 hashes were verified.
- **Shape & Coverage Audit (Training CutPaste vs. Dev Fixtures):**
  - `train_cutpaste_orig (0.03..0.18)`: `area = 22,027.1 px`, `short_axis = 115.1 px`, `28×28 cells = 106.1`.
  - `train_cutpaste_small (0.0015..0.01)`: `area = 1,236.4 px`, `short_axis = 28.6 px`, `28×28 cells = 9.8`.
  - `dev_medium_patch (n=127)`: `area = 2,639.3 px`, `short_axis = 47.0 px`, `28×28 cells = 16.9`.
  - `dev_tiny_scar (n=127)`: **`area = 39.6 px`, `short_axis = 2.6 px`, `28×28 cells = 2.7`** (`~10×` narrower and `~31×` smaller in area than `train_cutpaste_small`).

---

## 2. Equal-Capacity Isolation & Geometry Verification (`model/stage2/phase6k_models.py`)

- **Equal Capacity:** Both `K_LOCAL` and `K_HIER` use `Scale2ContextGateHead(1024, 384, ctx_dim=4, hidden=32)` (`45,315` trainable params, identical `copy.deepcopy` initialization).
  - `K_LOCAL`: `4` extra channels computed strictly from scale-2 (`28×28`) `dc_min`, `dv_min` (`3×3` max/avg pool).
  - `K_HIER`: `4` aligned cross-scale channels: `2` fine (`scale 1`, `56×56 -> 28×28` via `max_pool2d(2,2)` + `avg_pool2d(2,2)`) + `2` coarse (`scale 3`, `14×14 -> 28×28` bilinear + `3×3` avg).
- **Thin-Line Registration Tests:** `tests/test_phase6k_context.py` (`3 passed`) verifies `max_pool2d(2,2)` preserves `1`-cell horizontal/vertical lines without dilution.
- **Protocol Lock:** SHA-256 `3976a6f469ebb87435d90deb98c167066db9952eec427cef28f84c2b645f3622` (`docs/phase6k/phase6k_protocol_lock.json`).

---

## 3. Macro Results & Context Interventions (`docs/phase6k/phase6k_macro_summary.csv`)

### Primary Dev Fixtures (`primary_2026`, `n=381`)
| Arm | Image AUROC | All Pixel AP | **All AUPRO@0.05** | **Tiny Pixel AP (Primary)** | Tiny AUPRO@0.05 | **Med Pixel AP** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `B1_SWIN_ONLY_NN` *(6I ref)* | 0.903211 | 0.364800 | 0.869395 | 0.199685 | 0.940440 | 0.534694 |
| `FIXED_0010_NN` *(6I ref)* | 0.865326 | **0.449120** | 0.883875 | 0.240984 | 0.936466 | 0.578693 |
| `STATIC_BALANCED` *(6J ref)* | 0.890918 | 0.412395 | 0.886720 | 0.232059 | **0.941815** | 0.575057 |
| `D_LOCAL` *(6J ref)* | 0.906652 | 0.436521 | 0.897230 | 0.204988 | 0.938903 | 0.607755 |
| `K_LOCAL` | **0.907050** | 0.436901 | 0.897044 | 0.205201 | 0.938817 | 0.607779 |
| **`K_HIER`** | 0.906605 | 0.436056 | 0.897188 | **0.204582** | 0.938880 | 0.607618 |
| `K_HIER_NO_FINE` | 0.906616 | 0.436762 | 0.897184 | 0.204795 | 0.938799 | 0.607728 |
| `K_HIER_NO_COARSE` | 0.906409 | 0.436793 | **0.897275** | 0.205088 | 0.938944 | 0.607625 |
| `K_HIER_CTX_SHUF` | 0.906507 | 0.437473 | 0.897256 | 0.205287 | 0.938875 | **0.607824** |
| `K_HIER_MEAN_S2` (`alpha=0.6871`) | 0.877084 | 0.428088 | 0.889924 | **0.244188** | 0.941591 | 0.581006 |
| `K_HIER_SHUFFLED_S2` | 0.881995 | 0.428657 | 0.888883 | 0.224403 | 0.939130 | 0.582587 |

### Secondary Fixtures (`secondary_7777`, `n=381` — *shared 127 sources*)
- `K_LOCAL`: `image_auroc=0.924186`, `tiny_pixel_ap=0.203435`, `med_pixel_ap=0.621281`, `all_aupro_0_05=0.909618`.
- `K_HIER`: `image_auroc=0.924880`, `tiny_pixel_ap=0.203389`, `med_pixel_ap=0.621337`, `all_aupro_0_05=0.909680`.
- `K_HIER_NO_FINE` (`0.203277`), `K_HIER_NO_COARSE` (`0.203266`), `K_HIER_CTX_SHUF` (`0.203539`) are again identical within `±0.0002`.

---

## 4. Matched Bootstrap, Branch Choice & Resource Summary

- **Paired Bootstrap (`primary_2026`, `docs/phase6k/phase6k_bootstrap.json`):**
  - `K_HIER − K_LOCAL`: per-source tiny AP **`+0.000330 [-0.000429, +0.001163]`**, med AP **`-0.000006 [-0.000541, +0.000471]`**, image AUROC **`-0.000445 [-0.003510, +0.002695]`**.
  - `K_HIER − FIXED_0010`: per-source tiny AP **`-0.032828 [-0.055794, -0.011569]`**, med AP **`+0.023853 [+0.007395, +0.040911]`**, image AUROC **`+0.041279 [+0.022675, +0.059150]`**.
  - `K_HIER − K_HIER_CTX_SHUF`: per-source tiny AP **`-0.000985 [-0.001613, -0.000394]`**.
- **Branch-Choice Metrics (`docs/phase6k/phase6k_branch_choice_metrics.csv`):** `K_HIER` (`bacc = 0.3994` tiny / `0.5827` med) vs. `K_LOCAL` (`0.4456` tiny / `0.5909` med).
- **Compute & Storage (`docs/phase6k/phase6k_summary.json`):** Profile `25.81 min` projected GPU (`790.49 MB` VRAM). Total runtime `4,633.39 s` (`2,563.23 s` GPU+I/O + `2,070.16 s` CPU `compute_bounded_aupro`), peak VRAM `863.46 MB`, peak RSS `19,254.07 MB`. Lossless `.npz` archives saved under `runs/phase6k/maps/` with verified SHA-256 hashes.
- **Explanation Schema v3:** [explanation_evidence_schema_v3.json](file:///home/gokul-p/Project/Main%20Project/docs/phase6k/explanation_evidence_schema_v3.json) and [example_explanation_records_v3.json](file:///home/gokul-p/Project/Main%20Project/docs/phase6k/example_explanation_records_v3.json).

---

## 5. Direct Decision

**No — aligned cross-scale information (`K_HIER`) does NOT improve adaptive fusion beyond equal-capacity local gating (`K_LOCAL`) or strong static selection (`FIXED_0010` / `STATIC_BALANCED`).**
- **Advancement Screen: FAILED (`advancement_screen_passed = false`).** `K_HIER` (`0.204582` tiny AP) fails against `FIXED_0010` (`0.240984`), `STATIC_BALANCED` (`0.232059`), `K_LOCAL` (`0.205201`), `K_HIER_MEAN_S2` (`0.244188`), and `K_HIER_SHUFFLED_S2` (`0.224403`).
- Removing fine context (`K_HIER_NO_FINE`), removing coarse context (`K_HIER_NO_COARSE`), or shuffling cross-scale context across images (`K_HIER_CTX_SHUF`) leaves `K_HIER` virtually unchanged (`±0.0007` tiny AP), showing the 4 context channels are ignored relative to the 1,408 local descriptor channels. Stopping here before multi-seed runs, further architecture variants, or real-defect evaluation.

