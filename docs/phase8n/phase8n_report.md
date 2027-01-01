# Phase 8N Report — Higher-Resolution 2×2 Tiled `G3_J3` (`896×896`) vs `448×448` Baseline

**Status:** COMPLETE. Exploratory AD1 study only (VisA, AD2, Gemini, and production untouched). **Decision: Retain `A` (`A_448`)**.

## 1. Phase 8M Reconciliation & Protocol Lock
- **Manifest Product IDs (`p1_one_class_mvtec_ad1.json`):** `['cable', 'capsule', 'grid', 'screw', 'wood']`.
- **Phase 8M Baseline Verified:** All 5 `runs/phase8m/maps/{cat}/g3_j3_maps.npz` hashes match `localization_invariance.json`; `S1` reproduces `403/437 TP`, `17/162 FP`, `161/188 tiny TP`, `0.980307` macro image AUROC. (Note: `phase8m_protocol_lock.json` showed hash drift on `phase8m_protocol.yaml` and `phase8m_run.py` while `test_phase8m_aggregation.py`, `nominal_source_inventory.json`, and `rebuilt_bank_metadata.json` matched `True`; preserved untouched.)
- **Protocol & Lock:** [phase8n_protocol.yaml](file:///home/gokul-p/Project/Main%20Project/docs/phase8n/phase8n_protocol.yaml), [phase8n_protocol_lock.json](file:///home/gokul-p/Project/Main%20Project/docs/phase8n/phase8n_protocol_lock.json).

## 2. Nominal Profiling, FP32 Replay Parity & Resource Usage
- **`screw` Nominal Profile:** `500.94s`, `459.59 MB` VRAM, `1.961 GiB` RSS, `replay_max_diff = 0.0`.
- **Full 5-Category Run:** `57m49s` total wall time (`< 180 min` cap, `< 90 GPU min`), peak RSS `2.437 GiB` (`<= 6 GiB` target / `8 GiB` hard stop), `replay_max_diff = 0.0` (`0` decision mismatches) across all 5 products, `54.69 GB` (`~50.93 GiB`) free disk remaining (`>= 15 GiB`).
- **Latency & Storage Overhead (`B_TILED_896` vs `A_448`):** `1.20–1.31 s/test image` (`4×` forward passes + `4×` bank lookups), `~2.51 GB` maps + `~411 MB` FP32 banks under `runs/phase8n/` (vs `599 MB` for `A_448` maps).

## 3. Matched Arm Results ([arm_comparison.csv](file:///home/gokul-p/Project/Main%20Project/docs/phase8n/arm_comparison.csv), [evaluation_summary.json](file:///home/gokul-p/Project/Main%20Project/docs/phase8n/evaluation_summary.json))

| Arm | TP/437 | FP/162 | Pooled Recall | Pooled FPR | Tiny TP/188 (Recall) | Macro AUROC | Macro pAUROC (0–5%) | Macro Def-Img AP | Macro AUPRO@0.05 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_448` (`k=2008`) | **403** | **17** | **92.22%** | **10.49%** | **161** (**85.64%**) | **0.9803** | **0.9429** | 0.7167 | 0.8567 |
| `A_UPSAMPLED_896` (`k=8029`) | **403** | **17** | **92.22%** | **10.49%** | **161** (**85.64%**) | **0.9803** | **0.9429** | — | — |
| `B_TILED_896` (`k=8029`) | 391 | 22 | 89.47% | 13.58% | 158 (84.04%) | 0.9684 | 0.9226 | **0.7314** | **0.8600** |

- **Scoring Control (`A_UPSAMPLED_896`):** Identical to `A_448` (`403/17/161`, `0.980307`), proving upsampling and `k=8029` rounding cause zero change.
- **Paired `B - A` (2,000 product- & class-stratified source-grouped bootstrap replicates):**
  - Tiny Recall: **`-0.0160`** (`95% CI [-0.0652, +0.0316]`)
  - Overall Recall: **`-0.0275`** (`95% CI [-0.0526, -0.0046]`)
  - Pooled FP / FPR: **`+5` FP** (`+0.0309`, `95% CI [-0.0185, +0.0802]`)
  - Macro AUROC: **`-0.0119`** (`95% CI [-0.0214, -0.0031]`)
  - Macro Def-Img AP: **`+0.0147`** (`95% CI [+0.0025, +0.0272]`)
- **Transitions (`B` vs `A`, [failure_transitions.csv](file:///home/gokul-p/Project/Main%20Project/docs/phase8n/failure_transitions.csv)):** `9` recovered defects (`8` `screw`, `1` `capsule`) vs `21` newly missed (`9` `screw`, `7` `cable`, `5` `capsule`); `7` removed FPs vs `12` new FPs (`6` `screw`, `4` `wood`, `2` `capsule`). Leave-screw-out: `TP 308 -> 297`, `FP 13 -> 13`.

## 4. Tile-Seam Diagnostic & Decision
- **Seam Artifacts (`|y - 448| < 8` or `|x - 448| < 8`):** Normal images score **+39.7% higher inside the seam band** (`1.4762` vs `1.0564` outside), and **`9 / 22` (`40.9%`)** of `B`'s FP peaks fall inside the `3.5%`-area seam band!
- **Localization Split:** For **interior-only defects** (`166` defects not touching the seam), `B` boosts mean native AP from `0.5911` to **`0.6438` (`+0.0527`)**; for **seam-touching defects** (`271` defects), `B` drops AP (`0.7567 -> 0.7410`) and recall (`260 -> 253`).
- **Locked Decision Rule:**
  - Research advancement screen (`tiny >= +0.03`, `overall >= 0`, `FP <= +0`, `AP >= -0.005`): **FAILED** (`advancement_screen_passed = false`).
  - Operational `90/5` target (`>= 394/437 TP` and `<= 8/162 FP`): **NOT MET** (`operational_90_5_met_b = false`).
  - **Retain `A` (`A_448`)**. Stopped after report; no additional variants launched.

