# Phase 8O Report — Controlled Overlapping Tiled Inference & Seam Mitigation (`C_OVERLAP_896`)

**Status:** COMPLETE. Exploratory AD1 study only (VisA, AD2, Gemini, and production untouched).

## 1. Historical Reconciliation & Protocol Lock
- **Verified Archives:** `A_448` (`403/437 TP`, `17/162 FP`, `161/188 tiny TP`, `0.7167` def-img AP) and `B_TILED_896` (`391/437 TP`, `22/162 FP`, `158/188 tiny TP`, `0.7314` def-img AP, `9/22` FP peaks in `seam_448`) verified against aligned `test_sids`.
- **Protocol & Lock:** [phase8o_protocol.yaml](file:///home/gokul-p/Project/Main%20Project/docs/phase8o/phase8o_protocol.yaml), [phase8o_protocol_lock.json](file:///home/gokul-p/Project/Main%20Project/docs/phase8o/phase8o_protocol_lock.json).
- **Window & Bank Debiasing:** Separable raised-cosine window (`1.0` on outer `[0:224)`/`[672:896)` edges, raised-cosine taper on internal overlaps, weights sum to `1.0` everywhere); `16,384`-patch FP32 banks sampled with inverse-multiplicity weights (`1 / cov_2d`, `cov_2d in {1, 2, 4}`); LOSO `N2` excludes all 9 tiles per source.

## 2. Profiling, Replay Parity & Resource Usage
- **`screw` Nominal Profile:** `1210.44s`, `767.12 MB` VRAM, `2.326 GiB` RSS, `replay_max_diff = 0.0`.
- **Full 5-Category Run:** `2h8m28s` wall time (`< 240 min`), `~112 GPU min` (`< 120 min`), peak RSS `2.622 GiB` (`<= 6 GiB` target / `8 GiB` hard stop), peak VRAM `767.12 MB` (`<= 3.5 GiB`), `replay_max_diff = 0.0` across all 5 products, `~47.98 GiB` free disk remaining (`>= 15 GiB`), `~2.93 GB` additional storage (`<= 10 GiB`).
- **Latency Overhead (`C_OVERLAP_896`):** `2.87–3.04 s/test image` (9 tiles, ~`2.3×` `B_TILED_896` and ~`9×` `A_448`).

## 3. Matched Quantitative Results ([arm_comparison.csv](file:///home/gokul-p/Project/Main%20Project/docs/phase8o/arm_comparison.csv), [paired_bootstrap.json](file:///home/gokul-p/Project/Main%20Project/docs/phase8o/paired_bootstrap.json))

| Arm | TP/437 | FP/162 | Pooled Recall | Pooled FPR | Tiny TP/188 | Macro AUROC | Macro pAUROC (0–5%) | Macro Native Px AP | Macro Def-Img AP | Macro AUPRO@0.05 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_448` | **403** | **17** | **92.22%** | **10.49%** | **161** (**85.64%**) | **0.9803** | **0.9429** | 0.6291 | 0.7167 | 0.8567 |
| `B_TILED_896` | 391 | 22 | 89.47% | 13.58% | 158 (84.04%) | 0.9684 | 0.9226 | 0.6339 | 0.7314 | 0.8600 |
| `C_OVERLAP_896` | 378 | 18 | 86.50% | 11.11% | 150 (79.79%) | 0.9740 | 0.9345 | **0.6511** | **0.7444** | **0.8620** |

- **`C - A` (2,000-rep bootstrap):** Tiny Recall `-0.0585` `[-0.1105, -0.0057]`, Overall Recall `-0.0572` `[-0.0847, -0.0297]`, Pooled FP `+1` (`+0.0062` `[-0.0432, +0.0556]`), Macro AUROC `-0.0063` `[-0.0152, +0.0026]`, Macro Def-Img AP **`+0.0276`** `[+0.0153, +0.0401]`.
- **`C - B` (2,000-rep bootstrap):** Macro Def-Img AP **`+0.0130`** `[+0.0049, +0.0214]`, Pooled FP `-4` (`18` vs `22`), Macro AUROC `+0.0055` `[-0.0034, +0.0151]`, Overall Recall `-0.0297` `[-0.0549, -0.0046]`.
- **Per-Product Highlights:** On `screw`, `C_OVERLAP_896` outperformed `A_448` on every metric (`TP 95->99`, `tiny TP 76->81`, `FP 4->4`, `AUROC 0.9188->0.9295`, `Def-Img AP 0.5058->0.5562`), whereas `capsule` (`TP 104->86`) and `cable` (`87->76`) lost recall at `C1`.

## 4. Mechanistic Seam Analysis ([seam_diagnostics.json](file:///home/gokul-p/Project/Main%20Project/docs/phase8o/seam_diagnostics.json), `docs/phase8o/figures/`)
- **Seam Artifact Mitigated:** `B_TILED_896` had `9/22` FP peaks in `seam_448`; `C_OVERLAP_896` reduced this to **`1/18`** (`7/9` of `B`'s seam-associated FPs recovered), reduced normal `seam_448` elevation (`1.4762 - 1.0564 = +0.4198` -> `1.2707 - 0.9559 = +0.3148`), improved seam-touching defect AP (`0.7410 -> 0.7660`), and preserved interior localization gains (`0.6429` vs `0.6438`, above `A_448`'s `0.5911`).
- **Matched Visual Examples:** `ex_normal_seam_fp_recovered.png`, `ex_defect_recovered.png`, `ex_defect_new_miss.png`, `ex_tiny_unchanged.png` in `docs/phase8o/figures/`.

## 5. Independent Advancement Decisions ([evaluation_summary.json](file:///home/gokul-p/Project/Main%20Project/docs/phase8o/evaluation_summary.json))
- **Mechanism Success:** **PASSED** (`mechanism_success = true`).
- **Research Advancement vs `A`:** **FAILED** (`research_advancement_vs_a = false`).
- **Operational `90/5` Target (`>=394/437 TP` & `<=8/162 FP`):** **FAILED** (`operational_90_5_met_c = false`).

## 6. Answers to the 8 Research Questions
1. **Did overlap remove the seam artifact?** Yes (`9/22 -> 1/18` FP peaks in `seam_448`, `7/9` `B` seam FPs recovered, seam-defect AP `0.7410 -> 0.7660`).
2. **Did it recover the high-resolution localization advantage?** Yes — `C_OVERLAP_896` leads all localization metrics (`0.6511` native Pixel AP, `0.7444` def-img AP, `0.8620` AUPRO@0.05; `+0.0276` def-img AP over `A_448`).
3. **Does higher resolution improve tiny-defect image detection?** Only on `screw` (`76->81` tiny TP); overall tiny recall dropped (`85.64% -> 79.79%`) due to `capsule`/`cable` context loss.
4. **Remaining limitation?** **Spatial context vs resolution trade-off** (cropping loses global object context needed for `capsule`/`cable`) + `C1` nominal calibration variance (`wood` FPs).
5. **Does `G3_J3` (`A_448`) remain the best overall detector?** Yes (`403/437` TP, `17/162` FP, `0.9803` macro AUROC).
6. **Evidence to investigate adaptive resolution fusion instead of another scale-0 branch gate?** **Yes:** `A_448` preserves global context (`cable`, `capsule`) while `C_OVERLAP_896` excels at fine local detail (`screw` + overall localization `+0.0276` AP).
7. **Additional inference cost per image?** `2.87–3.04 s/image` (9 tiles) vs `1.20–1.31 s/image` (`B_TILED_896`) and `~0.3 s/image` (`A_448`).
8. **Defensible paper claims:** Overlap-weighted tiling eliminates artificial seam FPs and boosts native localization (`+0.0276` def-img AP over `A_448`), while `G3_J3` (`A_448`) remains the strongest image-level detector because global context is preserved.

## 7. Recommended Next Experiment (Not Launched)
- **Phase 8P (not launched):** Evaluate **full-image `896×896` `ResNet-50` `s0` + `A_448` `DINOv2` multi-resolution fusion** (or `A_448` + `C_OVERLAP_896` dual-resolution fusion) on AD1, preserving global context without quadrant cropping.

