# Phase 8B — Frozen Five-Product Real-Defect Evaluation Report (MVTec AD1)

**Study Status:** Frozen exploratory real-defect transfer study on the 5 previously exposed AD1 categories (`screw`, `cable`, `grid`, `capsule`, `wood`; `599` `test_final` images = `162` normal + `437` defective; `calib_nominal` = `127` normal images). **Not** an independent confirmatory test. Executed via Phase 8B-R bounded-memory recovery (`max_worker_rss = 2,173.9 MB`).

---

## 1. Eight-Arm Comparison Summary ([model_comparison.csv](file:///home/gokul-p/Project/Main%20Project/docs/phase8b/model_comparison.csv))

| Arm | Pooled Recall (TP/437) | Pooled FPR (FP/162) | Macro Recall / FPR | Macro Image AUROC | Recall@5% FPR | Macro Pooled Pixel AP | Macro Per-Img Pixel AP | Exact AUPRO@0.05 | Exact AUPRO@0.30 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B0_CNN_ONLY_NN` | `0.3844` (168/437) | `0.1481` (24/162) | `0.4070` / `0.1349` | `0.7565` | `0.3165` | `0.1245` | `0.3405` | `0.4860` | `0.8450` |
| `B1_SWIN_ONLY_NN` | **`0.6156`** (269/437) | `0.2160` (35/162) | **`0.6648`** / `0.2140` | `0.8268` | `0.4407` | `0.1617` | `0.5085` | `0.6464` | `0.8723` |
| `FIXED_0010_NN` | `0.5698` (249/437) | **`0.1111`** (18/162) | `0.6347` / `0.1281` | **`0.8517`** | `0.5093` | `0.1639` | `0.5249` | `0.6402` | `0.8815` |
| `STATIC_BALANCED` | `0.5995` (262/437) | `0.1420` (23/162) | `0.6561` / `0.1536` | `0.8473` | **`0.5132`** | `0.1659` | `0.5269` | **`0.6499`** | `0.8802` |
| `D_RELIABILITY_BALANCED` | `0.5858` (256/437) | `0.1667` (27/162) | `0.6372` / `0.1755` | `0.8316` | `0.4277` | `0.1645` | `0.5163` | `0.6444` | **`0.8818`** |
| `D_MEAN_S2` (`0.675528`) | `0.5927` (259/437) | `0.1173` (19/162) | `0.6538` / `0.1378` | `0.8492` | `0.5090` | `0.1662` | **`0.5294`** | `0.6484` | **`0.8818`** |
| `D_SHUFFLED_S2_LABEL_FREE` | `0.5789` (253/437) | `0.1358` (22/162) | `0.6386` / `0.1603` | `0.8471` | `0.4945` | `0.1644` | `0.5233` | `0.6439` | `0.8785` |
| `P0_PATCH_NN` (`224×224` ref) | `0.4645` (203/437) | `0.1543` (25/162) | `0.5290` / **`0.1134`** | `0.8289` | `0.4432` | **`0.1739`** | `0.4275` | `0.5914` | `0.8809` |

---

## 2. Paired Comparisons (`2,000`-rep Bootstrap, [paired_model_differences.csv](file:///home/gokul-p/Project/Main%20Project/docs/phase8b/paired_model_differences.csv))

- **`D_RELIABILITY_BALANCED - D_MEAN_S2` (Primary):** Raw score `+0.3362 [+0.2725, +0.3950]` (`5/5` categories), **per-image Pixel AP `-0.0131 [-0.0193, -0.0074]`** (`2` wins, `3` losses). `D_MEAN_S2` beats `D_RELIABILITY_BALANCED` on AUROC (`0.8492` vs `0.8316`), Recall@5% FPR (`0.5090` vs `0.4277`), frozen FPR (`0.1173` vs `0.1667`), and Pixel AP (`0.5294` vs `0.5163`).
- **`D_RELIABILITY_BALANCED - D_SHUFFLED_S2_LABEL_FREE`:** Pixel AP `-0.0071 [-0.0125, -0.0017]`.
- **`D_RELIABILITY_BALANCED - STATIC_BALANCED`:** Pixel AP `-0.0106 [-0.0163, -0.0052]`.
- **`D_RELIABILITY_BALANCED - FIXED_0010_NN`:** Pixel AP `-0.0087 [-0.0165, -0.0014]`.
- **`D_RELIABILITY_BALANCED - B1_SWIN_ONLY_NN`:** Pixel AP `+0.0077 [+0.0021, +0.0141]` (`2` wins, `3` losses).
- **`D_RELIABILITY_BALANCED - B0_CNN_ONLY_NN`:** Pixel AP `+0.1758 [+0.1571, +0.1944]` (`5/5` wins).

---

## 3. Section 18 Required Final Answers

1. **Does adaptive weighting improve real-defect detection relative to the matched mean gate?** **No.** `D_MEAN_S2` outperforms `D_RELIABILITY_BALANCED` on macro AUROC (`0.8492` vs `0.8316`), Recall@5% FPR (`0.5090` vs `0.4277`), pooled recall (`0.5927` vs `0.5858`), and pooled FPR (`0.1173` vs `0.1667`).
2. **Does adaptive fusion outperform CNN-only, Swin-only and fixed multiscale fusion?** It outperforms `B0_CNN_ONLY_NN` (`0.8316` vs `0.7565` AUROC) and slightly edges `B1_SWIN_ONLY_NN` on AUROC (`0.8316` vs `0.8268`) and per-image Pixel AP (`+0.0077`), **but underperforms `FIXED_0010_NN` (`0.8517` AUROC) and `STATIC_BALANCED` (`0.8473` AUROC).**
3. **Does it improve real-defect localization?** **No.** `D_RELIABILITY_BALANCED` is worse than `D_MEAN_S2` (`-0.0131` per-image Pixel AP), `STATIC_BALANCED` (`-0.0106`), and `FIXED_0010_NN` (`-0.0087`).
4. **Does the observed synthetic medium-defect advantage transfer?** **No.** On `134` `medium_large` real defects, `D_RELIABILITY_BALANCED` (`0.6119` recall, `0.4860` Pixel AP) trails `B1_SWIN_ONLY_NN` (`0.7090`, `0.4925`) and `STATIC_BALANCED` (`0.6418`, `0.4919`).
5. **Does the tiny-defect regression persist?** **Yes.** On `188` `tiny` real defects, `D_RELIABILITY_BALANCED` (`0.4747` Pixel AP) trails `FIXED_0010_NN` (`0.4911`), `D_MEAN_S2` (`0.4907`), and `STATIC_BALANCED` (`0.4865`).
6. **Which arm achieves the highest image AUROC, pixel AP and AUPRO@0.05?** Image AUROC: **`FIXED_0010_NN`** (`0.8517`). Pooled Pixel AP (with clean): **`P0_PATCH_NN`** (`0.1739`), followed by **`D_MEAN_S2`** (`0.1662`). Per-image Pixel AP: **`D_MEAN_S2`** (`0.5294`). Exact `AUPRO@0.05`: **`STATIC_BALANCED`** (`0.6499`), followed by `D_MEAN_S2` (`0.6484`).
7. **What recall is achievable at `<= 5%` FPR?** Macro retrospective Recall@5% FPR ranges from `0.3165` (`B0`) to **`0.5132`** (`STATIC_BALANCED`), `0.5093` (`FIXED_0010_NN`), `0.5090` (`D_MEAN_S2`), and `0.4277` (`D_RELIABILITY_BALANCED`).
8. **Does any model achieve the observed operational 90/5 target without test-based threshold tuning?** **No (`0/8` arms meet `90%` recall / `<= 5%` FPR).**
9. **How many actual defects are missed by each arm (`FN / 437`)?** `B1`: `168`, `STATIC_BALANCED`: `175`, `D_MEAN_S2`: `178`, `D_RELIABILITY_BALANCED`: `181`, `D_SHUFFLED`: `184`, `FIXED_0010_NN`: `188`, `P0_PATCH_NN`: `234`, `B0`: `269`.
10. **Does adaptive fusion recover defects missed by both single branches? How many new misses does it introduce?** `D_RELIABILITY_BALANCED` detects `8` defects missed by both `B0` and `B1`, **and misses `8` defects detected by both `B0` and `B1`** (plus `52` detected by either `B0` or `B1`).
11. **Is the adaptive component scientifically justified even if another model has better absolute detection performance?** Not in its current spatial scale-2 gate form: replacing it with its constant `train_nominal` mean (`D_MEAN_S2`) or `STATIC_BALANCED` improves both ranking and localization.
12. **Is multi-seed confirmation justified?** **No.** Under the frozen Phase 8A confirmation rule, `D_RELIABILITY_BALANCED` failed to beat `D_MEAN_S2` and `STATIC_BALANCED`, so additional seeds are not justified for this gate design.
13. **Should the research adaptive model replace the production P0 pipeline?** **No.** Neither `D_RELIABILITY_BALANCED` nor `P0` meets the 90/5 target, and `STATIC_BALANCED` / `FIXED_0010_NN` / `D_MEAN_S2` outperform `D_RELIABILITY_BALANCED` at 448×448 without adaptive-gate overhead.
14. **What remains before independent external validation?** Improving object-category (`screw`, `cable`, `capsule`) normal calibration and tiny-defect discrimination using static/fixed 448×448 multi-scale fusion before touching `mvtec_ad_2` `test_private` or `VisA`.
15. **What is the strongest defensible research conclusion from all experiments so far?** Moving from 224×224 to 448×448 paired normal-patch matching (`B_16384`) substantially improves tiny-defect localization (`0.4911` vs `0.3182` `P0` Pixel AP) and Swin/CNN complementarity (`B0` `0.7565` vs `FIXED_0010_NN` `0.8517` AUROC), **whereas the learned input-dependent scale-2 gate (`D_RELIABILITY_BALANCED`) adds complexity without improving real-defect detection or localization over a constant mean (`D_MEAN_S2`) or static (`STATIC_BALANCED`) weight.**

