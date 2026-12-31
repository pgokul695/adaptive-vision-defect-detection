# Phase 8H — Spatially Adaptive Scale-0 CNN–DINOv2 Fusion Report

## 1. Setup, Provenance & Development Screen
- **Scale-0 fusion:** $M_0 = \alpha \cdot \text{CNN0}_{N2} + (1-\alpha) \cdot \text{DINO\_b3}_{N2}$, keeping scales `1, 2, 3` (`DINO b6, b11, b9`) identical to `G2`/`G3`.
- **Parity verified:** `alpha=0` (`G2`) and `alpha=1` (`G3`) match Phase 8G `calib_nominal` thresholds (`<= 1e-6`) and `test_final` `TP/FP` counts identically.
- **Training & dev screen ([training_and_dev_provenance.json](file:///home/gokul-p/Project/Main%20Project/docs/phase8h/training_and_dev_provenance.json)):** Seed `42` on `80%` `train_nominal` + synthetic thin scars (`12.32` mean px at `112×112`) and medium patches (`67.74` mean px). On `20%` source-disjoint `dev_val`, `ADAPTIVE_SPATIAL` did not collapse (`mean = 0.4967`, within-image `std = 0.2609`, `sat = 0.0490`) and beat `LEARNED_PRODUCT` (`0.5745` vs `0.5226` scale-0 AP) and `ADAPTIVE_SHUFFLED` (`0.4653`).
- **Resources:** `20.92 min` GPU (`244.89 MB` VRAM, `6.63 GiB` RSS) + `35.10 min` CPU (`3.74 GiB` RSS) = `56.02 min` total (caps: `60 GPU min`, `120 wall min`, `8 GiB` RSS).

## 2. Nine-Arm Real-Defect Results ([aggregate_results.csv](file:///home/gokul-p/Project/Main%20Project/docs/phase8h/aggregate_results.csv), [paired_comparisons.csv](file:///home/gokul-p/Project/Main%20Project/docs/phase8h/paired_comparisons.csv))

| Arm | Pooled TP/437 (Recall) | Pooled FP/162 (FPR) | Macro Img AUROC | Macro Retro Rec@5%FPR | Native Pooled Px AP | Native Per-Img AP | Native Tiny AP | Native AUPRO@0.05 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `G2` (`alpha=0`) | 397 (0.9085) | 23 (0.1420) | 0.9694 | 0.8858 | 0.6199 | 0.6923 | 0.6742 | 0.8375 |
| `G3` (`alpha=1`) | 399 (0.9130) | **19 (0.1173)** | **0.9756** | **0.9176** | 0.6231 | **0.7130** | 0.6933 | **0.8514** |
| `EQUAL_STATIC` | 403 (0.9222) | 23 (0.1420) | 0.9735 | 0.9029 | 0.6283 | 0.7126 | 0.7006 | 0.8475 |
| `LEARNED_GLOBAL` | 400 (0.9153) | 22 (0.1358) | 0.9720 | 0.8994 | 0.6255 | 0.7042 | 0.6899 | 0.8432 |
| `LEARNED_PRODUCT` | 400 (0.9153) | 22 (0.1358) | 0.9717 | 0.8957 | 0.6278 | 0.7060 | 0.6917 | 0.8439 |
| `ADAPTIVE_SPATIAL` | 402 (0.9199) | 23 (0.1420) | 0.9736 | 0.8915 | 0.6253 | 0.7019 | 0.6939 | 0.8460 |
| `ADAPTIVE_PROD_MEAN` | 403 (0.9222) | 23 (0.1420) | 0.9735 | 0.9029 | **0.6286** | 0.7129 | **0.7010** | 0.8476 |
| `ADAPTIVE_IMG_MEAN` | **404 (0.9245)** | 21 (0.1296) | 0.9739 | 0.9051 | 0.6284 | 0.7124 | 0.7007 | 0.8470 |
| `ADAPTIVE_SHUFFLED` | **404 (0.9245)** | 21 (0.1296) | 0.9737 | 0.9051 | 0.6266 | 0.7086 | 0.6945 | 0.8463 |

## 3. Explicit Answers to the 6 Required Questions

1. **Does spatial adaptation beat product-specific weighting?**
   **No.** `ADAPTIVE_SPATIAL - LEARNED_PRODUCT` is **`-0.0041`** on native per-image Pixel AP (`95% CI [-0.0060, -0.0022]`), failing the predeclared `>= +0.010` advancement screen. It also loses to `ADAPTIVE_PROD_MEAN` (`-0.0110`, `[-0.0131, -0.0089]`) and `ADAPTIVE_IMG_MEAN` (`-0.0105`, `[-0.0126, -0.0086]`).
2. **Does correct spatial placement of gate weights matter?**
   **Yes, negatively on real defects:** `ADAPTIVE_SPATIAL` underperforms `ADAPTIVE_SHUFFLED` (`-0.0067` AP, `[-0.0090, -0.0045]`; `-0.0136` macro retro recall @ 5% FPR), showing that synthetic-trained spatial gate maps misplace weights on real defects relative to an image-matched constant or shuffled map.
3. **Do the gains (or findings) survive excluding `screw`?**
   **Yes.** Leave-screw-out `ADAPTIVE_SPATIAL - LEARNED_PRODUCT` is `-0.0045` (`[-0.0065, -0.0025]`), and `ADAPTIVE_SPATIAL - G3` is `-0.0153` (`[-0.0208, -0.0097]`).
4. **Is `G3` still the strongest practical baseline?**
   **Yes** for detection (`0.9756` AUROC, `0.9176` macro retro recall @ 5% FPR, lowest FPR `0.1173`) and overall localization (`0.7130` per-image AP, `0.8514` AUPRO@0.05), while `EQUAL_STATIC` / `ADAPTIVE_PROD_MEAN` (`0.5` scale-0 blend) slightly edges `G3` on `tiny` AP (`0.7006–0.7010` vs `0.6933`) and pooled AP (`0.6283–0.6286` vs `0.6231`).
5. **Can frozen calibration achieve `90/5` (`TP >= 394` & `FP <= 8`)?**
   **No.** All 9 arms except none (`397–404/437` TP) exceed `90%` recall, but frozen `calib_nominal` FPR is `19–23/162` (`11.73%–14.20%`), failing `FP <= 8`.
6. **Which distinct failure modes remain?**
   See [failure_examples.md](file:///home/gokul-p/Project/Main%20Project/docs/phase8h/failure_examples.md): (a) `wood` `calib_nominal -> test_final` normal shift (`9–11/19` FPs), (b) `screw` tiny-defect ranking (`29/119` misses in `G3`), and (c) synthetic-to-real spatial gate misplacement. Stopping here for review.

