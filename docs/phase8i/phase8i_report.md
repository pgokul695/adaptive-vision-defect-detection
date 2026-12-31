# Phase 8I — Normal-Only Calibration, Low-FPR Recovery & Adaptive Transfer Diagnosis

## 1. Calibration Comparison (`C0` vs `C1` vs `C2` vs `C3`, [calibration_comparison.csv](file:///home/gokul-p/Project/Main%20Project/docs/phase8i/calibration_comparison.csv))
- **`C0` (`np.quantile(0.95, linear)`, `>=`):** `G3` gets `399/437` (`0.9130`) recall at `19/162` (`0.1173`) FPR.
- **`C1` (split-conformal `p(x) <= 0.05`, `k = ceil((n+1)*0.95) = n`, strict `>`):** Cuts `G3` FPs from `19` to **`7/162` (`0.0432` <= 5%)**, removing `12` FPs with `0` introduced, **but** drops recall from `399` to `363/437` (`0.8307`, `-36` TP) because `n_calib = 22..32` forces `C1` to `max(calib)`.
- **`C2` (95%/95% tolerance bound):** Statistically unavailable (`n >= 59` per product, `n >= 91` for 5-product Bonferroni; [normal_sample_requirements.md](file:///home/gokul-p/Project/Main%20Project/docs/phase8i/normal_sample_requirements.md)).
- **`C3` (cross-fitted normal calibration):** Archived `train_nominal` LOO scores are not exchangeable with full-bank `calib_nominal` scores; requires a future K-fold rebuild ([phase8j_protocol_draft.yaml](file:///home/gokul-p/Project/Main%20Project/docs/phase8i/phase8j_protocol_draft.yaml)).

## 2. Explicit Answers to the 9 Final Questions

1. **Can normal-only calibration achieve `90/5` without changing `G3`'s representation?**
   Not with `n_calib = 22..32`: `C1` achieves `4.32%` FPR (`7/162`) but drops recall to `83.07%` (`363/437`), whereas `G3`'s DP oracle (`407/437` at `8/162`) shows the `G3` scores themselves can support `90/5` if calibrated with larger normal support (`C3`).
2. **How many additional FPs can be removed without losing `>5` net true detections?**
   In `G3`, `C1` removes `12` FPs (`19 -> 7`) at a cost of `36` TPs (`399 -> 363`), so `n_calib = 22..32` cannot remove `11+` FPs (`19 -> <=8`) without losing far more than `5` TPs.
3. **Is the `wood` issue calibration scarcity, distribution shift, or poor normal representation?**
   **Primarily genuine DINOv2 (`s1/s2`) distribution shift** amplified by `n_calib = 25`: `wood` test normals shift by `+0.9703` median (`2.7889 -> 3.7592`) and `2.47×` MAD (`0.3562 -> 0.8806`), with `8/9` `G3` FPs in the interior showing high `s2_dino_mean` (`2.14–4.98`) and low `s0_cnn_mean` (`0.61–1.07`) ([normal_distribution_shift.csv](file:///home/gokul-p/Project/Main%20Project/docs/phase8i/normal_distribution_shift.csv), [false_alarm_spatial_audit.csv](file:///home/gokul-p/Project/Main%20Project/docs/phase8i/false_alarm_spatial_audit.csv)).
4. **How many independent calibration normals are needed?**
   At least **`59` per product** (`95%/95%` single-product tolerance bound) and **`91` per product** (Bonferroni 5-product family-wise 95% confidence).
5. **Is `screw` still the main ranking limitation after calibration is controlled?**
   **Yes:** all `29/119` `G3` missed screw defects are `tiny` (`29/100`), while `0/19` non-tiny screw defects are missed.
6. **What evidence explains the adaptive gate's failure on real defects?**
   `ADAPTIVE_SPATIAL` (`alpha_in_gt = 0.13–0.26` on `cable/capsule/wood`, `alpha_out_gt ≈ 0.50`) lowers the scale-0 CNN weight *inside* real defects relative to the surrounding background ([adaptive_transfer_diagnosis.csv](file:///home/gokul-p/Project/Main%20Project/docs/phase8i/adaptive_transfer_diagnosis.csv)), reducing fine-edge contrast (`G3 = 0.7130`, `ADAPTIVE_IMG_MEAN = 0.7124`, `ADAPTIVE_SPATIAL = 0.7019`).
7. **Is another adaptive fusion approach scientifically justified?**
   Not before resolving calibration support (`C3`, Phase 8J) and tiny-`screw` representation, as `G3` + `EQUAL_STATIC` already capture the available scale-0 complementarity.
8. **What is the strongest defensible research contribution at this point?**
   (1) Empirical tail-rank normalization (`N2`) + top-1% (`S1`) aggregation (`+0.071` AUROC), (2) multi-depth DINOv2 + native `112×112` ResNet-50 `G3` fusion (`0.9756` AUROC, `0.9176` retro recall @ 5% FPR, `0.8514` AUPRO@0.05), and (3) rigorous negative/diagnostic evidence showing why synthetic-supervised spatial gating fails to transfer to real defects.
9. **Which single experiment should come next?**
   **Option B ([phase8j_protocol_draft.yaml](file:///home/gokul-p/Project/Main%20Project/docs/phase8i/phase8j_protocol_draft.yaml)):** 5-fold cross-fitted normal-only calibration (`C3`) on frozen `G3` (`n_eff >= 197` per product).

