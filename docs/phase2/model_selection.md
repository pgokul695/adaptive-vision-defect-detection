# Phase 2 — Model Selection & Trade-Off Analysis

## Selection Rule (Predeclared Before Test Evaluation)
1. Filter closed-set candidates within `0.005` Macro-F1 of the maximum validation Macro-F1 on `R-CLOSED val`.
2. Among practically equivalent candidates, select the simplest, smallest-parameter backbone (lowest `backbone_params`), preferring probabilistic heads (`logreg`).
3. For open-set rejection, select the `(backbone, method)` maximizing `dev_unknown` AUROC and OSCR AUC at `95%` `known_calib` acceptance.

## Selected Models
- **Closed-Set Winner**: `mobilenetv3_small` + L2-normalized `LogisticRegression` + `TemperatureScaler` (`T=0.1`).
  - `1,517,856` params (15× smaller than ResNet-50, 33× smaller than CNN+Swin), `263.79 MB` peak extraction VRAM, `1.0000` val Macro-F1.
  - **Final `test_final` (`N=1,725`)**: `0.9994` combined accuracy (`1.0000` normal, `0.9992` anomalous), `0.9995` Macro-F1, `1.0000` Top-3 accuracy, `ECE=0.0004`.
- **Open-Set Winner**: `mobilenetv3_small` + `LogisticRegression` + `MSP` (`threshold=1.0`, `higher_is_known`).
  - **Dev-Unknown (`N=319`)**: `unknown_auroc=1.0000`, `oscr_auc=0.9969`, `dev_unknown_recall=1.0000`, `val_known_frr=0.0260`.
  - **Final `eval_unknown` (`N=330`) vs `known_test` (`N=1,076`)**: `unknown_auroc=0.9977`, `unknown_aupr=0.9894`, `oscr_auc=0.9944`, `unknown_recall=1.0000`, `known_false_rejection_rate=0.1273` (`0.0519` normal, `0.1526` anomalous).

## Trade-Off Note
Temperature scaling (`T=0.1`) sharpened `known_calib` probabilities so the 5th percentile fell at `1.0`, producing conservative rejection (`100%` unknown recall, `12.73%` known FRR on defective known items). In Phase 3/9, calibrating thresholds on unsharpened logits/energy or per-category Mahalanobis distances can reduce known-anomalous FRR if needed without changing the frozen Phase 2 evaluation record.

