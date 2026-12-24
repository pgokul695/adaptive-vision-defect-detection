# Phase 3A — Stage 1 Calibration Follow-Up

## Root Cause of Phase 2 `threshold = 1.0`
- Phase 2's `TemperatureScaler` fit `T = 0.1000` on `known_calib` logits (`N=231`).
- In float64 softmax, `227 / 231` (`98.3%`) of `known_calib` samples saturated to `MSP = 1.00000000`, so `np.quantile(..., 0.05)` returned `1.0`.

## Comparison on Permitted Splits (`known_calib` + `known_val` + `dev_unknown`)
*(Note: `eval_unknown` was NOT touched; Phase 2 artifact `runs/phase2/artifacts/open_set_router.joblib` remains unchanged.)*

| Method | Threshold | Tied in Calib | Dev Unknown AUROC | Dev Unknown Recall | Val Known FRR | OSCR AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `unscaled_logit_margin` | `4.112623` | `0` | `1.0000` | `1.0000` | `0.0736` | `0.9958` |
| `log_softmax_max` | `-0.050007` | `0` | `1.0000` | `1.0000` | `0.0476` | `0.9958` |
| `cosine_distance` | `0.113960` | `0` | `1.0000` | `1.0000` | `0.0519` | `0.9958` |
| `mahalanobis` | `223.168917` | `0` | `1.0000` | `1.0000` | `0.0606` | `0.9958` |

Experimental alternative saved to `runs/phase3/artifacts/open_set_router_v2_exp.joblib` (`cosine_distance`, `threshold=0.11396`).

