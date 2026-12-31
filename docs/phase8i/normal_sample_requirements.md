# Phase 8I — Normal Calibration Sample-Size Requirements (`C2` & `C3` Audit)

## 1. Distribution-Free One-Sided Tolerance Bound (`C2`)
For $n$ independent exchangeable normal calibration observations, covering at least $\beta = 0.95$ of normal observations with confidence $1 - \gamma = 0.95$ using the maximum order statistic requires:
$$1 - \beta^n \ge 1 - \gamma \implies n \ge \left\lceil \frac{\ln(\gamma)}{\ln(\beta)} \right\rceil = \left\lceil \frac{\ln(0.05)}{\ln(0.95)} \right\rceil = 59 \text{ per product.}$$
For **simultaneous** 5-product validity via Bonferroni ($\gamma' = 0.05 / 5 = 0.01$):
$$n \ge \left\lceil \frac{\ln(0.01)}{\ln(0.95)} \right\rceil = 90 \text{ (or } 91 \text{ for strict } > 0.99 \text{)} \text{ per product.}$$
Because `calib_nominal` has only $n = 22..32$ (`screw=32, cable=22, grid=26, capsule=22, wood=25`), **`C2` is statistically unavailable** without new independent calibration normals.

## 2. Cross-Fitted Normal-Reference Calibration (`C3`) Audit
In [normal_score_provenance.csv](file:///home/gokul-p/Project/Main%20Project/docs/phase8i/normal_score_provenance.csv), `train_nominal` (`175..256` images) scores were computed with **leave-one-image-out (`source_img_idx != i`)** reference banks (1,132–256 = smaller effective bank + training-normal `N2` self-reference dependence), whereas `calib_nominal` and `test_final` use the **full** `B_16384` bank. Therefore, `train_nominal` scores are **not exchangeable** with `calib_nominal` or `test_final` scores and cannot be silently pooled. True `C3` cross-fitted calibration requires a prospective $K$-fold normal-only bank rebuild + `N2` refit per fold (drafted in [phase8j_protocol_draft.yaml](file:///home/gokul-p/Project/Main%20Project/docs/phase8i/phase8j_protocol_draft.yaml)).

