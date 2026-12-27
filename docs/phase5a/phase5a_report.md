# Phase 5A — Automatic Product Routing Replay on MVTec AD1

## 1. Protocol, Join Verification & Exploratory Status

- **Protocol & Lock:** Frozen in `docs/phase5a/phase5a_protocol.yaml` (`sha256: 3e0291c630c803f819674c9a1508895cde63258566b12275d846a4a0afa62580`, `docs/phase5a/phase5a_protocol_lock.json`).
- **Exploratory Status:** This is an **archived replay** on MVTec AD1 (`test_final`), not a live end-to-end application run. AD1 test results and Phase 4A diagnostic per-category thresholds were selected after AD1 results had been observed.
- **Cross-Study Join & Leakage Verification (`docs/phase5a/join_reconciliation.json`):**
  - Joined by `sample_id` across `P1` (`8e12762a4c8f...`), `R-CLOSED` (`e43625ac0048...`), Stage 1 `test_final` cache, `P0` `test_final` NPZ, and Phase 4A CV/OOF (`0da916608814...`).
  - Zero ID or exact `image_sha256` overlap between `test_final` (`1,725`) and `R-CLOSED` train/val/calib or `P0` banks; Phase 4A OOF fold assignments verified.
  - Population reconciliation: `1,725` detection images (`467` normal, `1,258` anomalous) = `1,683` eligible 14-category typing images (`455` normal, `1,228` anomalous) + `42` excluded `toothbrush` images (`12` normal, `30` single-class `"defective"`).
  - Known-routing baseline reproduced exactly: **`595` detected & correctly typed, `291` detected & mistyped, `342` missed, `42` false alarms (14-cat) / `45` false alarms (15-cat)**.

## 2. Closed-Set Routing Accuracy & Confusion Matrix (`docs/phase5a/routing_confusion_matrix_15.csv`)

- **All `1,725` `test_final` images:** `1,724 / 1,725` (**`99.94%`**)
- **Normal images (`467`):** **`467 / 467` (`100.00%`)** (`0` wrong routes)
- **Defective images (`1,258`):** **`1,257 / 1,258` (`99.92%`)** (`1,227 / 1,228` on 14 eligible categories)
- **Single Misrouted Image:** `mvtec_ad1:cable:test/missing_cable/006.png` (`true_category = cable`, `pred_category = bottle`, `true_defect = missing_cable`). Scored against the `bottle` `P0` bank (`78.6166 >= 45.2588`, detected as anomalous) rather than `cable` (`74.4187 >= 63.1169`), and marked `UNSUPPORTED_WRONG_ROUTE` (`incorrect_product_route`).

## 3. End-to-End Outcomes on 1,228 Eligible Defective Images

| Outcome Category | Count | Share of 1,228 |
| --- | ---: | ---: |
| `correct_route_detected_and_correct_type` | **594** | **48.37%** |
| `correct_route_detected_wrong_or_unsupported_type` | 291 | 23.70% |
| `correct_route_missed_defect` | 342 | 27.85% |
| `incorrect_product_route` | 1 | 0.08% |
| **Total Eligible Defective Images** | **1,228** | **100.00%** |

*(Note: `48.37%` is the defective-only strict joint success rate, not overall accuracy across normal and defective images.)*

### Paired Comparison vs. Known Product Routing (`docs/phase5a/paired_outcomes_1228.csv`)
- **Both correct:** `594`
- **Only known-routing correct:** `1` (`mvtec_ad1:cable:test/missing_cable/006.png`)
- **Only auto-routing correct:** `0`
- **Both wrong:** `633`

## 4. Detection & Normal Breakdown (15-Category & 14-Category)

- **Normal Images:**
  - 15-category (`467` normals): `0` wrong product routes, **`45` false anomaly alarms** (`9.64%` pooled FPR, `10.39%` macro FPR).
  - 14-category (`455` normals): `0` wrong product routes, **`42` false anomaly alarms** (`9.23%` pooled FPR, `9.35%` macro FPR).
- **Overall Detection (`P0` with `R-CLOSED` routing):**
  - 15-category (`1,725`): `TP=914, FP=45, TN=422, FN=344` (`72.66%` pooled recall, `74.71%` macro recall).
  - 14-category (`1,683`): `TP=886, FP=42, TN=413, FN=342` (`72.15%` pooled recall, `73.38%` macro recall).

## 5. Separate Open-Set `R-OPEN` Descriptive Table (`docs/phase2/open_set_results.json`)

Preserved strictly separate from the 15-category primary arm (`9` known training categories, `3` evaluation-unknown categories `{transistor, wood, zipper}`, `threshold = 1.0`):

| Population | Total | Accepted as Known | Rejected as Unknown | Rate |
| --- | ---: | ---: | ---: | --- |
| Known Normal | 270 | 256 | 14 | `5.19%` FRR |
| Known Anomalous | 806 | 683 | 123 | `15.26%` FRR |
| Evaluation Unknown | 330 | 0 | 330 | `100.00%` Unknown Recall |

## 6. Summary & Pre-Integration Gaps

- **595 Successes Retained:** **`594 / 595`** (`99.83%` retention; only `mvtec_ad1:cable:test/missing_cable/006.png` was lost due to `cable -> bottle` misrouting).
- **Change in Normal False Alarms:** **`0` change** (`42` on 14 categories; `45` on 15 categories; `0` normal images misrouted).
- **Remaining Unverified Before Live Integration:**
  1. Live end-to-end runtime inference (this study replayed cached MobileNetV3-Small GAP features, archived `P0` scores on correct routes, and OOF CV classifiers rather than a single deployed service).
  2. Live open-set rejection calibration (the `9`-known `R-OPEN` `threshold=1.0` rejects `15.26%` of known defective images and is incompatible with a `15`-category closed-set router).
  3. Production backend `/v1/predict` contract alignment (including the pre-existing `data:image/jpeg;base64,` vs `data:image/png;base64,` test mismatch).

