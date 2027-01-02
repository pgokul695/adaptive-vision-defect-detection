# Phase 9D Report — Offline Paired Evaluation of Automatic Product Routing vs. Known-Product `S0_58`

**Status:** COMPLETE (`1,683` eligible MVTec AD1 sources; **exposed-data replay**, NOT independent validation).  
**Recommendation (Local Automatic-Routing Preview Only):** **GO** (subject to explicit `toothbrush`/unsupported-route abstention and closed-set caveat; do **not** enable or begin another phase).  
**Human Evaluation:** **NOT CONDUCTED**  
**Preview Flags:** `ENABLE_V3_PREDICT=False`, `NEXT_PUBLIC_ENABLE_V3_PREVIEW=false` (both OFF).

---

## 1. Stage 1 Router & Seal Verification ([phase9d_protocol_lock.json](file:///home/gokul-p/Project/Main%20Project/docs/phase9d/phase9d_protocol_lock.json))
- **Router Artifact:** `runs/phase2/artifacts/closed_set_router.joblib` (`sha256: a33d87203454ad7da782aaef590c19cca9d415d7fd90e4c998748f093c87a6b7`).
- **Router Path:** `CategoryClassifier.load` -> `PairedTransform(INFERENCE, 224, normalize=True)` -> `Stage1FeatureExtractor(mobilenetv3_small, final_gap)` -> `l2_norm=True` -> 15-class logistic regression (`rejection_threshold = None`, closed-set).
- **Phase 5B.1 Parity:** Direct opaque-ID execution across all `1,683` eligible images matched `runs/phase5b/live_vs_archive_parity.csv` on **`1,683 / 1,683`** routes.
- **Phase 9A.2 Seals:** Verified all `14` `runs/phase9a2/predictions/{cat}_replay.npz` hashes against `docs/phase9a2/prediction_seal.json`.
- **Sealed Phase 9D Outputs:**
  - `runs/phase9d/router_outputs_sealed.json` (`sha256: 3982d19a179eca8a359e5ca2803d9703b6d8db15a043893a8c43cf49346561fb`)
  - `runs/phase9d/routed_predictions_sealed.json` (`sha256: 5fbff3f64ab12b05eae68a3d64b62a762a77cc3ce4cf7d666cea2d48c6480846`)

---

## 2. Paired Outcomes (`1,683` Sources; `1,228` Defective, `455` Normal)

### A. Product Routing
- **Accuracy:** **`1,682 / 1,683` (`99.9406%`)**, **`0` abstentions** (`toothbrush` predicted `0` times).
- **Single Misroute:** `cable_0124` (`mvtec_ad1:cable:test/missing_cable/006.png`) -> predicted `metal_nut`.

### B. Alarm Performance & Abstention Bounds
- **Known-Product Reference:** **`1,173 TP / 55 FN / 16 FP / 439 TN`** (`95.52%` pooled recall, `3.52%` pooled FPR; `96.50%` macro recall, `4.13%` macro FPR; `10 / 14` products meeting `>=90%` recall and `<=5%` FPR).
- **Routed (`S0_58`, `coverage = 1.000`, `0` abstentions):** **`1,173 TP / 55 FN / 16 FP / 439 TN`** (`95.52%` pooled recall, `3.52%` pooled FPR; `96.50%` macro recall, `4.13%` macro FPR; all-source recall bounds `[0.9552, 0.9552]`, FPR bounds `[0.0352, 0.0352]`; `10 / 14` products meeting `90/5`).
- **Decision Transitions:** **`0` decision flips** (`0` new misses, `0` new false alarms). On `cable_0124` (`missing_cable/006.png`), `S058Adapter("metal_nut")` scored `9.746666 > 4.598975` (`anomaly`, matching `known_pred = 1` at `8.512985`).

### C. Joint Correct Product AND Detection
- **`1,172 / 1,228` (`95.44%`)** defective sources had both the correct product route and a correct anomaly detection (`missing_cable/006.png` counts as a detection in Outcome B, not as a joint success in Outcome C).

---

## 3. Unsupported-Route Tests & Workload / Resources
- **Synthetic Unsupported-Route Tests (`tests/test_phase9d_routed_eval.py`):** **`1 passed`** — verified `toothbrush`, `None`/empty/unknown strings, unavailable banks, and `None` adapter all abstain (`decision=None`, `score=None`) with zero fallback to `P0`, normal verdict, or previous product bank, and zero `toothbrush` inference.
- **Workload:** Reused `1,682` Phase 9A.2 predictions; ran `1` new `S0_58` inference (`716.79 ms`); Stage 1 router sweep took `144.94 s`.
- **Resources:** Peak VRAM **`243.12 MB`** (`<= 3.5 GiB`), peak RSS **`1.573 GiB`** (`<= 8.0 GiB`), free disk **`42.68 GiB`** (`>= 15.0 GiB`).

---

## 4. Limitations & Recommendation
This offline comparison is an **exposed-data replay** on `1,683` eligible MVTec AD1 images; it does **not** measure browser latency, full defect-typing performance, unknown-product rejection (`rejection_threshold = None`), or independent validation.  
**Recommendation:** **GO** for a local automatic-routing preview (disabled by default, with mandatory `toothbrush`/unsupported-route abstention). **Human evaluation = NOT CONDUCTED**.

