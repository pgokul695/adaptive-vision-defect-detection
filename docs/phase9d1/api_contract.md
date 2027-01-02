# Phase 9D.1 API Contract — Opt-In Automatic Product Routing for `S0_58`

**Status:** Disabled by default (`ENABLE_V3_AUTO_ROUTE=False`, `NEXT_PUBLIC_ENABLE_V3_AUTO_PREVIEW=false`).  
**Preserved Defaults:** `/v1/predict`, `/v2/predict` (`P0`), and manual `POST /v3/predict` remain unchanged.

---

## 1. Endpoints & Contradiction Rules

### A. Manual `POST /v3/predict` (Preserved)
- Requires `ENABLE_V3_PREDICT=True`.
- Form fields: `product_id` (required, one of `ELIGIBLE_14`), `file` (required image bytes).
- Optional guard field `routing_mode`: if supplied as `"auto"` (or anything other than `"manual"` / `None`), rejected with `HTTP 400`.
- Missing `product_id` returns `HTTP 422` (never implies automatic routing).

### B. Automatic `POST /v3/predict/auto` (New Sibling Endpoint)
- Requires `ENABLE_V3_AUTO_ROUTE=True`.
- Form fields: `file` (required image bytes).
- Optional guard field `product_id`: if supplied (non-empty), rejected with `HTTP 400` (contradictory request).
- **Router:** Frozen Phase 9D `CategoryClassifier.load("runs/phase2/artifacts/closed_set_router.joblib")` (`mobilenetv3_small`, `final_gap`, `l2_norm=True`, 15 AD1 classes, `rejection_threshold=None`).
- **Detector:** Frozen `S058Adapter` (`S0_58_A448_G3`), fed the **original-resolution EXIF-transposed RGB image** (never the router's `224×224` tensor).

---

## 2. Response Outcomes

### Supported Product (`predicted_product in ELIGIBLE_14` and bank available)
- `status: "predicted"`
- `product_source: "model_predicted"`
- `product_id`: router's predicted product
- `router_id: "r_closed_mobilenetv3_small_logreg"`, `router_sha256_prefix`, `routing_confidence`
- `detector_id`, `recipe_id: "S0_58"`, `score`, `threshold`, `signed_margin`, `decision` (`"anomaly"` | `"normal"`), `explanation_valid`, `inspector_text`, `technical_evidence`, `anomaly_map_overlay`, `display_region_label`, `timings_ms` (`router`, `bank_load`, `backbone`, `nn_and_map`, `explanation`), `credits_consumed: 1`, `credits_remaining`.

### Unsupported / `toothbrush` / Invalid Router Output / Unavailable Bank
- `status: "abstained"`
- `decision: "abstained"` (no `"anomaly"` or `"normal"` verdict)
- `abstain_reason`: `"toothbrush_excluded"` | `"unsupported_product"` | `"missing_or_invalid_route"` | `"unavailable_bank_or_adapter"`
- `score: null`, `threshold: null`, `signed_margin: null`, `anomaly_map_overlay: null`, `technical_evidence: null`
- **No fallback** to `P0`, alternate banks, or previous product banks.
- **`credits_consumed: 0`** (net `0` charge verified via isolated accounting).

