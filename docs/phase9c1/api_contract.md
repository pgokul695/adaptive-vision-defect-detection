# `POST /v3/predict` API Contract (Opt-In, Disabled by Default)

- **Endpoint:** `POST /v3/predict` (`backend/app/api/routes/predict_v3.py`)
- **Feature Flag:** `settings.ENABLE_V3_PREDICT = False` (returns `503 v3_predict_disabled` without loading backbones or banks).
- **Auth & Limits:** Requires `get_current_principal` (session cookie + CSRF or `Authorization: Bearer avdd_live_...`), consumes `PREDICT_CREDIT_COST`, enforces `V3_MAX_UPLOAD_BYTES = 10 MiB` (`413`), and validates image bytes (`Image.verify()`).
- **Request (multipart/form-data):**
  - `product_id`: required, must be one of the `14` `S0_58` products (`toothbrush` and unknown IDs return `400`).
  - `file`: PNG/JPEG/WebP image upload.
- **Response (`PredictV3Response`):**
  - Compact API fields: `prediction_id`, `detector_id` (`S0_58_A448_G3`), `recipe_id` (`S0_58`), `product_id`, `product_source` (`user_supplied`), `typing_status` (`not_run`), `score`, `threshold`, `signed_margin`, `decision` (`strict >`), `explanation_valid`, `explanation_validation_errors`, `inspector_text`, `technical_evidence` (`orig_hw`, `decision_rule`, `scale_attribution_status: UNAVAILABLE`, `topk_support`, `peak_and_display_region`, `artifact_sha256_prefix`), `overlay_mime` (`image/jpeg`), `anomaly_map_overlay`, `display_region_label`, `timings_ms`, `credits_consumed`, `credits_remaining`, `latency_ms`.
  - **Offline-only / Excluded from API:** internal filesystem paths, dataset `sample_id`s, raw `448×448` arrays, per-pixel `2,008`-location lists, and bank tensors.

