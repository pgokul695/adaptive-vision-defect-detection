# Phase 9C.1 Report — Opt-In Local FastAPI Integration (`POST /v3/predict`)

**Status:** COMPLETE. **Human evaluation: `NOT CONDUCTED`**. **Recommendation for opt-in dashboard preview: `GO`** (all `28/28` HTTP calibration-normal smoke requests matched Phase 9A.1 to `0.0` score diff and `0` decision mismatches; `/v2/predict` and `P0` remain untouched). Zero production deployment, DB migrations, frontend edits, automatic routing, Stage 3 typing, `Q2` fusion, `toothbrush`, VisA, AD2, or Gemini calls.

## 1. Explanation Contract & Endpoint Isolation ([api_contract.md](file:///home/gokul-p/Project/Main%20Project/docs/phase9c1/api_contract.md), [predict_v3.py](file:///home/gokul-p/Project/Main%20Project/backend/app/api/routes/predict_v3.py))
- **Disabled by Default:** `settings.ENABLE_V3_PREDICT = False` returns `503` without loading `S058Adapter` backbones or banks.
- **Exact Prediction & Concurrency:** `_V3_INFER_LOCK` serializes single-request inference + Phase 9B explanation + `render_display_overlay_jpeg` using the exact same `map_448`, `score`, and `threshold` (`max_resident_products = 4` LRU cache).
- **Sanitized Response:** Exposes no internal file paths, source IDs, or bank tensors; marks `product_source = "user_supplied"`, `typing_status = "not_run"`, `scale_attribution_status = "UNAVAILABLE"`, and distinguishes `display_region_label` (`>= 0.85 * peak`) from top-`2,008` scoring support.

## 2. Isolated HTTP Tests & 28-Request Smoke Parity ([smoke_28_parity.csv](file:///home/gokul-p/Project/Main%20Project/docs/phase9c1/smoke_28_parity.csv), [example_sanitized_responses.json](file:///home/gokul-p/Project/Main%20Project/docs/phase9c1/example_sanitized_responses.json), [resource_log.json](file:///home/gokul-p/Project/Main%20Project/docs/phase9c1/resource_log.json))
- **Mocked HTTP Tests (`backend/tests/test_predict_v3_isolated.py`):** `2 passed` (auth `401/403`, disabled `503` with zero adapter load, `toothbrush`/`unknown` `400`, malformed `400`, oversized `413`, missing artifact `503`, strict `>` tie, concurrent requests).
- **In-Process 28-Request Calibration-Normal Smoke (`14` rank-58 boundary + `14` above-threshold):**
  - **`max_abs_score_diff = 0.0`**, **`decision_mismatches = 0`**, **`explanation_valid = True` (`28/28`)**.
  - **28-Request In-Process HTTP Latency (not a production latency benchmark):** `p50 = 553.91 ms`, `p95 = 755.30 ms` (standalone warmed detector `p50 = 339.39 ms` in Phase 9A.2).
  - **Resources:** Peak VRAM `532.64 MB` (`<= 3.5 GiB`), peak RSS `1.719 GiB` (`<= 8.0 GiB`), free disk `42.74 GiB` (`>= 15.0 GiB`).

## 3. Recommendation: **GO (Opt-In Dashboard Preview)**
- **GO** for building an opt-in dashboard preview calling `POST /v3/predict` with explicit `product_id` selection (`14` `S0_58` products, `ENABLE_V3_PREDICT=True` only when opted in locally), keeping `/v2/predict` and `P0` unchanged.
- **Reproduction & Rollback:** See [reproduction.md](file:///home/gokul-p/Project/Main%20Project/docs/phase9c1/reproduction.md) and [rollback.md](file:///home/gokul-p/Project/Main%20Project/docs/phase9c1/rollback.md). Stopping before frontend changes, automatic routing, or deployment.

