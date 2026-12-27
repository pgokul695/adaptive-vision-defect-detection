# Phase 5B — Live AD1 Inference Parity & Versioned Local Backend (`POST /v2/predict`)

## 1. Model & Artifact Inventory (`docs/phase5b/model_inventory.json`)

- **Dataset & Scope:** MVTec AD1 (`15` categories, IDs `0..14`). Zero AD2 artifacts loaded.
- **Stage 1 Closed-Set Router:** `runs/phase2/artifacts/closed_set_router.joblib` (`sha256: a33d87203454ad7da782aaef590c19cca9d415d7fd90e4c998748f093c87a6b7`, `CategoryClassifier` with `mobilenetv3_small_100`, `PairedTransform(INFERENCE, 224)`, L2-norm, LogisticRegression + TemperatureScaler).
- **Stage 2 Detector (`P0_PATCH_NN`):** Frozen `timm` `resnet50` (`out_indices=(2, 3)`), 15 AD1 banks under `runs/phase3f1/banks/`, and frozen diagnostic per-category thresholds in `docs/phase4a/p0_per_category_calibration_lock.json` (`>=`).
- **Stage 3 Full-Image Defect Classifiers:** Phase 4A did not save fold models to disk (only `runs/phase4a/embeddings_cache.npz` and `docs/phase4a/oof_predictions.csv`). For offline parity, all `70` fold classifiers (`14 × 5`) were reconstructed from `embeddings_cache.npz` + `phase4a_cv_manifest.json` (`StandardScaler` + `LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=42)`) and verified 100% against `oof_predictions.csv`.

## 2. Live-Image Parity Benchmark (`docs/phase5b/parity_summary.json`)

Executed `AD1LivePipeline` from raw image bytes across all `1,725` AD1 `test_final` images (`271.28 s` total on GTX 1650):
- **Route Mismatches vs. Archive:** **`0`** (`1,724 / 1,725` exact routes; single misroute is `mvtec_ad1:cable:test/missing_cable/006.png -> metal_nut`).
- **Decision Mismatches vs. Archive:** **`0`** (`max_score_abs_diff = 9.16e-5 <= 1e-4` frozen tolerance).
- **Reconciled Counts:**
  - All 15 products (`1,725`): `TP=914, FP=45, TN=422, FN=344`.
  - Eligible defects (`1,228`): **`594` strict successes, `291` detected & mistyped, `342` correctly routed misses, `1` incorrect route**.
  - Eligible normals (`455`): **`42` false alarms**.

## 3. Exported Demo Classifier Bundle (`docs/phase5b/demo_bundle_manifest.json`)

- **Artifact:** `runs/phase5b/ad1_demo_defect_classifiers.joblib` (`sha256: 3f203307e5e27bdfc7ef72d0c0e0424ad7835d919e2f6ef571abd2934c19d4bf`, `1.618 MB`, `14` supported products, `1,228` training embeddings).
- **Save/Load Parity:** Verified (`save_load_parity_verified: true`).
- **Disclaimer:** `594/1,228` reflects the exploratory 5-fold OOF replay (Phase 5A/5B), **not** independent validation of this all-data demo bundle.

## 4. Versioned Backend Endpoint (`POST /v2/predict`) & Legacy PNG/JPEG Resolution

- **Endpoint:** `backend/app/api/routes/predict_v2.py` mounted on `backend/app/main.py` alongside unchanged `POST /v1/predict`.
- **Contract:** Reuses existing auth (`get_current_principal`), credit metering (`consume_credits`, `log_usage_failure`), and upload validation. Uses `AD1LivePipeline(max_resident_banks=4)` under a thread-safe lock. Returns `predicted_product`, `routing_mode="closed_set_15"`, `routing_confidence`, raw `detector_score`, `detector_threshold`, `decision`, `typing_available`, `defect_type`, `defect_confidence`, `overlay_mime="image/jpeg"`, `anomaly_map_overlay`, `heatmap_semantics`, `model_versions`, `stage_timings_ms`, and `latency_ms`. Missing artifacts raise HTTP `503` (no fallback to `"bottle"` or `"normal"`).
- **Legacy PNG/JPEG Test Fix:** Updated the 3 assertions in `backend/tests/test_api_keys_and_predict.py` and `backend/tests/test_real_inference_pipeline.py` to match `render_heatmap_to_base64_overlay`'s intentional JPEG contract (`data:image/jpeg;base64,`) AND decode the base64 payload to verify `Image.open(...).format == "JPEG"`.

## 5. Latency & Resource Benchmark (`docs/phase5b/latency_benchmark.json`)

- **Cold Start (init + first request):** `2,171.02 ms` (`first_request_ms = 465.11 ms`)
- **Warm Same-Category (`n=15`):** `P50 = 147.39 ms`, `P95 = 170.18 ms` (`Stage 1 = 15.48 ms`, `Stage 2 = 83.05 ms`, `Stage 3 = 22.89 ms`, `Overlay = 11.49 ms`)
- **Category Switching (`LRU=4`, `n=16`):** `P50 = 227.23 ms`, `P95 = 277.60 ms` (`Stage 2 = 144.68 ms`)
- **Peak Host RSS / VRAM:** `1,781.19 MB` RSS / `653.65 MB` VRAM.

## 6. Limitations & Rollback

- **Limitations:** Closed-set 15-category routing only (no unknown-product rejection); `toothbrush` supports anomaly detection only (`typing_available=false`); Stage 2 diagnostic thresholds are post-exposure AD1 thresholds.
- **Rollback:** Remove `app.include_router(predict_v2.router)` from `backend/app/main.py` and delete `backend/app/api/routes/predict_v2.py` to revert cleanly to `/v1/predict`-only behavior.

