# Phase 9C.2 Backend Readiness Audit (`POST /v3/predict`)

**Date:** 2027-01-02  
**Scope:** Local backend readiness check for `backend/app/api/routes/predict_v3.py`, `backend/app/core/config.py`, and `docs/phase9c1/api_contract.md` before enabling any live browser-to-API `/v3/predict` requests.  
**Decision:** **MOCK-ONLY** — Do **NOT** enable live `/v3/predict` requests from the dashboard (`NEXT_PUBLIC_ENABLE_V3_PREVIEW` remains `"false"` by default; no live browser uploads executed).

---

## Executive Summary

Phase 9C.2 Step 1 requires verifying four backend readiness properties before authorizing live local browser-to-API verification:
1. Bounded waiting inference queue (`429`/`503` rejection rather than unbounded queueing)
2. Credit consumption safety across disabled, invalid, oversized, busy, failed, and successful requests
3. Bounded decoded image dimensions before expensive processing
4. Safe GPU model ownership across server worker processes

Audit of `backend/app/api/routes/predict_v3.py` and `backend/app/core/config.py` identified **four readiness gaps** that violate the live-preview gates. Per Phase 9C.2 instructions (*"If queueing is unbounded, GPU model ownership is unsafe, or rejected requests can consume credits unexpectedly, document the issue and keep the preview mock-only pending review. Do not silently change billing semantics or the backend contract."*), `predict_v3.py` and the backend contract were left untouched, and the frontend preview is implemented in **MOCK-ONLY** mode pending backend review.

---

## Detailed Findings

### 1. Unbounded Inference Queueing (Blocker)
- **Observed behavior:** `predict_v3.py` serializes GPU/CPU adapter execution using a bare `_V3_INFER_LOCK = asyncio.Lock()` (`async with _V3_INFER_LOCK:`).
- **Gap:** There is no pending-request counter, semaphore, or queue bound, and no `429 Too Many Requests` / `503 Service Unavailable` busy rejection when requests arrive concurrently while an inference is active.
- **Impact:** Concurrent browser or API requests can queue unboundedly on `_V3_INFER_LOCK`.

### 2. Unexpected Credit Consumption on Failed Inference (Blocker)
- **Observed behavior:** In `predict_v3.py`, `new_balance = await consume_credits(...)` is called **before** acquiring `_V3_INFER_LOCK` and running `await run_in_threadpool(_run_v3_sync, ...)`.
- **Credit status by outcome:**
  - **Disabled (`ENABLE_V3_PREDICT=False`):** Returns `404` before credit deduction (safe).
  - **Invalid MIME / magic bytes / corrupt image / invalid `product_id`:** Validated before `consume_credits(...)`, returns `400`/`422` (safe).
  - **Oversized upload (`> V3_MAX_UPLOAD_BYTES` = 10 MiB):** Checked before `consume_credits(...)`, returns `413` (safe).
  - **Insufficient credits:** Rejected by `consume_credits(...)` with `402` (safe).
  - **Failed inference / runtime error inside `_run_v3_sync` (`500`):** **Credits are already consumed** before `_run_v3_sync` executes, and no refund/rollback occurs on failure.
  - **Busy requests:** No busy rejection exists; queued requests that fail or time out at the client after `consume_credits` still lose credits.
- **Impact:** Failed server-side inference requests consume user credits unexpectedly.

### 3. Unbounded Decoded Image Dimensions (Blocker)
- **Observed behavior:** `predict_v3.py` enforces `len(image_bytes) > settings.V3_MAX_UPLOAD_BYTES` (`10,485,760` bytes / 10 MiB) and calls `im.verify()` on the uploaded image.
- **Gap:** `im.size` (width, height, total pixel count) is **not** checked against a maximum pixel/dimension bound before entering `_run_v3_sync` and `render_display_overlay_jpeg`.
- **Impact:** A compressed PNG/JPEG under 10 MiB with extreme pixel dimensions (e.g., decompression bomb or ultra-high-resolution raster) can trigger excessive memory allocation during decode/overlay rendering.

### 4. Multi-Worker GPU Model Ownership (Blocker)
- **Observed behavior:** `_ADAPTER_INSTANCE` in `predict_v3.py` is a module-level per-process singleton (`~532.64 MB` VRAM for `S058Adapter` with `V3_MAX_RESIDENT_BANKS = 4`).
- **Gap:** There is no process-count guard or external worker coordinator. Running Uvicorn/Gunicorn with `--workers > 1` loads an independent `S058Adapter` GPU model instance in each worker process.
- **Impact:** Multi-worker server configurations risk GPU VRAM exhaustion and duplicate bank caches (`4` resident banks per worker).

---

## Disposition

- **Backend modifications:** None. `backend/app/api/routes/predict_v3.py`, `backend/app/core/config.py`, and Phase 9C.1 contracts remain unchanged.
- **Frontend integration:** Implemented as an opt-in preview (`NEXT_PUBLIC_ENABLE_V3_PREVIEW=false` default) verified exclusively via **mocked Playwright browser tests** (`MOCK-ONLY` status).
- **Live local browser-to-API uploads:** **Not executed** (blocked by readiness findings 1–4).

