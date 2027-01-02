# Phase 9C.3 Report — `/v3/predict` Readiness Fixes & Conditional Local GPU Verification

**Status:** **GO (for a local preview only)**  
**Human Evaluation:** **NOT CONDUCTED**  
**Default Flags:** `ENABLE_V3_PREDICT=False`, `NEXT_PUBLIC_ENABLE_V3_PREVIEW=false` (both restored to OFF)

---

## 1. Readiness Fixes Implemented

All four Phase 9C.2 readiness blockers were resolved in `backend/app/api/routes/predict_v3.py`, `backend/app/services/credits.py`, `backend/app/core/config.py`, and `backend/app/main.py` without schema migrations, without modifying `/v1` or `/v2`/`P0`, and without altering billing semantics for existing routes:

1. **Bounded Inference & Cancellation (`BoundedInferenceQueue`):**
   - Enforces `1` active GPU inference and at most `V3_MAX_WAITING_JOBS = 2` waiting jobs; excess requests are rejected immediately with `HTTP 503` and `Retry-After: 5`.
   - Canceled waiting jobs are removed from `_waiting` before inference and never charged.
   - Client disconnects during active GPU execution (`asyncio.shield(worker_task)` + `worker_task.add_done_callback(...)`) retain ownership of the active slot until the worker actually finishes, preventing concurrent GPU overlap (`max_concurrent == 1`) and recovering cleanly on worker exceptions.
2. **Cross-Process GPU Model Ownership (`fcntl.flock`):**
   - `get_s058_adapter()` acquires an exclusive non-blocking kernel lock (`_resolve_gpu_lock_path()` -> `/tmp/s0_58_gpu_owner_{device_key}.lock` or `settings.V3_GPU_LOCK_PATH`) **before** instantiating `S058Adapter`.
   - A second process fails immediately with `V3GpuOwnershipError` (`HTTP 503` + `Retry-After`) prior to any GPU allocation.
   - Kernel-enforced `flock` releases automatically on process termination; `release_s058_adapter()` is registered via `atexit` and FastAPI lifespan shutdown.
   - Preserves `V3_MAX_RESIDENT_BANKS = 4`. Disabled mode (`ENABLE_V3_PREDICT=False`) loads no v3 backbones, banks, or lockfiles and does not affect `P0`.
3. **Bounded Upload & Pre-Decode Image Validation + Orientation Alignment:**
   - `_read_bounded_upload()` streams in `64 KiB` chunks and aborts immediately with `HTTP 413` if `V3_MAX_UPLOAD_BYTES` (`10 MiB`) is exceeded.
   - `_validate_image_bytes()` enforces `V3_MAX_IMAGE_FRAMES = 1`, `V3_MAX_IMAGE_WIDTH = 4096`, `V3_MAX_IMAGE_HEIGHT = 4096`, `V3_MAX_IMAGE_PIXELS = 16,777,216` (`4096 × 4096`) before full decoding, followed by `im.verify()` and `im.load()`.
   - Verified across all `826` approved calibration fixtures in all `14` eligible products: observed maxima were `1024 × 1024` (`1,048,576` px), `1,986,653` bytes (`~1.89 MiB`), `1` frame.
   - `_run_v3_sync()` applies `ImageOps.exif_transpose(im).convert("RGB")` before calling `adapter.predict(product_id, pil_rgb)` and `render_display_overlay_jpeg(rgb, map_448)`, ensuring the original image, `orig_hw`, and overlay share the exact same orientation and coordinate system.
4. **Isolated Credit Accounting & Idempotency:**
   - Added optional `reference` idempotency guard to `consume_credits()` and added `refund_credits_once()` using the existing `CreditTransactionType.REFUND` ledger type (no schema migration required).
   - Charges are committed via `consume_credits(..., reference=f"v3_charge:{request_id}")` only after validation, queue admission, and disconnect check (no DB transaction held open during GPU inference).
   - Disabled, unauthorized, invalid, oversized, busy, and canceled-before-start requests incur `0` charge; server inference failures (`500`) trigger `refund_credits_once(..., refund_reference=f"v3_refund:{request_id}", charge_reference=...)` for `0` net charge.
   - **Disconnect-during-inference policy:** Once GPU inference has started (`consume_credits` committed), the worker completes its run and the `1`-credit charge stands (no refund for client-initiated disconnect mid-inference).

---

## 2. Verification Results

- **Isolated Backend & Phase 9B Tests (`pytest backend/tests/test_predict_v3_isolated.py tests/test_phase9b_explainer.py -q`):** **9 passed, 3 warnings in 15.29s** (plus earlier run including `backend/tests/test_real_inference_pipeline.py`: **14 passed, 3 warnings in 35.11s**).
- **Mocked Playwright Suite (`frontend/test_phase9c2_v3_preview.py` with `NEXT_PUBLIC_ENABLE_V3_PREVIEW=true`):** **PASSED** across all states, race-safety checks, error states, and `1280px`/`375px` viewports.
- **Conditional Live Local GPU Calibration-Normal Smoke Test (`frontend/test_phase9c3_live_smoke.py`, 4 uploads, isolated SQLite DB, `workers=1`, no retries):**
  *Note: These are calibration-normal smoke tests, not defect-detection validation.*
  - `bottle_rank58_boundary` (`bottle/train/good/061.png`): score `4.778005160658483` vs ref `4.77800516` (`|Δ| = 6.58e-10 <= 1e-5`), threshold `4.778005160658483`, decision `"normal"` (`"No anomaly detected"`), `explanation_valid = true`, `orig_hw = [900, 900]`, latency `2769.75 ms`, `credits_remaining = 9`.
  - `bottle_rank59_above` (`bottle/train/good/132.png`): score `5.325148028206541` vs ref `5.32514803` (`|Δ| = 1.79e-9 <= 1e-5`), decision `"anomaly"` (`"Anomaly detected"`), `explanation_valid = true`, `orig_hw = [900, 900]`, latency `395.32 ms`, `credits_remaining = 8`.
  - `carpet_rank58_boundary` (`carpet/train/good/052.png`): score `4.57836032531176` vs ref `4.57836033` (`|Δ| = 4.69e-9 <= 1e-5`), threshold `4.57836032531176`, decision `"normal"` (`"No anomaly detected"`), `explanation_valid = true`, `orig_hw = [1024, 1024]`, latency `732.97 ms`, `credits_remaining = 7`.
  - `carpet_rank59_above` (`carpet/train/good/114.png`): score `5.5834676711207845` vs ref `5.58346767` (`|Δ| = 1.12e-9 <= 1e-5`), decision `"anomaly"` (`"Anomaly detected"`), `explanation_valid = true`, `orig_hw = [1024, 1024]`, latency `428.64 ms`, `credits_remaining = 6`.
  - **Accounting:** `initial_seed = 10`, `consumption_events = 4`, `net_balance = 6`, `usage_logs_success = 4`.
  - Screenshots saved in `docs/phase9c3/figures/live_*.png` and summary in `docs/phase9c3/live_smoke_results.json`.
- **Disabled-Preview Production Build (`NEXT_PUBLIC_ENABLE_V3_PREVIEW=false npm run build`):** **PASSED** (`16/16` static pages).
- **ESLint (`npx eslint lib/api.ts components/inspection-v3-result-view.tsx "app/(app)/inspect/page.tsx"`):** `0` new errors/warnings (`2` pre-existing `no-explicit-any` errors in `lib/api.ts` lines 226, 228; `5` pre-existing `no-unused-vars` warnings in `inspect/page.tsx`).

---

## 3. Recommendation

**GO (for a local preview only)** — All four backend readiness blockers are resolved and verified, and the 4 live calibration-normal browser uploads matched Phase 9C.1 references within `<= 4.69e-9` with `0` decision mismatches and verified accounting. Both `ENABLE_V3_PREDICT` and `NEXT_PUBLIC_ENABLE_V3_PREVIEW` remain **OFF** by default, local smoke servers are stopped, and **Human evaluation = NOT CONDUCTED**. Stop before Phase 9D or deployment.

