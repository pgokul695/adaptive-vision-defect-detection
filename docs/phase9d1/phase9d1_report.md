# Phase 9D.1 Report — Opt-In Automatic Product Routing for `S0_58`

**Status:** **GO (for local automatic preview only)**  
**Human Evaluation:** **NOT CONDUCTED**  
**Default Flags:** `ENABLE_V3_PREDICT=False`, `ENABLE_V3_AUTO_ROUTE=False`, `NEXT_PUBLIC_ENABLE_V3_PREVIEW=false`, `NEXT_PUBLIC_ENABLE_V3_AUTO_PREVIEW=false` (all OFF).

---

## 1. Contract & Backend Implementation ([api_contract.md](file:///home/gokul-p/Project/Main%20Project/docs/phase9d1/api_contract.md), [phase9d1_contract_lock.json](file:///home/gokul-p/Project/Main%20Project/docs/phase9d1/phase9d1_contract_lock.json))

- **Router Reuse:** `POST /v3/predict/auto` in `backend/app/api/routes/predict_v3.py` reuses the frozen Phase 9D router (`runs/phase2/artifacts/closed_set_router.joblib`, `sha256: a33d87203454ad7da782aaef590c19cca9d415d7fd90e4c998748f093c87a6b7`, `mobilenetv3_small` `final_gap`, `l2_norm=True`, `PairedTransform(224)`, `rejection_threshold=None`) inside the same GPU-owning process and `_V3_QUEUE` (`1` active + `2` waiting).
- **Contradiction Guards:** `POST /v3/predict/auto` rejects non-empty `product_id` (`HTTP 400`); manual `POST /v3/predict` rejects `routing_mode != "manual"` (`HTTP 400`) and requires `product_id` (`HTTP 422`).
- **Original-Resolution Detector Input:** `_run_v3_auto_sync` decodes `ImageOps.exif_transpose(im).convert("RGB")` and passes the original-resolution RGB image to `adapter.predict(pred_prod, pil_rgb)` (never the router's `224×224` tensor).
- **Abstention & Accounting:** `toothbrush`, invalid/empty routes, unsupported IDs, and unavailable banks return `status="abstained"`, `decision="abstained"`, `score=null`, `anomaly_map_overlay=null`, with zero fallback and `credits_consumed=0` (refunded via `refund_credits_once` for `0` net charge). Crash-recovery limitation (hard `SIGKILL` mid-inference) remains documented and unchanged.

---

## 2. Frontend Integration

- `frontend/lib/api.ts`, `frontend/.env.example`: Added `ENABLE_V3_AUTO_PREVIEW` (`NEXT_PUBLIC_ENABLE_V3_AUTO_PREVIEW=false` default), `PredictV3AutoResponse`, and `predictV3Auto()`.
- `frontend/components/inspection-v3-result-view.tsx` & `frontend/app/(app)/inspect/page.tsx`:
  - Preserves `Auto-Route 15 (v2)` (`P0`) as default.
  - Displays **`Model-selected product: <name>`** alongside the decision, closed-set routing caveat, and **"Change product"** button.
  - Clicking **"Change product"** clears the previous score, explanation, and overlay, preserves the original upload, switches to manual `S0_58` selection, and notifies the user that manual resubmission uses `1` credit.

---

## 3. Verification Results

- **Mocked Playwright Suite (`frontend/test_phase9d1_v3_auto.py`):** **PASSED** at `1280×800` and `375×812` (`Model-selected product`, `Change product` invalidation & `1`-credit notice, abstained UI, stale auto-response race safety).
- **4 Anonymized Live Automatic Browser Submissions (`frontend/test_phase9d1_live_smoke.py`, `upload_01.png`–`upload_04.png`, isolated SQLite DB, `workers=1`, no retries):**
  *Integration fixtures only; not a detection benchmark.*
  - `bottle_rank58_boundary` (`upload_01.png`): routed `bottle`, `score = 4.778005160658483` (`abs_diff = 0.0`), `"No anomaly detected"`, `router = 142.35 ms`, `api_latency = 3161.44 ms`, `browser_roundtrip = 3400.96 ms`, `credits_remaining = 9`.
  - `bottle_rank59_above` (`upload_02.png`): routed `bottle`, `score = 5.325148028206541` (`abs_diff = 0.0`), `"Anomaly detected"`, `router = 52.54 ms`, `api_latency = 450.74 ms`, `browser_roundtrip = 861.09 ms`, `credits_remaining = 8`.
  - `carpet_rank58_boundary` (`upload_03.png`): routed `carpet`, `score = 4.57836032531176` (`abs_diff = 0.0`), `"No anomaly detected"`, `router = 18.17 ms`, `api_latency = 798.24 ms`, `browser_roundtrip = 1457.06 ms`, `credits_remaining = 7`.
  - `carpet_rank59_above` (`upload_04.png`): routed `carpet`, `score = 5.5834676711207845` (`abs_diff = 0.0`), `"Anomaly detected"`, `router = 16.48 ms`, `api_latency = 444.27 ms`, `browser_roundtrip = 920.03 ms`, `credits_remaining = 6`.
  - **Accounting:** `initial_seed = 10`, `4` consumption events, `net_balance = 6`, `4` success `usage_logs`.
- **Disabled-Preview Build & Lint:** `NEXT_PUBLIC_ENABLE_V3_PREVIEW=false NEXT_PUBLIC_ENABLE_V3_AUTO_PREVIEW=false npm run build` passed (`16/16` static pages); ESLint reported `0` new errors/warnings (`2` pre-existing `no-explicit-any` errors in `lib/api.ts`, `5` pre-existing `no-unused-vars` warnings in `inspect/page.tsx`).

---

## 4. Recommendation

**GO (for local automatic preview only)** — Flags restored to OFF, local services stopped, **Human evaluation = NOT CONDUCTED**. Stop before production or Phase 9E.

