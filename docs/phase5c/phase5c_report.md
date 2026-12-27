# Phase 5C — Dashboard Integration with Local `POST /v2/predict`

## 1. Changed Files

- [frontend/lib/api.ts](file:///home/gokul-p/Project/Main%20Project/frontend/lib/api.ts): Added configurable `V2_PREDICT_ENDPOINT` (`NEXT_PUBLIC_V2_PREDICT_PATH || "/v2/predict"`), `PredictV2Response` interface, and `predictV2(image, signal)` sending **only** image bytes (`FormData` `file`), with zero ground-truth category, defect label, filename hint, or fold ID. Preserved `predict(...)` (`/v1/predict`).
- [frontend/components/inspection-v2-result-view.tsx](file:///home/gokul-p/Project/Main%20Project/frontend/components/inspection-v2-result-view.tsx): Renders:
  1. **Predicted Product** + explicit closed-set notice (`15 known products; cannot reject unfamiliar products`).
  2. **Anomaly Decision**: `"Anomaly detected"` or **`"No anomaly detected"`** (never `"Defect-free"`).
  3. **Defect Type**: shown only when predicted; **`"Not run"`** when no anomaly is detected; **`"Typing unavailable"`** when `typing_available=false` (`toothbrush`).
  4. **Original Image & Spatially Aligned Overlay**: aspect-ratio-preserved (`object-contain`), toggle (`Overlay On` / `Original Only`), opacity slider (`0–100%`), labeled as localization evidence only.
  5. **Technical Details**: raw anomaly distance (`detector_score`) and threshold (`detector_threshold`) together (never converted to confidence %), routing mode/confidence, stage timings, and model versions.
- [frontend/app/(app)/inspect/page.tsx](file:///home/gokul-p/Project/Main%20Project/frontend/app/(app)/inspect/page.tsx): Defaulted to `"Auto-Route 15 (v2)"` while preserving `"Legacy Bottle (v1)"`. Added `requestSeqRef` + `AbortController` guards against duplicate submits and out-of-order/stale responses, cleared results on error/new file, disabled automatic retries on metered predictions, and added keyboard navigation (`role="button"`, `tabIndex={0}`, `Enter`/`Space`) on the upload dropzone.
- [tests/test_phase5c_api_contract.py](file:///home/gokul-p/Project/Main%20Project/tests/test_phase5c_api_contract.py): Authenticated API contract tests against `POST /v2/predict` (`docs/phase5c/api_contract_checks.json`).

## 2. Verification Results

- **Next.js Production Build (`cd frontend && npm run build`):** Passed (`16/16` static pages, TypeScript clean).
- **ESLint (`cd frontend && npm run lint`):** `109 problems (23 errors, 86 warnings)` repo-wide; **0 errors** in new/modified Phase 5C code (`inspection-v2-result-view.tsx`, `inspect/page.tsx`; the 2 errors in `lib/api.ts:145,147` are pre-existing `ApiError.detail: any`).
- **API Contract (`tests/test_phase5c_api_contract.py`):** Verified normal (`bottle -> normal`, `defect_type=None`), anomalous (`bottle -> anomaly`, `broken_large`), `toothbrush` (`typing_available=false`, `defect_type=None`), misrouted cable (`cable/missing_cable/006.png -> metal_nut` without ground truth or offline flags), rectangular `240×120` JPEG overlay alignment, invalid upload (`400`), and unauthenticated request (`401`).
- **Local Startup Commands:**
  ```bash
  # Terminal 1: Backend (local only)
  uvicorn backend.app.main:app --host 127.0.0.1 --port 8000

  # Terminal 2: Frontend (local only)
  cd frontend && NEXT_PUBLIC_API_URL=http://127.0.0.1:8000 npm run dev
  ```
- **Remaining Limitations:**
  - Closed-set 15-product routing cannot reject unfamiliar/out-of-distribution products.
  - Browser UI screenshots were not captured via Playwright in this offline pass (layout, build, and API contract were verified via `next build` and `httpx` ASGITransport tests).
  - Production deployment and external uploads remain out of scope.

