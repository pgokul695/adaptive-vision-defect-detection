# Phase 9C.2 Report — Opt-In `S0_58` Dashboard Preview & Readiness Audit

**Status:** **MOCK-ONLY** (live `/v3/predict` browser uploads blocked by backend readiness findings; `NEXT_PUBLIC_ENABLE_V3_PREVIEW=false` default)  
**Human Evaluation:** **NOT CONDUCTED**

---

## 1. Backend Readiness Audit Summary

Before enabling any live browser-to-API requests against `POST /v3/predict`, `backend/app/api/routes/predict_v3.py`, `backend/app/core/config.py`, and `docs/phase9c1/api_contract.md` were audited. Four readiness blockers were identified (full details in `docs/phase9c2/backend_readiness_audit.md` and `docs/phase9c2/backend_readiness_audit.json`):

1. **Unbounded Inference Queueing:** `_V3_INFER_LOCK = asyncio.Lock()` serializes GPU work without a pending-request cap or `429`/`503` busy rejection.
2. **Pre-Inference Credit Consumption:** `consume_credits(...)` runs before `_run_v3_sync(...)`; server-side inference failures (`500`) still consume credits without rollback.
3. **Unbounded Decoded Image Dimensions:** `V3_MAX_UPLOAD_BYTES` (`10 MiB`) and `im.verify()` are checked, but `im.size` (width/height/total pixels) is not bounded before `_run_v3_sync`.
4. **Multi-Worker GPU Ownership:** `_ADAPTER_INSTANCE` is a module-level per-process singleton; running with `--workers > 1` loads separate `S058Adapter` GPU models (`~532.64 MB` VRAM each) per worker.

Per Phase 9C.2 instructions, `backend/app/api/routes/predict_v3.py` billing semantics and the backend contract were **not** modified, live `/v3/predict` browser uploads were **not** executed, and the frontend preview remains **MOCK-ONLY** pending backend review.

---

## 2. Frontend Preview Implementation (Opt-In, Disabled by Default)

- `frontend/.env.example`: Added `NEXT_PUBLIC_ENABLE_V3_PREVIEW=false` (opt-in flag disabled by default).
- `frontend/lib/api.ts`: Added `ENABLE_V3_PREVIEW`, `V3_PREDICT_ENDPOINT`, `S0_58_ELIGIBLE_PRODUCTS` (14 eligible products, excluding `toothbrush`), `PredictV3Response` types, and `predictV3(image, productId, signal)` using the existing authenticated `apiFetch` client (`credentials: "include"` + CSRF token; no API keys embedded).
- `frontend/components/inspection-v3-result-view.tsx`:
  - Renders `"Anomaly detected"` (`decision === "anomaly"`) or `"No anomaly detected"` (`decision === "normal"`).
  - Displays user-supplied product provenance (`product_id`, `product_source = "user_supplied"`), `S0_58` detector badge, `typing_status`, raw score, threshold, and signed margin.
  - Preserves aspect ratio for original image and aligned `anomaly_map_overlay` with toggle and opacity slider.
  - Displays `"Explanation unavailable."` whenever `explanation_valid === false`.
  - Provides collapsible `Technical Details` showing strict `>` decision rule, top-2,008 pooling rule, cutoff ties disclosure, connected components, additive reconstruction delta, original/448 peak coordinates, `scale_attribution_status: UNAVAILABLE`, and artifact SHA-256 prefix.
  - Excludes defect type classification, confidence percentages, branch attribution (`CNN`/`ViT` weights), and gate visualizations.
- `frontend/app/(app)/inspect/page.tsx`:
  - Preserves `v2` (`Auto-Route 15 (v2)` / `/v2/predict`) as the default pipeline.
  - Exposes `S0_58 Preview (v3)` only when `NEXT_PUBLIC_ENABLE_V3_PREVIEW === "true"`.
  - Requires explicit un-preselected `v3ProductId` selection from the 14 eligible products (`toothbrush` excluded).
  - Cancels in-flight requests via `AbortController` and sequence-number (`requestSeqRef`) invalidation on product/mode/file changes; prevents duplicate submits while running; renders distinct error states (`402`, `404`, `413`, `400`/`422`, `401`/`403`, `429`/`503`, `500`, network/timeout with server-side credit caveat).

---

## 3. Verification Results

- **Mocked Playwright Browser Suite (`frontend/test_phase9c2_v3_preview.py`):**
  - Flag-disabled pass (`NEXT_PUBLIC_ENABLE_V3_PREVIEW=false` on `127.0.0.1:3102`): **PASSED** (`v3` hidden, `v2` default `/v2/predict` unchanged).
  - Flag-enabled mocked pass (`NEXT_PUBLIC_ENABLE_V3_PREVIEW=true` on `127.0.0.1:3103`): **PASSED** across `v2` default, un-preselected 14-product dropdown, strict equality `score === threshold` (`No anomaly detected`), `Anomaly detected`, non-square `400x200` aspect-ratio preservation, overlay toggle & opacity slider, `explanation_valid=false` (`Explanation unavailable.`), duplicate click / delayed response / rapid product-switch cancellation, HTTP `402`/`404`/`413`/`422`/`429`/`503`/`500` error states, and `1280x800` desktop + `375x812` mobile viewports with zero horizontal overflow and zero uncaught page errors.
  - Screenshots saved in `docs/phase9c2/figures/`:
    - `v3_desktop_normal_strict_eq.png`
    - `v3_desktop_anomaly_1280.png`
    - `v3_mobile_anomaly_375.png`
    - `v3_desktop_error_500.png`
- **Production Build (`NEXT_PUBLIC_ENABLE_V3_PREVIEW=false npm run build`):** **PASSED** (16/16 static pages generated, TypeScript check passed).
- **ESLint (`npx eslint lib/api.ts components/inspection-v3-result-view.tsx "app/(app)/inspect/page.tsx"`):**
  - `components/inspection-v3-result-view.tsx`: **0 errors, 0 warnings**.
  - `app/(app)/inspect/page.tsx`: 0 errors, 5 pre-existing `@typescript-eslint/no-unused-vars` warnings.
  - `lib/api.ts`: 2 pre-existing `@typescript-eslint/no-explicit-any` errors (lines 226, 228).
- **Backend & Phase 9B Regression Tests (`pytest backend/tests/test_predict_v3_isolated.py backend/tests/test_real_inference_pipeline.py tests/test_phase9b_explainer.py -q`):** **11 passed, 3 warnings in 23.86s**.

---

## 4. Recommendation

**MOCK-ONLY** — Keep `NEXT_PUBLIC_ENABLE_V3_PREVIEW=false` by default and do not enable live `/v3/predict` dashboard traffic until backend readiness gaps (bounded queueing, post-validation/post-inference credit settlement or refund, decoded pixel-dimension bounds, and single-worker/shared GPU model ownership) are resolved in a future backend phase.  
**Human evaluation:** `NOT CONDUCTED`.

