# Phase 9C.2 Rollback Plan

To revert the Phase 9C.2 opt-in `S0_58` dashboard preview while preserving all Phase 9A–9C.1 backend artifacts:

1. Ensure `NEXT_PUBLIC_ENABLE_V3_PREVIEW` is unset or `"false"` in any frontend environment and rebuild `frontend/` (`npm run build`).
2. Revert or remove the Phase 9C.2 frontend changes:
   - `frontend/.env.example` (remove `NEXT_PUBLIC_ENABLE_V3_PREVIEW=false`)
   - `frontend/lib/api.ts` (remove `V3_PREDICT_ENDPOINT`, `ENABLE_V3_PREVIEW`, `S0_58_ELIGIBLE_PRODUCTS`, `PredictV3Response` interfaces, and `predictV3`)
   - `frontend/components/inspection-v3-result-view.tsx` (delete file)
   - `frontend/app/(app)/inspect/page.tsx` (restore `pipelineMode: "v2" | "v1"` without `"v3"`)
   - `frontend/test_phase9c2_v3_preview.py` (delete file)
3. `P0` and `/v2/predict` remain the default inspection path at all times.

