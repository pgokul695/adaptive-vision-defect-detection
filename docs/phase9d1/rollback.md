# Phase 9D.1 Rollback Plan

1. Keep `ENABLE_V3_PREDICT=False`, `ENABLE_V3_AUTO_ROUTE=False`, `NEXT_PUBLIC_ENABLE_V3_PREVIEW=false`, and `NEXT_PUBLIC_ENABLE_V3_AUTO_PREVIEW=false`.
2. Remove `/v3/predict/auto`, `PredictV3AutoResponse`, `get_s058_router`, `_run_v3_auto_sync`, and `routing_mode` guard from `backend/app/api/routes/predict_v3.py`, and `ENABLE_V3_AUTO_ROUTE` from `backend/app/core/config.py`.
3. Remove `ENABLE_V3_AUTO_PREVIEW`, `PredictV3AutoResponse`, and `predictV3Auto` from `frontend/lib/api.ts`, and revert `v3_auto` UI additions in `frontend/components/inspection-v3-result-view.tsx` and `frontend/app/(app)/inspect/page.tsx`.
4. Delete `backend/tests/test_predict_v3_auto_isolated.py`, `frontend/test_phase9d1_v3_auto.py`, and `frontend/test_phase9d1_live_smoke.py`.

