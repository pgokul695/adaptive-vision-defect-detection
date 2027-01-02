# Phase 9C.3 Rollback Plan

1. Keep `ENABLE_V3_PREDICT=False` and `NEXT_PUBLIC_ENABLE_V3_PREVIEW=false` (both default OFF).
2. To revert the Phase 9C.3 backend hardening while keeping Phase 9C.1 intact:
   - Restore `backend/app/core/config.py` (remove `V3_MAX_IMAGE_*`, `V3_MAX_WAITING_JOBS`, `V3_RETRY_AFTER_SECONDS`, `V3_GPU_LOCK_PATH`).
   - Restore `backend/app/services/credits.py` (remove optional `reference` in `consume_credits` and remove `refund_credits_once`).
   - Restore `backend/app/api/routes/predict_v3.py`, `backend/app/main.py`, and `backend/tests/test_predict_v3_isolated.py` to their Phase 9C.1 versions.
   - Remove `frontend/test_phase9c3_live_smoke.py`.
3. `/v1/predict`, `/v2/predict`, and `P0` remain unaffected.

