# Phase 9C.1 Rollback Instructions

1. Set `ENABLE_V3_PREDICT=False` (already the default in `backend/app/core/config.py`) to immediately disable `/v3/predict` without loading any `S0_58` weights or banks.
2. To remove the route completely, revert `backend/app/main.py` (`predict_v3` import & `app.include_router(predict_v3.router)`), `backend/app/core/config.py` (`ENABLE_V3_PREDICT`, `V3_MAX_UPLOAD_BYTES`, `V3_MAX_RESIDENT_BANKS`), and delete `backend/app/api/routes/predict_v3.py`. `/v2/predict` and `/v1/predict` remain completely untouched.

