# DefectLens Backend (`backend/`)

FastAPI + SQLAlchemy Async backend serving authentication, credit accounting, and ML inspection endpoints (`/v1`, `/v2`, `/v3`).

## Architecture & Security
- **Authentication (`app/core/deps.py`):** Session cookies (`HttpOnly` + CSRF token) and API keys (`Authorization: Bearer <key>`). Admin routes require `role == "admin"`; login attempts are rate-limited (`5` per `300 s`).
- **Database & Migrations:** PostgreSQL 16 (`asyncpg`) with Alembic (`backend/alembic.ini`). Isolated tests use `aiosqlite`.
- **Credit Ledger (`app/services/credits.py`):** Row-locked (`SELECT ... FOR UPDATE`) `consume_credits` and `refund_credits_once` with unique `reference` idempotency (`IntegrityError` fallback). Disabled, unauthorized, invalid, oversized, busy, canceled-before-start, abstained (`toothbrush`/unsupported), and failed inference requests (including disconnected active worker failures) incur **`0` net charge**. *Limitation:* hard `SIGKILL` mid-inference has no background reconciliation sweep.

## API Endpoints
- `POST /v2/predict` (default legacy `P0` + Linear SVM).
- `POST /v3/predict` (`ENABLE_V3_PREDICT=true`): Manual `product_id` (`14` eligible products) + `file`. Rejects `routing_mode != "manual"` (`400`) and missing `product_id` (`422`).
- `POST /v3/predict/auto` (`ENABLE_V3_AUTO_ROUTE=true`): `file` only (rejects `product_id` with `400`). Runs Stage 1 `closed_set_router.joblib` + `S058Adapter` on original-resolution EXIF-transposed RGB. Abstains (`status="abstained"`, `0` credits) on `toothbrush`, unsupported outputs, or unavailable banks.

### Example `/v3/predict/auto` Request
```bash
curl -X POST https://defectlens-api.gokulp.tech/v3/predict/auto \
  -H "Authorization: Bearer <API_KEY>" \
  -F "file=@specimen.png"
```

## Concurrency, Upload Limits & Ownership
- **Single-Worker GPU Ownership:** Must run with `--workers 1`; `fcntl.flock` prevents a second process from allocating `S058Adapter` GPU memory.
- **Bounded Queue:** `1` active GPU inference + at most `2` waiting jobs; excess requests receive `HTTP 503` with `Retry-After: 5`.
- **Upload Bounds:** `10 MiB` streaming cap (`HTTP 413`), `1` frame, `<= 4096 × 4096`, `<= 16,777,216` px, `im.verify()` + `im.load()`.

## Local Testing
```bash
python -m pytest backend/tests/test_predict_v3_isolated.py backend/tests/test_predict_v3_auto_isolated.py -q
```
