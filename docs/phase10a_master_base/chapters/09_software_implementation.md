# 09. Software Engineering and Deployment

## 1. Backend & Frontend Architecture
- **Backend (`backend/app/`):** FastAPI + SQLAlchemy Async ORM + PostgreSQL (isolated SQLite for local tests/smoke) with session-cookie + CSRF and API-key authentication (`Principal`), credit ledger (`CreditTransaction`, `UsageLog`, `SELECT ... FOR UPDATE` row locking).
- **Frontend (`frontend/`):** Next.js 16 (App Router, React 19, Tailwind v4, `shadcn/ui`) with typed `apiFetch` client (`frontend/lib/api.ts`), `InspectionV2ResultView`, `InspectionV3ResultView`, and `InspectPage`.
- **Preserved Production Defaults:** `POST /v2/predict` (`P0`) remains the default when preview flags are OFF (`ENABLE_V3_PREDICT=False`, `ENABLE_V3_AUTO_ROUTE=False`, `NEXT_PUBLIC_ENABLE_V3_PREVIEW=false`, `NEXT_PUBLIC_ENABLE_V3_AUTO_PREVIEW=false`).

## 2. Phase 9C.1–9D.1 Hardening on `/v3/predict` and `/v3/predict/auto`
- **Bounded Upload & Decode Validation:** `64 KiB` chunked read capped at `10 MiB` (`HTTP 413`); pre-decode header limits `1` frame, `4096 × 4096` max dimensions, `16,777,216` max pixels, `im.verify()`, `im.load()`, and `ImageOps.exif_transpose` orientation alignment.
- **Bounded Inference Queue (`BoundedInferenceQueue`):** `1` active GPU job and at most `2` waiting jobs; excess requests rejected immediately with `HTTP 503` and `Retry-After: 5`. Canceled waiting jobs exit before inference with `0` charge; disconnects during active inference hold the GPU slot until worker completion.
- **Cross-Process GPU Ownership (`fcntl.flock`):** Exclusive non-blocking kernel lock acquired before `S058Adapter` allocation (`HTTP 503` if another process holds it; automatic kernel release on process exit; `V3_MAX_RESIDENT_BANKS = 4` LRU cache).
- **Idempotent Accounting:** Unique `charge_reference` and `refund_reference` guards (with `IntegrityError` fallback) ensure `0` net charge for disabled, unauthorized, invalid, oversized, busy, canceled-before-start, abstained (`toothbrush`/unsupported), and server-failed requests (including disconnected active worker failures). *Documented limitation:* hard `SIGKILL` mid-inference has no background reconciliation sweep.

## 3. Measured Latency & Resource Separation (Do Not Extrapolate Production Throughput)
- **Standalone Warmed `S0_58` (`Phase 9A.2`):** `p50 = 339.39 ms`, `p95 = 376.74 ms`, product-switch mean `738.46 ms`, cold start `1.2724 s`, peak VRAM `532.64 MB`, peak RSS `1.859 GiB`.
- **Local Browser Smoke (`Phase 9C.3` manual, `4` uploads):** cold upload `2769.75 ms` API / `2860.31 ms` browser; warmed uploads `395.32–732.97 ms` API / `833.47–852.11 ms` browser.
- **Local Browser Auto Smoke (`Phase 9D.1` auto, `4` uploads):** router `16.48–142.35 ms`, cold API `3161.44 ms` / browser `3400.96 ms`, warmed API `444.27–798.24 ms` / browser `861.09–1457.06 ms`.

