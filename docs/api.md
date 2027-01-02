# Backend API Reference

DefectLens exposes a FastAPI inference service (`backend/app/main.py`) with versioned prediction endpoints, authentication, bounded GPU queueing, and credit-safe error handling.

---

## 1. Endpoint Overview

| Endpoint | Purpose | Default Status |
| :--- | :--- | :--- |
| `GET /health` | Liveness and service health check | Always enabled |
| `POST /v3/predict-auto` | **DefectLens v3 Auto:** Stage 1 ResNet-50 routing + `S0_58` detector + Phase 9B XAI | Enabled in production (`ENABLE_V3_S058_AUTO_ENDPOINT=true`), `false` in code default |
| `POST /v3/predict` | **DefectLens v3 Manual:** Explicit `product_id` + `S0_58` detector + Phase 9B XAI | Enabled in production (`ENABLE_V3_S058_ENDPOINT=true`), `false` in code default |
| `POST /v2/predict` | **Legacy `P0` Pipeline:** Fallback ResNet-50 + Swin-T + FPN detector | Always enabled (flags-off default) |
| `POST /v1/predict` | Legacy API-key endpoint wrapped by `sdk/python/` (`AVDDClient`) | Enabled for SDK compatibility |

---

## 2. `POST /v3/predict` & `POST /v3/predict-auto`

### Request Semantics

- **Authentication:** Requires valid user authentication / session credentials. Clients cannot supply weights, bank paths, thresholds, or another user's inspection ID.
- **Upload & Image Bounds:** Enforces maximum file size and decoded image dimension bounds before GPU processing.
- **Product Selection:**
  - `POST /v3/predict` requires an explicit `product_id` from the **14 eligible MVTec AD products** (`bottle`, `cable`, `capsule`, `carpet`, `grid`, `hazelnut`, `leather`, `metal_nut`, `pill`, `screw`, `tile`, `transistor`, `wood`, `zipper`). `toothbrush` is disabled.
  - `POST /v3/predict-auto` runs Stage 1 ResNet-50 product routing (`Phase 9D` path) and rejects contradictory requests that pass both automatic mode and a manual `product_id`. Missing `product_id` on `/v3/predict` never implies auto mode.

### Response & Explanation Contract (`Phase 9B` / `9C.1` / `9D.1`)

Each successful `v3` prediction returns:
- **Routing & Product Identity:** `product_id`, routing source (`manual` or `auto`), and unsupported-route abstention status when applicable.
- **Detection Decision:** `score` (top-1% `S1` mean), `threshold` (locked rank-58-of-59 cutoff), `signed_margin` (`score - threshold`), and `decision` (`"anomalous"` iff `score > threshold`, else `"normal"`).
- **Deterministic Explanation (`Phase 9B`):** Inspector-facing summary and technical attribution grounded in the `448×448` map and `2,008` top-scoring locations, with internal filesystem paths and bank internals stripped.
- **Heatmap Overlay:** Base64-encoded / structured `448×448` localization visualization.
- **Defect Typing:** `typing_status = "not_run"` (frozen research policy).

---

## 3. Bounded GPU Queueing & Billing Safety

- **Single GPU Owner:** Backend runs with `--workers 1` so only one process owns the GPU model and 4-product `S0_58` bank cache.
- **Bounded Queue:** Allows **1 active inference** and at most **2 waiting jobs**. Excess requests are rejected immediately (`503` with `Retry-After`).
- **Cancellation Safety:** Disconnecting while queued removes the job before inference; disconnecting during active GPU work retains slot ownership until completion.
- **Zero Net Charge on Failure/Abstention:** Disabled endpoints, invalid uploads, busy rejections, worker failures, and unsupported-route abstentions incur zero net credit charge.

See [backend/README.md](../backend/README.md) and [sdk/python/README.md](../sdk/python/README.md) for client usage.
