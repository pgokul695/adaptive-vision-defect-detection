# Deployment Guide

This guide documents the live **DefectLens v3** production deployment and how to self-host the stack locally or behind a reverse tunnel.

---

## 1. Live Production Architecture (`gokulp.tech`)

| Service | Public URL | Local Bind | Role |
| :--- | :--- | :--- | :--- |
| **Frontend (Next.js)** | `https://defectlens.gokulp.tech` | `127.0.0.1:4017` | DefectLens `v3` Auto UI (`v2` fallback) |
| **Backend (FastAPI)** | `https://defectlens-api.gokulp.tech` | `127.0.0.1:4018` | `--workers 1` GPU inference (`v3` + `v2` + `v1`) |
| **Ingress Tunnel** | Cloudflare Tunnel (`81c27ddd-2b3f-436e-b89e-e7c968c695e6`) | `/etc/cloudflared/config.yml` | TLS termination & public routing |

---

## 2. Required Production Flags

In production, all four `v3` preview flags are enabled so users land on **DefectLens v3 Auto** while retaining manual product correction and `v2` fallback:

```bash
# Backend (.env / systemd / launch script)
ENABLE_V3_S058_ENDPOINT=true
ENABLE_V3_S058_AUTO_ENDPOINT=true

# Frontend (.env.production / build-time)
NEXT_PUBLIC_ENABLE_V3_PREVIEW=true
NEXT_PUBLIC_ENABLE_V3_AUTO_PREVIEW=true
```

> **Important:** In repository source defaults, all four flags remain `false` (flags-off default preserves `v2` / `P0`).

---

## 3. Worker & Process Rules

1. **Always run Uvicorn with `--workers 1`:**
   ```bash
   uvicorn backend.app.main:app --host 127.0.0.1 --port 4018 --workers 1
   ```
   Multiple workers would load duplicate GPU models and bypass the in-process bounded queue (`1` active + `2` waiting) and 4-product LRU bank cache.
2. **Verify health before exposing traffic:**
   ```bash
   curl -sSf http://127.0.0.1:4018/health
   curl -sSf https://defectlens-api.gokulp.tech/health
   curl -sSI https://defectlens.gokulp.tech
   ```

See [deploy/README.md](../deploy/README.md) for service scripts, boot cron/systemd details, and rollback steps.
