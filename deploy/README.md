# Self-Hosting & Production Deployment (`deploy/`)

Production deployment configuration for **DefectLens** on Ubuntu Linux behind Cloudflare Tunnel.

## Endpoints & Ports
- **Frontend:** `https://defectlens.gokulp.tech` → `http://127.0.0.1:4017` (`avdd-frontend.service`)
- **Backend:** `https://defectlens-api.gokulp.tech` → `http://127.0.0.1:4018` (`avdd-backend.service`, `--workers 1` mandatory)
- **Cloudflare Tunnel:** `81c27ddd-2b3f-436e-b89e-e7c968c695e6` (`/etc/cloudflared/config.yml`)

## Environment & Flags
- **Backend (`.env`):** `ENVIRONMENT=production`, `FRONTEND_BASE_URL=https://defectlens.gokulp.tech`, `FRONTEND_ORIGIN=https://defectlens.gokulp.tech`, `ENABLE_V3_PREDICT=true`, `ENABLE_V3_AUTO_ROUTE=true`.
- **Frontend (`frontend/.env.production`):** `NEXT_PUBLIC_API_URL=https://defectlens-api.gokulp.tech`, `NEXT_PUBLIC_ENABLE_V3_PREVIEW=true`, `NEXT_PUBLIC_ENABLE_V3_AUTO_PREVIEW=true`.

## Build & Service Commands
```bash
# Build Next.js production bundle
cd frontend && npm run build && cd ..

# Restart user systemd services
systemctl --user restart avdd-backend avdd-frontend
systemctl --user status avdd-backend avdd-frontend

# Enable boot startup without login (linger)
sudo loginctl enable-linger gokul-p
```

## Health & Rollback
- Health check: `curl -s https://defectlens-api.gokulp.tech/health`
- To roll back `v3` to `v2` (`P0`): set `ENABLE_V3_PREDICT=false`, `ENABLE_V3_AUTO_ROUTE=false` in `.env`, set `NEXT_PUBLIC_ENABLE_V3_PREVIEW=false`, `NEXT_PUBLIC_ENABLE_V3_AUTO_PREVIEW=false` in `frontend/.env.production`, rebuild `frontend/`, and `systemctl --user restart avdd-backend avdd-frontend`.
- Full deployment & Cloudflare troubleshooting details: [docs/deployment.md](../docs/deployment.md).
