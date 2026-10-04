# Self-Hosting Deployment: DefectLens (Adaptive Vision Defect Detection)

This directory contains systemd service definitions and process runners for self-hosting DefectLens behind a Cloudflare Tunnel.

## Architecture & Ports
- **Backend API**: `127.0.0.1:4018` (Public hostname: `https://defectlens-api.gokulp.online`)
- **Frontend Dashboard**: `127.0.0.1:4017` (Public hostname: `https://defectlens.gokulp.online`)
- Both services are bound strictly to `127.0.0.1` so they are accessible only via the local `cloudflared` tunnel ingress.

## Critical Worker Constraint
- **MANDATORY**: The backend runs with **EXACTLY 1 worker** (`--workers 1`).
- The multi-scale fusion vision model (~55M parameters across ResNet50 + Swin-T + Linear SVM subclassifier) is loaded into GPU/shared memory once at startup.
- All real inference requests are serialized behind an in-process threading lock (`models._lock` in `backend/app/services/inference_service.py`).
- Spawning multiple workers would cause CUDA out-of-memory (OOM) on 4GB VRAM GPUs and break the in-process lock, creating concurrency conflicts.

## Installation into System Systemd
To install the systemd units system-wide:
```bash
sudo cp deploy/systemd/*.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now avdd-backend avdd-frontend
```

To manage the services:
```bash
sudo systemctl status avdd-backend avdd-frontend
sudo systemctl restart avdd-backend avdd-frontend
journalctl -u avdd-backend -f
journalctl -u avdd-frontend -f
```

## User Systemd Setup (Non-root)
Units can also run as user services:
```bash
systemctl --user enable --now avdd-backend avdd-frontend
systemctl --user status avdd-backend avdd-frontend
```
