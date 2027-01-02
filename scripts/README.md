# Utility Scripts (`scripts/`)

- `local_s058_auto_demo_server.py`: Standalone loopback FastAPI launcher (`127.0.0.1:8104`, `--workers 1`) with an isolated SQLite credit ledger (`/tmp/s058_auto_demo.db`) for local `S0_58` Auto verification without touching PostgreSQL or production `.env`.
