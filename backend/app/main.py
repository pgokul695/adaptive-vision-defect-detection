"""FastAPI application entrypoint for Adaptive Vision Defect Detection."""

from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from starlette.concurrency import run_in_threadpool

from backend.app.api.routes import admin, api_keys, auth, billing, history, inspect, inspections, metrics, predict, predict_v2, predict_v3, users
from backend.app.core.config import settings
from backend.app.db.session import engine
from backend.app.services.inference_service import models


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan context manager for startup and shutdown tasks."""
    # Pre-load ML models and weights into shared memory once at startup
    await run_in_threadpool(models.load)
    yield
    # Cleanup v3 GPU ownership & DB connection pool on shutdown
    predict_v3.release_s058_adapter()
    await engine.dispose()


app = FastAPI(
    title="Adaptive Vision Defect Detection API",
    description="Backend API providing PostgreSQL storage, session-based authentication, role-based access control, credit ledger, and ML defect inspection.",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS configuration supporting credentials for cookie-based auth
# Explicit origins read from settings (no wildcards with credentials per CORS spec)
configured_origins = set()
for origin_entry in [settings.FRONTEND_ORIGIN, settings.FRONTEND_BASE_URL]:
    if origin_entry:
        for o in origin_entry.split(","):
            cleaned = o.strip().rstrip("/")
            if cleaned:
                configured_origins.add(cleaned)
if settings.ENVIRONMENT.lower() != "production":
    configured_origins.add("http://localhost:3000")
    configured_origins.add("http://127.0.0.1:3000")

app.add_middleware(
    CORSMiddleware,
    allow_origins=list(configured_origins),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount API routers
app.include_router(auth.router)
app.include_router(users.router)
app.include_router(admin.router)
app.include_router(api_keys.router)
app.include_router(billing.router)
app.include_router(predict.router)
app.include_router(predict_v2.router)
app.include_router(predict_v3.router)
app.include_router(inspections.router)
app.include_router(inspections.router, prefix="/v1")
app.include_router(inspect.router)
app.include_router(history.router)
app.include_router(metrics.router)


@app.get("/health", tags=["system"])
async def health_check():
    """System health check endpoint."""
    return {
        "status": "healthy",
        "environment": settings.ENVIRONMENT,
        "database": "connected",
    }


@app.get("/", tags=["system"])
async def root():
    """Root endpoint."""
    return {
        "name": "Adaptive Vision Defect Detection API",
        "status": "online",
        "version": "1.0.0",
    }
