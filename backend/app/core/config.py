"""Core configuration and settings management."""

from pathlib import Path
from typing import Optional
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(".env", "../.env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Server Configuration
    BACKEND_HOST: str = "0.0.0.0"
    BACKEND_PORT: int = 8000
    ENVIRONMENT: str = "development"

    # Database Configuration (PostgreSQL + asyncpg)
    DATABASE_URL: str = (
        "postgresql+asyncpg://adaptive_vision_user:placeholder@localhost:5432/adaptive_vision_db"
    )

    # Session & Security
    SESSION_COOKIE_NAME: str = "session_token"
    SESSION_MAX_AGE_SECONDS: int = 7 * 24 * 3600  # 7 days
    CSRF_HEADER_NAME: str = "X-CSRF-Token"

    # Rate Limiting for Auth
    LOGIN_RATE_LIMIT_WINDOW_SECONDS: int = 300  # 5 minutes
    LOGIN_RATE_LIMIT_MAX_ATTEMPTS: int = 5

    # Dataset & ML Options
    PRODUCT_CATEGORY: str = "bottle"
    MVTEC_AD_ROOT: Optional[str] = None
    MVTEC_AD2_ROOT: Optional[str] = None
    GEMINI_API_KEY: Optional[str] = None
    DECISION_THRESHOLD: float = 0.617
    GEMINI_TIMEOUT_SECONDS: float = 12.0

    # Credit & Usage Metering
    PREDICT_CREDIT_COST: int = 1
    REASONING_CREDIT_COST: int = 1

    # Opt-in v3 S0_58 endpoint (disabled by default)
    ENABLE_V3_PREDICT: bool = False
    ENABLE_V3_AUTO_ROUTE: bool = False
    V3_MAX_UPLOAD_BYTES: int = 10 * 1024 * 1024
    V3_MAX_IMAGE_WIDTH: int = 4096
    V3_MAX_IMAGE_HEIGHT: int = 4096
    V3_MAX_IMAGE_PIXELS: int = 4096 * 4096
    V3_MAX_IMAGE_FRAMES: int = 1
    V3_MAX_WAITING_JOBS: int = 2
    V3_RETRY_AFTER_SECONDS: int = 5
    V3_GPU_LOCK_PATH: Optional[str] = None
    V3_MAX_RESIDENT_BANKS: int = 4

    # Email Service (Resend)
    RESEND_API_KEY: Optional[str] = None
    RESEND_FROM_ADDRESS: str = "Adaptive Vision Defect Detection <noreply@gokulp.online>"
    RESEND_SANDBOX_FROM_ADDRESS: str = "onboarding@resend.dev"
    # Frontend & CORS
    FRONTEND_BASE_URL: str = "http://localhost:3000"
    FRONTEND_ORIGIN: str = "http://localhost:3000"
    EMAIL_RESEND_RATE_LIMIT_MAX_ATTEMPTS: int = 3
    EMAIL_RESEND_RATE_LIMIT_WINDOW_SECONDS: int = 3600  # 1 hour

    # Payments & Billing (Stripe)
    STRIPE_SECRET_KEY: Optional[str] = None
    STRIPE_WEBHOOK_SECRET: Optional[str] = None


settings = Settings()
