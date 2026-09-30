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
