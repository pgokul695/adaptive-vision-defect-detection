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

    # Credit & Usage Metering
    PREDICT_CREDIT_COST: int = 1
    REASONING_CREDIT_COST: int = 1

    # Reserved for future prompts (Resend & Stripe)
    RESEND_API_KEY: Optional[str] = None
    STRIPE_SECRET_KEY: Optional[str] = None
    STRIPE_WEBHOOK_SECRET: Optional[str] = None


settings = Settings()
