"""SQLAlchemy ORM models for authentication, sessions, credit ledger, and inspection logging."""

import enum
import uuid
from datetime import datetime
from typing import List, Optional

from sqlalchemy import (
    Boolean,
    DateTime,
    Enum,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    Uuid,
    func,
    text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    """Base declarative class for all SQLAlchemy models."""
    pass


class UserRole(str, enum.Enum):
    """User access control roles."""
    ADMIN = "admin"
    USER = "user"


class TokenPurpose(str, enum.Enum):
    """Purpose enumeration for verification tokens."""
    EMAIL_VERIFY = "email_verify"
    PASSWORD_RESET = "password_reset"


class CreditTransactionType(str, enum.Enum):
    """Credit ledger transaction types."""
    PURCHASE = "purchase"
    CONSUMPTION = "consumption"
    ADMIN_ADJUSTMENT = "admin_adjustment"
    REFUND = "refund"


class User(Base):
    """User account entity with role-based access control."""
    __tablename__ = "users"

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid, primary_key=True, default=uuid.uuid4
    )
    email: Mapped[str] = mapped_column(
        String(255), unique=True, index=True, nullable=False
    )
    hashed_password: Mapped[str] = mapped_column(
        String(255), nullable=False
    )
    role: Mapped[UserRole] = mapped_column(
        Enum(
            UserRole,
            name="user_role",
            native_enum=True,
            values_callable=lambda obj: [e.value for e in obj],
        ),
        default=UserRole.USER,
        nullable=False,
    )
    email_verified: Mapped[bool] = mapped_column(
        Boolean, default=False, nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    # Relationships
    sessions: Mapped[List["Session"]] = relationship(
        "Session", back_populates="user", cascade="all, delete-orphan"
    )
    verification_tokens: Mapped[List["VerificationToken"]] = relationship(
        "VerificationToken", back_populates="user", cascade="all, delete-orphan"
    )
    credit_transactions: Mapped[List["CreditTransaction"]] = relationship(
        "CreditTransaction", back_populates="user", cascade="all, delete-orphan"
    )
    api_keys: Mapped[List["APIKey"]] = relationship(
        "APIKey", back_populates="user", cascade="all, delete-orphan"
    )
    usage_logs: Mapped[List["UsageLog"]] = relationship(
        "UsageLog", back_populates="user", cascade="all, delete-orphan"
    )
    inspections: Mapped[List["Inspection"]] = relationship(
        "Inspection", back_populates="user", cascade="all, delete-orphan"
    )

    def __repr__(self) -> str:
        return f"<User id={self.id} email={self.email} role={self.role}>"


class Session(Base):
    """Active user session mapped to a hashed opaque session token."""
    __tablename__ = "sessions"

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid, primary_key=True, default=uuid.uuid4
    )
    user_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False
    )
    token_hash: Mapped[str] = mapped_column(
        String(64), unique=True, index=True, nullable=False
    )
    csrf_token: Mapped[str] = mapped_column(
        String(128), nullable=False
    )
    expires_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    # Relationships
    user: Mapped["User"] = relationship("User", back_populates="sessions")

    def __repr__(self) -> str:
        return f"<Session id={self.id} user_id={self.user_id} expires_at={self.expires_at}>"


class VerificationToken(Base):
    """Hashed one-time verification and password reset tokens."""
    __tablename__ = "verification_tokens"

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid, primary_key=True, default=uuid.uuid4
    )
    user_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False
    )
    token_hash: Mapped[str] = mapped_column(
        String(64), unique=True, index=True, nullable=False
    )
    purpose: Mapped[TokenPurpose] = mapped_column(
        Enum(
            TokenPurpose,
            name="token_purpose",
            native_enum=True,
            values_callable=lambda obj: [e.value for e in obj],
        ),
        nullable=False,
    )
    expires_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    used_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    # Relationships
    user: Mapped["User"] = relationship("User", back_populates="verification_tokens")

    def __repr__(self) -> str:
        return f"<VerificationToken id={self.id} purpose={self.purpose} used_at={self.used_at}>"


class CreditTransaction(Base):
    """Ledger table for tracking credit purchases, consumption, adjustments, and refunds."""
    __tablename__ = "credit_transactions"

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid, primary_key=True, default=uuid.uuid4
    )
    user_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False
    )
    amount: Mapped[int] = mapped_column(
        Integer, nullable=False
    )  # Signed integer: positive = credit added, negative = credit consumed
    type: Mapped[CreditTransactionType] = mapped_column(
        Enum(
            CreditTransactionType,
            name="credit_transaction_type",
            native_enum=True,
            values_callable=lambda obj: [e.value for e in obj],
        ),
        nullable=False,
    )
    reference: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    # Relationships
    user: Mapped["User"] = relationship("User", back_populates="credit_transactions")

    __table_args__ = (
        Index(
            "uq_credit_transactions_purchase_reference",
            "reference",
            unique=True,
            postgresql_where=text("type = 'purchase' AND reference IS NOT NULL"),
        ),
    )

    def __repr__(self) -> str:
        return f"<CreditTransaction id={self.id} user_id={self.user_id} amount={self.amount} type={self.type}>"


class APIKey(Base):
    """API key entity for programmatic / third-party access."""
    __tablename__ = "api_keys"

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid, primary_key=True, default=uuid.uuid4
    )
    user_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False
    )
    key_hash: Mapped[str] = mapped_column(
        String(64), unique=True, index=True, nullable=False
    )
    key_prefix: Mapped[str] = mapped_column(
        String(24), index=True, nullable=False
    )
    label: Mapped[str] = mapped_column(
        String(255), nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    last_used_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    revoked_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    # Relationships
    user: Mapped["User"] = relationship("User", back_populates="api_keys")
    usage_logs: Mapped[List["UsageLog"]] = relationship("UsageLog", back_populates="api_key")

    @property
    def is_active(self) -> bool:
        return self.revoked_at is None

    def __repr__(self) -> str:
        return f"<APIKey id={self.id} prefix={self.key_prefix} label={self.label} active={self.is_active}>"


class UsageLog(Base):
    """Usage log tracking requests, endpoints, latency, and credits consumed."""
    __tablename__ = "usage_logs"

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid, primary_key=True, default=uuid.uuid4
    )
    user_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False
    )
    api_key_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        Uuid, ForeignKey("api_keys.id", ondelete="SET NULL"), index=True, nullable=True
    )
    endpoint: Mapped[str] = mapped_column(
        String(255), index=True, nullable=False
    )
    credits_consumed: Mapped[int] = mapped_column(
        Integer, default=0, nullable=False
    )
    status: Mapped[str] = mapped_column(
        String(50), default="success", nullable=False
    )  # "success" or "error"
    latency_ms: Mapped[float] = mapped_column(
        Float, default=0.0, nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), index=True, nullable=False
    )

    # Relationships
    user: Mapped["User"] = relationship("User", back_populates="usage_logs")
    api_key: Mapped[Optional["APIKey"]] = relationship("APIKey", back_populates="usage_logs")

    def __repr__(self) -> str:
        return f"<UsageLog id={self.id} user_id={self.user_id} endpoint={self.endpoint} credits={self.credits_consumed} status={self.status}>"


from sqlalchemy.dialects.postgresql import JSONB


class Inspection(Base):
    """Persisted inspection result and diagnostic telemetry.

    NOTE: Storing compressed thumbnail and overlay images directly in Postgres (as base64 data URIs)
    is a deliberate, disclosed simplification for current system scale, avoiding early S3 / object
    storage complexity. Thumbnails are downsampled to <=300px JPEG to maintain small row footprint (< 250 KB).
    """
    __tablename__ = "inspections"

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid, primary_key=True, default=uuid.uuid4
    )
    user_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), index=True, nullable=False
    )
    decision: Mapped[str] = mapped_column(
        String(32), nullable=False  # "anomalous" or "normal"
    )
    confidence: Mapped[float] = mapped_column(
        Float, nullable=False
    )
    severity: Mapped[str] = mapped_column(
        String(32), nullable=False  # "low", "medium", "high", "critical"
    )
    defect_type: Mapped[Optional[str]] = mapped_column(
        String(64), nullable=True  # "broken_large", "broken_small", "contamination", or None
    )
    defect_confidence: Mapped[Optional[float]] = mapped_column(
        Float, nullable=True
    )
    reasoning_text: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True
    )
    reasoning_source: Mapped[Optional[str]] = mapped_column(
        String(64), nullable=True  # "gemini-3.5-flash-lite", "template_fallback", None
    )
    thumbnail: Mapped[str] = mapped_column(
        Text, nullable=False  # Base64 data URI of downscaled original (<= 300px JPEG)
    )
    anomaly_map_overlay: Mapped[str] = mapped_column(
        Text, nullable=False  # Base64 data URI of localization anomaly heatmap overlay
    )
    gradcam_overlay: Mapped[str] = mapped_column(
        Text, nullable=False  # Base64 data URI of CNN Grad-CAM explainability overlay
    )
    attention_overlay: Mapped[str] = mapped_column(
        Text, nullable=False  # Base64 data URI of ViT Attention Rollout explainability overlay
    )
    fusion_importance: Mapped[dict] = mapped_column(
        JSONB, nullable=False  # {"cnn_weight": float, "vit_weight": float}
    )
    credits_consumed: Mapped[int] = mapped_column(
        Integer, default=0, nullable=False
    )

    # Relationships
    user: Mapped["User"] = relationship("User", back_populates="inspections")

    def __repr__(self) -> str:
        return f"<Inspection id={self.id} user_id={self.user_id} decision={self.decision} defect_type={self.defect_type}>"

