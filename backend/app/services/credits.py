"""Credit ledger management, race-safe deduction with row locking, and usage logging."""

import uuid
from typing import Optional
from fastapi import HTTPException, status
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.db.models import (
    CreditTransaction,
    CreditTransactionType,
    UsageLog,
    User,
)


class InsufficientCreditsException(HTTPException):
    """Exception raised when a user does not have enough credits for an action."""

    def __init__(self, current_balance: int, required_credits: int):
        super().__init__(
            status_code=status.HTTP_402_PAYMENT_REQUIRED,
            detail={
                "error": "insufficient_credits",
                "message": f"Insufficient credits: available {current_balance}, required {required_credits}.",
                "current_balance": current_balance,
                "required_credits": required_credits,
            },
        )
        self.current_balance = current_balance
        self.required_credits = required_credits


async def get_user_credit_balance(db: AsyncSession, user_id: uuid.UUID) -> int:
    """Calculate and return a user's current net credit balance from the ledger."""
    stmt = select(func.coalesce(func.sum(CreditTransaction.amount), 0)).where(
        CreditTransaction.user_id == user_id
    )
    result = await db.execute(stmt)
    return int(result.scalar_one())


async def consume_credits(
    db: AsyncSession,
    user_id: uuid.UUID,
    amount: int,
    endpoint: str,
    api_key_id: Optional[uuid.UUID] = None,
    latency_ms: float = 0.0,
) -> int:
    """Deduct credits in a race-safe transaction using row-level locking (SELECT ... FOR UPDATE).

    Locks the user row, verifies available balance, inserts a CONSUMPTION transaction,
    records a successful usage_logs entry, and commits atomically.
    Returns the new derived balance.
    """
    if amount < 0:
        raise ValueError("Credit consumption amount cannot be negative")

    # If cost is 0, simply record usage log without ledger row
    if amount == 0:
        current_bal = await get_user_credit_balance(db, user_id)
        usage = UsageLog(
            user_id=user_id,
            api_key_id=api_key_id,
            endpoint=endpoint,
            credits_consumed=0,
            status="success",
            latency_ms=latency_ms,
        )
        db.add(usage)
        await db.commit()
        return current_bal

    # Row-level lock on user row to guarantee race safety across concurrent requests
    user_lock_stmt = select(User).where(User.id == user_id).with_for_update()
    user_result = await db.execute(user_lock_stmt)
    user = user_result.scalar_one_or_none()
    if not user:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User not found",
        )

    # Derive current balance inside the locked transaction
    current_balance = await get_user_credit_balance(db, user_id)

    if current_balance < amount:
        raise InsufficientCreditsException(
            current_balance=current_balance,
            required_credits=amount,
        )

    # Insert consumption into credit_transactions ledger
    tx = CreditTransaction(
        user_id=user_id,
        amount=-amount,
        type=CreditTransactionType.CONSUMPTION,
        reference=f"Usage: {endpoint}",
    )
    db.add(tx)

    # Insert usage_logs record
    usage = UsageLog(
        user_id=user_id,
        api_key_id=api_key_id,
        endpoint=endpoint,
        credits_consumed=amount,
        status="success",
        latency_ms=latency_ms,
    )
    db.add(usage)

    await db.commit()
    new_balance = current_balance - amount
    return new_balance


async def log_usage_failure(
    db: AsyncSession,
    user_id: uuid.UUID,
    endpoint: str,
    api_key_id: Optional[uuid.UUID] = None,
    latency_ms: float = 0.0,
    status_label: str = "error",
) -> None:
    """Record an uncharged error event in usage_logs upon exception."""
    try:
        usage = UsageLog(
            user_id=user_id,
            api_key_id=api_key_id,
            endpoint=endpoint,
            credits_consumed=0,  # Do not charge for failed execution
            status=status_label,
            latency_ms=latency_ms,
        )
        db.add(usage)
        await db.commit()
    except Exception as exc:
        # Prevent secondary logging errors from masking the primary exception
        print(f"[USAGE LOG ERROR] Failed to record usage failure: {exc}")
