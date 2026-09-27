"""Admin-only routes for user management and credit ledger adjustments."""

import uuid
from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.core.deps import require_admin
from backend.app.db.models import CreditTransaction, CreditTransactionType, User
from backend.app.db.session import get_db

router = APIRouter(prefix="/admin", tags=["admin"], dependencies=[Depends(require_admin)])


class CreditAdjustmentRequest(BaseModel):
    amount: int = Field(
        ...,
        description="Signed integer: positive to add credits, negative to deduct",
    )
    reference: Optional[str] = Field(
        default="Admin manual adjustment",
        description="Optional reason or audit reference",
    )


class AdminUserItem(BaseModel):
    id: uuid.UUID
    email: str
    role: str
    email_verified: bool
    created_at: str
    credit_balance: int


@router.get("/users", response_model=List[AdminUserItem])
async def list_users(
    db: AsyncSession = Depends(get_db),
):
    """List all registered users along with their derived credit balance from the ledger."""
    # Group by user and sum ledger amounts
    stmt = (
        select(
            User,
            func.coalesce(func.sum(CreditTransaction.amount), 0).label("credit_balance"),
        )
        .outerjoin(CreditTransaction, User.id == CreditTransaction.user_id)
        .group_by(User.id)
        .order_by(User.created_at.asc())
    )
    result = await db.execute(stmt)
    rows = result.all()

    users_list = []
    for user_obj, balance in rows:
        users_list.append(
            AdminUserItem(
                id=user_obj.id,
                email=user_obj.email,
                role=user_obj.role.value,
                email_verified=user_obj.email_verified,
                created_at=user_obj.created_at.isoformat(),
                credit_balance=int(balance),
            )
        )
    return users_list


@router.post("/users/{user_id}/credits")
async def adjust_user_credits(
    user_id: uuid.UUID,
    data: CreditAdjustmentRequest,
    db: AsyncSession = Depends(get_db),
):
    """Record an admin credit adjustment in the transaction ledger."""
    # Verify user exists
    stmt_user = select(User).where(User.id == user_id)
    user_result = await db.execute(stmt_user)
    user = user_result.scalar_one_or_none()
    if not user:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"User with ID {user_id} not found",
        )

    # Insert transaction
    transaction = CreditTransaction(
        user_id=user.id,
        amount=data.amount,
        type=CreditTransactionType.ADMIN_ADJUSTMENT,
        reference=data.reference or "Admin manual adjustment",
    )
    db.add(transaction)
    await db.commit()

    # Calculate new derived balance
    stmt_bal = select(func.coalesce(func.sum(CreditTransaction.amount), 0)).where(
        CreditTransaction.user_id == user.id
    )
    new_balance = (await db.execute(stmt_bal)).scalar_one()

    return {
        "message": "Credit adjustment recorded successfully",
        "user_id": str(user.id),
        "email": user.email,
        "adjusted_amount": data.amount,
        "new_balance": int(new_balance),
        "reference": transaction.reference,
    }
