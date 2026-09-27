"""User routes for authenticated profile and ledger credit balance."""

from fastapi import APIRouter, Depends
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.core.deps import get_current_user
from backend.app.db.models import CreditTransaction, User
from backend.app.db.session import get_db

router = APIRouter(prefix="/users", tags=["users"])


@router.get("/me/credits")
async def get_my_credits(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Derive and return the current user's available credit balance from the ledger."""
    stmt = select(func.coalesce(func.sum(CreditTransaction.amount), 0)).where(
        CreditTransaction.user_id == current_user.id
    )
    result = await db.execute(stmt)
    balance = result.scalar_one()

    return {
        "user_id": str(current_user.id),
        "email": current_user.email,
        "credit_balance": int(balance),
    }
