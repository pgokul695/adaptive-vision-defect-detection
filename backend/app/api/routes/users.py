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


import uuid
from datetime import datetime, timedelta, timezone
from typing import List, Optional
from pydantic import BaseModel, ConfigDict, Field
from backend.app.db.models import UsageLog


class EndpointBreakdown(BaseModel):
    endpoint: str
    requests: int
    credits_consumed: int


class UsageSummary(BaseModel):
    total_requests_all_time: int
    total_credits_consumed_all_time: int
    total_requests_last_30_days: int
    total_credits_consumed_last_30_days: int
    breakdown_by_endpoint: List[EndpointBreakdown]


class UsageLogItem(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    endpoint: str
    credits_consumed: int
    status: str
    latency_ms: float
    created_at: str
    api_key_id: Optional[uuid.UUID]


class UserUsageResponse(BaseModel):
    summary: UsageSummary
    total_logs: int
    page: int
    page_size: int
    logs: List[UsageLogItem]


@router.get("/me/usage", response_model=UserUsageResponse)
async def get_my_usage(
    page: int = 1,
    page_size: int = 50,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Retrieve paginated usage logs and aggregate consumption metrics for current user."""
    page = max(1, page)
    page_size = max(1, min(100, page_size))
    now = datetime.now(timezone.utc)
    thirty_days_ago = now - timedelta(days=30)

    # All-time aggregates
    stmt_all = select(
        func.count(UsageLog.id),
        func.coalesce(func.sum(UsageLog.credits_consumed), 0),
    ).where(UsageLog.user_id == current_user.id)
    all_res = (await db.execute(stmt_all)).one()
    total_requests_all = all_res[0]
    total_credits_all = int(all_res[1])

    # 30-day aggregates
    stmt_30d = select(
        func.count(UsageLog.id),
        func.coalesce(func.sum(UsageLog.credits_consumed), 0),
    ).where(
        UsageLog.user_id == current_user.id,
        UsageLog.created_at >= thirty_days_ago,
    )
    res_30d = (await db.execute(stmt_30d)).one()
    total_requests_30d = res_30d[0]
    total_credits_30d = int(res_30d[1])

    # Endpoint breakdown
    stmt_breakdown = (
        select(
            UsageLog.endpoint,
            func.count(UsageLog.id),
            func.coalesce(func.sum(UsageLog.credits_consumed), 0),
        )
        .where(UsageLog.user_id == current_user.id)
        .group_by(UsageLog.endpoint)
    )
    breakdown_res = (await db.execute(stmt_breakdown)).all()
    breakdown_list = [
        EndpointBreakdown(
            endpoint=row[0],
            requests=row[1],
            credits_consumed=int(row[2]),
        )
        for row in breakdown_res
    ]

    # Paginated logs
    offset = (page - 1) * page_size
    stmt_logs = (
        select(UsageLog)
        .where(UsageLog.user_id == current_user.id)
        .order_by(UsageLog.created_at.desc())
        .offset(offset)
        .limit(page_size)
    )
    logs_res = (await db.execute(stmt_logs)).scalars().all()

    return UserUsageResponse(
        summary=UsageSummary(
            total_requests_all_time=total_requests_all,
            total_credits_consumed_all_time=total_credits_all,
            total_requests_last_30_days=total_requests_30d,
            total_credits_consumed_last_30_days=total_credits_30d,
            breakdown_by_endpoint=breakdown_list,
        ),
        total_logs=total_requests_all,
        page=page,
        page_size=page_size,
        logs=[
            UsageLogItem(
                id=log.id,
                endpoint=log.endpoint,
                credits_consumed=log.credits_consumed,
                status=log.status,
                latency_ms=log.latency_ms,
                created_at=log.created_at.isoformat(),
                api_key_id=log.api_key_id,
            )
            for log in logs_res
        ],
    )


class CreditTransactionItem(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    amount: int
    type: str
    reference: Optional[str] = None
    created_at: str


class UserCreditTransactionsResponse(BaseModel):
    items: List[CreditTransactionItem]
    total: int
    page: int
    page_size: int
    total_pages: int


@router.get("/me/credit-transactions", response_model=UserCreditTransactionsResponse)
async def get_my_credit_transactions(
    page: int = 1,
    page_size: int = 20,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Retrieve paginated ledger transaction history for current user, newest first."""
    page = max(1, page)
    page_size = max(1, min(100, page_size))

    count_stmt = select(func.count(CreditTransaction.id)).where(
        CreditTransaction.user_id == current_user.id
    )
    total_res = await db.execute(count_stmt)
    total = int(total_res.scalar_one() or 0)
    total_pages = max(1, (total + page_size - 1) // page_size) if total > 0 else 1
    offset = (page - 1) * page_size

    stmt = (
        select(CreditTransaction)
        .where(CreditTransaction.user_id == current_user.id)
        .order_by(CreditTransaction.created_at.desc())
        .offset(offset)
        .limit(page_size)
    )
    res = await db.execute(stmt)
    transactions = res.scalars().all()

    items = [
        CreditTransactionItem(
            id=tx.id,
            amount=tx.amount,
            type=tx.type.value if hasattr(tx.type, "value") else str(tx.type),
            reference=tx.reference,
            created_at=tx.created_at.isoformat(),
        )
        for tx in transactions
    ]

    return UserCreditTransactionsResponse(
        items=items,
        total=total,
        page=page,
        page_size=page_size,
        total_pages=total_pages,
    )


