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


from datetime import datetime, timedelta, timezone
from pydantic import ConfigDict
from backend.app.db.models import UsageLog


class AdminEndpointBreakdown(BaseModel):
    endpoint: str
    requests: int
    credits_consumed: int


class AdminUsageSummary(BaseModel):
    total_requests_all_time: int
    total_credits_consumed_all_time: int
    total_requests_last_30_days: int
    total_credits_consumed_last_30_days: int
    breakdown_by_endpoint: List[AdminEndpointBreakdown]


class AdminUsageLogItem(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    user_id: uuid.UUID
    endpoint: str
    credits_consumed: int
    status: str
    latency_ms: float
    created_at: str
    api_key_id: Optional[uuid.UUID]


class AdminUsageResponse(BaseModel):
    summary: AdminUsageSummary
    total_logs: int
    page: int
    page_size: int
    logs: List[AdminUsageLogItem]


@router.get("/usage", response_model=AdminUsageResponse)
async def get_all_usage(
    page: int = 1,
    page_size: int = 50,
    user_id: Optional[uuid.UUID] = None,
    db: AsyncSession = Depends(get_db),
):
    """Admin-only endpoint to view system-wide usage logs and aggregate consumption metrics."""
    page = max(1, page)
    page_size = max(1, min(100, page_size))
    now = datetime.now(timezone.utc)
    thirty_days_ago = now - timedelta(days=30)

    # Base filter
    filters_all = []
    filters_30d = [UsageLog.created_at >= thirty_days_ago]
    if user_id:
        filters_all.append(UsageLog.user_id == user_id)
        filters_30d.append(UsageLog.user_id == user_id)

    # All-time aggregates
    stmt_all = select(
        func.count(UsageLog.id),
        func.coalesce(func.sum(UsageLog.credits_consumed), 0),
    )
    if filters_all:
        stmt_all = stmt_all.where(*filters_all)
    all_res = (await db.execute(stmt_all)).one()
    total_requests_all = all_res[0]
    total_credits_all = int(all_res[1])

    # 30-day aggregates
    stmt_30d = select(
        func.count(UsageLog.id),
        func.coalesce(func.sum(UsageLog.credits_consumed), 0),
    ).where(*filters_30d)
    res_30d = (await db.execute(stmt_30d)).one()
    total_requests_30d = res_30d[0]
    total_credits_30d = int(res_30d[1])

    # Endpoint breakdown
    stmt_breakdown = select(
        UsageLog.endpoint,
        func.count(UsageLog.id),
        func.coalesce(func.sum(UsageLog.credits_consumed), 0),
    )
    if filters_all:
        stmt_breakdown = stmt_breakdown.where(*filters_all)
    stmt_breakdown = stmt_breakdown.group_by(UsageLog.endpoint)
    breakdown_res = (await db.execute(stmt_breakdown)).all()

    breakdown_list = [
        AdminEndpointBreakdown(
            endpoint=row[0],
            requests=row[1],
            credits_consumed=int(row[2]),
        )
        for row in breakdown_res
    ]

    # Paginated logs
    offset = (page - 1) * page_size
    stmt_logs = select(UsageLog)
    if filters_all:
        stmt_logs = stmt_logs.where(*filters_all)
    stmt_logs = stmt_logs.order_by(UsageLog.created_at.desc()).offset(offset).limit(page_size)
    logs_res = (await db.execute(stmt_logs)).scalars().all()

    return AdminUsageResponse(
        summary=AdminUsageSummary(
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
            AdminUsageLogItem(
                id=log.id,
                user_id=log.user_id,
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

