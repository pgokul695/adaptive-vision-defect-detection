"""Billing routes: package listings, hosted Stripe Checkout sessions, and webhook processing."""

import logging
import uuid
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
import stripe

from backend.app.core.billing_config import CreditPackage, get_credit_package, list_credit_packages
from backend.app.core.deps import get_current_user
from backend.app.db.models import CreditTransaction, CreditTransactionType, User
from backend.app.db.session import get_db
from backend.app.services.stripe_client import (
    construct_webhook_event,
    create_checkout_session,
    get_stripe_api_key,
)

logger = logging.getLogger("adaptive_vision.billing")

router = APIRouter(prefix="/billing", tags=["billing"])


# --- Schemas ---

class CreditPackageResponse(BaseModel):
    """Credit package information for pricing tables and checkout selection."""
    package_id: str
    name: str
    credit_amount: int
    price_cents: int
    currency: str
    description: str
    price_display: str


class CreateCheckoutSessionRequest(BaseModel):
    """Request payload to initiate a hosted Stripe Checkout Session."""
    package_id: str = Field(
        ...,
        description="Canonical ID of the credit package (e.g., 'starter', 'standard', 'bulk')",
        json_schema_extra={"example": "starter"},
    )


class CreateCheckoutSessionResponse(BaseModel):
    """Response containing the hosted Stripe Checkout URL and session ID."""
    checkout_url: str
    session_id: str
    package_id: str
    credit_amount: int


# --- Endpoints ---

@router.get("/packages", response_model=List[CreditPackageResponse])
async def get_packages() -> List[CreditPackageResponse]:
    """Public endpoint returning all available credit packages for purchase."""
    packages = list_credit_packages()
    return [CreditPackageResponse(**pkg.to_dict()) for pkg in packages]


@router.post("/checkout-session", response_model=CreateCheckoutSessionResponse)
async def create_billing_checkout_session(
    payload: CreateCheckoutSessionRequest,
    current_user: User = Depends(get_current_user),
) -> CreateCheckoutSessionResponse:
    """Create a hosted Stripe Checkout Session for purchasing a credit package.
    
    Session-authenticated. Validates that the requested package exists,
    builds the session with user and package metadata, and returns the Stripe hosted URL.
    """
    package = get_credit_package(payload.package_id)
    if not package:
        valid_ids = [p.package_id for p in list_credit_packages()]
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid package_id '{payload.package_id}'. Valid options: {', '.join(valid_ids)}",
        )

    try:
        session = create_checkout_session(
            user_id=current_user.id,
            package=package,
            customer_email=current_user.email,
        )
    except Exception as exc:
        logger.error(f"Failed to create Stripe Checkout session for user {current_user.id}: {exc}")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Failed to initiate Stripe Checkout session. Please try again.",
        )

    return CreateCheckoutSessionResponse(
        checkout_url=session.url or "",
        session_id=session.id,
        package_id=package.package_id,
        credit_amount=package.credit_amount,
    )


@router.post("/webhook")
async def stripe_webhook(
    request: Request,
    db: AsyncSession = Depends(get_db),
) -> Dict[str, Any]:
    """Stripe webhook receiver endpoint.
    
    No session or API key authentication. Authenticity is verified strictly via
    Stripe-Signature header and raw request body bytes.
    
    Handles:
    - checkout.session.completed: Idempotently grants package credit amount to user.
    - charge.refunded: Attempts to resolve and deduct matching refund credits.
    - All other events: Explicitly ignored with HTTP 200.
    """
    raw_payload = await request.body()
    sig_header = (
        request.headers.get("stripe-signature")
        or request.headers.get("Stripe-Signature")
    )

    if not sig_header:
        logger.warning("Stripe webhook received without Stripe-Signature header")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Missing Stripe-Signature header",
        )

    try:
        event = construct_webhook_event(raw_payload, sig_header)
    except (ValueError, stripe.error.SignatureVerificationError) as exc:
        logger.warning(f"Stripe webhook signature verification failed: {exc}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Webhook signature verification failed: {str(exc)}",
        )

    if hasattr(event, "to_dict"):
        event_dict = event.to_dict()
    elif isinstance(event, dict):
        event_dict = event
    else:
        event_dict = dict(event)

    event_type = event_dict.get("type", "")
    data_raw = event_dict.get("data", {}).get("object", {})
    if hasattr(data_raw, "to_dict"):
        data_object = data_raw.to_dict()
    elif isinstance(data_raw, dict):
        data_object = data_raw
    else:
        data_object = dict(data_raw)

    logger.info(f"Received verified Stripe webhook event: {event_type}")

    # 1. Handle checkout.session.completed
    if event_type == "checkout.session.completed":
        session_id = data_object.get("id")
        metadata = data_object.get("metadata") or {}
        if hasattr(metadata, "to_dict"):
            metadata = metadata.to_dict()

        if not session_id:
            logger.error("checkout.session.completed event missing session ID")
            return {"status": "ignored", "reason": "missing session id"}

        user_id_str = metadata.get("user_id") if isinstance(metadata, dict) else None
        package_id = metadata.get("package_id") if isinstance(metadata, dict) else None

        if not user_id_str or not package_id:
            logger.warning(
                f"checkout.session.completed event {session_id} missing user_id or package_id in metadata: {metadata}"
            )
            return {"status": "ignored", "reason": "missing required metadata"}

        package = get_credit_package(package_id)
        if not package:
            logger.warning(
                f"checkout.session.completed {session_id} references unknown package_id '{package_id}'"
            )
            return {"status": "ignored", "reason": f"unknown package_id {package_id}"}

        try:
            user_id = uuid.UUID(user_id_str)
        except ValueError:
            logger.warning(f"Invalid UUID user_id '{user_id_str}' in session {session_id}")
            return {"status": "ignored", "reason": "invalid user_id"}

        user = await db.get(User, user_id)
        if not user:
            logger.warning(f"User {user_id} not found in database for session {session_id}")
            return {"status": "ignored", "reason": "user not found"}

        # Application-level idempotency check: check for existing purchase with this session ID
        stmt = select(CreditTransaction).where(
            CreditTransaction.reference == session_id,
            CreditTransaction.type == CreditTransactionType.PURCHASE,
        )
        existing_tx = (await db.execute(stmt)).scalar_one_or_none()
        if existing_tx:
            logger.info(
                f"Idempotent skip: session {session_id} already granted {existing_tx.amount} credits (tx={existing_tx.id})"
            )
            return {
                "status": "success",
                "message": "Already processed",
                "transaction_id": str(existing_tx.id),
                "credits": existing_tx.amount,
            }

        # Grant credit amount from canonical package config (never client-supplied)
        purchase_tx = CreditTransaction(
            user_id=user.id,
            amount=package.credit_amount,
            type=CreditTransactionType.PURCHASE,
            reference=session_id,
        )
        db.add(purchase_tx)

        try:
            await db.commit()
            await db.refresh(purchase_tx)
        except IntegrityError:
            # Race condition defense-in-depth: caught by partial unique index
            await db.rollback()
            logger.info(
                f"Concurrent duplicate checkout session {session_id} caught by unique constraint. Idempotent no-op."
            )
            return {
                "status": "success",
                "message": "Already processed (concurrent)",
            }

        logger.info(
            f"Granted {package.credit_amount} credits to user {user.id} ({user.email}) for session {session_id} (tx={purchase_tx.id})"
        )
        return {
            "status": "success",
            "granted_credits": package.credit_amount,
            "transaction_id": str(purchase_tx.id),
        }

    # 2. Handle charge.refunded
    elif event_type == "charge.refunded":
        charge_id = data_object.get("id")
        payment_intent_id = data_object.get("payment_intent")
        refund_reference = f"refund_{charge_id}" if charge_id else None

        logger.info(f"Processing charge.refunded: charge_id={charge_id}, payment_intent={payment_intent_id}")

        matched_session_id: Optional[str] = None

        # Attempt to resolve the original checkout session via Stripe API if payment_intent exists
        if payment_intent_id:
            try:
                stripe.api_key = get_stripe_api_key()
                sessions = stripe.checkout.Session.list(payment_intent=payment_intent_id, limit=1)
                if sessions and sessions.data:
                    matched_session_id = sessions.data[0].id
                    logger.info(f"Resolved payment_intent {payment_intent_id} to checkout session {matched_session_id}")
            except Exception as e:
                logger.warning(f"Could not retrieve checkout session for payment_intent {payment_intent_id}: {e}")

        # Check database for original purchase transaction
        original_tx: Optional[CreditTransaction] = None
        if matched_session_id:
            stmt = select(CreditTransaction).where(
                CreditTransaction.reference == matched_session_id,
                CreditTransaction.type == CreditTransactionType.PURCHASE,
            )
            original_tx = (await db.execute(stmt)).scalar_one_or_none()

        if not original_tx and charge_id:
            # Fallback: check if reference stored charge_id
            stmt = select(CreditTransaction).where(
                CreditTransaction.reference == charge_id,
                CreditTransaction.type == CreditTransactionType.PURCHASE,
            )
            original_tx = (await db.execute(stmt)).scalar_one_or_none()

        if not original_tx:
            logger.warning(
                f"Could not resolve prior purchase for refunded charge {charge_id} (payment_intent={payment_intent_id}); skipping refund deduction."
            )
            return {"status": "skipped", "reason": "unmatched charge refund"}

        # Idempotency check for refund
        stmt_refund = select(CreditTransaction).where(
            CreditTransaction.reference == refund_reference,
            CreditTransaction.type == CreditTransactionType.REFUND,
        )
        existing_refund = (await db.execute(stmt_refund)).scalar_one_or_none()
        if existing_refund:
            logger.info(f"Refund {refund_reference} already processed (tx={existing_refund.id}). Idempotent no-op.")
            return {"status": "success", "message": "Refund already processed"}

        # Insert negative credit transaction matching the original purchase
        deduct_amount = -abs(original_tx.amount)
        refund_tx = CreditTransaction(
            user_id=original_tx.user_id,
            amount=deduct_amount,
            type=CreditTransactionType.REFUND,
            reference=refund_reference,
        )
        db.add(refund_tx)
        await db.commit()
        await db.refresh(refund_tx)

        logger.info(
            f"Deducted {abs(deduct_amount)} credits from user {original_tx.user_id} due to refund for charge {charge_id} (tx={refund_tx.id})"
        )
        return {
            "status": "success",
            "deducted_credits": abs(deduct_amount),
            "transaction_id": str(refund_tx.id),
        }

    # 3. Explicitly ignore all other event types
    else:
        logger.info(f"Ignoring unhandled Stripe event type: '{event_type}'. Returning HTTP 200.")
        return {"status": "ignored", "event_type": event_type}
