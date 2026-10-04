"""Stripe client service for Checkout Session creation and webhook signature verification."""

import logging
import os
import uuid
from typing import Any, Dict, Optional

import stripe

from backend.app.core.billing_config import CreditPackage
from backend.app.core.config import settings

logger = logging.getLogger("adaptive_vision.stripe")


def get_stripe_api_key() -> str:
    """Retrieve and validate Stripe secret key from config/environment."""
    key = settings.STRIPE_SECRET_KEY or os.getenv("STRIPE_SECRET_KEY", "")
    if not key:
        raise ValueError("STRIPE_SECRET_KEY is not configured.")
    return key.strip()


def create_checkout_session(
    user_id: uuid.UUID,
    package: CreditPackage,
    customer_email: Optional[str] = None,
    success_url: Optional[str] = None,
    cancel_url: Optional[str] = None,
) -> stripe.checkout.Session:
    """Create a Stripe Checkout Session for purchasing a credit package.

    Args:
        user_id: The UUID of the authenticated purchasing user.
        package: The canonical CreditPackage configuration.
        customer_email: Optional email to pre-fill on the Checkout page.
        success_url: Optional override for redirection after completion.
        cancel_url: Optional override for redirection on cancellation.

    Returns:
        stripe.checkout.Session: The created Stripe Checkout Session object.
    """
    stripe.api_key = get_stripe_api_key()

    frontend_base = settings.FRONTEND_BASE_URL.rstrip("/")
    resolved_success_url = (
        success_url
        or f"{frontend_base}/account/billing?checkout=success&session_id={{CHECKOUT_SESSION_ID}}"
    )
    resolved_cancel_url = (
        cancel_url or f"{frontend_base}/account/billing?checkout=canceled"
    )

    metadata: Dict[str, str] = {
        "user_id": str(user_id),
        "package_id": package.package_id,
        "credits": str(package.credit_amount),
    }

    session_params: Dict[str, Any] = {
        "mode": "payment",
        "payment_method_types": ["card"],
        "line_items": [
            {
                "price_data": {
                    "currency": package.currency.lower(),
                    "unit_amount": package.price_cents,
                    "product_data": {
                        "name": f"Adaptive Vision - {package.name}",
                        "description": package.description
                        or f"{package.credit_amount} inspection credits",
                    },
                },
                "quantity": 1,
            }
        ],
        "metadata": metadata,
        "success_url": resolved_success_url,
        "cancel_url": resolved_cancel_url,
    }

    if customer_email:
        session_params["customer_email"] = customer_email

    logger.info(
        f"Creating Stripe Checkout Session for user={user_id}, package={package.package_id}, amount={package.price_cents} cents"
    )
    return stripe.checkout.Session.create(**session_params)


def construct_webhook_event(
    payload: bytes,
    sig_header: str,
    webhook_secret: Optional[str] = None,
) -> stripe.Event:
    """Verify and construct a Stripe Event from raw request body bytes and signature header.

    Args:
        payload: The raw HTTP request body bytes (NOT parsed JSON).
        sig_header: The 'Stripe-Signature' HTTP header string.
        webhook_secret: The endpoint secret (defaults to STRIPE_WEBHOOK_SECRET).

    Returns:
        stripe.Event: The verified Stripe Event.

    Raises:
        stripe.error.SignatureVerificationError: If the signature is invalid.
        ValueError: If payload or header is malformed.
    """
    secret = (
        webhook_secret
        or settings.STRIPE_WEBHOOK_SECRET
        or os.getenv("STRIPE_WEBHOOK_SECRET", "")
    )
    if not secret:
        raise ValueError("STRIPE_WEBHOOK_SECRET is not configured.")

    stripe.api_key = get_stripe_api_key()
    return stripe.Webhook.construct_event(
        payload=payload,
        sig_header=sig_header,
        secret=secret,
    )
