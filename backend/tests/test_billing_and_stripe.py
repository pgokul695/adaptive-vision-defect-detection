"""Integration tests for Stripe billing: packages, checkout session creation,
webhook signature verification, idempotency defense, and credit ledger updates.
"""

import json
import re
import time
import uuid
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import func, select
import stripe

from backend.app.core.billing_config import CREDIT_PACKAGES, list_credit_packages
from backend.app.core.config import settings
from backend.app.db.models import CreditTransaction, CreditTransactionType, User
from backend.app.db.session import AsyncSessionLocal
from backend.app.main import app

BASE_DIR = Path(__file__).resolve().parent.parent.parent
CREDS_FILE = BASE_DIR / ".creds"


def get_user_credentials():
    text = CREDS_FILE.read_text(encoding="utf-8")
    user_m = re.search(r"Email: user@gokulp\.online\s+Password:\s*([^\s]+)", text)
    if not user_m:
        raise ValueError("Could not extract user credentials from .creds")
    return "user@gokulp.online", user_m.group(1).strip()


@pytest.mark.asyncio
async def test_get_billing_packages():
    """Test public GET /billing/packages returns canonical packages."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        res = await client.get("/billing/packages")
        assert res.status_code == 200
        packages = res.json()
        assert len(packages) == 3
        package_ids = [p["package_id"] for p in packages]
        assert package_ids == ["starter", "standard", "bulk"]

        starter = next(p for p in packages if p["package_id"] == "starter")
        assert starter["credit_amount"] == 100
        assert starter["price_cents"] == 500
        assert starter["currency"] == "usd"
        assert starter["price_display"] == "$5.00"

        standard = next(p for p in packages if p["package_id"] == "standard")
        assert standard["credit_amount"] == 500
        assert standard["price_cents"] == 2000
        assert standard["currency"] == "usd"

        bulk = next(p for p in packages if p["package_id"] == "bulk")
        assert bulk["credit_amount"] == 2000
        assert bulk["price_cents"] == 7000
        assert bulk["currency"] == "usd"


@pytest.mark.asyncio
async def test_checkout_session_creation():
    """Test POST /billing/checkout-session creates a real Stripe test session."""
    user_email, user_pw = get_user_credentials()
    transport = ASGITransport(app=app)

    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        # Unauthenticated request should fail with 401
        unauth_res = await client.post(
            "/billing/checkout-session",
            json={"package_id": "starter"},
        )
        assert unauth_res.status_code == 401

        # Login as user
        login_res = await client.post(
            "/auth/login",
            json={"email": user_email, "password": user_pw},
        )
        assert login_res.status_code == 200
        csrf_token = login_res.json()["csrf_token"]
        user_id = login_res.json()["user"]["id"]

        # Invalid package_id should return 400
        bad_pkg_res = await client.post(
            "/billing/checkout-session",
            json={"package_id": "nonexistent_pack"},
            headers={"X-CSRF-Token": csrf_token},
        )
        assert bad_pkg_res.status_code == 400

        # Valid package_id calls Stripe test API
        checkout_res = await client.post(
            "/billing/checkout-session",
            json={"package_id": "starter"},
            headers={"X-CSRF-Token": csrf_token},
        )
        assert checkout_res.status_code == 200
        data = checkout_res.json()
        assert "checkout_url" in data
        assert "session_id" in data
        assert data["package_id"] == "starter"
        assert data["credit_amount"] == 100
        assert data["session_id"].startswith("cs_test_")
        assert data["checkout_url"].startswith("https://checkout.stripe.com/")


@pytest.mark.asyncio
async def test_webhook_signature_verification_failures():
    """Test webhook rejection on missing or invalid signature."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        # Missing signature
        no_sig_res = await client.post(
            "/billing/webhook",
            content=b'{"type": "ping"}',
            headers={"Content-Type": "application/json"},
        )
        assert no_sig_res.status_code == 400
        assert "Missing Stripe-Signature" in no_sig_res.json()["detail"]

        # Invalid signature
        bad_sig_res = await client.post(
            "/billing/webhook",
            content=b'{"type": "ping"}',
            headers={
                "Content-Type": "application/json",
                "Stripe-Signature": "t=123456,v1=invalidsignature000000000000",
            },
        )
        assert bad_sig_res.status_code == 400
        assert "Webhook signature verification failed" in bad_sig_res.json()["detail"]


@pytest.mark.asyncio
async def test_webhook_checkout_completed_and_idempotency():
    """Test checkout.session.completed credit grant and verify duplicate idempotency."""
    user_email, user_pw = get_user_credentials()
    transport = ASGITransport(app=app)

    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        # Login to record initial balance
        login_res = await client.post(
            "/auth/login",
            json={"email": user_email, "password": user_pw},
        )
        assert login_res.status_code == 200
        user_id = uuid.UUID(login_res.json()["user"]["id"])

        bal_res = await client.get("/users/me/credits")
        assert bal_res.status_code == 200
        initial_balance = bal_res.json()["credit_balance"]

        # Build checkout.session.completed event for "starter" (100 credits)
        session_id = f"cs_test_{uuid.uuid4().hex}"
        event_id = f"evt_test_{uuid.uuid4().hex}"
        payload_dict = {
            "id": event_id,
            "object": "event",
            "api_version": "2024-06-20",
            "created": int(time.time()),
            "type": "checkout.session.completed",
            "data": {
                "object": {
                    "id": session_id,
                    "object": "checkout.session",
                    "mode": "payment",
                    "payment_status": "paid",
                    "status": "complete",
                    "amount_total": 500,
                    "currency": "usd",
                    "metadata": {
                        "user_id": str(user_id),
                        "package_id": "starter",
                        "credits": "100",
                    },
                }
            },
        }
        payload_bytes = json.dumps(payload_dict).encode("utf-8")

        # Generate genuine Stripe signature header using Stripe SDK helper
        webhook_secret = settings.STRIPE_WEBHOOK_SECRET
        assert webhook_secret and webhook_secret.startswith("whsec_")
        sig_header = stripe.WebhookSignature.generate_signature_header(
            payload=payload_bytes.decode("utf-8"),
            secret=webhook_secret,
        )

        # 1. First delivery of webhook
        wh_res = await client.post(
            "/billing/webhook",
            content=payload_bytes,
            headers={
                "Content-Type": "application/json",
                "Stripe-Signature": sig_header,
            },
        )
        assert wh_res.status_code == 200
        data = wh_res.json()
        assert data["status"] == "success"
        assert data["granted_credits"] == 100

        # Confirm new balance reflects exactly +100 credits
        bal_res2 = await client.get("/users/me/credits")
        assert bal_res2.status_code == 200
        new_balance = bal_res2.json()["credit_balance"]
        assert new_balance == initial_balance + 100

        # Verify ledger row in DB
        async with AsyncSessionLocal() as db:
            tx_stmt = select(CreditTransaction).where(
                CreditTransaction.reference == session_id,
                CreditTransaction.type == CreditTransactionType.PURCHASE,
            )
            txs = (await db.execute(tx_stmt)).scalars().all()
            assert len(txs) == 1
            assert txs[0].amount == 100
            assert txs[0].user_id == user_id

        # 2. Second delivery of the EXACT same event (Idempotency test)
        wh_res_dup = await client.post(
            "/billing/webhook",
            content=payload_bytes,
            headers={
                "Content-Type": "application/json",
                "Stripe-Signature": sig_header,
            },
        )
        assert wh_res_dup.status_code == 200
        dup_data = wh_res_dup.json()
        assert dup_data["status"] == "success"
        assert dup_data["message"] == "Already processed"

        # Verify balance DID NOT increase a second time
        bal_res3 = await client.get("/users/me/credits")
        assert bal_res3.status_code == 200
        assert bal_res3.json()["credit_balance"] == new_balance

        # Verify ledger still only has 1 transaction
        async with AsyncSessionLocal() as db:
            txs_after = (await db.execute(tx_stmt)).scalars().all()
            assert len(txs_after) == 1


@pytest.mark.asyncio
async def test_webhook_unhandled_event_returns_200():
    """Test that unrelated/unhandled Stripe event types return 200 without error."""
    transport = ASGITransport(app=app)
    webhook_secret = settings.STRIPE_WEBHOOK_SECRET

    payload_dict = {
        "id": f"evt_test_{uuid.uuid4().hex}",
        "object": "event",
        "api_version": "2024-06-20",
        "created": int(time.time()),
        "type": "payment_intent.created",
        "data": {
            "object": {
                "id": "pi_test_12345",
                "object": "payment_intent",
                "amount": 2000,
                "currency": "usd",
            }
        },
    }
    payload_str = json.dumps(payload_dict)
    sig_header = stripe.WebhookSignature.generate_signature_header(
        payload=payload_str,
        secret=webhook_secret,
    )

    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        res = await client.post(
            "/billing/webhook",
            content=payload_str.encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Stripe-Signature": sig_header,
            },
        )
        assert res.status_code == 200
        data = res.json()
        assert data["status"] == "ignored"
        assert data["event_type"] == "payment_intent.created"


@pytest.mark.asyncio
async def test_webhook_charge_refunded_flow():
    """Test charge.refunded handling and idempotency."""
    user_email, user_pw = get_user_credentials()
    transport = ASGITransport(app=app)
    webhook_secret = settings.STRIPE_WEBHOOK_SECRET

    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        # Login
        login_res = await client.post(
            "/auth/login",
            json={"email": user_email, "password": user_pw},
        )
        user_id = uuid.UUID(login_res.json()["user"]["id"])

        # Create a mock purchase transaction with a known reference
        charge_id = f"ch_test_{uuid.uuid4().hex}"
        async with AsyncSessionLocal() as db:
            purchase_tx = CreditTransaction(
                user_id=user_id,
                amount=500,
                type=CreditTransactionType.PURCHASE,
                reference=charge_id,
            )
            db.add(purchase_tx)
            await db.commit()

        # Send charge.refunded event matching that charge_id
        payload_dict = {
            "id": f"evt_test_{uuid.uuid4().hex}",
            "object": "event",
            "api_version": "2024-06-20",
            "created": int(time.time()),
            "type": "charge.refunded",
            "data": {
                "object": {
                    "id": charge_id,
                    "object": "charge",
                    "amount_refunded": 2000,
                    "currency": "usd",
                    "payment_intent": None,
                }
            },
        }
        payload_str = json.dumps(payload_dict)
        sig_header = stripe.WebhookSignature.generate_signature_header(
            payload=payload_str,
            secret=webhook_secret,
        )

        # 1. Process refund
        res = await client.post(
            "/billing/webhook",
            content=payload_str.encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Stripe-Signature": sig_header,
            },
        )
        assert res.status_code == 200
        data = res.json()
        assert data["status"] == "success"
        assert data["deducted_credits"] == 500

        # Check DB for negative refund transaction
        async with AsyncSessionLocal() as db:
            stmt = select(CreditTransaction).where(
                CreditTransaction.reference == f"refund_{charge_id}",
                CreditTransaction.type == CreditTransactionType.REFUND,
            )
            refund_tx = (await db.execute(stmt)).scalar_one_or_none()
            assert refund_tx is not None
            assert refund_tx.amount == -500

        # 2. Resend refund (Idempotency)
        res_dup = await client.post(
            "/billing/webhook",
            content=payload_str.encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Stripe-Signature": sig_header,
            },
        )
        assert res_dup.status_code == 200
        assert res_dup.json()["status"] == "success"
        assert res_dup.json()["message"] == "Refund already processed"

        # 3. Unresolvable charge refund should log and return 200 without crashing
        unresolvable_charge = f"ch_unknown_{uuid.uuid4().hex}"
        unres_payload = {
            "id": f"evt_test_{uuid.uuid4().hex}",
            "object": "event",
            "type": "charge.refunded",
            "data": {
                "object": {
                    "id": unresolvable_charge,
                    "object": "charge",
                    "amount_refunded": 500,
                    "payment_intent": "pi_unmatched_12345",
                }
            },
        }
        unres_str = json.dumps(unres_payload)
        unres_sig = stripe.WebhookSignature.generate_signature_header(
            payload=unres_str,
            secret=webhook_secret,
        )
        unres_res = await client.post(
            "/billing/webhook",
            content=unres_str.encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Stripe-Signature": unres_sig,
            },
        )
        assert unres_res.status_code == 200
        assert unres_res.json()["status"] == "skipped"
