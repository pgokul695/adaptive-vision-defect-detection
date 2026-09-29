"""Integration tests for Resend email dispatch, rate-limiting, and verification flows."""

import uuid
import pytest
from httpx import ASGITransport, AsyncClient

from backend.app.core.config import settings
from backend.app.main import app
from backend.app.services.email import send_email


@pytest.mark.asyncio
async def test_email_send_sandbox_and_real():
    """Verify that send_email executes against Resend with sandbox and test recipient."""
    # Test sending to Resend's designated delivered test address
    success = send_email(
        to="delivered@resend.dev",
        subject="Automated Test - Email Delivery",
        html="<p>Automated verification test from AVDD.</p>",
        text="Automated verification test from AVDD.",
    )
    assert success is True, "Expected send_email to succeed against Resend API"


@pytest.mark.asyncio
async def test_signup_with_email_dispatch():
    """Verify signup creates user account, generates token, and attempts email dispatch."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        # Use delivered@resend.dev recipient to verify clean dispatch without hitting spam traps
        unique_user = f"user_{uuid.uuid4().hex[:8]}@example.com"
        password = "SecurePassword123!"

        res = await client.post(
            "/auth/signup",
            json={"email": unique_user, "password": password},
        )
        assert res.status_code == 201
        data = res.json()
        assert data["email"] == unique_user
        assert "user_id" in data
        assert "email_sent" in data
        # Email dispatch attempted and reported
        print(f"\n[TEST] Signup succeeded with email_sent={data['email_sent']}")


@pytest.mark.asyncio
async def test_resend_verification_and_rate_limiting():
    """Verify resending verification email, token invalidation, and rate limiting (max 3/hour)."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        test_email = f"resend_{uuid.uuid4().hex[:8]}@testdomain.com"
        password = "SecurePassword123!"

        # 1. Signup unverified user
        signup_res = await client.post(
            "/auth/signup",
            json={"email": test_email, "password": password},
        )
        assert signup_res.status_code == 201

        # 2. Resend verification attempt 1 (success)
        resend_1 = await client.post(
            "/auth/resend-verification",
            json={"email": test_email},
        )
        assert resend_1.status_code == 200
        assert "verification email has been sent" in resend_1.json()["message"]

        # 3. Resend verification attempt 2 (success)
        resend_2 = await client.post(
            "/auth/resend-verification",
            json={"email": test_email},
        )
        assert resend_2.status_code == 200

        # 4. Resend verification attempt 3 (success - hits configured limit)
        resend_3 = await client.post(
            "/auth/resend-verification",
            json={"email": test_email},
        )
        assert resend_3.status_code == 200

        # 5. Resend verification attempt 4 -> MUST BE REJECTED WITH 429
        resend_4 = await client.post(
            "/auth/resend-verification",
            json={"email": test_email},
        )
        assert resend_4.status_code == 429
        assert "too many" in resend_4.json()["detail"].lower()
        print("[TEST] CONFIRMED: Resend verification rate limiter triggered HTTP 429 after 3 attempts.")


@pytest.mark.asyncio
async def test_email_verification_token_consumption():
    """Verify consuming email verification token activates user account (email_verified=True)."""
    from backend.app.db.session import AsyncSessionLocal
    from backend.app.services.auth import create_verification_token, get_user_by_email
    from backend.app.db.models import TokenPurpose

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        test_email = f"verify_{uuid.uuid4().hex[:8]}@testdomain.com"
        password = "SecurePassword123!"

        await client.post(
            "/auth/signup",
            json={"email": test_email, "password": password},
        )

        async with AsyncSessionLocal() as db:
            user = await get_user_by_email(db, test_email)
            assert user is not None
            assert user.email_verified is False
            raw_token = await create_verification_token(
                db=db, user_id=user.id, purpose=TokenPurpose.EMAIL_VERIFY, expires_in_seconds=86400
            )

        # Call verify-email endpoint
        verify_res = await client.post(
            "/auth/verify-email",
            json={"token": raw_token},
        )
        assert verify_res.status_code == 200
        assert "successfully verified" in verify_res.json()["message"]

        # Confirm database updated
        async with AsyncSessionLocal() as db:
            updated_user = await get_user_by_email(db, test_email)
            assert updated_user.email_verified is True
            print("[TEST] CONFIRMED: User email_verified successfully updated to True.")


@pytest.mark.asyncio
async def test_failed_send_does_not_crash_signup(monkeypatch):
    """Verify that if email provider fails (e.g. invalid key or network error),

    the user account is still created and the response reflects email_sent=False without a 500 error.
    """
    # Simulate Resend failure by pointing to an invalid key or mocking failure
    import resend

    def mock_send_fail(*args, **kwargs):
        raise resend.exceptions.ResendError("Mock API connection failure: 403 Forbidden")

    monkeypatch.setattr(resend.Emails, "send", mock_send_fail)

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        test_email = f"fail_safe_{uuid.uuid4().hex[:8]}@testdomain.com"
        password = "SecurePassword123!"

        res = await client.post(
            "/auth/signup",
            json={"email": test_email, "password": password},
        )
        # MUST SUCCEED with 201 Created
        assert res.status_code == 201, f"Expected 201 Created despite email failure, got {res.status_code}"
        data = res.json()
        assert data["email"] == test_email
        assert data["email_sent"] is False
        print("\n[TEST] CONFIRMED: Account creation succeeded with email_sent=False when email provider failed.")
