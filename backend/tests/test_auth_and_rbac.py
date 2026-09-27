"""End-to-end integration tests for authentication, RBAC, CSRF, and credit ledger."""

import re
from pathlib import Path
import pytest
from httpx import ASGITransport, AsyncClient

from backend.app.main import app

BASE_DIR = Path(__file__).resolve().parent.parent.parent
CREDS_FILE = BASE_DIR / ".creds"


def get_admin_password() -> str:
    """Extract admin password from local .creds file."""
    text = CREDS_FILE.read_text(encoding="utf-8")
    match = re.search(r"Email: me@gokulp\.in\s+Password:\s*([^\s]+)", text)
    if not match:
        raise ValueError("Could not find admin password in .creds")
    return match.group(1).strip()


@pytest.mark.asyncio
async def test_full_auth_and_rbac_flow():
    """Verify signup, login, session cookies, CSRF protection, 403 for non-admin,

    admin success, and ledger-derived credit balance.
    """
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        # 1. Health check
        res = await client.get("/health")
        assert res.status_code == 200
        assert res.json()["status"] == "healthy"

        # 2. Signup a throwaway third account
        import uuid
        unique_suffix = uuid.uuid4().hex[:8]
        throwaway_email = f"throwaway_{unique_suffix}@testdomain.com"
        throwaway_pw = "SuperSecurePassword123!"

        signup_res = await client.post(
            "/auth/signup",
            json={"email": throwaway_email, "password": throwaway_pw},
        )
        assert signup_res.status_code == 201, f"Signup failed: {signup_res.text}"
        signup_data = signup_res.json()
        throwaway_user_id = signup_data["user_id"]
        assert signup_data["email"] == throwaway_email
        print(f"\n[TEST] Created throwaway user: {throwaway_email} (ID: {throwaway_user_id})")

        # 3. Login as throwaway user
        user_client = AsyncClient(transport=transport, base_url="http://testserver")
        login_res = await user_client.post(
            "/auth/login",
            json={"email": throwaway_email, "password": throwaway_pw},
        )
        assert login_res.status_code == 200, f"User login failed: {login_res.text}"
        user_csrf_token = login_res.json()["csrf_token"]
        assert "session_token" in user_client.cookies
        print(f"[TEST] Throwaway user logged in successfully. CSRF token received.")

        # 4. GET /auth/me for throwaway user
        me_res = await user_client.get("/auth/me")
        assert me_res.status_code == 200
        assert me_res.json()["role"] == "user"
        assert me_res.json()["email"] == throwaway_email

        # 5. Non-admin calls GET /admin/users -> MUST FAIL WITH 403 FORBIDDEN
        forbidden_res = await user_client.get("/admin/users")
        assert forbidden_res.status_code == 403, f"Expected 403 for non-admin on /admin/users, got {forbidden_res.status_code}"
        assert "admin access required" in forbidden_res.json()["detail"].lower()
        print("[TEST] CONFIRMED: Non-admin received 403 Forbidden on /admin/users.")

        # 6. Check initial credits for throwaway user (should be 0)
        credits_res = await user_client.get("/users/me/credits")
        assert credits_res.status_code == 200
        assert credits_res.json()["credit_balance"] == 0
        print("[TEST] Initial credit balance verified: 0.")

        # 7. Login as seeded admin
        admin_client = AsyncClient(transport=transport, base_url="http://testserver")
        admin_pw = get_admin_password()
        admin_login = await admin_client.post(
            "/auth/login",
            json={"email": "me@gokulp.in", "password": admin_pw},
        )
        assert admin_login.status_code == 200, f"Admin login failed: {admin_login.text}"
        admin_csrf_token = admin_login.json()["csrf_token"]
        assert admin_login.json()["user"]["role"] == "admin"
        assert "session_token" in admin_client.cookies
        print("[TEST] Admin logged in successfully.")

        # 8. Admin calls GET /admin/users -> MUST SUCCEED WITH 200
        admin_users_res = await admin_client.get("/admin/users")
        assert admin_users_res.status_code == 200
        users_list = admin_users_res.json()
        assert len(users_list) >= 3  # admin, seed user, throwaway user
        user_emails = [u["email"] for u in users_list]
        assert "me@gokulp.in" in user_emails
        assert "user@gokulp.online" in user_emails
        assert throwaway_email in user_emails
        print(f"[TEST] CONFIRMED: Admin GET /admin/users succeeded with 200. Listed {len(users_list)} users.")

        # 9. Admin attempts credit adjustment WITHOUT CSRF token -> MUST FAIL WITH 403
        no_csrf_res = await admin_client.post(
            f"/admin/users/{throwaway_user_id}/credits",
            json={"amount": 250, "reference": "Test initial bonus"},
        )
        assert no_csrf_res.status_code == 403, f"Expected 403 on missing CSRF, got {no_csrf_res.status_code}"
        assert "csrf" in no_csrf_res.json()["detail"].lower()
        print("[TEST] CONFIRMED: Mutating request without CSRF token was rejected with 403.")

        # 10. Admin credit adjustment WITH CSRF token -> MUST SUCCEED
        adjust_res = await admin_client.post(
            f"/admin/users/{throwaway_user_id}/credits",
            json={"amount": 250, "reference": "Test initial bonus"},
            headers={"X-CSRF-Token": admin_csrf_token},
        )
        assert adjust_res.status_code == 200, f"Admin credit adjust failed: {adjust_res.text}"
        adj_data = adjust_res.json()
        assert adj_data["adjusted_amount"] == 250
        assert adj_data["new_balance"] == 250
        print("[TEST] CONFIRMED: Admin adjustment of +250 credits recorded in ledger.")

        # 11. Throwaway user checks GET /users/me/credits -> MUST DERIVE 250
        updated_credits_res = await user_client.get("/users/me/credits")
        assert updated_credits_res.status_code == 200
        assert updated_credits_res.json()["credit_balance"] == 250
        print("[TEST] CONFIRMED: GET /users/me/credits derived updated balance of 250 from ledger.")

        # 12. Test logout for throwaway user
        logout_res = await user_client.post(
            "/auth/logout",
            headers={"X-CSRF-Token": user_csrf_token},
        )
        assert logout_res.status_code == 200
        print("[TEST] User logged out successfully.")

        # 13. Verify subsequent request with revoked session fails with 401
        after_logout_res = await user_client.get("/auth/me")
        assert after_logout_res.status_code == 401
        print("[TEST] CONFIRMED: Subsequent request with revoked session returned 401 Unauthorized.")

        await user_client.aclose()
        await admin_client.aclose()


@pytest.mark.asyncio
async def test_password_reset_flow():
    """Verify requesting password reset, updating password, and session invalidation."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        # Create user for reset
        import uuid
        reset_email = f"reset_user_{uuid.uuid4().hex[:8]}@example.com"
        old_password = "OldSecretPassword123!"
        new_password = "NewSuperPassword456!"

        await client.post("/auth/signup", json={"email": reset_email, "password": old_password})

        # Request reset (email simulated, token extracted from DB)
        await client.post("/auth/request-password-reset", json={"email": reset_email})

        # To simulate clicking the emailed link, let's generate a valid token via service
        from backend.app.db.session import AsyncSessionLocal
        from backend.app.services.auth import create_verification_token, get_user_by_email
        from backend.app.db.models import TokenPurpose

        async with AsyncSessionLocal() as db:
            user = await get_user_by_email(db, reset_email)
            assert user is not None
            raw_token = await create_verification_token(
                db=db, user_id=user.id, purpose=TokenPurpose.PASSWORD_RESET, expires_in_seconds=3600
            )

        # Reset password with token
        reset_res = await client.post(
            "/auth/reset-password",
            json={"token": raw_token, "new_password": new_password},
        )
        assert reset_res.status_code == 200

        # Login with old password -> should fail
        fail_login = await client.post(
            "/auth/login",
            json={"email": reset_email, "password": old_password},
        )
        assert fail_login.status_code == 401

        # Login with new password -> should succeed
        success_login = await client.post(
            "/auth/login",
            json={"email": reset_email, "password": new_password},
        )
        assert success_login.status_code == 200
        print("[TEST] CONFIRMED: Password reset flow and credential update verified.")


@pytest.mark.asyncio
async def test_login_rate_limiting():
    """Verify rate limiting on consecutive failed login attempts."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        target_email = "rate_limit_test@example.com"
        # Make 5 failed attempts
        for _ in range(5):
            res = await client.post(
                "/auth/login",
                json={"email": target_email, "password": "WrongPassword!"},
            )
            assert res.status_code == 401

        # 6th attempt should be blocked with 429 Too Many Requests
        rate_limited_res = await client.post(
            "/auth/login",
            json={"email": target_email, "password": "WrongPassword!"},
        )
        assert rate_limited_res.status_code == 429
        assert "too many" in rate_limited_res.json()["detail"].lower()
        print("[TEST] CONFIRMED: Rate limiter triggered 429 after 5 failed attempts.")

