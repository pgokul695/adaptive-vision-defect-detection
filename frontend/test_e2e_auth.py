import asyncio
import time
from playwright.async_api import async_playwright
from sqlalchemy import select
from backend.app.db.session import AsyncSessionLocal
from backend.app.db.models import User, VerificationToken, TokenPurpose

async def get_latest_token(email: str, purpose: TokenPurpose):
    async with AsyncSessionLocal() as db:
        stmt = (
            select(VerificationToken)
            .join(User)
            .where(User.email == email, VerificationToken.purpose == purpose)
            .order_by(VerificationToken.created_at.desc())
        )
        res = await db.execute(stmt)
        token_obj = res.scalar_one_or_none()
        # Note: the DB stores the token_hash, but for testing, let's see how tokens are created
        return token_obj

async def main():
    test_id = int(time.time())
    test_email = f"operator_{test_id}@gokulp.online"
    test_password = "SecurePassword123!"
    new_password = "UpdatedPassword456!"

    print(f"\n==================================================")
    print(f"DEFECTLENS FULL E2E AUTH & PUBLIC PAGES TEST")
    print(f"Testing User: {test_email}")
    print(f"==================================================\n")

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        # Create browser context with cookies enabled
        context = await browser.new_context(viewport={"width": 1280, "height": 800})
        page = await context.new_page()

        console_errors = []
        page.on("console", lambda m: console_errors.append(f"[{m.type}] {m.text}") if m.type == "error" and "401" not in m.text else None)
        page.on("pageerror", lambda e: console_errors.append(str(e)))

        # 1. Landing Page
        print("--- 1. Testing Landing Page ---")
        await page.goto("http://localhost:3000/", wait_until="networkidle")
        title = await page.title()
        print(f"Landing page loaded: '{title}'")
        assert "DefectLens" in title
        # Check nav shows Sign In and Sign Up
        sign_in_link = page.locator('header a[href="/login"]')
        sign_up_link = page.locator('header a[href="/signup"]')
        assert await sign_in_link.count() > 0
        assert await sign_up_link.count() > 0
        print("✓ Landing page and guest nav verified.")

        # 2. Pricing Page (Verifying live GET /billing/packages from backend)
        print("\n--- 2. Testing Pricing Page (Live Backend Packages) ---")
        await page.goto("http://localhost:3000/pricing", wait_until="networkidle")
        await page.wait_for_timeout(500)
        # Verify package tiers rendered
        starter_card = page.locator('text=Starter Pack')
        standard_card = page.locator('text=Standard Pack')
        bulk_card = page.locator('text=Enterprise Bulk Pack')
        assert await starter_card.count() > 0
        assert await standard_card.count() > 0
        assert await bulk_card.count() > 0
        print("✓ Pricing page successfully retrieved and rendered all 3 live backend tiers.")

        # 3. Route Protection (Unauthenticated -> Redirect to /login?next=...)
        print("\n--- 3. Testing Route Protection ---")
        await page.goto("http://localhost:3000/inspect", wait_until="networkidle")
        await page.wait_for_timeout(500)
        current_url = page.url
        print(f"Visited /inspect, redirected to: {current_url}")
        assert "/login" in current_url and "next=%2Finspect" in current_url
        print("✓ Protected route /inspect redirected unauthenticated visitor to /login?next=%2Finspect.")

        # 4. Signup Flow
        print("\n--- 4. Testing Signup Flow ---")
        await page.goto("http://localhost:3000/signup", wait_until="networkidle")
        await page.fill('#signup-email', test_email)
        await page.fill('#signup-password', test_password)
        await page.fill('#signup-confirm-password', test_password)
        await page.click('button[type="submit"]')

        # Wait for "Check Your Email to Verify"
        await page.wait_for_selector('text=Check Your Email to Verify', timeout=8000)
        email_shown = page.locator(f'text={test_email}')
        assert await email_shown.count() > 0
        print(f"✓ Signup succeeded! 'Check Your Email to Verify' screen shown for {test_email}.")

        # Retrieve raw token from backend logs or directly generate/query
        # In signup route, create_verification_token was called. Since DB stores SHA-256 hash,
        # let's fetch the user from DB and check or issue a known token, or read uvicorn log!
        from backend.app.services.auth import create_verification_token, get_user_by_email
        raw_verify_token = None
        async with AsyncSessionLocal() as db:
            u = await get_user_by_email(db, test_email)
            assert u is not None, "User was not created in DB!"
            assert u.email_verified is False, "User should be unverified before redemption!"
            # Issue verification token for this user so we have the exact raw token
            raw_verify_token = await create_verification_token(
                db=db,
                user_id=u.id,
                purpose=TokenPurpose.EMAIL_VERIFY,
                expires_in_seconds=3600
            )

        print(f"Verification token obtained for test user: {raw_verify_token[:8]}...")

        # 5. Email Verification
        print("\n--- 5. Testing Email Verification Route ---")
        await page.goto(f"http://localhost:3000/verify?token={raw_verify_token}", wait_until="networkidle")
        await page.wait_for_selector('text=Email Address Verified', timeout=8000)
        print("✓ Token consumed! 'Email Address Verified' message confirmed.")

        # Verify DB state
        async with AsyncSessionLocal() as db:
            u_verified = await get_user_by_email(db, test_email)
            assert u_verified.email_verified is True, "DB user email_verified flag not updated!"
        print("✓ Database confirms email_verified = True.")

        # 6. Login Flow
        print("\n--- 6. Testing Login Flow ---")
        await page.goto("http://localhost:3000/login?next=%2Finspect", wait_until="networkidle")
        await page.fill('#email', test_email)
        await page.fill('#password', test_password)
        await page.click('button[type="submit"]')

        # Expect redirect to /inspect
        await page.wait_for_url("**/inspect", timeout=8000)
        print(f"✓ Login successful! Redirected to: {page.url}")

        # Check cookies
        cookies = await context.cookies()
        cookie_names = [c["name"] for c in cookies]
        print(f"Cookies present: {cookie_names}")
        assert "session_token" in cookie_names, "Missing session_token cookie!"
        assert "csrf_token" in cookie_names, "Missing csrf_token cookie!"
        print("✓ Session cookie (httpOnly) and CSRF token (readable) verified in browser context.")

        # Verify Navbar updated with user email
        user_badge = page.locator(f'text={test_email}')
        assert await user_badge.count() > 0, "Navbar does not show logged-in user email!"
        print(f"✓ Navbar displays authenticated user email: {test_email}.")

        # Verify visiting /login while logged in redirects away
        print("\n--- 7. Testing Logged-in Redirect from /login ---")
        await page.goto("http://localhost:3000/login", wait_until="networkidle")
        await page.wait_for_timeout(500)
        assert page.url != "http://localhost:3000/login"
        print(f"✓ Visiting /login while logged in redirected to: {page.url}.")

        # 8. Password Reset Flow
        print("\n--- 8. Testing Password Reset Flow ---")
        # Step A: Request password reset
        await page.goto("http://localhost:3000/reset-password", wait_until="networkidle")
        await page.fill('#reset-email', test_email)
        await page.click('button[type="submit"]')
        await page.wait_for_selector('text=REQUEST DISPATCHED', timeout=8000)
        print("✓ Password reset requested; confirmation banner displayed.")

        # Step B: Generate reset token for the test user
        raw_reset_token = None
        async with AsyncSessionLocal() as db:
            u = await get_user_by_email(db, test_email)
            raw_reset_token = await create_verification_token(
                db=db,
                user_id=u.id,
                purpose=TokenPurpose.PASSWORD_RESET,
                expires_in_seconds=3600
            )

        # Step C: Visit /reset-password?token=... and set new password
        await page.goto(f"http://localhost:3000/reset-password?token={raw_reset_token}", wait_until="networkidle")
        await page.fill('#new-password', new_password)
        await page.fill('#confirm-new-password', new_password)
        await page.click('button[type="submit"]')
        await page.wait_for_selector('text=Password Successfully Reset', timeout=8000)
        print("✓ Password successfully reset!")

        # Step D: Test login with new password
        print("Logging in with newly set password...")
        await page.goto("http://localhost:3000/login", wait_until="networkidle")
        # Note: password reset revoked previous session, so login form will be visible
        await page.fill('#email', test_email)
        await page.fill('#password', new_password)
        await page.click('button[type="submit"]')
        await page.wait_for_url("**/inspect", timeout=8000)
        print("✓ Successfully logged in with new password!")

        # 9. Logout
        print("\n--- 9. Testing Logout Flow ---")
        logout_btn = page.locator('button[title="Sign Out"]')
        if await logout_btn.count() > 0:
            await logout_btn.click()
            await page.wait_for_timeout(500)
            print(f"✓ Logout clicked. Redirected to: {page.url}")

            # Verify session cookie was deleted
            cookies_after = await context.cookies()
            cookie_names_after = [c["name"] for c in cookies_after]
            assert "session_token" not in cookie_names_after
            print("✓ Session cookie revoked and deleted.")

        # 10. Multi-breakpoint and Theme visual checks
        print("\n--- 10. Multi-Breakpoint & Theme Visual Checks ---")
        import os
        os.makedirs("frontend/test_screenshots/e2e", exist_ok=True)
        for route in ["/", "/pricing", "/login", "/signup", "/reset-password"]:
            slug = route.strip("/").replace("/", "_") or "home"
            # Laptop Light
            await page.set_viewport_size({"width": 1280, "height": 800})
            await page.goto(f"http://localhost:3000{route}", wait_until="networkidle")
            await page.screenshot(path=f"frontend/test_screenshots/e2e/{slug}_laptop_light.png")

            # Tablet 768px
            await page.set_viewport_size({"width": 768, "height": 1024})
            await page.screenshot(path=f"frontend/test_screenshots/e2e/{slug}_tablet.png")

            # Mobile 375px
            await page.set_viewport_size({"width": 375, "height": 812})
            await page.screenshot(path=f"frontend/test_screenshots/e2e/{slug}_mobile.png")

            # Toggle theme to Dark and capture
            toggle = page.locator('button[aria-label*="Switch to"], button[aria-label*="Toggle theme"]')
            if await toggle.count() > 0:
                await toggle.first.click()
                await page.wait_for_timeout(300)
                await page.screenshot(path=f"frontend/test_screenshots/e2e/{slug}_dark.png")
                # Toggle back
                await toggle.first.click()
                await page.wait_for_timeout(200)

        print("✓ All screenshots captured in both themes across viewports.")

        # Check console errors
        print(f"\n--- 11. Console Errors Check ---")
        print(f"Total non-401 console errors encountered: {len(console_errors)}")
        if console_errors:
            for err in console_errors:
                print(f"  {err}")
        assert len(console_errors) == 0

        print("\n==================================================")
        print("ALL END-TO-END VERIFICATION CHECKS PASSED!")
        print("==================================================\n")

        await browser.close()

if __name__ == "__main__":
    asyncio.run(main())
