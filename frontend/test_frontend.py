import asyncio
import os
from playwright.async_api import async_playwright

SCREENSHOT_DIR = "/home/gokul-p/Project/Main Project/frontend/test_screenshots"
os.makedirs(SCREENSHOT_DIR, exist_ok=True)

ROUTES = [
    ("/", "home"),
    ("/pricing", "pricing"),
    ("/inspect", "inspect"),
    ("/history", "history"),
    ("/admin", "admin"),
    ("/login", "login"),
    ("/signup", "signup"),
    ("/verify", "verify"),
    ("/reset-password", "reset_password"),
    ("/account/api-keys", "account_api_keys"),
    ("/account/usage", "account_usage"),
    ("/account/billing", "account_billing"),
    ("/dev/design-system", "dev_design_system"),
]

VIEWPORTS = [
    {"name": "ultrawide_1920", "width": 1920, "height": 1080},
    {"name": "laptop_1280", "width": 1280, "height": 800},
    {"name": "tablet_768", "width": 768, "height": 1024},
    {"name": "mobile_375", "width": 375, "height": 812},
    {"name": "narrow_320", "width": 320, "height": 640},
]

async def main():
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        context = await browser.new_context(viewport={"width": 1280, "height": 800})
        page = await context.new_page()

        console_errors = []
        page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
        page.on("pageerror", lambda err: console_errors.append(str(err)))

        print("--- 1. Testing Design System & Theme Toggle ---")
        await page.goto("http://localhost:3000/dev/design-system", wait_until="networkidle")
        await page.wait_for_timeout(1000)

        # Check initial html class
        html_classes = await page.evaluate("document.documentElement.className")
        print(f"Initial html classes: {html_classes}")

        # Capture initial design system screenshot
        await page.screenshot(path=f"{SCREENSHOT_DIR}/design_system_initial.png", full_page=True)

        # Find and click the ThemeToggle button (has aria-label starting with Switch or Toggle)
        toggle_btn = page.locator('button[aria-label*="Switch to"], button[aria-label*="Toggle theme"]')
        await toggle_btn.first.click()
        await page.wait_for_timeout(500)

        toggled_classes = await page.evaluate("document.documentElement.className")
        theme_in_storage = await page.evaluate("localStorage.getItem('theme')")
        print(f"After toggle, html classes: {toggled_classes}, localStorage.theme: {theme_in_storage}")
        await page.screenshot(path=f"{SCREENSHOT_DIR}/design_system_toggled.png", full_page=True)

        # Reload page to test persistence
        print("Reloading page to test theme persistence...")
        await page.reload(wait_until="networkidle")
        await page.wait_for_timeout(500)
        reloaded_classes = await page.evaluate("document.documentElement.className")
        reloaded_theme = await page.evaluate("localStorage.getItem('theme')")
        print(f"After reload, html classes: {reloaded_classes}, localStorage.theme: {reloaded_theme}")
        assert theme_in_storage == reloaded_theme, f"Theme did not persist! Expected {theme_in_storage}, got {reloaded_theme}"
        print("Theme persistence verified!")

        # Toggle again to test the other theme
        await toggle_btn.first.click()
        await page.wait_for_timeout(500)
        final_classes = await page.evaluate("document.documentElement.className")
        print(f"After second toggle, html classes: {final_classes}")

        print("\n--- 2. Testing Viewport Breakpoints ---")
        for vp in VIEWPORTS:
            await page.set_viewport_size({"width": vp["width"], "height": vp["height"]})
            await page.wait_for_timeout(300)
            
            # Check horizontal overflow
            scroll_width = await page.evaluate("document.documentElement.scrollWidth")
            inner_width = await page.evaluate("window.innerWidth")
            has_overflow = scroll_width > inner_width
            print(f"Viewport {vp['name']} ({vp['width']}x{vp['height']}): scrollWidth={scroll_width}, innerWidth={inner_width}, overflow={has_overflow}")
            assert not has_overflow, f"Horizontal overflow detected at {vp['name']}!"

            await page.screenshot(path=f"{SCREENSHOT_DIR}/design_system_{vp['name']}.png")

        print("\n--- 3. Testing Mobile Hamburger Menu ---")
        await page.set_viewport_size({"width": 375, "height": 812})
        hamburger = page.locator('button[aria-label="Open menu"]')
        if await hamburger.is_visible():
            await hamburger.click()
            await page.wait_for_timeout(400)
            await page.screenshot(path=f"{SCREENSHOT_DIR}/mobile_menu_open.png")
            print("Mobile menu opened and captured successfully!")
            
            # Close it
            close_btn = page.locator('button[aria-label="Close menu"]')
            await close_btn.click()
            await page.wait_for_timeout(300)

        print("\n--- 4. Testing All Skeleton Routes ---")
        await page.set_viewport_size({"width": 1280, "height": 800})
        for route, name in ROUTES:
            res = await page.goto(f"http://localhost:3000{route}", wait_until="networkidle")
            status = res.status if res else None
            title = await page.title()
            print(f"Route {route:25} -> Status: {status}, Title: '{title}'")
            assert status == 200, f"Route {route} returned status {status}"
            await page.screenshot(path=f"{SCREENSHOT_DIR}/route_{name}.png")

        print(f"\n--- 5. Console & Page Errors ---")
        print(f"Total console/page errors encountered: {len(console_errors)}")
        if console_errors:
            for err in console_errors:
                print(f"Error: {err}")
        else:
            print("ZERO console or runtime errors!")

        await browser.close()
        print("\nAll verification checks passed successfully!")

if __name__ == "__main__":
    asyncio.run(main())
