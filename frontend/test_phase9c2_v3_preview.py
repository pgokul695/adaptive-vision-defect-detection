import asyncio
import base64
import io
import json
import os
import sys
from pathlib import Path
from PIL import Image
from playwright.async_api import async_playwright

ROOT = Path(__file__).resolve().parent.parent
FIGURES_DIR = ROOT / "docs" / "phase9c2" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

BASE_URL = os.environ.get("PHASE9C2_BASE_URL", "http://127.0.0.1:3102")
EXPECT_V3_ENABLED = os.environ.get("PHASE9C2_EXPECT_V3_ENABLED", "true").lower() == "true"


def make_test_png(width: int, height: int, color: tuple[int, int, int]) -> bytes:
    img = Image.new("RGB", (width, height), color=color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def make_overlay_data_uri(width: int, height: int, color: tuple[int, int, int]) -> str:
    img = Image.new("RGB", (width, height), color=color)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def build_v3_payload(
    *,
    product_id: str = "screw",
    decision: str = "normal",
    score: float = 1.25,
    threshold: float = 1.25,
    explanation_valid: bool = True,
    inspector_text: str = "No anomaly detected; top-2,008 mean score equals threshold (strict > not exceeded).",
    orig_hw: tuple[int, int] = (200, 400),
) -> dict:
    signed_margin = score - threshold
    overlay = make_overlay_data_uri(orig_hw[1], orig_hw[0], (220, 80, 40) if decision == "anomaly" else (40, 140, 220))
    return {
        "prediction_id": f"pred-v3-{product_id}-{decision}",
        "detector_id": "S0_58_A448_G3_J3",
        "recipe_id": "S0_58",
        "product_id": product_id,
        "product_source": "user_supplied",
        "typing_status": "not_run",
        "score": score,
        "threshold": threshold,
        "signed_margin": signed_margin,
        "decision": decision,
        "explanation_valid": explanation_valid,
        "explanation_validation_errors": [] if explanation_valid else ["grounding_mismatch"],
        "inspector_text": inspector_text,
        "technical_evidence": {
            "detector_id": "S0_58_A448_G3_J3",
            "orig_hw": [orig_hw[0], orig_hw[1]],
            "decision_rule": "score > threshold",
            "scale_attribution_status": "UNAVAILABLE",
            "topk_support": {
                "k": 2008,
                "total_pixels": 200704,
                "kth_cutoff_value": 1.182345,
                "ties_at_kth_cutoff": 3,
                "tie_ambiguity_disclosed": True,
                "additive_score_reconstruction": score,
                "reconstruction_abs_diff": 1.2e-7,
                "n_connected_components": 2,
                "largest_component_score_share": 0.74,
                "concentration_label": "concentrated",
                "bbox_448_xyxy": [110, 80, 210, 170],
            },
            "peak_and_display_region": {
                "peak_448_yx": [120, 160],
                "peak_value": 3.4125,
                "peak_orig_yx": [54, 143],
                "display_region_rule": "pixels >= 0.85 * peak",
                "display_region_bbox_orig_xyxy": [120, 40, 170, 80],
            },
            "artifact_sha256_prefix": "9a2f0e1c4b7d",
        },
        "overlay_mime": "image/jpeg",
        "anomaly_map_overlay": overlay,
        "display_region_label": "Localization evidence only (pixels >= 0.85 * peak; not a calibrated probability)",
        "timings_ms": {"adapter_ms": 145.2, "overlay_ms": 11.4},
        "credits_consumed": 1,
        "credits_remaining": 49,
        "latency_ms": 162.5,
    }


def build_v2_payload() -> dict:
    return {
        "prediction_id": "pred-v2-bottle-001",
        "predicted_product": "bottle",
        "routing_mode": "closed_set_15",
        "routing_confidence": 0.992,
        "detector_score": 0.8421,
        "detector_threshold": 0.617,
        "decision": "anomaly",
        "typing_available": True,
        "defect_type": "broken_large",
        "defect_confidence": 0.914,
        "overlay_mime": "image/jpeg",
        "anomaly_map_overlay": make_overlay_data_uri(256, 256, (210, 60, 60)),
        "heatmap_semantics": "raw_p0_distance",
        "model_versions": {"stage1_router": "dinov2-s14", "stage2_detector": "p0-1nn"},
        "stage_timings_ms": {"stage1_ms": 18.0, "stage2_ms": 42.0, "stage3_ms": 15.0},
        "credits_consumed": 1,
        "credits_remaining": 48,
        "latency_ms": 79.0,
    }


async def run_flag_disabled_check() -> None:
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        context = await browser.new_context(viewport={"width": 1280, "height": 800})
        page = await context.new_page()

        await page.route("**/auth/me", lambda r: r.fulfill(status=200, content_type="application/json", body=json.dumps({
            "id": "u-1", "email": "mock@example.com", "role": "user", "email_verified": True, "created_at": "2027-01-01T00:00:00Z", "csrf_token": "csrf-mock"
        })))
        v2_called = 0

        async def handle_v2(route):
            nonlocal v2_called
            v2_called += 1
            await route.fulfill(status=200, content_type="application/json", body=json.dumps(build_v2_payload()))

        await page.route("**/v2/predict", handle_v2)

        await page.goto(f"{BASE_URL}/inspect", wait_until="networkidle")
        assert await page.locator('[data-testid="pipeline-mode-v3"]').count() == 0, "v3 button should not appear when flag is false"

        png_bytes = make_test_png(256, 256, (100, 120, 140))
        await page.set_input_files('input[type="file"]', {"name": "bottle.png", "mimeType": "image/png", "buffer": png_bytes})
        await page.click('[data-testid="execute-inspection-btn"]')
        await page.wait_for_selector("text=Anomaly detected", timeout=5000)
        assert v2_called == 1, f"Expected v2 to be called once, got {v2_called}"
        await browser.close()
    print("[PASS] Flag-disabled check: v3 hidden, v2 default unchanged.")


async def run_v3_mock_suite() -> None:
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        context = await browser.new_context(viewport={"width": 1280, "height": 800})
        page = await context.new_page()

        console_errors: list[str] = []
        page_errors: list[str] = []
        page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)
        page.on("pageerror", lambda e: page_errors.append(str(e)))

        await page.route("**/auth/me", lambda r: r.fulfill(status=200, content_type="application/json", body=json.dumps({
            "id": "u-1", "email": "mock@example.com", "role": "user", "email_verified": True, "created_at": "2027-01-01T00:00:00Z", "csrf_token": "csrf-mock"
        })))

        v2_calls = 0
        v3_calls: list[dict] = []
        next_v3_handler = {"mode": "normal_strict_eq"}

        async def handle_v2(route):
            nonlocal v2_calls
            v2_calls += 1
            await route.fulfill(status=200, content_type="application/json", body=json.dumps(build_v2_payload()))

        async def handle_v3(route):
            post_data = route.request.post_data or ""
            v3_calls.append({"mode": next_v3_handler["mode"], "has_product": "product_id" in post_data})
            mode = next_v3_handler["mode"]
            if mode == "normal_strict_eq":
                payload = build_v3_payload(product_id="screw", decision="normal", score=1.250000, threshold=1.250000)
                await route.fulfill(status=200, content_type="application/json", body=json.dumps(payload))
            elif mode == "anomaly_nonsquare":
                payload = build_v3_payload(
                    product_id="cable",
                    decision="anomaly",
                    score=2.145000,
                    threshold=1.310000,
                    inspector_text="Anomaly detected on cable specimen; concentrated top-2,008 region exceeds threshold.",
                    orig_hw=(200, 400),
                )
                await route.fulfill(status=200, content_type="application/json", body=json.dumps(payload))
            elif mode == "explanation_unavailable":
                payload = build_v3_payload(
                    product_id="grid",
                    decision="anomaly",
                    score=1.800000,
                    threshold=1.200000,
                    explanation_valid=False,
                    inspector_text="SHOULD_NOT_APPEAR",
                )
                await route.fulfill(status=200, content_type="application/json", body=json.dumps(payload))
            elif mode == "delayed_screw":
                await asyncio.sleep(0.5)
                payload = build_v3_payload(product_id="screw", decision="anomaly", score=2.5, threshold=1.2)
                await route.fulfill(status=200, content_type="application/json", body=json.dumps(payload))
            elif mode.startswith("error_"):
                status_code = int(mode.split("_")[1])
                await route.fulfill(
                    status=status_code,
                    content_type="application/json",
                    body=json.dumps({"detail": f"Mocked HTTP {status_code} failure"}),
                )

        await page.route("**/v2/predict", handle_v2)
        await page.route("**/v3/predict", handle_v3)

        # 1. Load /inspect -> verify v2 is default, switch to v3
        await page.goto(f"{BASE_URL}/inspect", wait_until="networkidle")
        non_square_png = make_test_png(400, 200, (90, 110, 130))
        await page.set_input_files('input[type="file"]', {"name": "specimen_400x200.png", "mimeType": "image/png", "buffer": non_square_png})

        # Verify v2 still works by default
        await page.click('[data-testid="execute-inspection-btn"]')
        await page.wait_for_selector("text=Anomaly detected", timeout=5000)
        assert v2_calls == 1

        # 2. Switch to v3 -> product selector un-preselected, toothbrush absent, 14 options + placeholder
        await page.click('[data-testid="pipeline-mode-v3"]')
        select_loc = page.locator('[data-testid="v3-product-select"]')
        assert await select_loc.input_value() == "", "v3 product must not be preselected"
        options = await select_loc.locator("option").all_text_contents()
        assert "toothbrush" not in options, "toothbrush must be excluded"
        assert len(options) == 15, f"Expected 1 placeholder + 14 products, got {len(options)}"
        assert await page.locator('[data-testid="execute-inspection-btn"]').is_disabled(), "Run button must stay disabled until product selected"

        # 3. Normal with strict equality score == threshold -> "No anomaly detected"
        next_v3_handler["mode"] = "normal_strict_eq"
        await select_loc.select_option("screw")
        await page.click('[data-testid="execute-inspection-btn"]')
        await page.wait_for_selector('[data-testid="v3-decision-label"]', timeout=5000)
        assert (await page.locator('[data-testid="v3-decision-label"]').inner_text()).strip() == "No anomaly detected"
        # Expand Technical Details and verify strict >, top-2008, tie disclosure, UNAVAILABLE scale attribution
        await page.click('button:has-text("Show")')
        tech_text = await page.locator('[data-testid="v3-technical-details"]').inner_text()
        assert "strict >" in tech_text
        assert "2,008" in tech_text
        assert "disclosed: yes" in tech_text
        assert "UNAVAILABLE" in tech_text
        # Ensure forbidden v1/v2 fields are absent
        full_v3_text = await page.locator('[data-testid="v3-result-view"]').inner_text()
        assert "Classifier confidence" not in full_v3_text
        assert "Grad-CAM" not in full_v3_text
        assert "CNN Weight" not in full_v3_text
        await page.screenshot(path=str(FIGURES_DIR / "v3_desktop_normal_strict_eq.png"), full_page=True)

        # 4. Anomaly + non-square aspect ratio + overlay toggle & opacity slider
        next_v3_handler["mode"] = "anomaly_nonsquare"
        await select_loc.select_option("cable")
        await page.click('[data-testid="execute-inspection-btn"]')
        await page.wait_for_selector('[data-testid="v3-decision-label"]:has-text("Anomaly detected")', timeout=5000)
        orig_box = await page.locator('[data-testid="v3-original-image"]').bounding_box()
        assert orig_box is not None and orig_box["width"] > orig_box["height"] * 1.8, f"Non-square 2:1 aspect ratio not preserved: {orig_box}"
        await page.locator('input[aria-label="Anomaly overlay opacity"]').fill("40")
        await page.click('button:has-text("Overlay On")')
        assert await page.locator('[data-testid="v3-overlay-image"]').count() == 0
        await page.click('button:has-text("Original Only")')
        assert await page.locator('[data-testid="v3-overlay-image"]').count() == 1
        await page.screenshot(path=str(FIGURES_DIR / "v3_desktop_anomaly_1280.png"), full_page=True)

        # 5. Mobile viewport 375px check (no horizontal overflow)
        await page.set_viewport_size({"width": 375, "height": 812})
        await page.wait_for_timeout(200)
        overflow = await page.evaluate("document.documentElement.scrollWidth > window.innerWidth")
        assert not overflow, "Horizontal overflow detected at 375px mobile viewport"
        await page.screenshot(path=str(FIGURES_DIR / "v3_mobile_anomaly_375.png"), full_page=True)
        await page.set_viewport_size({"width": 1280, "height": 800})

        # 6. Explanation unavailable (explanation_valid == false)
        next_v3_handler["mode"] = "explanation_unavailable"
        await select_loc.select_option("grid")
        await page.click('[data-testid="execute-inspection-btn"]')
        await page.wait_for_selector('[data-testid="v3-explanation-unavailable"]', timeout=5000)
        assert (await page.locator('[data-testid="v3-explanation-unavailable"]').inner_text()).strip() == "Explanation unavailable."
        assert "SHOULD_NOT_APPEAR" not in await page.locator('[data-testid="v3-result-view"]').inner_text()

        # 7. Delayed response + duplicate click + rapid product change cancellation
        calls_before_delay = len(v3_calls)
        next_v3_handler["mode"] = "delayed_screw"
        await select_loc.select_option("screw")
        await page.click('[data-testid="execute-inspection-btn"]')
        # Duplicate click while running should be ignored / disabled
        assert await page.locator('[data-testid="execute-inspection-btn"]').is_disabled()
        # Rapidly switch product before delayed response resolves
        await select_loc.select_option("bottle")
        await page.wait_for_timeout(700)
        assert len(v3_calls) == calls_before_delay + 1, "Duplicate click or extra call should not occur"
        assert await page.locator('[data-testid="v3-result-view"]').count() == 0, "Stale screw result must not render after switching to bottle"

        # Assert zero console/page errors before intentional HTTP error injection
        assert len(console_errors) == 0, f"Unexpected console errors: {console_errors}"
        assert len(page_errors) == 0, f"Unexpected page errors: {page_errors}"

        # 8. Error states: 402, 404, 413, 422, 429, 503, 500
        for code, expected_substr in [
            (402, "Insufficient credits"),
            (404, "HTTP 404"),
            (413, "HTTP 413"),
            (422, "HTTP 422"),
            (429, "HTTP 429"),
            (503, "HTTP 503"),
            (500, "HTTP 500"),
        ]:
            next_v3_handler["mode"] = f"error_{code}"
            await page.click('[data-testid="execute-inspection-btn"]')
            await page.wait_for_selector(f"text={expected_substr}", timeout=5000)

        await page.screenshot(path=str(FIGURES_DIR / "v3_desktop_error_500.png"), full_page=True)
        await browser.close()

        assert len(page_errors) == 0, f"Unexpected uncaught page errors: {page_errors}"
    print("[PASS] Full mocked v3 Playwright suite passed (all states, race safety, 1280px & 375px).")


async def main() -> None:
    if EXPECT_V3_ENABLED:
        await run_v3_mock_suite()
    else:
        await run_flag_disabled_check()


if __name__ == "__main__":
    asyncio.run(main())

