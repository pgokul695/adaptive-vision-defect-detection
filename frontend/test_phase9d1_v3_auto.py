import asyncio
import base64
import io
import json
import os
from pathlib import Path
from PIL import Image
from playwright.async_api import async_playwright

ROOT = Path(__file__).resolve().parent.parent
FIGURES_DIR = ROOT / "docs" / "phase9d1" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
BASE_URL = os.environ.get("PHASE9D1_BASE_URL", "http://127.0.0.1:3104")


def make_png(w: int = 200, h: int = 120) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), color=(90, 110, 130)).save(buf, format="PNG")
    return buf.getvalue()


def make_overlay_uri(w: int = 200, h: int = 120) -> str:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), color=(210, 70, 50)).save(buf, format="JPEG")
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def auto_predicted_payload(product_id: str = "metal_nut", decision: str = "anomaly") -> dict:
    return {
        "prediction_id": f"auto-{product_id}-{decision}",
        "status": "predicted",
        "abstain_reason": None,
        "detector_id": "S0_58_A448_G3",
        "recipe_id": "S0_58",
        "router_id": "r_closed_mobilenetv3_small_logreg",
        "router_sha256_prefix": "a33d87203454ad7d",
        "product_id": product_id,
        "product_source": "model_predicted",
        "routing_confidence": 0.98,
        "typing_status": "not_run",
        "score": 5.25 if decision == "anomaly" else 4.20,
        "threshold": 4.60,
        "signed_margin": 0.65 if decision == "anomaly" else -0.40,
        "decision": decision,
        "explanation_valid": True,
        "explanation_validation_errors": [],
        "inspector_text": f"Mocked auto explanation for {product_id}.",
        "technical_evidence": {
            "detector_id": "S0_58_A448_G3",
            "orig_hw": [120, 200],
            "decision_rule": "score > threshold",
            "scale_attribution_status": "UNAVAILABLE",
            "topk_support": {
                "k": 2008, "total_pixels": 200704, "kth_cutoff_value": 1.1,
                "ties_at_kth_cutoff": 1, "tie_ambiguity_disclosed": True,
                "additive_score_reconstruction": 5.25, "reconstruction_abs_diff": 0.0,
                "n_connected_components": 1, "largest_component_score_share": 1.0,
                "concentration_label": "concentrated", "bbox_448_xyxy": [10, 10, 50, 50],
            },
            "peak_and_display_region": {
                "peak_448_yx": [20, 20], "peak_value": 6.1, "peak_orig_yx": [10, 15],
                "display_region_rule": "pixels >= 0.85 * peak",
                "display_region_bbox_orig_xyxy": [5, 5, 25, 25],
            },
            "artifact_sha256_prefix": "deadbeef12345678",
        },
        "overlay_mime": "image/jpeg",
        "anomaly_map_overlay": make_overlay_uri(200, 120),
        "display_region_label": "Display region (>=0.85 * peak)",
        "timings_ms": {"router": 12.0, "backbone": 35.0},
        "credits_consumed": 1,
        "credits_remaining": 49,
        "latency_ms": 52.0,
    }


def auto_abstained_payload(reason: str = "toothbrush_excluded") -> dict:
    return {
        "prediction_id": "auto-abstained-1",
        "status": "abstained",
        "abstain_reason": reason,
        "detector_id": "S0_58_A448_G3",
        "recipe_id": "S0_58",
        "router_id": "r_closed_mobilenetv3_small_logreg",
        "router_sha256_prefix": "a33d87203454ad7d",
        "product_id": "toothbrush" if reason == "toothbrush_excluded" else None,
        "product_source": "model_predicted",
        "routing_confidence": 0.91,
        "typing_status": "not_run",
        "score": None,
        "threshold": None,
        "signed_margin": None,
        "decision": "abstained",
        "explanation_valid": False,
        "explanation_validation_errors": [],
        "inspector_text": f"Automatic routing abstained ({reason}); no anomaly or normal verdict was issued.",
        "technical_evidence": None,
        "overlay_mime": None,
        "anomaly_map_overlay": None,
        "display_region_label": None,
        "timings_ms": {"router": 11.0},
        "credits_consumed": 0,
        "credits_remaining": 49,
        "latency_ms": 14.0,
    }


async def main() -> None:
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        context = await browser.new_context(viewport={"width": 1280, "height": 800})
        page = await context.new_page()
        page_errors = []
        page.on("pageerror", lambda e: page_errors.append(str(e)))

        await page.route("**/auth/me", lambda r: r.fulfill(status=200, content_type="application/json", body=json.dumps({
            "id": "u-auto", "email": "auto@example.com", "role": "user", "email_verified": True, "created_at": "2027-01-01T00:00:00Z", "csrf_token": "csrf-auto"
        })))

        mode = {"kind": "predicted"}

        async def handle_auto(route):
            if mode["kind"] == "predicted":
                await route.fulfill(status=200, content_type="application/json", body=json.dumps(auto_predicted_payload("metal_nut", "anomaly")))
            elif mode["kind"] == "abstained":
                await route.fulfill(status=200, content_type="application/json", body=json.dumps(auto_abstained_payload("toothbrush_excluded")))
            elif mode["kind"] == "delayed":
                await asyncio.sleep(0.5)
                await route.fulfill(status=200, content_type="application/json", body=json.dumps(auto_predicted_payload("carpet", "normal")))

        await page.route("**/v3/predict/auto", handle_auto)

        await page.goto(f"{BASE_URL}/inspect", wait_until="networkidle")
        png = make_png(200, 120)
        await page.set_input_files('input[type="file"]', {"name": "upload_01.png", "mimeType": "image/png", "buffer": png})
        await page.click('[data-testid="pipeline-mode-v3-auto"]')

        # 1. Predicted auto result -> shows Model-selected product + Change product + caveat
        mode["kind"] = "predicted"
        await page.click('[data-testid="execute-inspection-btn"]')
        await page.wait_for_selector('[data-testid="v3-model-selected-product"]', timeout=5000)
        assert "Model-selected product: metal_nut" in await page.locator('[data-testid="v3-model-selected-product"]').inner_text()
        await page.screenshot(path=str(FIGURES_DIR / "mock_auto_desktop_1280.png"), full_page=True)

        # Mobile 375px check
        await page.set_viewport_size({"width": 375, "height": 812})
        await page.wait_for_timeout(150)
        assert not await page.evaluate("document.documentElement.scrollWidth > window.innerWidth")
        await page.screenshot(path=str(FIGURES_DIR / "mock_auto_mobile_375.png"), full_page=True)
        await page.set_viewport_size({"width": 1280, "height": 800})

        # 2. Click "Change product" -> invalidates score/explanation/overlay, preserves upload, shows 1-credit notice
        await page.click('[data-testid="v3-change-product-btn"]')
        assert await page.locator('[data-testid="v3-result-view"]').count() == 0
        assert await page.locator('[data-testid="v3-change-product-notice"]').count() == 1
        assert "uses 1 credit" in await page.locator('[data-testid="v3-change-product-notice"]').inner_text()
        assert await page.locator('[data-testid="v3-product-select"]').input_value() == ""
        assert await page.locator('img[alt="Staged specimen preview"]').count() == 1

        # 3. Abstained auto result -> no verdict/score/overlay
        await page.click('[data-testid="pipeline-mode-v3-auto"]')
        mode["kind"] = "abstained"
        await page.click('[data-testid="execute-inspection-btn"]')
        await page.wait_for_selector('[data-testid="v3-abstained-banner"]', timeout=5000)
        assert await page.locator('[data-testid="v3-decision-label"]').count() == 0
        assert await page.locator('[data-testid="v3-overlay-image"]').count() == 0

        # 4. Stale delayed auto response cannot overwrite manual correction
        mode["kind"] = "delayed"
        await page.click('[data-testid="execute-inspection-btn"]')
        await page.wait_for_timeout(100)
        # Staging a new image cancels in-flight auto request; then switch to manual v3 and select cable
        await page.set_input_files('input[type="file"]', {"name": "upload_02.png", "mimeType": "image/png", "buffer": png})
        await page.click('[data-testid="pipeline-mode-v3"]')
        await page.select_option('[data-testid="v3-product-select"]', "cable")
        await page.wait_for_timeout(600)
        assert await page.locator('[data-testid="v3-result-view"]').count() == 0
        assert await page.locator('[data-testid="v3-product-select"]').input_value() == "cable"

        await browser.close()
        assert len(page_errors) == 0, f"Uncaught page errors: {page_errors}"
    print("[PASS] Mocked Phase 9D.1 Playwright suite passed (desktop 1280px, mobile 375px, Change product, abstention, race safety).")


if __name__ == "__main__":
    asyncio.run(main())
