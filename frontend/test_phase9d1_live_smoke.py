import asyncio
import json
import os
from pathlib import Path
import sqlite3
import time
from playwright.async_api import async_playwright

ROOT = Path(__file__).resolve().parent.parent
FIGURES_DIR = ROOT / "docs" / "phase9d1" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
BASE_URL = os.environ.get("PHASE9D1_BASE_URL", "http://127.0.0.1:3104")

CASES = [
    {
        "name": "bottle_rank58_boundary",
        "expected_product": "bottle",
        "path": ROOT / "mvtec_anomaly_detection/bottle/train/good/061.png",
        "ref_score": 4.778005160658483,
        "ref_threshold": 4.778005160658483,
        "expected_decision": "No anomaly detected",
    },
    {
        "name": "bottle_rank59_above",
        "expected_product": "bottle",
        "path": ROOT / "mvtec_anomaly_detection/bottle/train/good/132.png",
        "ref_score": 5.325148028206541,
        "ref_threshold": 4.778005160658483,
        "expected_decision": "Anomaly detected",
    },
    {
        "name": "carpet_rank58_boundary",
        "expected_product": "carpet",
        "path": ROOT / "mvtec_anomaly_detection/carpet/train/good/052.png",
        "ref_score": 4.57836032531176,
        "ref_threshold": 4.57836032531176,
        "expected_decision": "No anomaly detected",
    },
    {
        "name": "carpet_rank59_above",
        "expected_product": "carpet",
        "path": ROOT / "mvtec_anomaly_detection/carpet/train/good/114.png",
        "ref_score": 5.5834676711207845,
        "ref_threshold": 4.57836032531176,
        "expected_decision": "Anomaly detected",
    },
]


async def main() -> None:
    results = []
    sanitized_responses = []
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        context = await browser.new_context(viewport={"width": 1280, "height": 800})
        page = await context.new_page()
        page_errors = []
        page.on("pageerror", lambda e: page_errors.append(str(e)))

        await page.route("**/auth/me", lambda r: r.fulfill(status=200, content_type="application/json", body=json.dumps({
            "id": "22222222-2222-2222-2222-222222222222",
            "email": "auto9d1@example.com",
            "role": "user",
            "email_verified": True,
            "created_at": "2027-01-01T00:00:00Z",
            "csrf_token": "csrf-auto-9d1",
        })))

        auto_responses = []

        async def on_response(resp):
            if "/v3/predict/auto" in resp.url:
                auto_responses.append(await resp.json())

        page.on("response", on_response)

        await page.goto(f"{BASE_URL}/inspect", wait_until="networkidle")
        await page.click('[data-testid="pipeline-mode-v3-auto"]')

        for idx, case in enumerate(CASES):
            assert case["path"].is_file(), f"Missing fixture: {case['path']}"
            # Anonymized filename: no product ID, label, or path sent to automatic predictor
            anon_name = f"upload_{idx + 1:02d}.png"
            await page.set_input_files(
                'input[type="file"]',
                {"name": anon_name, "mimeType": "image/png", "buffer": case["path"].read_bytes()},
            )

            t0 = time.perf_counter()
            await page.click('[data-testid="execute-inspection-btn"]')
            await page.wait_for_selector('[data-testid="v3-decision-label"]', timeout=60000)
            browser_ms = (time.perf_counter() - t0) * 1000.0

            model_prod_text = (await page.locator('[data-testid="v3-model-selected-product"]').inner_text()).strip()
            decision_text = (await page.locator('[data-testid="v3-decision-label"]').inner_text()).strip()
            assert f"Model-selected product: {case['expected_product']}" in model_prod_text
            assert decision_text == case["expected_decision"]
            assert await page.locator('[data-testid="v3-inspector-text"]').count() == 1
            assert await page.locator('[data-testid="v3-change-product-btn"]').count() == 1

            orig_box = await page.locator('[data-testid="v3-original-image"]').bounding_box()
            ov_box = await page.locator('[data-testid="v3-overlay-image"]').bounding_box()
            assert orig_box and ov_box
            assert abs(orig_box["width"] - ov_box["width"]) < 2.0
            assert abs(orig_box["height"] - ov_box["height"]) < 2.0

            payload = auto_responses[idx]
            abs_diff = abs(float(payload["score"]) - case["ref_score"])
            assert abs_diff <= 1e-5, f"{case['name']}: score diff {abs_diff} > 1e-5"
            assert payload["threshold"] == case["ref_threshold"]
            assert payload["product_source"] == "model_predicted"

            await page.screenshot(path=str(FIGURES_DIR / f"live_auto_{case['name']}.png"), full_page=True)

            sanitized_copy = {k: v for k, v in payload.items() if k != "anomaly_map_overlay"}
            sanitized_copy["overlay_present"] = bool(payload.get("anomaly_map_overlay"))
            sanitized_responses.append(sanitized_copy)

            results.append({
                "case": case["name"],
                "uploaded_filename": anon_name,
                "expected_product": case["expected_product"],
                "predicted_product": payload["product_id"],
                "route_correct": payload["product_id"] == case["expected_product"],
                "score": payload["score"],
                "ref_score": case["ref_score"],
                "abs_diff": abs_diff,
                "threshold": payload["threshold"],
                "decision": payload["decision"],
                "browser_decision_text": decision_text,
                "explanation_valid": payload["explanation_valid"],
                "timings_ms": payload["timings_ms"],
                "api_latency_ms": payload["latency_ms"],
                "browser_roundtrip_ms": round(browser_ms, 2),
                "credits_remaining": payload["credits_remaining"],
            })

        await browser.close()
        assert len(page_errors) == 0, f"Uncaught page errors: {page_errors}"
        assert len(auto_responses) == 4

    conn = sqlite3.connect("/tmp/phase9d1_isolated_smoke.db")
    cur = conn.cursor()
    tx_rows = cur.execute("SELECT amount, type, reference FROM credit_transactions ORDER BY created_at ASC").fetchall()
    usage_rows = cur.execute("SELECT endpoint, credits_consumed, status FROM usage_logs ORDER BY created_at ASC").fetchall()
    conn.close()

    net_balance = sum(r[0] for r in tx_rows)
    consumption_rows = [r for r in tx_rows if r[1] == "consumption"]
    assert len(consumption_rows) == 4 and net_balance == 6
    assert len(usage_rows) == 4 and all(r[0] == "/v3/predict/auto" and r[1] == 1 and r[2] == "success" for r in usage_rows)

    summary = {
        "cases": results,
        "accounting": {
            "initial_seed": 10,
            "consumption_events": len(consumption_rows),
            "net_balance": net_balance,
            "usage_logs_success": len(usage_rows),
        },
        "sanitized_responses": sanitized_responses,
    }
    (ROOT / "docs" / "phase9d1" / "live_auto_smoke_results.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({"cases": results, "accounting": summary["accounting"]}, indent=2))
    print("[PASS] All 4 anonymized live auto browser uploads matched references (0.0/<=1e-5) and accounting verified.")


if __name__ == "__main__":
    asyncio.run(main())

