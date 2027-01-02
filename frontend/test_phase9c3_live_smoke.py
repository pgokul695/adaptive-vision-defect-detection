import asyncio
import json
import os
from pathlib import Path
import sqlite3
import time
from playwright.async_api import async_playwright

ROOT = Path(__file__).resolve().parent.parent
FIGURES_DIR = ROOT / "docs" / "phase9c3" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
BASE_URL = os.environ.get("PHASE9C3_BASE_URL", "http://127.0.0.1:3103")

CASES = [
    {
        "name": "bottle_rank58_boundary",
        "product": "bottle",
        "path": ROOT / "mvtec_anomaly_detection/bottle/train/good/061.png",
        "ref_score": 4.77800516,
        "expected_decision": "No anomaly detected",
    },
    {
        "name": "bottle_rank59_above",
        "product": "bottle",
        "path": ROOT / "mvtec_anomaly_detection/bottle/train/good/132.png",
        "ref_score": 5.32514803,
        "expected_decision": "Anomaly detected",
    },
    {
        "name": "carpet_rank58_boundary",
        "product": "carpet",
        "path": ROOT / "mvtec_anomaly_detection/carpet/train/good/052.png",
        "ref_score": 4.57836033,
        "expected_decision": "No anomaly detected",
    },
    {
        "name": "carpet_rank59_above",
        "product": "carpet",
        "path": ROOT / "mvtec_anomaly_detection/carpet/train/good/114.png",
        "ref_score": 5.58346767,
        "expected_decision": "Anomaly detected",
    },
]


async def main() -> None:
    results = []
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        context = await browser.new_context(viewport={"width": 1280, "height": 800})
        page = await context.new_page()

        page_errors = []
        page.on("pageerror", lambda e: page_errors.append(str(e)))

        # Only mock /auth/me for test session; /v3/predict hits the live local GPU backend!
        await page.route("**/auth/me", lambda r: r.fulfill(status=200, content_type="application/json", body=json.dumps({
            "id": "11111111-1111-1111-1111-111111111111",
            "email": "smoke9c3@example.com",
            "role": "user",
            "email_verified": True,
            "created_at": "2027-01-01T00:00:00Z",
            "csrf_token": "csrf-smoke-9c3",
        })))

        v3_responses = []

        async def on_response(resp):
            if "/v3/predict" in resp.url:
                v3_responses.append(await resp.json())

        page.on("response", on_response)

        await page.goto(f"{BASE_URL}/inspect", wait_until="networkidle")
        await page.click('[data-testid="pipeline-mode-v3"]')

        for idx, case in enumerate(CASES):
            assert case["path"].is_file(), f"Missing fixture: {case['path']}"
            await page.set_input_files('input[type="file"]', str(case["path"]))
            await page.select_option('[data-testid="v3-product-select"]', case["product"])

            t0 = time.perf_counter()
            await page.click('[data-testid="execute-inspection-btn"]')
            await page.wait_for_selector('[data-testid="v3-decision-label"]', timeout=60000)
            browser_ms = (time.perf_counter() - t0) * 1000.0

            decision_text = (await page.locator('[data-testid="v3-decision-label"]').inner_text()).strip()
            assert decision_text == case["expected_decision"], (
                f"{case['name']}: expected {case['expected_decision']!r}, got {decision_text!r}"
            )
            assert await page.locator('[data-testid="v3-inspector-text"]').count() == 1, (
                f"{case['name']}: expected valid inspector explanation"
            )

            # Check overlay geometry matches original aspect ratio
            orig_box = await page.locator('[data-testid="v3-original-image"]').bounding_box()
            ov_box = await page.locator('[data-testid="v3-overlay-image"]').bounding_box()
            assert orig_box and ov_box
            assert abs(orig_box["width"] - ov_box["width"]) < 2.0
            assert abs(orig_box["height"] - ov_box["height"]) < 2.0

            payload = v3_responses[idx]
            abs_diff = abs(float(payload["score"]) - case["ref_score"])
            assert abs_diff <= 1e-5, f"{case['name']}: score diff {abs_diff} > 1e-5"

            await page.screenshot(path=str(FIGURES_DIR / f"live_{case['name']}.png"), full_page=True)
            results.append({
                "case": case["name"],
                "product": payload["product_id"],
                "score": payload["score"],
                "ref_score": case["ref_score"],
                "abs_diff": abs_diff,
                "threshold": payload["threshold"],
                "decision": payload["decision"],
                "browser_decision_text": decision_text,
                "explanation_valid": payload["explanation_valid"],
                "orig_hw": payload["technical_evidence"]["orig_hw"],
                "latency_ms": payload["latency_ms"],
                "browser_roundtrip_ms": round(browser_ms, 2),
                "credits_remaining": payload["credits_remaining"],
            })

        await browser.close()
        assert len(page_errors) == 0, f"Uncaught page errors: {page_errors}"
        assert len(v3_responses) == 4, f"Expected exactly 4 /v3/predict calls, got {len(v3_responses)}"

    # Verify isolated SQLite accounting events
    conn = sqlite3.connect("/tmp/phase9c3_isolated_smoke.db")
    cur = conn.cursor()
    tx_rows = cur.execute("SELECT amount, type, reference FROM credit_transactions ORDER BY created_at ASC").fetchall()
    usage_rows = cur.execute("SELECT endpoint, credits_consumed, status FROM usage_logs ORDER BY created_at ASC").fetchall()
    conn.close()

    net_balance = sum(r[0] for r in tx_rows)
    consumption_rows = [r for r in tx_rows if r[1] == "consumption"]
    assert len(consumption_rows) == 4, f"Expected 4 consumption rows, got {consumption_rows}"
    assert net_balance == 6, f"Expected remaining balance 6 from 10, got {net_balance}"
    assert len(usage_rows) == 4 and all(r[1] == 1 and r[2] == "success" for r in usage_rows)

    summary = {
        "cases": results,
        "accounting": {
            "initial_seed": 10,
            "consumption_events": len(consumption_rows),
            "net_balance": net_balance,
            "usage_logs_success": len(usage_rows),
        },
    }
    (ROOT / "docs" / "phase9c3" / "live_smoke_results.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print("[PASS] All 4 live calibration-normal browser uploads matched references (<=1e-5) and accounting verified.")


if __name__ == "__main__":
    asyncio.run(main())

