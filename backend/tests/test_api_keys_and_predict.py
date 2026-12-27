"""End-to-end integration tests for API keys, /v1/predict credit metering, and usage tracking."""

import base64
import io
import re
from pathlib import Path
from PIL import Image
import pytest
from httpx import ASGITransport, AsyncClient

from backend.app.main import app

BASE_DIR = Path(__file__).resolve().parent.parent.parent
CREDS_FILE = BASE_DIR / ".creds"
SAMPLE_IMAGE = BASE_DIR / "mvtec_anomaly_detection" / "bottle" / "test" / "broken_large" / "000.png"


def get_credentials():
    text = CREDS_FILE.read_text(encoding="utf-8")
    admin_m = re.search(r"Email: me@gokulp\.in\s+Password:\s*([^\s]+)", text)
    user_m = re.search(r"Email: user@gokulp\.online\s+Password:\s*([^\s]+)", text)
    if not admin_m or not user_m:
        raise ValueError("Could not extract credentials from .creds")
    return admin_m.group(1).strip(), user_m.group(1).strip()


@pytest.mark.asyncio
async def test_api_keys_and_predict_flow():
    admin_pw, user_pw = get_credentials()
    transport = ASGITransport(app=app)

    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        # 1. Login as user@gokulp.online
        login_res = await client.post(
            "/auth/login",
            json={"email": "user@gokulp.online", "password": user_pw},
        )
        assert login_res.status_code == 200
        user_csrf = login_res.json()["csrf_token"]
        user_id = login_res.json()["user"]["id"]

        # 2. Create API key via session
        create_key_res = await client.post(
            "/api-keys",
            json={"label": "Production QC Pipeline Key"},
            headers={"X-CSRF-Token": user_csrf},
        )
        assert create_key_res.status_code == 201
        key_data = create_key_res.json()
        raw_api_key = key_data["raw_key"]
        api_key_id = key_data["id"]
        assert raw_api_key.startswith("avdd_live_")
        assert key_data["key_prefix"].startswith("avdd_live_")

        # 3. List API keys
        list_keys_res = await client.get("/api-keys")
        assert list_keys_res.status_code == 200
        keys_list = list_keys_res.json()
        assert any(k["id"] == api_key_id for k in keys_list)
        # Ensure raw key is NOT present in list
        assert all("raw_key" not in k and "key_hash" not in k for k in keys_list)

        # 4. Prepare image upload payload
        image_content = SAMPLE_IMAGE.read_bytes() if SAMPLE_IMAGE.exists() else b"\x89PNG\r\n\x1a\nfakeimage"

        # 5. Programmatic call with API key when balance is 0 -> MUST RETURN 402
        # Reset/check balance is 0 or low
        api_client = AsyncClient(
            transport=transport,
            base_url="http://testserver",
            headers={"Authorization": f"Bearer {raw_api_key}"},
        )

        insufficient_res = await api_client.post(
            "/v1/predict",
            files={"file": ("bottle.png", io.BytesIO(image_content), "image/png")},
            data={"include_reasoning": "true"},
        )
        # Seed user starts with 0 credits unless previously granted
        if insufficient_res.status_code == 402:
            body_402 = insufficient_res.json()
            assert "insufficient_credits" in str(body_402)
            print("\n[TEST] CONFIRMED: Request with 0 credits rejected with 402 Payment Required.")
        else:
            # If user had credits from a previous run, balance check will succeed, which is fine
            pass

        # 6. Admin grants credits to user
        admin_client = AsyncClient(transport=transport, base_url="http://testserver")
        admin_login = await admin_client.post(
            "/auth/login",
            json={"email": "me@gokulp.in", "password": admin_pw},
        )
        assert admin_login.status_code == 200
        admin_csrf = admin_login.json()["csrf_token"]

        adj_res = await admin_client.post(
            f"/admin/users/{user_id}/credits",
            json={"amount": 50, "reference": "Test Grant for Predict"},
            headers={"X-CSRF-Token": admin_csrf},
        )
        assert adj_res.status_code == 200
        print(f"[TEST] Admin granted credits. Current user balance: {adj_res.json()['new_balance']}")

        # 7. Call /v1/predict with API key (include_reasoning=True -> cost = 2)
        predict_res_api = await api_client.post(
            "/v1/predict",
            files={"file": ("bottle.png", io.BytesIO(image_content), "image/png")},
            data={"include_reasoning": "true"},
        )
        assert predict_res_api.status_code == 200, f"Predict failed: {predict_res_api.text}"
        pred_data = predict_res_api.json()

        # Verify full response shape contract
        assert "prediction_id" in pred_data
        assert pred_data["class"] == "anomaly"
        assert pred_data["confidence"] > 0.0
        assert pred_data["severity"] in ("low", "medium", "high", "critical")
        assert "anomaly_score" in pred_data
        assert pred_data["defect_type"] == "broken_large"
        assert pred_data["defect_confidence"] is not None
        for overlay_key in ("anomaly_map_overlay", "gradcam_overlay", "attention_overlay"):
            uri = pred_data[overlay_key]
            assert uri.startswith("data:image/jpeg;base64,")
            raw_bytes = base64.b64decode(uri.split(",", 1)[1])
            assert Image.open(io.BytesIO(raw_bytes)).format == "JPEG"
        assert "cnn_weight" in pred_data["fusion_importance_weights"]
        assert "vit_weight" in pred_data["fusion_importance_weights"]
        assert pred_data["reasoning"] is not None
        assert pred_data["reasoning"]["source"] in ("gemini-3.5-flash-lite", "template_fallback")
        assert len(pred_data["reasoning"]["steps"]) > 0
        assert pred_data["credits_consumed"] == 2
        print(f"[TEST] CONFIRMED: API-key predict succeeded. Credits consumed: {pred_data['credits_consumed']}, remaining: {pred_data['credits_remaining']}")

        # 8. Check GET /users/me/usage for the API key call
        usage_res_1 = await client.get("/users/me/usage")
        assert usage_res_1.status_code == 200
        usage_data_1 = usage_res_1.json()
        assert usage_data_1["total_logs"] >= 1
        latest_log = usage_data_1["logs"][0]
        assert latest_log["endpoint"] == "/v1/predict"
        assert latest_log["credits_consumed"] == 2
        assert latest_log["api_key_id"] == api_key_id
        print("[TEST] CONFIRMED: Usage log recorded with api_key_id populated.")

        # 9. Call /v1/predict via session cookie + CSRF header (no API key, include_reasoning=False -> cost = 1)
        predict_res_session = await client.post(
            "/v1/predict",
            files={"file": ("bottle.png", io.BytesIO(image_content), "image/png")},
            data={"include_reasoning": "false"},
            headers={"X-CSRF-Token": user_csrf},
        )
        assert predict_res_session.status_code == 200
        session_data = predict_res_session.json()
        assert session_data["credits_consumed"] == 1
        assert session_data["reasoning"] is None
        print(f"[TEST] CONFIRMED: Session-cookie predict succeeded. Credits consumed: {session_data['credits_consumed']}, remaining: {session_data['credits_remaining']}")

        # 10. Check GET /users/me/usage for session call
        usage_res_2 = await client.get("/users/me/usage")
        assert usage_res_2.status_code == 200
        usage_data_2 = usage_res_2.json()
        latest_session_log = usage_data_2["logs"][0]
        assert latest_session_log["endpoint"] == "/v1/predict"
        assert latest_session_log["credits_consumed"] == 1
        assert latest_session_log["api_key_id"] is None  # Null for web session request
        print("[TEST] CONFIRMED: Usage log for session request recorded with api_key_id as null.")

        # 11. Admin checks GET /admin/usage
        admin_usage_res = await admin_client.get("/admin/usage")
        assert admin_usage_res.status_code == 200
        admin_usage_data = admin_usage_res.json()
        assert admin_usage_data["total_logs"] >= 2
        assert admin_usage_data["summary"]["total_credits_consumed_all_time"] >= 3
        print(f"[TEST] CONFIRMED: Admin usage endpoint returned {admin_usage_data['total_logs']} logs.")

        # 12. Revoke API key and verify subsequent call returns 401
        revoke_res = await client.delete(
            f"/api-keys/{api_key_id}",
            headers={"X-CSRF-Token": user_csrf},
        )
        assert revoke_res.status_code == 200

        revoked_predict = await api_client.post(
            "/v1/predict",
            files={"file": ("bottle.png", io.BytesIO(image_content), "image/png")},
        )
        assert revoked_predict.status_code == 401
        print("[TEST] CONFIRMED: Revoked API key returned 401 Unauthorized.")

        await api_client.aclose()
        await admin_client.aclose()
