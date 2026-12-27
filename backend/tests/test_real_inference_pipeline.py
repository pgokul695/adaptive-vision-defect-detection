"""Comprehensive integration tests for the real ML inference pipeline at POST /v1/predict.

Verifies:
1. Real anomalous bottle prediction with 5-view TTA subclassifier and explainability.
2. Real normal bottle prediction with calibrated decision threshold.
3. Concurrency locking test (3 simultaneous requests via asyncio.gather).
4. Failure path on corrupt/invalid image upload (clean 400, 0 credits, usage log error).
5. Category mismatch rejection (clean 400, only 'bottle' supported).
"""

import asyncio
import io
import re
import uuid
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient
from PIL import Image
from sqlalchemy import select

from backend.app.core.config import settings
from backend.app.db.models import CreditTransaction, CreditTransactionType, UsageLog, User
from backend.app.db.session import AsyncSessionLocal
from backend.app.main import app

BASE_DIR = Path(__file__).resolve().parent.parent.parent
CREDS_FILE = BASE_DIR / ".creds"
ANOMALOUS_IMAGE = BASE_DIR / "mvtec_anomaly_detection" / "bottle" / "test" / "broken_large" / "000.png"
NORMAL_IMAGE = BASE_DIR / "mvtec_anomaly_detection" / "bottle" / "test" / "good" / "000.png"


def get_user_credentials():
    text = CREDS_FILE.read_text(encoding="utf-8")
    user_m = re.search(r"Email: user@gokulp\.online\s+Password:\s*([^\s]+)", text)
    if not user_m:
        raise ValueError("Could not extract user credentials from .creds")
    return "user@gokulp.online", user_m.group(1).strip()


async def get_authenticated_client(transport):
    email, password = get_user_credentials()
    client = AsyncClient(transport=transport, base_url="http://testserver")
    login_res = await client.post("/auth/login", json={"email": email, "password": password})
    assert login_res.status_code == 200
    csrf_token = login_res.json()["csrf_token"]
    user_id = uuid.UUID(login_res.json()["user"]["id"])

    # Create an API key for programmatic requests
    key_res = await client.post(
        "/api-keys",
        json={"label": "Inference Test Key"},
        headers={"X-CSRF-Token": csrf_token},
    )
    assert key_res.status_code == 201
    raw_api_key = key_res.json()["raw_key"]

    api_client = AsyncClient(
        transport=transport,
        base_url="http://testserver",
        headers={"Authorization": f"Bearer {raw_api_key}"},
        timeout=60.0,
    )
    return api_client, user_id, raw_api_key


@pytest.mark.asyncio
async def test_real_inference_anomalous_bottle():
    """Test full real ML inference pipeline on an authentic anomalous bottle sample."""
    transport = ASGITransport(app=app)
    api_client, user_id, _ = await get_authenticated_client(transport)

    async with api_client:
        # Check initial balance
        async with AsyncSessionLocal() as db:
            user = await db.get(User, user_id)
            # Ensure sufficient credits
            db.add(CreditTransaction(user_id=user_id, amount=100, type=CreditTransactionType.ADMIN_ADJUSTMENT))
            await db.commit()

        image_bytes = ANOMALOUS_IMAGE.read_bytes()
        files = {"file": ("000.png", image_bytes, "image/png")}
        data = {"include_reasoning": "true"}

        res = await api_client.post("/v1/predict", files=files, data=data)
        assert res.status_code == 200, f"Predict failed: {res.text}"
        result = res.json()

        # Contract assertions
        assert "prediction_id" in result
        assert result["class"] == "anomaly"
        assert result["anomaly_score"] >= settings.DECISION_THRESHOLD
        assert result["confidence"] >= 0.50
        assert result["severity"] in ("medium", "high", "critical")
        assert result["defect_type"] in ("broken_large", "broken_small", "contamination")
        assert result["defect_confidence"] is not None and result["defect_confidence"] > 0.0

        # Base64 JPEG overlays (matching render_heatmap_to_base64_overlay contract)
        import base64 as _b64, io as _io
        from PIL import Image as _PILImage
        for key in ("anomaly_map_overlay", "gradcam_overlay", "attention_overlay"):
            uri = result[key]
            assert uri.startswith("data:image/jpeg;base64,")
            raw = _b64.b64decode(uri.split(",", 1)[1])
            assert _PILImage.open(_io.BytesIO(raw)).format == "JPEG"

        # Fusion weights
        fusion = result["fusion_importance_weights"]
        assert 0.0 <= fusion["cnn_weight"] <= 1.0
        assert 0.0 <= fusion["vit_weight"] <= 1.0

        # Reasoning details
        reasoning = result["reasoning"]
        assert reasoning is not None
        assert len(reasoning["text"]) > 20
        assert reasoning["source"] in ("gemini-3.5-flash-lite", "template_fallback")
        assert len(reasoning["steps"]) >= 3

        # Credits & latency
        assert result["credits_consumed"] == 2
        assert result["latency_ms"] > 0.0


@pytest.mark.asyncio
async def test_real_inference_normal_bottle():
    """Test full real ML inference pipeline on an authentic normal (good) bottle sample."""
    transport = ASGITransport(app=app)
    api_client, user_id, _ = await get_authenticated_client(transport)

    async with api_client:
        image_bytes = NORMAL_IMAGE.read_bytes()
        files = {"file": ("000.png", image_bytes, "image/png")}
        data = {"include_reasoning": "true"}

        res = await api_client.post("/v1/predict", files=files, data=data)
        assert res.status_code == 200, f"Predict failed: {res.text}"
        result = res.json()

        assert result["class"] == "normal"
        assert result["anomaly_score"] < settings.DECISION_THRESHOLD
        assert result["defect_type"] is None
        assert result["defect_confidence"] is None
        assert result["severity"] == "low"
        assert result["anomaly_map_overlay"].startswith("data:image/jpeg;base64,")
        import base64 as _b64, io as _io
        from PIL import Image as _PILImage
        raw_norm = _b64.b64decode(result["anomaly_map_overlay"].split(",", 1)[1])
        assert _PILImage.open(_io.BytesIO(raw_norm)).format == "JPEG"


@pytest.mark.asyncio
async def test_concurrent_inference_locking():
    """Test that concurrent requests queue behind the global inference lock without corrupted state."""
    transport = ASGITransport(app=app)
    api_client, user_id, _ = await get_authenticated_client(transport)

    async with api_client:
        image_bytes_anom = ANOMALOUS_IMAGE.read_bytes()
        image_bytes_norm = NORMAL_IMAGE.read_bytes()

        async def send_req(img_data: bytes, req_id: int):
            files = {"file": (f"test_{req_id}.png", img_data, "image/png")}
            data = {"include_reasoning": "false"}  # test GPU lock without extra network variance
            return await api_client.post("/v1/predict", files=files, data=data)

        # Launch 3 concurrent requests (2 anomalous, 1 normal)
        tasks = [
            send_req(image_bytes_anom, 1),
            send_req(image_bytes_norm, 2),
            send_req(image_bytes_anom, 3),
        ]
        responses = await asyncio.gather(*tasks)

        assert all(r.status_code == 200 for r in responses)
        res1, res2, res3 = [r.json() for r in responses]

        # Verify correct uncrossed results
        assert res1["class"] == "anomaly"
        assert res2["class"] == "normal"
        assert res3["class"] == "anomaly"
        assert res1["prediction_id"] != res3["prediction_id"]


@pytest.mark.asyncio
async def test_failure_on_corrupt_image():
    """Test deliberate failure on corrupt/non-image upload: 400, 0 credits, usage_log error row."""
    transport = ASGITransport(app=app)
    api_client, user_id, _ = await get_authenticated_client(transport)

    async with api_client:
        # Check initial credit balance
        async with AsyncSessionLocal() as db:
            bal_stmt = select(User).where(User.id == user_id)
            user = (await db.execute(bal_stmt)).scalar_one()

        corrupt_bytes = b"NOT_A_REAL_IMAGE_DATA_0123456789"
        files = {"file": ("broken.png", corrupt_bytes, "image/png")}

        res = await api_client.post("/v1/predict", files=files)
        assert res.status_code == 400
        assert "Corrupted or invalid image" in res.json()["detail"]

        # Confirm an error row exists in usage_logs with credits_consumed = 0
        async with AsyncSessionLocal() as db:
            log_stmt = (
                select(UsageLog)
                .where(UsageLog.user_id == user_id, UsageLog.status == "error")
                .order_by(UsageLog.created_at.desc())
            )
            latest_error_log = (await db.execute(log_stmt)).scalars().first()
            assert latest_error_log is not None
            assert latest_error_log.credits_consumed == 0
            assert latest_error_log.status == "error"


@pytest.mark.asyncio
async def test_category_mismatch_rejected():
    """Test category mismatch rejection returns clean 400."""
    transport = ASGITransport(app=app)
    api_client, user_id, _ = await get_authenticated_client(transport)

    async with api_client:
        image_bytes = ANOMALOUS_IMAGE.read_bytes()
        files = {"file": ("000.png", image_bytes, "image/png")}
        data = {"category": "transistor"}

        res = await api_client.post("/v1/predict", files=files, data=data)
        assert res.status_code == 400
        assert "Only 'bottle' is currently supported" in res.json()["detail"]
