"""Phase 0 regression tests for legacy bottle ML pipeline and FastAPI contracts.

Runs completely isolated from PostgreSQL, Stripe, and Resend:
- Tests Stage2Model + Stage3 Linear SVM + Explainability + Template Reasoning.
- Tests POST /v1/predict API contract, category validation, corrupt image handling,
  and credit non-deduction on failed inference using mocked DB/auth dependencies.
"""

import io
import uuid
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import joblib
import numpy as np
import pytest
import torch
import yaml
from httpx import ASGITransport, AsyncClient
from PIL import Image

from backend.app.core.deps import Principal, get_current_principal
from backend.app.db.models import User, UserRole
from backend.app.db.session import get_db
from backend.app.main import app
from model.explainability import (
    compute_attention_rollout,
    compute_fusion_importance,
    compute_gradcam,
)
from model.pipeline import Stage2Model
from model.reasoning import EvidencePackage, generate_reasoning

ROOT_DIR = Path(__file__).resolve().parent.parent
ANOMALOUS_BOTTLE = ROOT_DIR / "mvtec_anomaly_detection" / "bottle" / "test" / "broken_large" / "000.png"
NORMAL_BOTTLE = ROOT_DIR / "mvtec_anomaly_detection" / "bottle" / "test" / "good" / "000.png"


def test_stage2_and_explainability_cpu_deterministic():
    """Verify Stage2Model loads stage2_finetuned.pt and produces deterministic outputs."""
    with open(ROOT_DIR / "model/config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    model = Stage2Model.from_config(cfg)
    ckpt = torch.load(ROOT_DIR / "model/checkpoints/stage2_finetuned.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt.get("model_state_dict", ckpt))
    model.eval()

    x = torch.zeros(1, 3, 224, 224)
    with torch.no_grad():
        out1 = model(x)
        out2 = model(x)

    assert out1["anomaly_map"].shape == (1, 1, 224, 224)
    assert out1["anomaly_score"].shape == (1,)
    assert torch.allclose(out1["anomaly_map"], out2["anomaly_map"])
    assert torch.allclose(out1["anomaly_score"], out2["anomaly_score"])

    gcam = compute_gradcam(model, x)
    assert gcam["combined_cam"].shape == (1, 1, 224, 224)
    assert len(gcam["stage_cams"]) == 4

    attn = compute_attention_rollout(model, x, method="final_block")
    assert attn["attention_map"].shape == (1, 1, 224, 224)

    fus = compute_fusion_importance(model, x)
    assert len(fus["cnn_weights"]) == 4
    assert len(fus["vit_weights"]) == 4


def test_svm_artifact_compatibility():
    """Verify Stage 3 Linear SVM artifact loads and expects 1024-d P1..P4 features."""
    pkg = joblib.load(ROOT_DIR / "model/checkpoints/subclassifier_svm.joblib")
    assert pkg["levels"] == ["P1", "P2", "P3", "P4"]
    assert pkg["idx_to_class"] == {0: "broken_large", 1: "broken_small", 2: "contamination"}
    dummy = np.zeros((1, 1024), dtype=np.float32)
    scaled = pkg["scaler"].transform(dummy)
    probs = pkg["classifier"].predict_proba(scaled)
    assert probs.shape == (1, 3)


def test_reasoning_template_fallback():
    """Verify deterministic template reasoning fallback without external API calls."""
    ev = EvidencePackage(
        category="bottle",
        anomaly_score=0.98,
        decision="anomalous",
        defect_type="broken_large",
        confidence=0.95,
        region="center-left",
        fusion_summary={"cnn_weights": [0.5, 0.5, 0.5, 0.5], "vit_weights": [0.5, 0.5, 0.5, 0.5]},
        threshold=0.617,
    )
    res = generate_reasoning(ev, overlay_image=None, force_fallback=True)
    assert res["source"] == "template_fallback"
    assert res["consistency_flag"] is True
    assert "broken_large" in res["text"]


@pytest.mark.asyncio
async def test_predict_api_contract_isolated():
    """Verify POST /v1/predict contract, error handling, and credit safety with mocked DB."""
    fake_user = User(
        id=uuid.uuid4(),
        email="test@example.com",
        hashed_password="x",
        role=UserRole.USER,
        email_verified=True,
    )
    fake_key = MagicMock()
    fake_key.id = uuid.uuid4()
    fake_principal = Principal(
        user=fake_user,
        auth_method="api_key",
        api_key=fake_key,
    )

    mock_db = AsyncMock()
    mock_db.add = MagicMock()
    mock_db.commit = AsyncMock()
    mock_db.rollback = AsyncMock()

    async def override_get_db():
        yield mock_db

    async def override_principal():
        return fake_principal

    # Test 1: Unauthenticated request without override -> 401
    app.dependency_overrides.clear()
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as client:
        res_unauth = await client.post("/v1/predict")
        assert res_unauth.status_code == 401

    # Now apply isolated overrides
    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_current_principal] = override_principal

    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as client:
            # Test 2: Unsupported product category -> 400, no credits deducted
            with patch("backend.app.api.routes.predict.log_usage_failure", new=AsyncMock()):
                with patch("backend.app.api.routes.predict.consume_credits", new=AsyncMock()) as mock_deduct:
                    res_cat = await client.post(
                        "/v1/predict",
                        files={"file": ("test.png", io.BytesIO(b"fake"), "image/png")},
                        data={"category": "cable", "include_reasoning": "false"},
                    )
                    assert res_cat.status_code == 400
                    assert "bottle" in res_cat.json()["detail"].lower()
                    mock_deduct.assert_not_called()

            # Test 3: Corrupt image -> 400, no credits deducted
            with patch("backend.app.api.routes.predict.log_usage_failure", new=AsyncMock()):
                with patch("backend.app.api.routes.predict.consume_credits", new=AsyncMock()) as mock_deduct:
                    res_corrupt = await client.post(
                        "/v1/predict",
                        files={"file": ("bad.png", io.BytesIO(b"not-an-image"), "image/png")},
                        data={"include_reasoning": "false"},
                    )
                    assert res_corrupt.status_code == 400
                    mock_deduct.assert_not_called()

            # Test 4: Real anomalous bottle image -> 200, 1 credit deducted (include_reasoning=false)
            if ANOMALOUS_BOTTLE.is_file():
                with patch("backend.app.api.routes.predict.consume_credits", new=AsyncMock(return_value=99)) as mock_deduct:
                    res_ok = await client.post(
                        "/v1/predict",
                        files={"file": ("000.png", io.BytesIO(ANOMALOUS_BOTTLE.read_bytes()), "image/png")},
                        data={"include_reasoning": "false"},
                    )
                    assert res_ok.status_code == 200
                    body = res_ok.json()
                    assert body["class"] == "anomaly"
                    assert body["anomaly_score"] >= 0.617
                    assert body["defect_type"] in ("broken_large", "broken_small", "contamination")
                    assert body["credits_consumed"] == 1
                    assert body["credits_remaining"] == 99
                    assert "anomaly_map_overlay" in body
                    assert "gradcam_overlay" in body
                    assert "attention_overlay" in body
                    mock_deduct.assert_awaited_once()
    finally:
        app.dependency_overrides.clear()
