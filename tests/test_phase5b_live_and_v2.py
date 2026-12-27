"""Phase 5B tests: live AD1 pipeline, missing artifacts, LRU bank isolation, MIME, and POST /v2/predict."""
from __future__ import annotations

import asyncio
import base64
import io
from pathlib import Path

import numpy as np
import pytest
from httpx import ASGITransport
from PIL import Image

from backend.app.main import app
from backend.tests.test_real_inference_pipeline import get_authenticated_client
from model.stage5.ad1_live_pipeline import AD1LivePipeline, render_display_overlay_jpeg

ROOT_DIR = Path(__file__).resolve().parent.parent
AD1_DIR = ROOT_DIR / "mvtec_anomaly_detection"


def test_missing_artifacts_raise_explicit_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        AD1LivePipeline(router_path=tmp_path / "missing_router.joblib")
    with pytest.raises(FileNotFoundError):
        AD1LivePipeline(banks_dir=tmp_path / "missing_banks")


def test_rectangular_overlay_alignment_and_jpeg_mime():
    img = np.zeros((120, 240, 3), dtype=np.uint8)
    raw_map = np.linspace(10.0, 80.0, 224 * 224, dtype=np.float32).reshape(224, 224)
    uri = render_display_overlay_jpeg(img, raw_map)
    assert uri.startswith("data:image/jpeg;base64,")
    decoded = Image.open(io.BytesIO(base64.b64decode(uri.split(",", 1)[1])))
    assert decoded.format == "JPEG"
    assert decoded.size == (240, 120)


def test_live_pipeline_normal_anomalous_toothbrush_and_lru_isolation():
    pipe = AD1LivePipeline(max_resident_banks=2)

    # Normal bottle
    res_norm = pipe.predict((AD1_DIR / "bottle/test/good/000.png").read_bytes())
    assert res_norm["predicted_product"] == "bottle"
    assert res_norm["routing_mode"] == "closed_set_15"
    assert res_norm["decision"] == "normal"
    assert res_norm["defect_type"] is None
    assert res_norm["typing_available"] is True

    # Anomalous bottle
    res_anom = pipe.predict((AD1_DIR / "bottle/test/broken_large/000.png").read_bytes())
    assert res_anom["predicted_product"] == "bottle"
    assert res_anom["decision"] == "anomaly"
    assert res_anom["defect_type"] == "broken_large"

    # Toothbrush (typing_available=False)
    res_tb = pipe.predict((AD1_DIR / "toothbrush/test/defective/000.png").read_bytes())
    assert res_tb["predicted_product"] == "toothbrush"
    assert res_tb["typing_available"] is False
    assert res_tb["defect_type"] is None

    # Alternating products & bounded LRU cache (max 2)
    res_cable = pipe.predict((AD1_DIR / "cable/test/bent_wire/000.png").read_bytes())
    assert res_cable["predicted_product"] == "cable"
    assert len(pipe.resident_bank_categories()) <= 2


@pytest.mark.asyncio
async def test_v2_predict_endpoint_and_invalid_upload():
    transport = ASGITransport(app=app)
    api_client, _, _ = await get_authenticated_client(transport)
    async with api_client:
        # Valid anomalous bottle
        img_bytes = (AD1_DIR / "bottle/test/broken_large/000.png").read_bytes()
        res = await api_client.post("/v2/predict", files={"file": ("000.png", img_bytes, "image/png")})
        assert res.status_code == 200, res.text
        body = res.json()
        assert body["predicted_product"] == "bottle"
        assert body["routing_mode"] == "closed_set_15"
        assert body["decision"] == "anomaly"
        assert body["defect_type"] == "broken_large"
        assert body["overlay_mime"] == "image/jpeg"
        assert body["anomaly_map_overlay"].startswith("data:image/jpeg;base64,")
        raw = base64.b64decode(body["anomaly_map_overlay"].split(",", 1)[1])
        assert Image.open(io.BytesIO(raw)).format == "JPEG"

        # Invalid upload
        bad_res = await api_client.post("/v2/predict", files={"file": ("bad.txt", b"not_an_image", "text/plain")})
        assert bad_res.status_code == 400

