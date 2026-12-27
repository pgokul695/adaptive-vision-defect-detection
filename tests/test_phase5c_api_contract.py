"""Phase 5C API contract tests for POST /v2/predict (authenticated, non-production test account)."""
from __future__ import annotations

import base64
import io
import json
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient
from PIL import Image

from backend.app.main import app
from backend.tests.test_real_inference_pipeline import get_authenticated_client

ROOT_DIR = Path(__file__).resolve().parent.parent
AD1_DIR = ROOT_DIR / "mvtec_anomaly_detection"


@pytest.mark.asyncio
async def test_phase5c_v2_predict_all_product_cases_and_errors():
    transport = ASGITransport(app=app)
    api_client, _, _ = await get_authenticated_client(transport)
    records = []

    async with api_client:
        # 1. Normal bottle
        r_norm = await api_client.post(
            "/v2/predict",
            files={"file": ("good.png", (AD1_DIR / "bottle/test/good/000.png").read_bytes(), "image/png")},
        )
        assert r_norm.status_code == 200, r_norm.text
        b_norm = r_norm.json()
        assert b_norm["predicted_product"] == "bottle"
        assert b_norm["decision"] == "normal"
        assert b_norm["defect_type"] is None
        assert b_norm["typing_available"] is True
        records.append({"case": "normal_bottle", **{k: b_norm[k] for k in ("predicted_product", "decision", "defect_type", "typing_available", "detector_score", "detector_threshold")}})

        # 2. Anomalous bottle
        r_anom = await api_client.post(
            "/v2/predict",
            files={"file": ("broken_large.png", (AD1_DIR / "bottle/test/broken_large/000.png").read_bytes(), "image/png")},
        )
        assert r_anom.status_code == 200, r_anom.text
        b_anom = r_anom.json()
        assert b_anom["predicted_product"] == "bottle"
        assert b_anom["decision"] == "anomaly"
        assert b_anom["defect_type"] == "broken_large"
        records.append({"case": "anomalous_bottle", **{k: b_anom[k] for k in ("predicted_product", "decision", "defect_type", "typing_available", "detector_score", "detector_threshold")}})

        # 3. Toothbrush (typing_available=False)
        r_tb = await api_client.post(
            "/v2/predict",
            files={"file": ("tb.png", (AD1_DIR / "toothbrush/test/defective/000.png").read_bytes(), "image/png")},
        )
        assert r_tb.status_code == 200, r_tb.text
        b_tb = r_tb.json()
        assert b_tb["predicted_product"] == "toothbrush"
        assert b_tb["typing_available"] is False
        assert b_tb["defect_type"] is None
        records.append({"case": "toothbrush", **{k: b_tb[k] for k in ("predicted_product", "decision", "defect_type", "typing_available", "detector_score", "detector_threshold")}})

        # 4. Misrouted cable (missing_cable/006.png -> metal_nut; never exposes ground truth or offline wrong-route flag)
        r_mis = await api_client.post(
            "/v2/predict",
            files={"file": ("006.png", (AD1_DIR / "cable/test/missing_cable/006.png").read_bytes(), "image/png")},
        )
        assert r_mis.status_code == 200, r_mis.text
        b_mis = r_mis.json()
        assert b_mis["predicted_product"] == "metal_nut"
        assert "UNSUPPORTED_WRONG_ROUTE" not in str(b_mis)
        records.append({"case": "misrouted_cable", **{k: b_mis[k] for k in ("predicted_product", "decision", "defect_type", "typing_available", "detector_score", "detector_threshold")}})

        # 5. Alternating product + rectangular aspect-ratio overlay alignment
        rect_buf = io.BytesIO()
        Image.new("RGB", (240, 120), color=(120, 140, 160)).save(rect_buf, format="PNG")
        r_rect = await api_client.post(
            "/v2/predict",
            files={"file": ("rect.png", rect_buf.getvalue(), "image/png")},
        )
        assert r_rect.status_code == 200, r_rect.text
        b_rect = r_rect.json()
        dec_rect = Image.open(io.BytesIO(base64.b64decode(b_rect["anomaly_map_overlay"].split(",", 1)[1])))
        assert dec_rect.format == "JPEG"
        assert dec_rect.size == (240, 120)

        # 6. Invalid file -> 400
        r_inv = await api_client.post("/v2/predict", files={"file": ("bad.txt", b"not_an_image", "text/plain")})
        assert r_inv.status_code == 400

    # 7. Unauthenticated -> 401
    async with AsyncClient(transport=transport, base_url="http://test") as unauth_client:
        r_unauth = await unauth_client.post(
            "/v2/predict",
            files={"file": ("good.png", (AD1_DIR / "bottle/test/good/000.png").read_bytes(), "image/png")},
        )
        assert r_unauth.status_code == 401

    out_dir = ROOT_DIR / "docs/phase5c"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "api_contract_checks.json").write_text(json.dumps(records, indent=2), encoding="utf-8")

