"""Isolated FastAPI tests for opt-in POST /v3/predict/auto (synthetic router outputs, accounting, queue)."""

from __future__ import annotations

import asyncio
import io
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch
import uuid

import numpy as np
from PIL import Image
import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from backend.app.api.routes import predict_v3
from backend.app.core.config import settings
from backend.app.core.deps import Principal, get_current_principal
from backend.app.db.models import APIKey, Base, CreditTransaction, CreditTransactionType, UsageLog, User, UserRole
from backend.app.db.session import get_db
from backend.app.main import app
from backend.app.services.credits import get_user_credit_balance


def _png_bytes(w: int = 64, h: int = 48) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), color=(120, 130, 140)).save(buf, format="PNG")
    return buf.getvalue()


class _FakeRouter:
    def __init__(self, route_value: str | None = "bottle", conf: float = 0.99) -> None:
        self.route_value = route_value
        self.conf = conf

    def predict(self, pil_img: Image.Image):
        return SimpleNamespace(
            best_candidate_category=self.route_value,
            calibrated_confidence=self.conf,
            classification_score=self.conf,
            status="known",
        )


class _FakeAutoAdapter:
    def __init__(self, anomaly_products: set[str] | None = None, fail_products: set[str] | None = None, delay_s: float = 0.0) -> None:
        self.anomaly_products = anomaly_products or {"metal_nut", "bottle"}
        self.fail_products = fail_products or set()
        self.delay_s = delay_s
        self.calls: list[tuple[str, tuple[int, int]]] = []
        self._lock = threading.Lock()
        self.current_concurrent = 0
        self.max_concurrent = 0

    def predict(self, product: str, image_input: bytes | Image.Image) -> dict:
        with self._lock:
            self.current_concurrent += 1
            self.max_concurrent = max(self.max_concurrent, self.current_concurrent)
            size = image_input.size if isinstance(image_input, Image.Image) else (0, 0)
            self.calls.append((product, size))
        try:
            if product == "toothbrush":
                raise AssertionError("toothbrush inference must NEVER execute")
            if self.delay_s > 0:
                time.sleep(self.delay_s)
            if product in self.fail_products:
                raise FileNotFoundError(f"Bank unavailable for {product}")

            m = np.full((448, 448), 4.0, dtype=np.float32)
            tau = 4.0
            if product in self.anomaly_products:
                m[10:60, 10:60] = 5.0
            sc = float(np.sort(m.ravel())[-2008:].mean())
            w, h = size
            return {
                "product": product,
                "detector_id": "S0_58_A448_G3",
                "score": sc,
                "threshold": tau,
                "decision": "anomaly" if sc > tau else "normal",
                "map_448": m,
                "native_shape": (h, w),
                "provenance": {"bank_sha256": f"{product}_sha_" + ("a" * 50)},
                "timings_ms": {"bank_load": 1.0, "backbone": 2.0, "nn_and_map": 3.0},
            }
        finally:
            with self._lock:
                self.current_concurrent -= 1


@pytest.mark.asyncio
async def test_v3_auto_disabled_contradictory_and_missing_manual_product() -> None:
    fake_principal = Principal(
        user=SimpleNamespace(id=uuid.uuid4(), email="auto@example.com", role="user", credit_balance=100),
        auth_method="api_key",
    )
    app.dependency_overrides[get_current_principal] = lambda: fake_principal
    app.dependency_overrides[get_db] = lambda: None
    predict_v3._V3_QUEUE = predict_v3.BoundedInferenceQueue(max_waiting=2)
    try:
        transport = ASGITransport(app=app)
        img = _png_bytes()
        # 1. Disabled by default -> 503 and no model loads
        with (
            patch.object(settings, "ENABLE_V3_AUTO_ROUTE", False),
            patch.object(predict_v3, "get_s058_adapter") as m_ad,
            patch.object(predict_v3, "get_s058_router") as m_rt,
        ):
            async with AsyncClient(transport=transport, base_url="http://testserver") as c:
                r = await c.post("/v3/predict/auto", files={"file": ("u.png", img, "image/png")})
            assert r.status_code == 503
            m_ad.assert_not_called()
            m_rt.assert_not_called()

        # 2. Contradictory requests & missing manual product
        with patch.object(settings, "ENABLE_V3_AUTO_ROUTE", True), patch.object(settings, "ENABLE_V3_PREDICT", True):
            async with AsyncClient(transport=transport, base_url="http://testserver") as c:
                r_c1 = await c.post("/v3/predict/auto", data={"product_id": "bottle"}, files={"file": ("u.png", img, "image/png")})
                assert r_c1.status_code == 400
                r_c2 = await c.post("/v3/predict", data={"product_id": "bottle", "routing_mode": "auto"}, files={"file": ("u.png", img, "image/png")})
                assert r_c2.status_code == 400
                r_miss = await c.post("/v3/predict", files={"file": ("u.png", img, "image/png")})
                assert r_miss.status_code == 422
    finally:
        app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_v3_auto_failure_modes_and_isolated_accounting(tmp_path) -> None:
    db_path = tmp_path / "auto_acct.db"
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_path}", poolclass=NullPool, connect_args={"timeout": 30})
    async with engine.begin() as conn:
        await conn.run_sync(
            lambda sc: Base.metadata.create_all(
                sc, tables=[User.__table__, APIKey.__table__, CreditTransaction.__table__, UsageLog.__table__]
            )
        )
    SessionMaker = async_sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)
    user_id = uuid.uuid4()
    async with SessionMaker() as db:
        db.add(User(id=user_id, email="auto_acct@example.com", hashed_password="x", role=UserRole.USER, email_verified=True))
        db.add(CreditTransaction(user_id=user_id, amount=10, type=CreditTransactionType.PURCHASE, reference="seed_10"))
        await db.commit()

    async def override_get_db():
        async with SessionMaker() as s:
            yield s

    app.dependency_overrides[get_current_principal] = lambda: Principal(
        user=SimpleNamespace(id=user_id, email="auto_acct@example.com", role="user", credit_balance=10), auth_method="api_key"
    )
    app.dependency_overrides[get_db] = override_get_db
    predict_v3._V3_QUEUE = predict_v3.BoundedInferenceQueue(max_waiting=2)

    try:
        transport = ASGITransport(app=app)
        img = _png_bytes(120, 80)  # Verify original-resolution (120, 80) reaches detector, not 224x224
        adapter = _FakeAutoAdapter(anomaly_products={"metal_nut"}, fail_products={"screw"})

        with (
            patch.object(settings, "ENABLE_V3_AUTO_ROUTE", True),
            patch.object(predict_v3, "get_s058_adapter", return_value=adapter),
            patch.object(predict_v3, "get_background_session_maker", return_value=SessionMaker),
        ):
            async with AsyncClient(transport=transport, base_url="http://testserver") as c:
                # A. cable -> metal_nut (unchanged anomaly) -> charges 1 credit, orig_hw=[80, 120]
                with patch.object(predict_v3, "get_s058_router", return_value=_FakeRouter("metal_nut")):
                    r_mn = await c.post("/v3/predict/auto", files={"file": ("u1.png", img, "image/png")})
                assert r_mn.status_code == 200
                d_mn = r_mn.json()
                assert d_mn["status"] == "predicted" and d_mn["product_id"] == "metal_nut"
                assert d_mn["product_source"] == "model_predicted" and d_mn["decision"] == "anomaly"
                assert d_mn["technical_evidence"]["orig_hw"] == [80, 120]
                assert adapter.calls[-1] == ("metal_nut", (120, 80))
                assert d_mn["credits_consumed"] == 1 and d_mn["credits_remaining"] == 9

                # B. Wrong route changing alarm: bottle image routed to carpet (normal) -> uses carpet bank
                with patch.object(predict_v3, "get_s058_router", return_value=_FakeRouter("carpet")):
                    r_cp = await c.post("/v3/predict/auto", files={"file": ("u2.png", img, "image/png")})
                assert r_cp.status_code == 200 and r_cp.json()["decision"] == "normal"
                assert r_cp.json()["credits_remaining"] == 8

                # C. toothbrush -> abstained, 0 net charge, never calls adapter("toothbrush")
                with patch.object(predict_v3, "get_s058_router", return_value=_FakeRouter("toothbrush")):
                    r_tb = await c.post("/v3/predict/auto", files={"file": ("u3.png", img, "image/png")})
                assert r_tb.status_code == 200
                d_tb = r_tb.json()
                assert d_tb["status"] == "abstained" and d_tb["decision"] == "abstained"
                assert d_tb["score"] is None and d_tb["anomaly_map_overlay"] is None
                assert d_tb["credits_consumed"] == 0 and d_tb["credits_remaining"] == 8

                # D. Unavailable bank ("screw") -> abstained, 0 net charge, no fallback to carpet
                with patch.object(predict_v3, "get_s058_router", return_value=_FakeRouter("screw")):
                    r_un = await c.post("/v3/predict/auto", files={"file": ("u4.png", img, "image/png")})
                assert r_un.status_code == 200 and r_un.json()["status"] == "abstained"
                assert r_un.json()["credits_consumed"] == 0 and r_un.json()["credits_remaining"] == 8

                # E. Invalid router output (None / "") -> abstained, 0 net charge
                with patch.object(predict_v3, "get_s058_router", return_value=_FakeRouter(None)):
                    r_inv = await c.post("/v3/predict/auto", files={"file": ("u5.png", img, "image/png")})
                assert r_inv.status_code == 200 and r_inv.json()["status"] == "abstained"
                assert r_inv.json()["credits_consumed"] == 0 and r_inv.json()["credits_remaining"] == 8

        async with SessionMaker() as db:
            assert await get_user_credit_balance(db, user_id) == 8
    finally:
        app.dependency_overrides.clear()
        await engine.dispose()


@pytest.mark.asyncio
async def test_v3_auto_and_manual_shared_queue_contention() -> None:
    app.dependency_overrides[get_current_principal] = lambda: Principal(
        user=SimpleNamespace(id=uuid.uuid4(), email="q@example.com", role="user", credit_balance=100), auth_method="api_key"
    )
    app.dependency_overrides[get_db] = lambda: None
    predict_v3._V3_QUEUE = predict_v3.BoundedInferenceQueue(max_waiting=2)

    try:
        transport = ASGITransport(app=app)
        img = _png_bytes()
        adapter = _FakeAutoAdapter(delay_s=0.15)
        with (
            patch.object(settings, "ENABLE_V3_PREDICT", True),
            patch.object(settings, "ENABLE_V3_AUTO_ROUTE", True),
            patch.object(predict_v3, "consume_credits", return_value=99),
            patch.object(predict_v3, "get_s058_adapter", return_value=adapter),
            patch.object(predict_v3, "get_s058_router", return_value=_FakeRouter("bottle")),
        ):
            async with AsyncClient(transport=transport, base_url="http://testserver") as c:
                resps = await asyncio.gather(
                    c.post("/v3/predict/auto", files={"file": ("1.png", img, "image/png")}),
                    c.post("/v3/predict", data={"product_id": "bottle"}, files={"file": ("2.png", img, "image/png")}),
                    c.post("/v3/predict/auto", files={"file": ("3.png", img, "image/png")}),
                    c.post("/v3/predict", data={"product_id": "carpet"}, files={"file": ("4.png", img, "image/png")}),
                )
            codes = sorted(r.status_code for r in resps)
            assert codes == [200, 200, 200, 503], f"Expected 3x200 and 1x503 across shared queue, got {codes}"
            assert adapter.max_concurrent == 1
    finally:
        app.dependency_overrides.clear()

