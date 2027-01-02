"""Isolated FastAPI HTTP, concurrency, ownership, image, and accounting tests for POST /v3/predict."""

from __future__ import annotations

import asyncio
import base64
import io
import multiprocessing
import os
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
from backend.app.services.credits import consume_credits, get_user_credit_balance, refund_credits_once


def _png_bytes(w: int = 64, h: int = 48) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), color=(120, 130, 140)).save(buf, format="PNG")
    return buf.getvalue()


def _exif_rotated_jpeg_bytes(w: int = 120, h: int = 80, orientation: int = 6) -> bytes:
    img = Image.new("RGB", (w, h), color=(180, 90, 40))
    exif = Image.Exif()
    exif[274] = orientation  # 274 = Orientation tag; 6 = Rotate 90 CW -> transposed (80x120)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif.tobytes())
    return buf.getvalue()


def _multiframe_gif_bytes() -> bytes:
    f1 = Image.new("RGB", (32, 32), color=(255, 0, 0))
    f2 = Image.new("RGB", (32, 32), color=(0, 255, 0))
    buf = io.BytesIO()
    f1.save(buf, format="GIF", save_all=True, append_images=[f2], duration=100, loop=0)
    return buf.getvalue()


class _FakeAdapter:
    def __init__(self, tie_mode: bool = False, delay_s: float = 0.0, raise_on_product: str | None = None) -> None:
        self.tie_mode = tie_mode
        self.delay_s = delay_s
        self.raise_on_product = raise_on_product
        self._lock = threading.Lock()
        self.current_concurrent = 0
        self.max_concurrent = 0
        self.calls: list[str] = []

    def predict(self, product: str, image_input: bytes | Image.Image) -> dict:
        with self._lock:
            self.current_concurrent += 1
            self.max_concurrent = max(self.max_concurrent, self.current_concurrent)
            self.calls.append(product)
        try:
            if self.delay_s > 0:
                time.sleep(self.delay_s)
            if self.raise_on_product and product == self.raise_on_product:
                raise RuntimeError(f"Simulated GPU worker failure for {product}")

            if isinstance(image_input, Image.Image):
                w, h = image_input.size
            else:
                with Image.open(io.BytesIO(image_input)) as im:
                    w, h = im.size

            m = np.full((448, 448), 4.0, dtype=np.float32)
            tau = 4.0
            if not self.tie_mode and product == "bottle":
                m[10:60, 10:60] = 5.0
            sc = float(np.sort(m.ravel())[-2008:].mean())
            return {
                "product": product,
                "detector_id": "S0_58_A448_G3",
                "score": sc,
                "threshold": tau,
                "decision": "anomaly" if sc > tau else "normal",
                "map_448": m,
                "native_shape": (h, w),
                "provenance": {"bank_sha256": "deadbeef" * 8},
                "timings_ms": {"bank_load": 1.0, "backbone": 2.0, "nn_and_map": 3.0},
            }
        finally:
            with self._lock:
                self.current_concurrent -= 1


@pytest.fixture
def isolated_client():
    fake_principal = Principal(
        user=SimpleNamespace(id=uuid.uuid4(), email="test@example.com", role="user", credit_balance=100),
        auth_method="api_key",
    )
    app.dependency_overrides[get_current_principal] = lambda: fake_principal
    app.dependency_overrides[get_db] = lambda: None
    predict_v3._V3_QUEUE = predict_v3.BoundedInferenceQueue(max_waiting=2)
    yield fake_principal
    app.dependency_overrides.clear()
    predict_v3.release_s058_adapter()


@pytest.mark.asyncio
async def test_v3_auth_disabled_and_input_validation(isolated_client) -> None:
    transport = ASGITransport(app=app)
    img = _png_bytes()

    # 1. Disabled by default -> 503 and adapter never loaded
    with patch.object(settings, "ENABLE_V3_PREDICT", False), patch.object(predict_v3, "get_s058_adapter") as mock_get:
        async with AsyncClient(transport=transport, base_url="http://testserver") as c:
            res = await c.post("/v3/predict", data={"product_id": "bottle"}, files={"file": ("a.png", img, "image/png")})
        assert res.status_code == 503
        mock_get.assert_not_called()

    # 2. Unauthenticated -> 401/403
    app.dependency_overrides.pop(get_current_principal, None)
    with patch.object(settings, "ENABLE_V3_PREDICT", True):
        async with AsyncClient(transport=transport, base_url="http://testserver") as c:
            res = await c.post("/v3/predict", data={"product_id": "bottle"}, files={"file": ("a.png", img, "image/png")})
        assert res.status_code in (401, 403)
    app.dependency_overrides[get_current_principal] = lambda: isolated_client

    # 3. Unsupported product, corrupt, truncated, oversized-bytes, oversized-dims, multi-frame, missing artifact
    truncated_png = img[: len(img) // 2]
    with (
        patch.object(settings, "ENABLE_V3_PREDICT", True),
        patch.object(predict_v3, "consume_credits", return_value=99),
        patch.object(predict_v3, "get_s058_adapter", return_value=_FakeAdapter()),
    ):
        async with AsyncClient(transport=transport, base_url="http://testserver") as c:
            r_tb = await c.post("/v3/predict", data={"product_id": "toothbrush"}, files={"file": ("a.png", img, "image/png")})
            assert r_tb.status_code == 400
            r_bad = await c.post("/v3/predict", data={"product_id": "bottle"}, files={"file": ("a.png", b"notanimage", "image/png")})
            assert r_bad.status_code == 400
            r_trunc = await c.post("/v3/predict", data={"product_id": "bottle"}, files={"file": ("a.png", truncated_png, "image/png")})
            assert r_trunc.status_code == 400
            r_gif = await c.post("/v3/predict", data={"product_id": "bottle"}, files={"file": ("a.gif", _multiframe_gif_bytes(), "image/gif")})
            assert r_gif.status_code == 400
            with patch.object(settings, "V3_MAX_UPLOAD_BYTES", 10):
                r_big = await c.post("/v3/predict", data={"product_id": "bottle"}, files={"file": ("a.png", img, "image/png")})
                assert r_big.status_code == 413
            with patch.object(settings, "V3_MAX_IMAGE_WIDTH", 32):
                r_wide = await c.post("/v3/predict", data={"product_id": "bottle"}, files={"file": ("a.png", img, "image/png")})
                assert r_wide.status_code == 400
            with patch.object(settings, "V3_MAX_IMAGE_PIXELS", 100):
                r_px = await c.post("/v3/predict", data={"product_id": "bottle"}, files={"file": ("a.png", img, "image/png")})
                assert r_px.status_code == 400
            with patch.object(predict_v3, "get_s058_adapter", side_effect=FileNotFoundError("missing bank")):
                r_miss = await c.post("/v3/predict", data={"product_id": "bottle"}, files={"file": ("a.png", img, "image/png")})
                assert r_miss.status_code == 503


@pytest.mark.asyncio
async def test_v3_nonsquare_and_exif_rotated_orientation(isolated_client) -> None:
    transport = ASGITransport(app=app)
    nonsq = _png_bytes(120, 80)
    exif_rot = _exif_rotated_jpeg_bytes(120, 80, orientation=6)  # transposed -> (w=80, h=120)

    with (
        patch.object(settings, "ENABLE_V3_PREDICT", True),
        patch.object(predict_v3, "consume_credits", return_value=99),
        patch.object(predict_v3, "get_s058_adapter", return_value=_FakeAdapter()),
    ):
        async with AsyncClient(transport=transport, base_url="http://testserver") as c:
            r1 = await c.post("/v3/predict", data={"product_id": "bottle"}, files={"file": ("ns.png", nonsq, "image/png")})
            assert r1.status_code == 200
            d1 = r1.json()
            assert d1["technical_evidence"]["orig_hw"] == [80, 120]
            ov1_bytes = base64.b64decode(d1["anomaly_map_overlay"].split(",", 1)[1])
            with Image.open(io.BytesIO(ov1_bytes)) as ov_im1:
                assert ov_im1.size == (120, 80)

            r2 = await c.post("/v3/predict", data={"product_id": "carpet"}, files={"file": ("rot.jpg", exif_rot, "image/jpeg")})
            assert r2.status_code == 200
            d2 = r2.json()
            assert d2["technical_evidence"]["orig_hw"] == [120, 80]
            ov2_bytes = base64.b64decode(d2["anomaly_map_overlay"].split(",", 1)[1])
            with Image.open(io.BytesIO(ov2_bytes)) as ov_im2:
                assert ov_im2.size == (80, 120)


@pytest.mark.asyncio
async def test_v3_bounded_queue_cancellation_and_recovery(isolated_client) -> None:
    transport = ASGITransport(app=app)
    img = _png_bytes()
    fake = _FakeAdapter(delay_s=0.15, raise_on_product="grid")

    with (
        patch.object(settings, "ENABLE_V3_PREDICT", True),
        patch.object(predict_v3, "consume_credits", return_value=99),
        patch.object(predict_v3, "get_s058_adapter", return_value=fake),
    ):
        async with AsyncClient(transport=transport, base_url="http://testserver") as c:
            # 1 active + 2 waiting = 3 admitted; 4th & 5th rejected immediately with 503 + Retry-After
            tasks = [
                asyncio.create_task(c.post("/v3/predict", data={"product_id": "bottle"}, files={"file": ("1.png", img, "image/png")})),
                asyncio.create_task(c.post("/v3/predict", data={"product_id": "carpet"}, files={"file": ("2.png", img, "image/png")})),
                asyncio.create_task(c.post("/v3/predict", data={"product_id": "bottle"}, files={"file": ("3.png", img, "image/png")})),
                asyncio.create_task(c.post("/v3/predict", data={"product_id": "carpet"}, files={"file": ("4.png", img, "image/png")})),
            ]
            resps = await asyncio.gather(*tasks)
            codes = sorted(r.status_code for r in resps)
            assert codes == [200, 200, 200, 503], f"Expected 3x200 and 1x503, got {codes}"
            busy_resp = [r for r in resps if r.status_code == 503][0]
            assert "Retry-After" in busy_resp.headers
            assert fake.max_concurrent == 1

            # Worker exception recovery: "grid" raises RuntimeError -> 500, then "bottle" succeeds
            r_err = await c.post("/v3/predict", data={"product_id": "grid"}, files={"file": ("g.png", img, "image/png")})
            assert r_err.status_code == 500
            r_ok = await c.post("/v3/predict", data={"product_id": "bottle"}, files={"file": ("b.png", img, "image/png")})
            assert r_ok.status_code == 200

    # Queue cancellation before start vs disconnect during inference
    q = predict_v3.BoundedInferenceQueue(max_waiting=2)
    await q.acquire()  # active = 1
    w1 = asyncio.create_task(q.acquire())
    await asyncio.sleep(0.01)
    assert q.stats() == {"active": 1, "waiting": 1}
    w1.cancel()
    with pytest.raises(asyncio.CancelledError):
        await w1
    assert q.stats() == {"active": 1, "waiting": 0}
    q.release()
    assert q.stats() == {"active": 0, "waiting": 0}


def _second_process_acquire(lock_path: str, q_out: multiprocessing.Queue) -> None:
    os.environ["V3_GPU_LOCK_PATH"] = lock_path
    try:
        predict_v3.settings.V3_GPU_LOCK_PATH = lock_path
        predict_v3._acquire_gpu_ownership(lock_path)
        q_out.put("ACQUIRED")
    except predict_v3.V3GpuOwnershipError:
        q_out.put("BLOCKED")


def test_v3_cross_process_gpu_ownership_and_recovery(tmp_path) -> None:
    lock_path = str(tmp_path / "gpu_owner.lock")
    with patch.object(settings, "V3_GPU_LOCK_PATH", lock_path):
        fd = predict_v3._acquire_gpu_ownership(lock_path)
        try:
            ctx = multiprocessing.get_context("spawn")
            q_out = ctx.Queue()
            p = ctx.Process(target=_second_process_acquire, args=(lock_path, q_out))
            p.start()
            p.join(timeout=10)
            assert q_out.get(timeout=2) == "BLOCKED"
            q_out.close()
            q_out.join_thread()
        finally:
            os.close(fd)

        # After owner releases/exits, a new process acquires ownership cleanly
        ctx = multiprocessing.get_context("spawn")
        q_out2 = ctx.Queue()
        p2 = ctx.Process(target=_second_process_acquire, args=(lock_path, q_out2))
        p2.start()
        p2.join(timeout=10)
        assert q_out2.get(timeout=2) == "ACQUIRED"
        q_out2.close()
        q_out2.join_thread()


@pytest.mark.asyncio
async def test_v3_isolated_accounting_zero_net_on_failures_and_idempotency(tmp_path) -> None:
    db_path = tmp_path / "isolated_acct.db"
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_path}", poolclass=NullPool)
    async with engine.begin() as conn:
        await conn.run_sync(
            lambda sync_conn: Base.metadata.create_all(
                sync_conn,
                tables=[User.__table__, APIKey.__table__, CreditTransaction.__table__, UsageLog.__table__],
            )
        )
    SessionMaker = async_sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)

    user_id = uuid.uuid4()
    async with SessionMaker() as db:
        db.add(User(id=user_id, email="acct@example.com", hashed_password="x", role=UserRole.USER, email_verified=True))
        db.add(CreditTransaction(user_id=user_id, amount=5, type=CreditTransactionType.PURCHASE, reference="seed_5"))
        await db.commit()
        assert await get_user_credit_balance(db, user_id) == 5

        # Duplicate charge callback cannot double-charge
        bal1 = await consume_credits(db, user_id, 1, "/v3/predict", reference="v3_charge:req1")
        bal2 = await consume_credits(db, user_id, 1, "/v3/predict", reference="v3_charge:req1")
        assert bal1 == 4 and bal2 == 4

        # Duplicate refund callback cannot double-refund
        rbal1 = await refund_credits_once(db, user_id, 1, "/v3/predict", refund_reference="v3_refund:req1", charge_reference="v3_charge:req1")
        rbal2 = await refund_credits_once(db, user_id, 1, "/v3/predict", refund_reference="v3_refund:req1", charge_reference="v3_charge:req1")
        assert rbal1 == 5 and rbal2 == 5

        # Uncharged request cannot be refunded
        rbal3 = await refund_credits_once(db, user_id, 1, "/v3/predict", refund_reference="v3_refund:never", charge_reference="v3_charge:never")
        assert rbal3 == 5

    # End-to-end FastAPI with real SQLite DB session: failure refunds -> net 0; success charges -> net -1
    async def override_get_db():
        async with SessionMaker() as session:
            yield session

    fake_principal = Principal(
        user=SimpleNamespace(id=user_id, email="acct@example.com", role="user", credit_balance=5),
        auth_method="api_key",
    )
    app.dependency_overrides[get_current_principal] = lambda: fake_principal
    app.dependency_overrides[get_db] = override_get_db
    predict_v3._V3_QUEUE = predict_v3.BoundedInferenceQueue(max_waiting=2)

    try:
        transport = ASGITransport(app=app)
        img = _png_bytes()
        fake = _FakeAdapter(raise_on_product="grid")
        with (
            patch.object(settings, "ENABLE_V3_PREDICT", True),
            patch.object(predict_v3, "get_s058_adapter", return_value=fake),
        ):
            async with AsyncClient(transport=transport, base_url="http://testserver") as c:
                # Server failure -> 500 -> net 0 charge
                r_fail = await c.post("/v3/predict", data={"product_id": "grid"}, files={"file": ("g.png", img, "image/png")})
                assert r_fail.status_code == 500
                async with SessionMaker() as db:
                    assert await get_user_credit_balance(db, user_id) == 5

                # Success -> 200 -> exactly 1 credit charged
                r_ok = await c.post("/v3/predict", data={"product_id": "bottle"}, files={"file": ("b.png", img, "image/png")})
                assert r_ok.status_code == 200
                assert r_ok.json()["credits_consumed"] == 1
                assert r_ok.json()["credits_remaining"] == 4
                async with SessionMaker() as db:
                    assert await get_user_credit_balance(db, user_id) == 4
    finally:
        app.dependency_overrides.clear()
        await engine.dispose()


@pytest.mark.asyncio
async def test_v3_disconnected_active_job_failure_and_concurrent_dup_charge(tmp_path) -> None:
    db_path = tmp_path / "isolated_disconnect_acct.db"
    engine = create_async_engine(
        f"sqlite+aiosqlite:///{db_path}",
        poolclass=NullPool,
        connect_args={"timeout": 30},
    )
    async with engine.begin() as conn:
        await conn.run_sync(
            lambda sync_conn: Base.metadata.create_all(
                sync_conn,
                tables=[User.__table__, APIKey.__table__, CreditTransaction.__table__, UsageLog.__table__],
            )
        )
    SessionMaker = async_sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)

    user_id = uuid.uuid4()
    async with SessionMaker() as db:
        db.add(User(id=user_id, email="disc@example.com", hashed_password="x", role=UserRole.USER, email_verified=True))
        db.add(CreditTransaction(user_id=user_id, amount=10, type=CreditTransactionType.PURCHASE, reference="seed_10"))
        await db.commit()

    # 1. Concurrent duplicate transaction references cannot double-charge
    async def _charge_once() -> int:
        async with SessionMaker() as s:
            return await consume_credits(s, user_id, 1, "/v3/predict", reference="v3_charge:concurrent_dup")

    b_a, b_b = await asyncio.gather(_charge_once(), _charge_once())
    assert b_a == 9 and b_b == 9
    async with SessionMaker() as db:
        assert await get_user_credit_balance(db, user_id) == 9

    # 2. Disconnected active job that subsequently fails gets exactly one refund;
    #    disconnected active job that succeeds keeps its 1-credit charge.
    async def override_get_db():
        async with SessionMaker() as session:
            yield session

    fake_principal = Principal(
        user=SimpleNamespace(id=user_id, email="disc@example.com", role="user", credit_balance=9),
        auth_method="api_key",
    )
    app.dependency_overrides[get_current_principal] = lambda: fake_principal
    app.dependency_overrides[get_db] = override_get_db
    predict_v3._V3_QUEUE = predict_v3.BoundedInferenceQueue(max_waiting=2)

    try:
        transport = ASGITransport(app=app)
        img = _png_bytes()
        fake_slow_fail = _FakeAdapter(delay_s=0.15, raise_on_product="grid")
        with (
            patch.object(settings, "ENABLE_V3_PREDICT", True),
            patch.object(predict_v3, "get_s058_adapter", return_value=fake_slow_fail),
            patch.object(predict_v3, "get_background_session_maker", return_value=SessionMaker),
        ):
            async with AsyncClient(transport=transport, base_url="http://testserver") as c:
                # Disconnect mid-inference on failing product ("grid") -> 1 refund after worker fails -> net 0
                t_fail = asyncio.create_task(
                    c.post("/v3/predict", data={"product_id": "grid"}, files={"file": ("g.png", img, "image/png")})
                )
                await asyncio.sleep(0.05)
                t_fail.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await t_fail
                # Wait for worker + background refund task to finish
                await asyncio.sleep(0.25)
                if predict_v3._BACKGROUND_REFUND_TASKS:
                    await asyncio.gather(*list(predict_v3._BACKGROUND_REFUND_TASKS))
                async with SessionMaker() as db:
                    assert await get_user_credit_balance(db, user_id) == 9

                # Disconnect mid-inference on succeeding product ("bottle") -> charge stands -> 8
                t_ok = asyncio.create_task(
                    c.post("/v3/predict", data={"product_id": "bottle"}, files={"file": ("b.png", img, "image/png")})
                )
                await asyncio.sleep(0.05)
                t_ok.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await t_ok
                await asyncio.sleep(0.25)
                async with SessionMaker() as db:
                    assert await get_user_credit_balance(db, user_id) == 8
    finally:
        app.dependency_overrides.clear()
        await engine.dispose()
