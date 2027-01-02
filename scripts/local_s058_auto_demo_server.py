"""Local-only S0_58 Auto demo server (1 worker on loopback, isolated SQLite accounting)."""
from __future__ import annotations

import asyncio
from pathlib import Path
import sys
import uuid

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool
import uvicorn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.app.api.routes import predict_v2, predict_v3
from backend.app.core.config import settings
from backend.app.core.deps import Principal, get_current_principal
from backend.app.db.models import APIKey, Base, CreditTransaction, CreditTransactionType, UsageLog, User, UserRole
from backend.app.db.session import get_db

DB_PATH = Path("/tmp/s058_auto_demo.db")
if DB_PATH.exists():
    DB_PATH.unlink()

USER_ID = uuid.UUID("33333333-3333-3333-3333-333333333333")
engine = create_async_engine(f"sqlite+aiosqlite:///{DB_PATH}", poolclass=NullPool, connect_args={"timeout": 30})
SessionMaker = async_sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)


async def init_db() -> None:
    async with engine.begin() as conn:
        await conn.run_sync(
            lambda sc: Base.metadata.create_all(
                sc,
                tables=[User.__table__, APIKey.__table__, CreditTransaction.__table__, UsageLog.__table__],
            )
        )
    async with SessionMaker() as db:
        db.add(User(id=USER_ID, email="demo@local.test", hashed_password="x", role=UserRole.USER, email_verified=True))
        db.add(CreditTransaction(user_id=USER_ID, amount=100, type=CreditTransactionType.PURCHASE, reference="demo_seed_100"))
        await db.commit()


asyncio.run(init_db())

settings.ENABLE_V3_PREDICT = True
settings.ENABLE_V3_AUTO_ROUTE = True
settings.V3_GPU_LOCK_PATH = "/tmp/s058_auto_demo_gpu.lock"

app = FastAPI(title="DefectLens Local S0_58 Auto Demo")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:3104", "http://localhost:3104"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(predict_v3.router)
app.include_router(predict_v2.router)

demo_user = User(id=USER_ID, email="demo@local.test", hashed_password="x", role=UserRole.USER, email_verified=True)
fake_principal = Principal(user=demo_user, auth_method="session")


@app.get("/auth/me")
async def auth_me():
    return {
        "id": str(USER_ID),
        "email": "demo@local.test",
        "role": "user",
        "email_verified": True,
        "created_at": "2027-01-01T00:00:00Z",
        "csrf_token": "local-demo-csrf",
    }


async def override_get_db():
    async with SessionMaker() as session:
        yield session


app.dependency_overrides[get_current_principal] = lambda: fake_principal
app.dependency_overrides[get_db] = override_get_db


@app.on_event("shutdown")
async def _shutdown() -> None:
    predict_v3.release_s058_adapter()
    await engine.dispose()


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8104, workers=1, log_level="warning")

