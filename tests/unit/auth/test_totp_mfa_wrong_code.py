"""Regression tests for #438: hardcoded wrong TOTP codes colliding with drift window."""

from __future__ import annotations

import time
import uuid
from collections.abc import AsyncIterator
from typing import Any

import pyotp
import pytest
from cryptography.fernet import Fernet
from fastapi import FastAPI
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from src.api.auth import auth_router
from src.api.middleware.rate_limiter import InMemoryRateLimitStore
from src.auth import mfa
from src.auth.jwt_service import JWTService
from src.core.config import settings
from src.middleware.auth_middleware import get_jwt_service
from src.models.db.base import Base
from src.models.db.session import get_session
from src.models.db.user import MfaRecoveryCode, User
from src.security.audit_middleware import AuditTrailMiddleware
from src.security.login_throttle import LoginThrottle
from tests.integration import test_totp_mfa

# Real 160-bit Base32 secret whose step+1 TOTP at COLLIDING_NOW (the CI #438
# failure timestamp 2026-12-24T12:18:25Z) is "123456".
COLLIDING_NOW = 1798114705.0
COLLIDING_SECRET_123456 = "AAAAAAAAAAAAAAAAAAAAAAAAAAAADRKZ"


async def _sqlite_mfa_client(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[test_totp_mfa._Client, async_sessionmaker[AsyncSession], uuid.UUID, Any]:
    monkeypatch.setattr(
        settings, "DOCUMENT_ENCRYPTION_KEY", Fernet.generate_key().decode()
    )
    monkeypatch.setattr(settings, "ENABLE_MFA", True)

    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(
            Base.metadata.create_all,
            tables=[
                Base.metadata.tables[User.__tablename__],
                Base.metadata.tables[MfaRecoveryCode.__tablename__],
            ],
        )
    sessions = async_sessionmaker(engine, expire_on_commit=False)

    uid = uuid.uuid4()
    email = f"{uid}-{test_totp_mfa.EMAIL}"
    async with sessions() as db:
        db.add(
            User.create_with_password(
                email=email,
                username=str(uid),
                password=test_totp_mfa.PASSWORD,
                id=uid,
                organization_id=uuid.uuid4(),
                is_active=True,
            )
        )
        await db.commit()

    app = FastAPI()
    app.middleware("http")(AuditTrailMiddleware())
    app.state.audit_logger = test_totp_mfa._AuditSpy()
    app.include_router(auth_router.router)
    jwt_service = JWTService(redis_client=test_totp_mfa._FakeRedis())  # type: ignore[arg-type]
    throttle = LoginThrottle(
        InMemoryRateLimitStore(),
        max_failures=test_totp_mfa.MAX_FAILURES,
        lockout_seconds=60,
    )

    async def session() -> AsyncIterator[AsyncSession]:
        async with sessions() as db:
            yield db

    app.dependency_overrides[get_session] = session
    app.dependency_overrides[get_jwt_service] = lambda: jwt_service
    app.dependency_overrides[auth_router.get_login_throttle] = lambda: throttle
    app.dependency_overrides[auth_router.get_password_service] = lambda: None

    return test_totp_mfa._Client(app, email), sessions, uid, engine


async def test_wrong_code_login_test_is_immune_to_totp_window_collision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pinning the secret whose step+1 code is '123456' must not break the wrong-code test."""
    # Sanity-check the fixture: "123456" is genuinely valid at step+1 for this secret.
    assert pyotp.TOTP(COLLIDING_SECRET_123456).at(COLLIDING_NOW + 30) == "123456"
    assert (
        mfa.matching_step(COLLIDING_SECRET_123456, "123456", now=COLLIDING_NOW)
        == int(COLLIDING_NOW // 30) + 1
    )

    client, sessions, uid, engine = await _sqlite_mfa_client(monkeypatch)
    monkeypatch.setattr(mfa, "new_secret", lambda: COLLIDING_SECRET_123456)
    monkeypatch.setattr(time, "time", lambda: COLLIDING_NOW)

    try:
        await test_totp_mfa.test_enrolled_login_with_a_wrong_code_is_401(client)
        async with sessions() as db:
            enabled = (
                await db.execute(select(User.totp_enabled).where(User.id == uid))
            ).scalar_one()
        assert enabled is True
    finally:
        await engine.dispose()


def test_wrong_code_helper_avoids_every_code_in_extended_drift_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(time, "time", lambda: COLLIDING_NOW)

    code = test_totp_mfa._wrong_code(COLLIDING_SECRET_123456)

    assert mfa.is_totp_format(code)
    assert code != "123456"
    for offset in (-30, 0, 30):
        assert (
            mfa.matching_step(COLLIDING_SECRET_123456, code, now=COLLIDING_NOW + offset)
            is None
        )
