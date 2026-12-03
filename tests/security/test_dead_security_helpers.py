"""Regression tests for removed dead security, auth, repository, and registry helpers."""

from __future__ import annotations

import inspect
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

import src.agents.tools as tools_package
import src.agents.tools.registry as registry_module
from src.middleware.auth_middleware import AuthMiddleware
from src.models.db.audit_log import AuditEventType, AuditLog
from src.models.db.base import Base
from src.models.db.security_alert import AlertSeverity, AlertType, SecurityAlert
from src.models.db.user import User
from src.repositories.base import BaseRepository
from src.security.audit_logger import AuditLogger


class _ScalarResult:
    def __init__(self, value: int) -> None:
        self._value = value

    def scalar(self) -> int:
        return self._value


class _AuditSession:
    def __init__(self, store: _AuditStore) -> None:
        self._store = store
        self._pending: list[Any] = []

    async def __aenter__(self) -> _AuditSession:
        return self

    async def __aexit__(self, *_args: Any) -> None:
        return None

    def add(self, row: Any) -> None:
        self._pending.append(row)

    async def commit(self) -> None:
        self._store.rows.extend(self._pending)
        self._pending.clear()

    async def execute(self, query: Any) -> _ScalarResult:
        params = query.compile().params
        event_type = next(
            (v for v in params.values() if isinstance(v, AuditEventType)),
            None,
        )
        ip_address = next(
            (
                v
                for v in params.values()
                if isinstance(v, str) and not isinstance(v, AuditEventType)
            ),
            None,
        )
        count = sum(
            1
            for row in self._store.rows
            if isinstance(row, AuditLog)
            and row.event_type == event_type
            and row.ip_address == ip_address
        )
        return _ScalarResult(count)


class _AuditStore:
    def __init__(self) -> None:
        self.rows: list[Any] = []

    def __call__(self) -> _AuditSession:
        return _AuditSession(self)

    @property
    def alerts(self) -> list[SecurityAlert]:
        return [row for row in self.rows if isinstance(row, SecurityAlert)]


def test_audit_logger_has_no_query_or_compliance_report_methods() -> None:
    assert not hasattr(AuditLogger, "query_logs")
    assert not hasattr(AuditLogger, "generate_compliance_report")


def test_audit_logger_only_exposes_live_alert_thresholds() -> None:
    logger = AuditLogger()

    assert set(logger._default_alert_thresholds()) == {
        "failed_login_attempts",
        "rate_limit_exceeded",
    }
    assert set(logger.get_metrics()["alert_thresholds"]) == {
        "failed_login_attempts",
        "rate_limit_exceeded",
    }


def test_get_metrics_reports_only_effective_live_thresholds_under_partial_override() -> (
    None
):
    partial_with_retired = AuditLogger(
        alert_threshold={"failed_login_attempts": 3, "suspicious_activity": 10}
    )
    assert partial_with_retired.get_metrics()["alert_thresholds"] == {
        "failed_login_attempts": 3,
        "rate_limit_exceeded": 1,
    }

    reverse_partial = AuditLogger(
        alert_threshold={"rate_limit_exceeded": 4, "xss_attempt": 2}
    )
    assert reverse_partial.get_metrics()["alert_thresholds"] == {
        "failed_login_attempts": 5,
        "rate_limit_exceeded": 4,
    }

    reverse_partial.alert_threshold = {
        "failed_login_attempts": 2,
        "suspicious_activity": 9,
    }
    assert reverse_partial.get_metrics()["alert_thresholds"] == {
        "failed_login_attempts": 2,
        "rate_limit_exceeded": 1,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    (
        "threshold_key",
        "event_type",
        "expected_alert_type",
        "expected_severity",
        "limit",
    ),
    [
        (
            "failed_login_attempts",
            AuditEventType.LOGIN_FAILED,
            AlertType.FAILED_LOGIN_ATTEMPTS,
            AlertSeverity.HIGH,
            2,
        ),
        (
            "failed_login_attempts",
            AuditEventType.LOGIN_FAILED,
            AlertType.FAILED_LOGIN_ATTEMPTS,
            AlertSeverity.HIGH,
            4,
        ),
        (
            "rate_limit_exceeded",
            AuditEventType.RATE_LIMIT_EXCEEDED,
            AlertType.API_RATE_LIMIT,
            AlertSeverity.MEDIUM,
            2,
        ),
        (
            "rate_limit_exceeded",
            AuditEventType.RATE_LIMIT_EXCEEDED,
            AlertType.API_RATE_LIMIT,
            AlertSeverity.MEDIUM,
            4,
        ),
    ],
)
async def test_each_live_alert_threshold_triggers_on_nth_event(
    threshold_key: str,
    event_type: AuditEventType,
    expected_alert_type: AlertType,
    expected_severity: AlertSeverity,
    limit: int,
) -> None:
    """Configured non-default thresholds suppress alerts until the Nth event."""
    store = _AuditStore()
    logger = AuditLogger(
        session_factory=store,
        alert_threshold={threshold_key: limit},
    )

    for _ in range(limit - 1):
        await logger.log_event(
            event_type=event_type,
            action="threshold_probe",
            ip_address="203.0.113.10",
            result="failure",
        )
        await logger.flush_buffer()

    assert store.alerts == []
    assert logger.metrics["alerts_generated"] == 0

    await logger.log_event(
        event_type=event_type,
        action="threshold_probe",
        ip_address="203.0.113.10",
        result="failure",
    )
    await logger.flush_buffer()

    assert len(store.alerts) == 1
    assert store.alerts[0].alert_type is expected_alert_type
    assert store.alerts[0].severity is expected_severity
    assert logger.metrics["alerts_generated"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    (
        "threshold_key",
        "event_type",
        "expected_alert_type",
        "expected_severity",
        "recent_ages_minutes",
        "expired_minutes",
    ),
    [
        (
            "failed_login_attempts",
            AuditEventType.LOGIN_FAILED,
            AlertType.FAILED_LOGIN_ATTEMPTS,
            AlertSeverity.HIGH,
            (1, 10),
            30,
        ),
        (
            "rate_limit_exceeded",
            AuditEventType.RATE_LIMIT_EXCEEDED,
            AlertType.API_RATE_LIMIT,
            AlertSeverity.MEDIUM,
            (1, 3),
            10,
        ),
    ],
)
async def test_threshold_window_counts_recent_and_ignores_expired_rows_in_sqlite(
    *,
    threshold_key: str,
    event_type: AuditEventType,
    expected_alert_type: AlertType,
    expected_severity: AlertSeverity,
    recent_ages_minutes: tuple[int, ...],
    expired_minutes: int,
) -> None:
    """Real SQLite time-window query counts recent rows and ignores expired rows."""
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    try:
        async with engine.begin() as conn:
            await conn.run_sync(
                Base.metadata.create_all,
                tables=[
                    Base.metadata.tables[model.__tablename__]
                    for model in (User, AuditLog, SecurityAlert)
                ],
            )
        factory = async_sessionmaker(engine, expire_on_commit=False)
        now = datetime.now(UTC)
        expired_ip = "203.0.113.55"
        recent_ip = "203.0.113.56"

        async with factory() as session:
            session.add_all(
                [
                    AuditLog(
                        event_type=event_type,
                        action="recent_probe",
                        ip_address=expired_ip,
                        result="failure",
                        created_at=now - timedelta(minutes=recent_ages_minutes[0]),
                    ),
                    AuditLog(
                        event_type=event_type,
                        action="expired_probe",
                        ip_address=expired_ip,
                        result="failure",
                        created_at=now - timedelta(minutes=expired_minutes),
                    ),
                    AuditLog(
                        event_type=event_type,
                        action="expired_probe",
                        ip_address=expired_ip,
                        result="failure",
                        created_at=now - timedelta(minutes=expired_minutes + 5),
                    ),
                    *(
                        AuditLog(
                            event_type=event_type,
                            action="recent_probe",
                            ip_address=recent_ip,
                            result="failure",
                            created_at=now - timedelta(minutes=age),
                        )
                        for age in recent_ages_minutes
                    ),
                ]
            )
            await session.commit()

        logger = AuditLogger(
            session_factory=factory,
            alert_threshold={threshold_key: len(recent_ages_minutes) + 1},
        )

        # expired_ip has 1 recent + 2 expired rows, so 1 new event stays below 3.
        await logger.log_event(
            event_type=event_type,
            action="window_probe",
            ip_address=expired_ip,
            result="failure",
        )
        await logger.flush_buffer()

        async with factory() as session:
            alerts = list((await session.execute(select(SecurityAlert))).scalars())
        assert alerts == []

        # recent_ip needs every in-window row (including 10m login / 3m rate-limit) to hit 3.
        await logger.log_event(
            event_type=event_type,
            action="window_probe",
            ip_address=recent_ip,
            result="failure",
        )
        await logger.flush_buffer()

        async with factory() as session:
            alerts = list((await session.execute(select(SecurityAlert))).scalars())
        assert len(alerts) == 1
        assert alerts[0].alert_type is expected_alert_type
        assert alerts[0].severity is expected_severity
        assert alerts[0].ip_address == recent_ip
    finally:
        await engine.dispose()


def test_auth_middleware_has_no_exclude_paths_parameter() -> None:
    assert "exclude_paths" not in inspect.signature(AuthMiddleware.__init__).parameters
    app = FastAPI()
    middleware = AuthMiddleware(app)
    assert not hasattr(middleware, "exclude_paths")
    with pytest.raises(TypeError):
        AuthMiddleware(app, exclude_paths=["/private"])  # type: ignore[call-arg]


def test_auth_middleware_allowlist_remains_only_public_gate() -> None:
    app = FastAPI()
    app.add_middleware(AuthMiddleware)

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/not-on-allowlist")
    async def protected() -> dict[str, str]:
        return {"secret": "value"}

    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        response = client.get("/not-on-allowlist")
        assert response.status_code == 401


def test_base_repository_has_no_hard_delete_or_restore() -> None:
    assert not hasattr(BaseRepository, "hard_delete")
    assert not hasattr(BaseRepository, "restore")


def test_create_default_registry_is_not_exported_from_src_agents_tools() -> None:
    assert not hasattr(tools_package, "create_default_registry")
    assert "create_default_registry" not in tools_package.__all__
    assert not hasattr(registry_module, "create_default_registry")
    assert "create_default_registry" not in registry_module.__all__
