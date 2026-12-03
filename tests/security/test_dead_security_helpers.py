"""Regression tests for removed dead security, auth, repository, and registry helpers."""

from __future__ import annotations

import inspect
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import src.agents.tools as tools_package
import src.agents.tools.registry as registry_module
from src.middleware.auth_middleware import AuthMiddleware
from src.models.db.audit_log import AuditEventType, AuditLog
from src.models.db.security_alert import AlertSeverity, AlertType, SecurityAlert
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
            3,
        ),
        (
            "rate_limit_exceeded",
            AuditEventType.RATE_LIMIT_EXCEEDED,
            AlertType.API_RATE_LIMIT,
            AlertSeverity.MEDIUM,
            3,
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
