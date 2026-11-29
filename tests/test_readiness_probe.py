"""``/ready`` is the Kubernetes readiness probe, so it must reflect the dependencies."""

from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from src.api.routes import health
from src.middleware.auth_middleware import AuthenticationServiceUnavailableError


class _Session:
    def __init__(self, error: Exception | None) -> None:
        self.error = error

    async def __aenter__(self) -> "_Session":
        return self

    async def __aexit__(self, *_exc: object) -> None:
        return None

    async def execute(self, _statement: object) -> None:
        if self.error:
            raise self.error


class _Redis:
    def __init__(self, error: Exception | None) -> None:
        self.error = error
        self.closed = False

    async def ping(self) -> bool:
        if self.error:
            raise self.error
        return True

    async def __aenter__(self) -> "_Redis":
        return self

    async def __aexit__(self, *_exc: object) -> None:
        self.closed = True


class _Task:
    def __init__(self, done: bool) -> None:
        self._done = done

    def done(self) -> bool:
        return self._done


def _dependency_checks(response: Any) -> dict[str, str]:
    # ``providers`` and ``grammar`` are informational and never gate readiness.
    checks = response.json()["checks"]
    return {k: v for k, v in checks.items() if k not in {"providers", "grammar"}}


@pytest.fixture
def probe(monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    """Return ``call(db_error, redis_error)`` hitting /ready on the real app."""
    from src.api.main import app

    redis_clients: list[_Redis] = []

    def call(
        db_error: Exception | None = None,
        redis_error: Exception | None = None,
        qdrant_error: Exception | None = None,
        audit_running: bool = True,
        jwt_error: Exception | None = None,
    ) -> Any:
        app.state.audit_logger = SimpleNamespace(
            flush_task=_Task(done=not audit_running)
        )

        async def get_jwt_service() -> object:
            if jwt_error:
                raise jwt_error
            return object()

        async def check_qdrant() -> None:
            if qdrant_error:
                raise qdrant_error

        monkeypatch.setattr(health, "get_jwt_service", get_jwt_service)
        monkeypatch.setattr(health, "_check_qdrant", check_qdrant)
        monkeypatch.setattr(
            health, "get_session_factory", lambda: lambda: _Session(db_error)
        )

        def from_url(_url: str) -> _Redis:
            client = _Redis(redis_error)
            redis_clients.append(client)
            return client

        monkeypatch.setattr(health, "redis", SimpleNamespace(from_url=from_url))
        # No Authorization header: /ready must stay public.
        response = TestClient(app).get("/ready")
        return response, redis_clients

    yield call
    del app.state.audit_logger


def test_ready_when_both_dependencies_answer(probe: Any) -> None:
    response, clients = probe()
    assert response.status_code == 200
    assert _dependency_checks(response) == {
        "database": "ok",
        "redis": "ok",
        "qdrant": "ok",
        "audit_logger": "ok",
        "jwt_keys": "ok",
        "snapshot_store": "ok",
    }
    assert clients[0].closed


def test_database_failure_is_503(probe: Any) -> None:
    response, _ = probe(db_error=ConnectionError("db down"))
    assert response.status_code == 503
    assert _dependency_checks(response) == {
        "database": "unavailable",
        "redis": "ok",
        "qdrant": "ok",
        "audit_logger": "ok",
        "jwt_keys": "ok",
        "snapshot_store": "ok",
    }


def test_redis_failure_is_503(probe: Any) -> None:
    response, clients = probe(redis_error=ConnectionError("redis down"))
    assert response.status_code == 503
    assert _dependency_checks(response) == {
        "database": "ok",
        "redis": "unavailable",
        "qdrant": "ok",
        "audit_logger": "ok",
        "jwt_keys": "ok",
        "snapshot_store": "ok",
    }
    assert clients[0].closed


def test_qdrant_failure_reports_unavailable_and_stays_200(probe: Any) -> None:
    response, _ = probe(qdrant_error=ConnectionError("qdrant down"))
    assert response.status_code == 200
    assert response.json()["status"] == "ready"
    assert _dependency_checks(response) == {
        "database": "ok",
        "redis": "ok",
        "qdrant": "unavailable",
        "audit_logger": "ok",
        "jwt_keys": "ok",
        "snapshot_store": "ok",
    }


def test_qdrant_disabled_reports_disabled_and_stays_200(
    probe: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(health.settings, "SEMANTIC_MEMORY_ENABLED", False)
    response, _ = probe(qdrant_error=ConnectionError("qdrant down"))
    assert response.status_code == 200
    assert response.json()["checks"]["qdrant"] == "disabled"


def test_missing_production_snapshot_dir_is_503(
    probe: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    monkeypatch.setattr(health.settings, "ENVIRONMENT", "production")
    monkeypatch.setattr(
        health.settings, "SOURCE_SNAPSHOT_DIR", str(tmp_path / "missing-snapshots")
    )
    response, _ = probe()
    assert response.status_code == 503
    assert response.json()["checks"]["snapshot_store"] == "unavailable"


def test_ephemeral_tmp_snapshot_dir_in_production_is_503(
    probe: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(health.settings, "ENVIRONMENT", "production")
    monkeypatch.setattr(
        health.settings, "SOURCE_SNAPSHOT_DIR", "/tmp/cerebro-ephemeral"
    )
    response, _ = probe()
    assert response.status_code == 503
    assert response.json()["checks"]["snapshot_store"] == "unavailable"


def test_stopped_audit_logger_is_503(probe: Any) -> None:
    response, _ = probe(audit_running=False)
    assert response.status_code == 503
    assert response.json()["checks"]["audit_logger"] == "unavailable"


def test_unloadable_jwt_keys_are_503(probe: Any) -> None:
    response, _ = probe(jwt_error=AuthenticationServiceUnavailableError())
    assert response.status_code == 503
    assert response.json()["checks"]["jwt_keys"] == "unavailable"


def test_uninitialised_database_is_503_not_500(
    probe: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    response, _ = probe(db_error=RuntimeError("Database not initialized"))
    assert response.status_code == 503


def test_hung_dependency_times_out(probe: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio

    monkeypatch.setattr(health, "_PROBE_TIMEOUT_SECONDS", 0.05)

    async def hang() -> None:
        await asyncio.sleep(5)

    monkeypatch.setattr(health, "_check_database", hang)
    response, _ = probe()
    assert response.status_code == 503
    assert response.json()["checks"]["database"] == "unavailable"


def test_temporal_is_not_reported(probe: Any) -> None:
    response, _ = probe()
    assert "temporal" not in response.json()["checks"]


def test_grammar_reports_disabled_when_unconfigured(
    probe: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(health.settings, "GRAMMAR_CHECK_URL", "")
    response, _ = probe()
    assert response.status_code == 200
    assert response.json()["checks"]["grammar"] == "disabled"


def test_grammar_reports_ok_when_languagetool_answers(
    probe: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    import httpx

    monkeypatch.setattr(
        health.settings, "GRAMMAR_CHECK_URL", "http://languagetool:8010"
    )
    seen_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        return httpx.Response(200, json=[{"name": "English", "code": "en"}])

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(
        health,
        "_grammar_http_client",
        lambda timeout: httpx.AsyncClient(transport=transport, timeout=timeout),
    )

    response, _ = probe()
    assert response.status_code == 200
    assert response.json()["checks"]["grammar"] == "ok"
    assert seen_urls == ["http://languagetool:8010/v2/languages"]


def test_grammar_unavailable_never_turns_ready_into_503(
    probe: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    import httpx

    monkeypatch.setattr(
        health.settings, "GRAMMAR_CHECK_URL", "http://languagetool:8010"
    )

    def handler(_request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("languagetool down")

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(
        health,
        "_grammar_http_client",
        lambda timeout: httpx.AsyncClient(transport=transport, timeout=timeout),
    )

    response, _ = probe()
    assert response.status_code == 200
    assert response.json()["status"] == "ready"
    assert response.json()["checks"]["grammar"] == "unavailable"


def test_grammar_non_200_reports_unavailable_with_200_ready(
    probe: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    import httpx

    monkeypatch.setattr(
        health.settings, "GRAMMAR_CHECK_URL", "http://languagetool:8010"
    )

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(503)

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(
        health,
        "_grammar_http_client",
        lambda timeout: httpx.AsyncClient(transport=transport, timeout=timeout),
    )

    response, _ = probe()
    assert response.status_code == 200
    assert response.json()["checks"]["grammar"] == "unavailable"


def test_grammar_hung_probe_times_out_and_keeps_ready_200(
    probe: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio
    import time

    monkeypatch.setattr(health, "_GRAMMAR_PROBE_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(
        health.settings, "GRAMMAR_CHECK_URL", "http://languagetool:8010"
    )

    class _HangingClient:
        async def __aenter__(self) -> "_HangingClient":
            return self

        async def __aexit__(self, *_exc: object) -> None:
            return None

        async def get(self, _url: str) -> Any:
            await asyncio.sleep(5)
            raise AssertionError("should have timed out")

    monkeypatch.setattr(health, "_grammar_http_client", lambda _t: _HangingClient())

    started = time.monotonic()
    response, _ = probe()
    elapsed = time.monotonic() - started

    assert response.status_code == 200
    assert response.json()["status"] == "ready"
    assert response.json()["checks"]["grammar"] == "unavailable"
    assert elapsed < 1.0


def test_grammar_probe_rejects_non_http_scheme_and_disables_redirects(
    probe: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = health._grammar_http_client(1.0)
    assert client.follow_redirects is False

    monkeypatch.setattr(health.settings, "GRAMMAR_CHECK_URL", "file:///etc/passwd")

    def fail_if_called(_timeout: float) -> Any:
        raise AssertionError("non-http scheme must be rejected before client creation")

    monkeypatch.setattr(health, "_grammar_http_client", fail_if_called)

    response, _ = probe()
    assert response.status_code == 200
    assert response.json()["checks"]["grammar"] == "unavailable"


def test_grammar_probe_runs_concurrently_with_gating_probes(
    probe: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio
    import time

    monkeypatch.setattr(
        health.settings, "GRAMMAR_CHECK_URL", "http://languagetool:8010"
    )

    async def slow_snapshot() -> None:
        await asyncio.sleep(0.08)

    async def slow_grammar() -> str:
        await asyncio.sleep(0.08)
        return "ok"

    monkeypatch.setattr(health, "_check_snapshot_store", slow_snapshot)
    monkeypatch.setattr(health, "_check_grammar", slow_grammar)

    started = time.monotonic()
    response, _ = probe()
    elapsed = time.monotonic() - started

    assert response.status_code == 200
    assert response.json()["checks"]["grammar"] == "ok"
    assert elapsed < 0.14
