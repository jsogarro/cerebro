"""Offline unit tests for the N11 oauth_accounts drop migration harness and docs.

Verifies without Docker or any live database connection:
- Every Alembic subprocess sets both DATABASE_URL and MIGRATION_DATABASE_URL to
  the disposable fixture URL so an inherited MIGRATION_DATABASE_URL cannot redirect
  Alembic to an owner database.
- Each round trip creates and drops its own fresh disposable database rather than
  mutating or reusing MIGRATION_TEST_DATABASE_URL across runs.
- docs/reference/14-data-model-and-persistence.md matches the exact registered
  SQLAlchemy ORM table inventory.
"""

from __future__ import annotations

import inspect
import re
import subprocess
import sys
from collections.abc import Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.parse import urlsplit

import asyncpg
import pytest
from sqlalchemy.engine import make_url

import src.models.db  # noqa: F401 - register all ORM models on Base.metadata
from src.models.db.base import Base, BaseModel
from tests import test_auth_schema_cleanup as auth_cleanup_tests
from tests.integration import test_oauth_accounts_drop_migration as drop_mod

REPO_ROOT = Path(__file__).resolve().parents[2]
PERSISTENCE_DOC = REPO_ROOT / "docs" / "reference" / "14-data-model-and-persistence.md"
_ASYNCPG_CONNECT_SIG = inspect.signature(asyncpg.connect)


def _effective_asyncpg_connect_args(url: str) -> dict[str, Any]:
    """Return effective SQLAlchemy asyncpg connect kwargs and verify asyncpg accepts them."""
    parsed = make_url(url)
    args, kwargs = parsed.get_dialect()().create_connect_args(parsed)
    assert args == []
    _ASYNCPG_CONNECT_SIG.bind(**kwargs)
    return dict(kwargs)


class _FakeResult:
    def __init__(self, rows: list[tuple[Any, ...]]) -> None:
        self._rows = rows

    def __iter__(self) -> Iterator[tuple[Any, ...]]:
        return iter(self._rows)


class _FakeAsyncConnection:
    def __init__(
        self,
        url: str,
        executed: list[tuple[str, str, dict[str, Any] | None]],
        *,
        fail_on_sql: str | None = None,
        existing_roles: set[str] | None = None,
    ) -> None:
        self._url = url
        self._executed = executed
        self._fail_on_sql = fail_on_sql
        self._existing_roles = existing_roles or set()

    async def execute(
        self, statement: Any, params: dict[str, Any] | None = None
    ) -> _FakeResult:
        sql = str(statement)
        self._executed.append((self._url, sql, params))
        if self._fail_on_sql and self._fail_on_sql in sql:
            raise RuntimeError("injected query failure")
        responses: list[tuple[bool, list[tuple[Any, ...]]]] = [
            (
                "FROM pg_roles" in sql and "rolname" in sql,
                [(role,) for role in sorted(self._existing_roles)],
            ),
            (
                "FROM information_schema.columns" in sql,
                [
                    ("id", "uuid", None, "NO", None, None),
                    ("first_connected_at", "timestamptz", None, "NO", "now()", None),
                ],
            ),
            (
                "typname = 'oauth_provider'" in sql and "pg_enum" in sql,
                [("google",), ("github",)],
            ),
            (
                "FROM pg_constraint" in sql,
                [
                    (
                        "uq_oauth_provider_user",
                        "u",
                        "UNIQUE (provider, provider_user_id)",
                    ),
                    (
                        "oauth_accounts_user_id_fkey",
                        "f",
                        "FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE",
                    ),
                ],
            ),
            (
                "FROM pg_indexes" in sql and "tablename = 'oauth_accounts'" in sql,
                [
                    (f"idx_oauth_account_{i}", f"CREATE INDEX idx_oauth_account_{i}")
                    for i in range(7)
                ],
            ),
            (
                "typname = 'audit_event_type'" in sql,
                [
                    ("oauth_connected",),
                    ("oauth_disconnected",),
                    ("oauth_login",),
                ],
            ),
        ]
        for matched, rows in responses:
            if matched:
                return _FakeResult(rows)
        return _FakeResult([])

    async def scalar(self, statement: Any) -> Any:
        sql = str(statement)
        self._executed.append((self._url, sql, None))
        if "to_regclass('public.oauth_accounts')" in sql:
            return None
        if "pg_backend_pid()" in sql:
            return 4242
        return 0


class _FakeAsyncEngine:
    def __init__(
        self,
        url: str,
        kwargs: dict[str, Any],
        executed: list[tuple[str, str, dict[str, Any] | None]],
        disposed: list[str],
        *,
        fail_on_sql: str | None = None,
        existing_roles: set[str] | None = None,
    ) -> None:
        self.connect_args = _effective_asyncpg_connect_args(url)
        self.url = url
        self.kwargs = kwargs
        self._executed = executed
        self._disposed = disposed
        self._fail_on_sql = fail_on_sql
        self._existing_roles = existing_roles

    @asynccontextmanager
    async def connect(self) -> Any:
        yield _FakeAsyncConnection(
            self.url,
            self._executed,
            fail_on_sql=self._fail_on_sql,
            existing_roles=self._existing_roles,
        )

    async def dispose(self) -> None:
        self._disposed.append(self.url)


def test_run_alembic_sets_both_database_url_and_migration_database_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    owner_url = "postgresql://owner:secret@owner.invalid:5432/owner_prod"
    app_url = "postgresql://app:secret@app.invalid:5432/app_prod"
    fixture_url = "postgresql://test:pw@127.0.0.1:55432/oauth_drop_test_deadbeef1234"
    monkeypatch.setenv("MIGRATION_DATABASE_URL", owner_url)
    monkeypatch.setenv("DATABASE_URL", app_url)

    captured: list[dict[str, str]] = []

    def fake_run(cmd: list[str], **kwargs: Any) -> SimpleNamespace:
        captured.append(dict(kwargs["env"]))
        return SimpleNamespace(returncode=0, stdout="ok", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)

    drop_mod._run_alembic(fixture_url, "upgrade", drop_mod.PARENT_REVISION)

    assert len(captured) == 1
    assert captured[0]["DATABASE_URL"] == fixture_url
    assert captured[0]["MIGRATION_DATABASE_URL"] == fixture_url


def test_alembic_env_resolves_fixture_url_despite_conflicting_inherited_migration_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real alembic/env.py resolution must target the fixture URL, not owner DB."""
    owner_url = "postgresql://owner:secret@owner.invalid:5432/owner_prod"
    fixture_url = "postgresql://test:pw@127.0.0.1:55432/oauth_drop_test_0123456789ab"
    monkeypatch.setenv("MIGRATION_DATABASE_URL", owner_url)
    monkeypatch.setenv("DATABASE_URL", owner_url)

    captured_env: dict[str, str] = {}

    def capture_env(_cmd: list[str], **kwargs: Any) -> SimpleNamespace:
        captured_env.update(kwargs["env"])
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    with monkeypatch.context() as mp:
        mp.setattr(subprocess, "run", capture_env)
        drop_mod._run_alembic(fixture_url, "heads")

    resolved = _resolve_alembic_env_url(captured_env)
    assert resolved == fixture_url.replace("postgresql://", "postgresql+asyncpg://", 1)
    assert owner_url not in resolved


def test_offline_cleanup_alembic_helper_overrides_inherited_migration_database_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    owner_url = "postgresql://owner:secret@owner.invalid:5432/owner_prod"
    monkeypatch.setenv("MIGRATION_DATABASE_URL", owner_url)

    captured_env: dict[str, str] = {}

    def capture_env(_cmd: list[str], **kwargs: Any) -> SimpleNamespace:
        captured_env.update(kwargs["env"])
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    with monkeypatch.context() as mp:
        mp.setattr(subprocess, "run", capture_env)
        auth_cleanup_tests._run_alembic(
            "upgrade",
            f"{auth_cleanup_tests.DROP_PARENT_REVISION}:{auth_cleanup_tests.DROP_REVISION}",
        )

    assert captured_env["MIGRATION_DATABASE_URL"] == captured_env["DATABASE_URL"]
    assert captured_env["MIGRATION_DATABASE_URL"] != owner_url


@pytest.mark.asyncio
async def test_disposable_database_creates_fresh_db_and_drops_on_exit_and_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base_url = "postgresql://tester:pw@127.0.0.1:5432/shared_base_db?ssl=disable"
    executed: list[tuple[str, str, dict[str, Any] | None]] = []
    disposed: list[str] = []
    created_engines: list[_FakeAsyncEngine] = []

    def fake_engine(url: str, **kwargs: Any) -> _FakeAsyncEngine:
        eng = _FakeAsyncEngine(url, kwargs, executed, disposed)
        created_engines.append(eng)
        return eng

    monkeypatch.setattr(drop_mod, "create_async_engine", fake_engine)

    # Normal exit
    async with drop_mod._disposable_database(base_url) as first_url:
        parsed_first = urlsplit(first_url)
        first_db = parsed_first.path.lstrip("/")
        assert first_db != "shared_base_db"
        assert first_db.startswith("oauth_drop_test_")
        assert parsed_first.query == "ssl=disable"
        assert first_url.startswith("postgresql://")
        first_connect_args = _effective_asyncpg_connect_args(
            drop_mod._to_async_url(first_url)
        )
        assert first_connect_args["database"] == first_db
        assert first_connect_args["ssl"] == "disable"

    assert any(f'CREATE DATABASE "{first_db}"' in sql for _, sql, _ in executed)
    assert all("pg_terminate_backend" not in sql for _, sql, _ in executed)
    assert any(
        f'DROP DATABASE IF EXISTS "{first_db}" WITH (FORCE)' in sql
        for _, sql, _ in executed
    )
    assert all(
        'DROP DATABASE IF EXISTS "shared_base_db"' not in sql for _, sql, _ in executed
    )
    assert created_engines[0].kwargs.get("isolation_level") == "AUTOCOMMIT"

    # Exception inside block still drops only the disposable DB
    executed.clear()
    with pytest.raises(RuntimeError, match="mid-round-trip failure"):
        async with drop_mod._disposable_database(base_url) as second_url:
            second_db = urlsplit(second_url).path.lstrip("/")
            assert second_db != first_db
            raise RuntimeError("mid-round-trip failure")

    assert any(f'CREATE DATABASE "{second_db}"' in sql for _, sql, _ in executed)
    assert any(
        f'DROP DATABASE IF EXISTS "{second_db}" WITH (FORCE)' in sql
        for _, sql, _ in executed
    )


@pytest.mark.asyncio
async def test_round_trip_is_repeatable_against_reused_migration_test_database_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two consecutive round trips against the same server URL use distinct fresh DBs."""
    server_url = "postgresql://tester:pw@127.0.0.1:5432/reused_migration_test_db"
    owner_url = "postgresql://owner:secret@owner.invalid:5432/owner_db"
    monkeypatch.setenv("MIGRATION_DATABASE_URL", owner_url)

    executed: list[tuple[str, str, dict[str, Any] | None]] = []
    disposed: list[str] = []
    alembic_calls: list[tuple[list[str], str, str]] = []

    def fake_engine(url: str, **kwargs: Any) -> _FakeAsyncEngine:
        return _FakeAsyncEngine(url, kwargs, executed, disposed)

    def fake_subprocess_run(cmd: list[str], **kwargs: Any) -> SimpleNamespace:
        env = kwargs["env"]
        alembic_calls.append(
            (list(cmd), env["DATABASE_URL"], env["MIGRATION_DATABASE_URL"])
        )
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(drop_mod, "create_async_engine", fake_engine)
    monkeypatch.setattr(subprocess, "run", fake_subprocess_run)

    await drop_mod._run_round_trip(server_url)
    await drop_mod._run_round_trip(server_url)

    # 4 alembic invocations per round trip x 2 round trips = 8 calls
    assert len(alembic_calls) == 8
    first_round_urls = {db_url for _, db_url, _ in alembic_calls[:4]}
    second_round_urls = {db_url for _, db_url, _ in alembic_calls[4:]}
    assert len(first_round_urls) == 1
    assert len(second_round_urls) == 1
    first_url = next(iter(first_round_urls))
    second_url = next(iter(second_round_urls))
    assert first_url != second_url
    assert first_url != server_url
    assert second_url != server_url

    for _cmd, db_url, mig_url in alembic_calls:
        assert db_url == mig_url
        assert db_url != server_url
        assert db_url != owner_url

    first_db = urlsplit(first_url).path.lstrip("/")
    second_db = urlsplit(second_url).path.lstrip("/")
    assert any(
        f'DROP DATABASE IF EXISTS "{first_db}" WITH (FORCE)' in sql
        for _, sql, _ in executed
    )
    assert any(
        f'DROP DATABASE IF EXISTS "{second_db}" WITH (FORCE)' in sql
        for _, sql, _ in executed
    )


def _resolve_alembic_env_url(env: dict[str, str]) -> str:
    script = (
        "import ast\n"
        "from pathlib import Path\n"
        "src = Path('alembic/env.py').read_text()\n"
        "tree = ast.parse(src)\n"
        "fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'get_database_url')\n"
        "ns = {'os': __import__('os'), 'config': type('C', (), {'get_main_option': lambda self, k: None})()}\n"
        "exec(compile(ast.Module(body=[fn], type_ignores=[]), 'alembic/env.py', 'exec'), ns)\n"
        "print(ns['get_database_url']())\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


@pytest.mark.parametrize(
    ("raw_url", "expected_ssl"),
    [
        (
            "postgresql://tester:pw@127.0.0.1:5432/shared_base?database=shared_base&ssl=disable",
            "disable",
        ),
        (
            "postgresql://tester:pw@127.0.0.1:5432/other_path?database=shared_base",
            None,
        ),
        (
            "postgresql://tester:pw@127.0.0.1:5432/shared_base?DATABASE=shared_base&ssl=disable",
            "disable",
        ),
        (
            "postgresql://tester:pw@127.0.0.1:5432/shared_base?dbname=shared_base&ssl=disable",
            "disable",
        ),
        (
            "postgresql://tester:pw@127.0.0.1:5432/shared_base?database=shared_base&database=other&ssl=disable",
            "disable",
        ),
        (
            "postgresql://tester:pw@127.0.0.1:5432/shared_base?dsn=postgresql://owner:pw@127.0.0.1:5432/shared_base",
            None,
        ),
    ],
)
def test_with_database_strips_query_db_overrides_for_effective_asyncpg_target(
    raw_url: str,
    expected_ssl: str | None,
) -> None:
    target_db = "oauth_drop_test_a1b2c3d4e5f6"
    disposable_url = drop_mod._with_database(raw_url, target_db)
    async_url = drop_mod._to_async_url(disposable_url)

    connect_args = _effective_asyncpg_connect_args(async_url)
    assert connect_args["database"] == target_db
    assert connect_args["database"] != "shared_base"
    assert "dbname" not in connect_args
    assert "dsn" not in connect_args
    if expected_ssl is not None:
        assert connect_args["ssl"] == expected_ssl


@pytest.mark.asyncio
async def test_round_trip_with_query_database_param_targets_disposable_db_in_alembic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server_url = "postgresql://tester:pw@127.0.0.1:5432/shared_base?database=shared_base&ssl=disable"
    executed: list[tuple[str, str, dict[str, Any] | None]] = []
    disposed: list[str] = []
    alembic_envs: list[dict[str, str]] = []

    def fake_engine(url: str, **kwargs: Any) -> _FakeAsyncEngine:
        return _FakeAsyncEngine(url, kwargs, executed, disposed)

    def fake_subprocess_run(_cmd: list[str], **kwargs: Any) -> SimpleNamespace:
        alembic_envs.append(dict(kwargs["env"]))
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    with monkeypatch.context() as mp:
        mp.setattr(drop_mod, "create_async_engine", fake_engine)
        mp.setattr(subprocess, "run", fake_subprocess_run)
        await drop_mod._run_round_trip(server_url)

    assert len(alembic_envs) == 4
    resolved_url = _resolve_alembic_env_url(alembic_envs[0])
    connect_args = _effective_asyncpg_connect_args(resolved_url)
    assert connect_args["database"].startswith("oauth_drop_test_")
    assert connect_args["database"] != "shared_base"
    assert connect_args["ssl"] == "disable"


def test_sslmode_query_param_is_rejected_by_asyncpg_connect() -> None:
    bad_url = "postgresql+asyncpg://tester:pw@127.0.0.1:5432/db?sslmode=disable"
    with pytest.raises(TypeError, match="sslmode"):
        _effective_asyncpg_connect_args(bad_url)


@pytest.mark.parametrize("config_filename", ["alembic.ini", "pyproject.toml"])
def test_alembic_helpers_ignore_inherited_alembic_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    config_filename: str,
) -> None:
    evil_config = tmp_path / config_filename
    if config_filename == "alembic.ini":
        evil_config.write_text("[alembic]\nscript_location = /nonexistent/evil\n")
    else:
        evil_config.write_text(
            '[tool.alembic]\nscript_location = "/nonexistent/evil"\n'
        )

    monkeypatch.setenv("ALEMBIC_CONFIG", str(evil_config))

    captured_cmd: list[str] = []
    captured_env: dict[str, str] = {}
    cleanup_cmd: list[str] = []
    cleanup_env: dict[str, str] = {}

    def capture_run(cmd: list[str], **kwargs: Any) -> SimpleNamespace:
        if not captured_cmd:
            captured_cmd.extend(cmd)
            captured_env.update(kwargs["env"])
        else:
            cleanup_cmd.extend(cmd)
            cleanup_env.update(kwargs["env"])
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    with monkeypatch.context() as mp:
        mp.setattr(subprocess, "run", capture_run)
        drop_mod._run_alembic(
            "postgresql://tester:pw@127.0.0.1:5432/disposable_db", "heads"
        )
        auth_cleanup_tests._run_alembic(
            "upgrade",
            f"{auth_cleanup_tests.DROP_PARENT_REVISION}:{auth_cleanup_tests.DROP_REVISION}",
        )

    for cmd, env in ((captured_cmd, captured_env), (cleanup_cmd, cleanup_env)):
        assert "ALEMBIC_CONFIG" not in env
        assert "-c" in cmd
        c_index = cmd.index("-c")
        assert Path(cmd[c_index + 1]).resolve() == (REPO_ROOT / "alembic.ini").resolve()

    # Real offline alembic subprocess execution for both harnesses under poisoned ALEMBIC_CONFIG
    drop_sql = drop_mod._run_alembic(
        "postgresql://tester:pw@127.0.0.1:5432/disposable_db",
        "upgrade",
        f"{drop_mod.PARENT_REVISION}:{drop_mod.DROP_REVISION}",
        "--sql",
    )
    assert "DROP TABLE oauth_accounts" in drop_sql

    cleanup_result = auth_cleanup_tests._run_alembic(
        "upgrade",
        f"{auth_cleanup_tests.DROP_PARENT_REVISION}:{auth_cleanup_tests.DROP_REVISION}",
    )
    assert cleanup_result.returncode == 0, cleanup_result.stdout + cleanup_result.stderr
    assert "DROP TABLE oauth_accounts" in cleanup_result.stdout


def test_migration_created_roles_inventory_matches_alembic_versions() -> None:
    roles_in_migrations: set[str] = set()
    for path in (REPO_ROOT / "alembic" / "versions").glob("*.py"):
        for match in re.finditer(
            r"\bCREATE\s+ROLE\s+([a-zA-Z_][a-zA-Z0-9_]*)",
            path.read_text(encoding="utf-8"),
            flags=re.IGNORECASE,
        ):
            roles_in_migrations.add(match.group(1))
    assert roles_in_migrations == {"cerebro_app", "cerebro_maint"}
    assert set(drop_mod._MIGRATION_CREATED_ROLES) == roles_in_migrations


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("existing_roles", "expected_dropped", "expected_preserved"),
    [
        (set(), {"cerebro_app", "cerebro_maint"}, set()),
        ({"cerebro_app"}, {"cerebro_maint"}, {"cerebro_app"}),
        ({"cerebro_app", "cerebro_maint"}, set(), {"cerebro_app", "cerebro_maint"}),
    ],
)
async def test_disposable_database_cleans_only_newly_created_cluster_roles_under_advisory_lock(
    monkeypatch: pytest.MonkeyPatch,
    existing_roles: set[str],
    expected_dropped: set[str],
    expected_preserved: set[str],
) -> None:
    base_url = "postgresql://tester:pw@127.0.0.1:5432/shared_base_db?ssl=disable"
    executed: list[tuple[str, str, dict[str, Any] | None]] = []
    disposed: list[str] = []

    def fake_engine(url: str, **kwargs: Any) -> _FakeAsyncEngine:
        return _FakeAsyncEngine(
            url, kwargs, executed, disposed, existing_roles=existing_roles
        )

    monkeypatch.setattr(drop_mod, "create_async_engine", fake_engine)

    async with drop_mod._disposable_database(base_url) as disposable_url:
        db_name = urlsplit(disposable_url).path.lstrip("/")

    sqls = [sql for _, sql, _ in executed]
    lock_idx = next(i for i, sql in enumerate(sqls) if "pg_advisory_lock" in sql)
    roles_idx = next(i for i, sql in enumerate(sqls) if "FROM pg_roles" in sql)
    create_idx = next(
        i for i, sql in enumerate(sqls) if f'CREATE DATABASE "{db_name}"' in sql
    )
    drop_db_idx = next(
        i
        for i, sql in enumerate(sqls)
        if f'DROP DATABASE IF EXISTS "{db_name}" WITH (FORCE)' in sql
    )
    unlock_idx = next(i for i, sql in enumerate(sqls) if "pg_advisory_unlock" in sql)

    assert lock_idx < roles_idx < create_idx < drop_db_idx < unlock_idx

    for role in expected_dropped:
        role_drop_indices = [
            i
            for i, sql in enumerate(sqls)
            if f'DROP ROLE "{role}"' in sql
            and "dependent_objects_still_exist" in sql
            and "undefined_object" in sql
            and "insufficient_privilege" in sql
        ]
        assert len(role_drop_indices) == 1
        assert drop_db_idx < role_drop_indices[0] < unlock_idx

    for role in expected_preserved:
        assert all(f'DROP ROLE "{role}"' not in sql for sql in sqls)

    lock_params = [params for _, sql, params in executed if "pg_advisory_lock" in sql]
    unlock_params = [
        params for _, sql, params in executed if "pg_advisory_unlock" in sql
    ]
    assert lock_params == unlock_params == [{"lock_id": drop_mod._CLUSTER_ROLE_LOCK_ID}]


@pytest.mark.asyncio
async def test_disposable_database_cleans_roles_and_unlocks_on_body_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base_url = "postgresql://tester:pw@127.0.0.1:5432/shared_base_db?ssl=disable"
    executed: list[tuple[str, str, dict[str, Any] | None]] = []
    disposed: list[str] = []

    def fake_engine(url: str, **kwargs: Any) -> _FakeAsyncEngine:
        return _FakeAsyncEngine(url, kwargs, executed, disposed, existing_roles=set())

    monkeypatch.setattr(drop_mod, "create_async_engine", fake_engine)

    with pytest.raises(RuntimeError, match="boom"):
        async with drop_mod._disposable_database(base_url) as disposable_url:
            db_name = urlsplit(disposable_url).path.lstrip("/")
            raise RuntimeError("boom")

    sqls = [sql for _, sql, _ in executed]
    drop_db_idx = next(
        i
        for i, sql in enumerate(sqls)
        if f'DROP DATABASE IF EXISTS "{db_name}" WITH (FORCE)' in sql
    )
    unlock_idx = next(i for i, sql in enumerate(sqls) if "pg_advisory_unlock" in sql)
    for role in ("cerebro_app", "cerebro_maint"):
        role_idx = next(i for i, sql in enumerate(sqls) if f'DROP ROLE "{role}"' in sql)
        assert drop_db_idx < role_idx < unlock_idx
    assert len(disposed) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "raw_url",
    [
        "postgres://tester:p%40ss@127.0.0.1:5432/base_db",
        "postgresql+asyncpg://tester:p%40ss@127.0.0.1:5432/base_db?ssl=disable",
    ],
)
async def test_disposable_database_normalizes_postgres_schemes(
    monkeypatch: pytest.MonkeyPatch,
    raw_url: str,
) -> None:
    executed: list[tuple[str, str, dict[str, Any] | None]] = []
    disposed: list[str] = []
    engine_urls: list[str] = []

    def fake_engine(url: str, **kwargs: Any) -> _FakeAsyncEngine:
        engine_urls.append(url)
        return _FakeAsyncEngine(url, kwargs, executed, disposed)

    monkeypatch.setattr(drop_mod, "create_async_engine", fake_engine)

    async with drop_mod._disposable_database(raw_url) as disposable_url:
        assert disposable_url.startswith("postgresql://")
        assert urlsplit(disposable_url).path.lstrip("/") != "base_db"
        assert "p%40ss" in disposable_url

    assert engine_urls == [drop_mod._to_async_url(raw_url)]
    assert engine_urls[0].startswith("postgresql+asyncpg://")


@pytest.mark.asyncio
async def test_disposable_database_does_not_drop_when_create_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base_url = "postgresql://tester:pw@127.0.0.1:5432/shared_base_db"
    executed: list[tuple[str, str, dict[str, Any] | None]] = []
    disposed: list[str] = []

    def fake_engine(url: str, **kwargs: Any) -> _FakeAsyncEngine:
        return _FakeAsyncEngine(
            url, kwargs, executed, disposed, fail_on_sql="CREATE DATABASE"
        )

    monkeypatch.setattr(drop_mod, "create_async_engine", fake_engine)

    with pytest.raises(RuntimeError, match="injected query failure"):
        async with drop_mod._disposable_database(base_url):
            pytest.fail("body must not run when CREATE DATABASE fails")

    assert all("DROP DATABASE" not in sql for _, sql, _ in executed)
    assert all("DROP ROLE" not in sql for _, sql, _ in executed)
    lock_params = [params for _, sql, params in executed if "pg_advisory_lock" in sql]
    unlock_params = [
        params for _, sql, params in executed if "pg_advisory_unlock" in sql
    ]
    assert lock_params == unlock_params
    assert len(lock_params) == 1
    assert len(disposed) == 1


@pytest.mark.asyncio
async def test_integration_entrypoints_delegate_with_conflicting_env_and_repeatability(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server_url = "postgresql://tester:pw@127.0.0.1:5432/reused_server_db"
    executed: list[tuple[str, str, dict[str, Any] | None]] = []
    disposed: list[str] = []
    alembic_envs: list[dict[str, str]] = []

    def fake_engine(url: str, **kwargs: Any) -> _FakeAsyncEngine:
        return _FakeAsyncEngine(url, kwargs, executed, disposed)

    def fake_subprocess_run(_cmd: list[str], **kwargs: Any) -> SimpleNamespace:
        alembic_envs.append(dict(kwargs["env"]))
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(drop_mod, "create_async_engine", fake_engine)
    monkeypatch.setattr(subprocess, "run", fake_subprocess_run)

    await drop_mod.test_oauth_accounts_drop_migration_ignores_inherited_migration_database_url(
        server_url, monkeypatch
    )
    assert len(alembic_envs) == 4
    for env in alembic_envs:
        assert env["DATABASE_URL"] == env["MIGRATION_DATABASE_URL"]
        assert "ALEMBIC_CONFIG" not in env
        assert "owner_never_touch" not in env["MIGRATION_DATABASE_URL"]
        assert env["DATABASE_URL"] != server_url

    await (
        drop_mod.test_oauth_accounts_drop_migration_is_repeatable_on_reused_server_url(
            server_url
        )
    )
    assert len(alembic_envs) == 12
    await drop_mod.test_oauth_accounts_drop_migration_preserves_sibling_connection_and_cleans_roles(
        server_url
    )
    assert len(alembic_envs) == 16
    distinct_dbs = {urlsplit(e["DATABASE_URL"]).path.lstrip("/") for e in alembic_envs}
    assert len(distinct_dbs) == 4
    assert "reused_server_db" not in distinct_dbs


def _extract_markdown_section(doc: str, heading: str) -> str:
    pattern = rf"^## {re.escape(heading)}\n(.*?)(?=^## |\Z)"
    match = re.search(pattern, doc, flags=re.MULTILINE | re.DOTALL)
    assert match is not None, f"Missing section ## {heading}"
    return match.group(1)


def _extract_first_column_backtick_tables(section: str) -> list[str]:
    tables: list[str] = []
    for line in section.splitlines():
        match = re.match(r"^\|\s*`([a-z0-9_]+)`\s*\|", line)
        if match:
            tables.append(match.group(1))
    return tables


def test_persistence_doc_inventory_matches_all_registered_orm_tables() -> None:
    doc = PERSISTENCE_DOC.read_text(encoding="utf-8")

    expected_all_tables = set(Base.metadata.tables.keys())
    expected_direct_base = {
        mapper.tables[0].name
        for mapper in Base.registry.mappers
        if not issubclass(mapper.class_, BaseModel)
    }
    expected_base_model = {
        mapper.tables[0].name
        for mapper in Base.registry.mappers
        if issubclass(mapper.class_, BaseModel)
    }
    expected_tenant_tables = {
        name
        for name, table in Base.metadata.tables.items()
        if "organization_id" in table.columns
    }

    assert len(expected_all_tables) == 39
    assert "personal_access_tokens" in expected_all_tables

    tables_section = _extract_markdown_section(doc, "Tables")
    assert f"The models declare {len(expected_all_tables)} tables." in tables_section
    documented_tables = _extract_first_column_backtick_tables(tables_section)
    assert len(documented_tables) == len(set(documented_tables)), (
        "Duplicate table rows in ## Tables"
    )
    assert set(documented_tables) == expected_all_tables
    assert "personal_access_tokens" in documented_tables

    base_section = _extract_markdown_section(doc, "Model base classes")
    assert (
        f"The other {len(expected_base_model)} tables extend `BaseModel`"
        in base_section
    )
    documented_direct_base = [
        t
        for t in _extract_first_column_backtick_tables(base_section)
        if t in expected_all_tables
    ]
    assert len(documented_direct_base) == len(set(documented_direct_base))
    assert set(documented_direct_base) == expected_direct_base
    assert "Nineteen tables extend `Base` directly" in base_section

    tenancy_section = _extract_markdown_section(doc, "Tenancy in the data layer")
    assert len(expected_tenant_tables) == 33
    assert "Thirty-three tables carry an `organization_id` column" in tenancy_section
