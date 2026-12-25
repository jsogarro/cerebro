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

import importlib.util
import inspect
import io
import os
import re
import subprocess
import sys
import traceback
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.parse import urlsplit

import asyncpg
import pytest
import sqlalchemy as sa
from alembic.config import Config
from alembic.operations import Operations
from alembic.runtime.migration import MigrationContext
from alembic.script import ScriptDirectory
from sqlalchemy.engine import make_url
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import async_engine_from_config, create_async_engine
from sqlalchemy.pool import NullPool

import src.models.db  # noqa: F401 - register all ORM models on Base.metadata
from src.models.db.base import Base, BaseModel
from tests import test_auth_schema_cleanup as auth_cleanup_tests
from tests.integration import test_oauth_accounts_drop_migration as drop_mod

REPO_ROOT = Path(__file__).resolve().parents[2]
PERSISTENCE_DOC = REPO_ROOT / "docs" / "reference" / "14-data-model-and-persistence.md"
_ASYNCPG_CONNECT_SIG = inspect.signature(asyncpg.connect)
_DIALECT_URL_OPTIONS = frozenset({"prepared_statement_cache_size"})


def _effective_asyncpg_connect_args(url: str) -> dict[str, Any]:
    """Return effective SQLAlchemy asyncpg connect kwargs and verify driver args."""
    parsed = drop_mod._parse_url_preserving_blanks(url)
    args, kwargs = parsed.get_dialect()().create_connect_args(parsed)
    assert args == []
    driver_kwargs = dict(kwargs)
    for key in _DIALECT_URL_OPTIONS:
        if key in driver_kwargs:
            val = driver_kwargs.pop(key)
            assert isinstance(val, int) and val >= 0
    _ASYNCPG_CONNECT_SIG.bind(**driver_kwargs)
    return dict(kwargs)


class _FakeResult:
    def __init__(self, rows: list[tuple[Any, ...]]) -> None:
        self._rows = rows

    def __iter__(self) -> Iterator[tuple[Any, ...]]:
        return iter(self._rows)

    def all(self) -> list[tuple[Any, ...]]:
        return list(self._rows)


class _FakeAsyncConnection:
    def __init__(
        self,
        url: str,
        executed: list[tuple[str, str, dict[str, Any] | None]],
        *,
        fail_on_sql: str | None = None,
        existing_roles: set[str] | None = None,
        dropped_dbs: set[str] | None = None,
        events: list[tuple[str, str | None, str]] | None = None,
        oauth_rows_by_db: dict[str, int] | None = None,
        oauth_records_by_db: dict[str, list[tuple[Any, Any]]] | None = None,
        revisions_by_db: dict[str, str] | None = None,
    ) -> None:
        self._url = url
        self._db_name = make_url(url).database
        self._executed = executed
        self._fail_on_sql = fail_on_sql
        self._existing_roles = (
            set(existing_roles) if existing_roles is not None else set()
        )
        self._dropped_dbs = dropped_dbs if dropped_dbs is not None else set()
        self._events = events
        self._oauth_rows_by_db = oauth_rows_by_db
        self._oauth_records_by_db = oauth_records_by_db
        self._revisions_by_db = revisions_by_db
        self._closed = False

    def _ensure_not_force_dropped(self) -> None:
        if self._db_name is not None and self._db_name in self._dropped_dbs:
            raise DBAPIError(
                "SELECT 1",
                {},
                RuntimeError("terminating connection due to administrator command"),
            )

    def _record_oauth_dml(self, sql: str, params: dict[str, Any] | None) -> None:
        if self._oauth_rows_by_db is None or self._db_name is None:
            return
        if "INSERT INTO oauth_accounts" in sql:
            self._oauth_rows_by_db[self._db_name] = (
                self._oauth_rows_by_db.get(self._db_name, 0) + 1
            )
            if (
                self._oauth_records_by_db is not None
                and params
                and "id" in params
                and "provider_user_id" in params
            ):
                self._oauth_records_by_db.setdefault(self._db_name, []).append(
                    (params["id"], params["provider_user_id"])
                )
        elif "DELETE FROM oauth_accounts" in sql:
            self._oauth_rows_by_db[self._db_name] = 0
            if self._oauth_records_by_db is not None:
                self._oauth_records_by_db[self._db_name] = []

    async def execute(
        self, statement: Any, params: dict[str, Any] | None = None
    ) -> _FakeResult:
        self._ensure_not_force_dropped()
        sql = str(statement)
        self._executed.append((self._url, sql, params))
        if self._events is not None:
            self._events.append(("sql", self._db_name, sql))
        if self._fail_on_sql and self._fail_on_sql in sql:
            raise RuntimeError("injected query failure")
        drop_match = re.search(
            r'DROP DATABASE IF EXISTS "([^"]+)" WITH \(FORCE\)',
            sql,
        )
        if drop_match:
            self._dropped_dbs.add(drop_match.group(1))
        self._record_oauth_dml(sql, params)
        if (
            "SELECT id, provider_user_id FROM oauth_accounts" in sql
            and self._oauth_records_by_db is not None
            and self._db_name is not None
        ):
            return _FakeResult(list(self._oauth_records_by_db.get(self._db_name, [])))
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

    def _oauth_table_present(self) -> bool:
        return (
            self._revisions_by_db is not None
            and self._db_name is not None
            and self._revisions_by_db.get(self._db_name) != drop_mod.DROP_REVISION
        )

    async def scalar(self, statement: Any, params: dict[str, Any] | None = None) -> Any:
        self._ensure_not_force_dropped()
        sql = str(statement)
        self._executed.append((self._url, sql, params))
        if self._events is not None:
            self._events.append(("sql", self._db_name, sql))
        db_name = self._db_name
        table_present = self._oauth_table_present()
        pid = 4242 if db_name and not db_name.startswith("oauth_drop_test_") else 9191
        revision = (
            self._revisions_by_db.get(db_name, drop_mod.PARENT_REVISION)
            if self._revisions_by_db is not None and db_name is not None
            else drop_mod.PARENT_REVISION
        )
        oauth_rows = (
            self._oauth_rows_by_db.get(db_name, 0)
            if self._oauth_rows_by_db is not None and db_name is not None
            else 0
        )
        scalar_responses: tuple[tuple[str, Any], ...] = (
            ("SELECT version_num FROM alembic_version", revision),
            ("SELECT count(*) FROM oauth_accounts", oauth_rows),
            (
                "to_regclass('public.oauth_accounts')",
                "oauth_accounts" if table_present else None,
            ),
            (
                "SELECT count(*) FROM pg_type WHERE typname = 'oauth_provider'",
                1 if table_present else 0,
            ),
            ("pg_backend_pid()", pid),
            ("current_database()", db_name),
        )
        for token, value in scalar_responses:
            if token in sql:
                return value
        return 0

    async def close(self) -> None:
        if not self._closed:
            self._closed = True
            if self._events is not None:
                self._events.append(("close", self._db_name, self._url))


class _FakeAsyncConnectContext:
    def __init__(self, conn: _FakeAsyncConnection) -> None:
        self._conn = conn

    def __await__(self) -> Any:
        async def _open() -> _FakeAsyncConnection:
            return self._conn

        return _open().__await__()

    async def __aenter__(self) -> _FakeAsyncConnection:
        return self._conn

    async def __aexit__(self, *_exc: object) -> None:
        await self._conn.close()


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
        dropped_dbs: set[str] | None = None,
        events: list[tuple[str, str | None, str]] | None = None,
        oauth_rows_by_db: dict[str, int] | None = None,
        oauth_records_by_db: dict[str, list[tuple[Any, Any]]] | None = None,
        revisions_by_db: dict[str, str] | None = None,
    ) -> None:
        self.connect_args = _effective_asyncpg_connect_args(url)
        self.url = url
        self.kwargs = kwargs
        self._executed = executed
        self._disposed = disposed
        self._fail_on_sql = fail_on_sql
        self._existing_roles = existing_roles
        self._dropped_dbs = dropped_dbs
        self._events = events
        self._oauth_rows_by_db = oauth_rows_by_db
        self._oauth_records_by_db = oauth_records_by_db
        self._revisions_by_db = revisions_by_db

    def connect(self) -> _FakeAsyncConnectContext:
        return _FakeAsyncConnectContext(
            _FakeAsyncConnection(
                self.url,
                self._executed,
                fail_on_sql=self._fail_on_sql,
                existing_roles=self._existing_roles,
                dropped_dbs=self._dropped_dbs,
                events=self._events,
                oauth_rows_by_db=self._oauth_rows_by_db,
                oauth_records_by_db=self._oauth_records_by_db,
                revisions_by_db=self._revisions_by_db,
            )
        )

    def begin(self) -> _FakeAsyncConnectContext:
        return self.connect()

    async def dispose(self) -> None:
        self._disposed.append(self.url)
        if self._events is not None:
            self._events.append(("dispose", make_url(self.url).database, self.url))


class _FakeAsyncpgTransaction:
    def __init__(self, conn: _FakeAsyncpgConnection) -> None:
        self._conn = conn

    async def start(self) -> None:
        self._conn._in_tx = True

    async def commit(self) -> None:
        self._conn._commit_pending()

    async def rollback(self) -> None:
        self._conn._pending_records.clear()
        self._conn._in_tx = False


class _FakeAsyncpgConnection:
    def __init__(
        self,
        db_name: str,
        *,
        oauth_rows_by_db: dict[str, int],
        oauth_records_by_db: dict[str, list[tuple[Any, Any]]],
        revisions_by_db: dict[str, str],
        pending_lock_dbs: set[str],
    ) -> None:
        self._db_name = db_name
        self._oauth_rows_by_db = oauth_rows_by_db
        self._oauth_records_by_db = oauth_records_by_db
        self._revisions_by_db = revisions_by_db
        self._pending_lock_dbs = pending_lock_dbs
        self._in_tx = False
        self._pending_records: list[tuple[Any, Any]] = []
        self._closed = False

    def transaction(self) -> _FakeAsyncpgTransaction:
        return _FakeAsyncpgTransaction(self)

    def _commit_pending(self) -> None:
        records = self._oauth_records_by_db.setdefault(self._db_name, [])
        records.extend(self._pending_records)
        self._oauth_rows_by_db[self._db_name] = len(records)
        self._pending_records.clear()
        self._in_tx = False

    async def execute(self, sql: str, *args: Any) -> str:
        if "INSERT INTO oauth_accounts" in sql:
            record = (args[0], args[2])
            if self._in_tx:
                self._pending_records.append(record)
            else:
                records = self._oauth_records_by_db.setdefault(self._db_name, [])
                records.append(record)
                self._oauth_rows_by_db[self._db_name] = len(records)
            return "INSERT 0 1"
        if "DROP TABLE oauth_accounts" in sql:
            rows = self._oauth_rows_by_db.get(self._db_name, 0)
            if rows > 0:
                raise asyncpg.RaiseError(
                    f"Refusing to drop oauth_accounts: table contains {rows} row(s). "
                    "Export or delete remaining rows before applying migration e2b4d6f8a1c3."
                )
            self._revisions_by_db[self._db_name] = drop_mod.DROP_REVISION
            return "COMMIT"
        return "OK"

    async def fetchval(self, sql: str) -> Any:
        if "pg_backend_pid()" in sql:
            return 7777
        return 0

    async def fetchrow(self, sql: str, *_args: Any) -> dict[str, Any] | None:
        if "pg_locks" in sql and self._db_name in self._pending_lock_dbs:
            return {
                "query": "LOCK TABLE oauth_accounts IN ACCESS EXCLUSIVE MODE",
                "relname": "oauth_accounts",
            }
        return None

    def is_closed(self) -> bool:
        return self._closed

    async def close(self) -> None:
        self._closed = True


class _FakeAlembicPopen:
    def __init__(
        self,
        db_name: str,
        *,
        oauth_rows_by_db: dict[str, int],
        revisions_by_db: dict[str, str],
        pending_lock_dbs: set[str],
    ) -> None:
        self._db_name = db_name
        self._oauth_rows_by_db = oauth_rows_by_db
        self._revisions_by_db = revisions_by_db
        self._pending_lock_dbs = pending_lock_dbs
        self.returncode: int | None = None
        self._pending_lock_dbs.add(db_name)

    def poll(self) -> int | None:
        return self.returncode

    def communicate(self, _timeout: float | None = None) -> tuple[str, str]:
        self._pending_lock_dbs.discard(self._db_name)
        rows = self._oauth_rows_by_db.get(self._db_name, 0)
        if rows > 0:
            self.returncode = 1
            return (
                "",
                f"RuntimeError: Refusing to drop oauth_accounts: table contains {rows} row(s).",
            )
        self._revisions_by_db[self._db_name] = drop_mod.DROP_REVISION
        self.returncode = 0
        return ("", "")

    def kill(self) -> None:
        self._pending_lock_dbs.discard(self._db_name)
        self.returncode = -9

    def wait(self, _timeout: float | None = None) -> int:
        return self.returncode if self.returncode is not None else 0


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
        eng = _FakeAsyncEngine(
            url,
            kwargs,
            executed,
            disposed,
            existing_roles={"cerebro_app", "cerebro_maint"},
        )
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
        return _FakeAsyncEngine(
            url,
            kwargs,
            executed,
            disposed,
            existing_roles={"cerebro_app", "cerebro_maint"},
        )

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
@pytest.mark.parametrize(
    "server_url",
    [
        "postgresql://tester:pw@127.0.0.1:5432/shared_base?database=shared_base&ssl=disable",
        "postgresql://tester:pw@127.0.0.1:5432/shared_base?DATABASE=shared_base&ssl=disable",
        "postgresql://tester:pw@127.0.0.1:5432/shared_base?dbname=shared_base&ssl=disable",
        "postgresql://tester:pw@127.0.0.1:5432/?dbname=shared_base&ssl=disable",
    ],
)
async def test_round_trip_with_query_database_param_targets_disposable_db_in_alembic(
    monkeypatch: pytest.MonkeyPatch,
    server_url: str,
) -> None:
    executed: list[tuple[str, str, dict[str, Any] | None]] = []
    disposed: list[str] = []
    alembic_envs: list[dict[str, str]] = []
    engine_urls: list[str] = []

    def fake_engine(url: str, **kwargs: Any) -> _FakeAsyncEngine:
        engine_urls.append(url)
        return _FakeAsyncEngine(
            url,
            kwargs,
            executed,
            disposed,
            existing_roles={"cerebro_app", "cerebro_maint"},
        )

    def fake_subprocess_run(_cmd: list[str], **kwargs: Any) -> SimpleNamespace:
        alembic_envs.append(dict(kwargs["env"]))
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    with monkeypatch.context() as mp:
        mp.setattr(drop_mod, "create_async_engine", fake_engine)
        mp.setattr(subprocess, "run", fake_subprocess_run)
        await drop_mod._run_round_trip(server_url)

    assert len(alembic_envs) == 4
    admin_connect_args = _effective_asyncpg_connect_args(engine_urls[0])
    assert admin_connect_args["database"] == "shared_base"
    assert admin_connect_args["ssl"] == "disable"
    assert "dbname" not in admin_connect_args
    assert "DATABASE" not in admin_connect_args

    resolved_url = _resolve_alembic_env_url(alembic_envs[0])
    connect_args = _effective_asyncpg_connect_args(resolved_url)
    assert connect_args["database"].startswith("oauth_drop_test_")
    assert connect_args["database"] != "shared_base"
    assert connect_args["ssl"] == "disable"


@pytest.mark.parametrize(
    ("raw_url", "expected_url"),
    [
        (
            "postgresql://tester:pw@127.0.0.1:5432/shared_base?database=shared_base&ssl=disable",
            "postgresql://tester:pw@127.0.0.1:5432/shared_base?ssl=disable",
        ),
        (
            "postgresql://tester:pw@127.0.0.1:5432/shared_base?DATABASE=shared_base&ssl=disable",
            "postgresql://tester:pw@127.0.0.1:5432/shared_base?ssl=disable",
        ),
        (
            "postgresql://tester:pw@127.0.0.1:5432/shared_base?dbname=shared_base&ssl=disable",
            "postgresql://tester:pw@127.0.0.1:5432/shared_base?ssl=disable",
        ),
        (
            "postgresql://tester:pw@127.0.0.1:5432/?DBNAME=shared_base&ssl=disable",
            "postgresql://tester:pw@127.0.0.1:5432/shared_base?ssl=disable",
        ),
        (
            "postgres://tester:p%40ss@127.0.0.1:5432/base_db",
            "postgresql://tester:p%40ss@127.0.0.1:5432/base_db",
        ),
    ],
)
def test_normalize_server_url_normalizes_unambiguous_db_params(
    raw_url: str,
    expected_url: str,
) -> None:
    normalized = drop_mod._normalize_server_url(raw_url)
    assert normalized == expected_url
    connect_args = _effective_asyncpg_connect_args(drop_mod._to_async_url(normalized))
    assert "dbname" not in connect_args
    assert "DATABASE" not in connect_args
    assert "dsn" not in connect_args


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad_url",
    [
        "postgresql://tester:pw@127.0.0.1:5432/other_path?database=shared_base",
        "postgresql://tester:pw@127.0.0.1:5432/shared_base?DATABASE=other_db",
        "postgresql://tester:pw@127.0.0.1:5432/shared_base?dbname=other_db",
        "postgresql://tester:pw@127.0.0.1:5432/shared_base?database=shared_base&database=other",
        "postgresql://tester:pw@127.0.0.1:5432/?database=a&dbname=b",
        "postgresql://tester:pw@127.0.0.1:5432/shared_base?dsn=postgresql://owner:pw@127.0.0.1:5432/shared_base",
        "postgresql://tester:pw@127.0.0.1:5432/shared_base?DSN=postgresql://owner:pw@127.0.0.1:5432/shared_base",
        "postgresql://tester:pw@127.0.0.1:5432/shared_base?dbname=",
        "postgresql://tester:pw@127.0.0.1:5432",
        "postgresql://tester:pw@127.0.0.1:5432/shared_base?sslmode=disable",
        "postgresql://tester:pw@127.0.0.1:5432/shared_base?prepared_statement_cache_size=0&unknown_opt=1",
        "postgresql://tester:pw@127.0.0.1:5432/shared_base?prepared_statement_cache_size=0&sslmode=disable",
        "postgresql://tester:pw@127.0.0.1:5432/shared_base?prepared_statement_cache_size=abc",
        "postgresql://tester:pw@127.0.0.1:5432/shared_base?prepared_statement_cache_size=-1",
        "postgresql://tester:pw@127.0.0.1:5432/shared_base?prepared_statement_cache_size=",
        "postgresql://tester:pw@127.0.0.1:5432/shared_base?prepared_statement_cache_size=0&prepared_statement_cache_size=10",
        "postgresql://tester:pw@127.0.0.1:5432/shared_base?PREPARED_STATEMENT_CACHE_SIZE=0",
        "postgresql://tester:pw@127.0.0.1:5432/shared_base?async_creator_fn=foo",
        "postgresql://tester:pw@127.0.0.1:5432/shared_base?prepared_statement_name_func=foo",
        "sqlite:///tmp/not_postgres.db",
    ],
)
async def test_ambiguous_or_invalid_server_urls_rejected_before_any_connection(
    monkeypatch: pytest.MonkeyPatch,
    bad_url: str,
) -> None:
    engine_calls: list[str] = []

    def fail_if_called(url: str, **_kwargs: Any) -> Any:
        engine_calls.append(url)
        pytest.fail(f"create_async_engine must not be called for invalid URL: {url}")

    monkeypatch.setattr(drop_mod, "create_async_engine", fail_if_called)

    with pytest.raises(ValueError):
        drop_mod._normalize_server_url(bad_url)

    if (
        bad_url.startswith("postgresql://")
        and "prepared_statement_cache_size" in bad_url
    ):
        with pytest.raises(ValueError):
            drop_mod._validate_asyncpg_url(bad_url)

    with pytest.raises(ValueError):
        async with drop_mod._disposable_database(bad_url):
            pytest.fail("body must not run for invalid URL")

    monkeypatch.setenv("MIGRATION_TEST_DATABASE_URL", bad_url)
    with pytest.raises(ValueError), drop_mod._migration_server():
        pytest.fail("server context must not yield for invalid URL")

    assert engine_calls == []


def test_sslmode_query_param_is_rejected_by_asyncpg_connect() -> None:
    bad_url = "postgresql+asyncpg://tester:pw@127.0.0.1:5432/db?sslmode=disable"
    with pytest.raises(TypeError, match="sslmode"):
        _effective_asyncpg_connect_args(bad_url)


@pytest.mark.parametrize(
    ("raw_url", "expected_url", "expected_cache_size"),
    [
        (
            "postgresql://tester:pw@127.0.0.1:5432/shared_base?prepared_statement_cache_size=0",
            "postgresql://tester:pw@127.0.0.1:5432/shared_base?prepared_statement_cache_size=0",
            0,
        ),
        (
            "postgresql://tester:pw@127.0.0.1:5432/shared_base?prepared_statement_cache_size=250&ssl=disable",
            "postgresql://tester:pw@127.0.0.1:5432/shared_base?prepared_statement_cache_size=250&ssl=disable",
            250,
        ),
        (
            "postgresql://tester:pw@127.0.0.1:5432/shared_base?dbname=shared_base&prepared_statement_cache_size=0&ssl=disable",
            "postgresql://tester:pw@127.0.0.1:5432/shared_base?prepared_statement_cache_size=0&ssl=disable",
            0,
        ),
        (
            "postgresql+asyncpg://tester:pw@127.0.0.1:5432/shared_base?prepared_statement_cache_size=0",
            "postgresql://tester:pw@127.0.0.1:5432/shared_base?prepared_statement_cache_size=0",
            0,
        ),
    ],
)
def test_normalize_and_with_database_preserve_prepared_statement_cache_size(
    raw_url: str,
    expected_url: str,
    expected_cache_size: int,
) -> None:
    normalized = drop_mod._normalize_server_url(raw_url)
    assert normalized == expected_url

    validated = drop_mod._validate_asyncpg_url(normalized)
    assert validated["prepared_statement_cache_size"] == expected_cache_size
    assert validated["database"] == "shared_base"

    disposable = drop_mod._with_database(normalized, "oauth_drop_test_deadbeef1234")
    disposable_validated = drop_mod._validate_asyncpg_url(disposable)
    assert disposable_validated["prepared_statement_cache_size"] == expected_cache_size
    assert disposable_validated["database"] == "oauth_drop_test_deadbeef1234"
    assert make_url(disposable).query["prepared_statement_cache_size"] == str(
        expected_cache_size
    )


@pytest.mark.asyncio
async def test_round_trip_and_migration_server_preserve_prepared_statement_cache_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw_server_url = (
        "postgresql://tester:pw@127.0.0.1:5432/shared_base"
        "?dbname=shared_base&prepared_statement_cache_size=0&ssl=disable"
    )
    executed: list[tuple[str, str, dict[str, Any] | None]] = []
    disposed: list[str] = []
    engine_urls: list[str] = []
    alembic_envs: list[dict[str, str]] = []

    def fake_engine(url: str, **kwargs: Any) -> _FakeAsyncEngine:
        engine_urls.append(url)
        return _FakeAsyncEngine(
            url,
            kwargs,
            executed,
            disposed,
            existing_roles={"cerebro_app", "cerebro_maint"},
        )

    def fake_subprocess_run(_cmd: list[str], **kwargs: Any) -> SimpleNamespace:
        alembic_envs.append(dict(kwargs["env"]))
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    with monkeypatch.context() as mp:
        mp.setenv("MIGRATION_TEST_DATABASE_URL", raw_server_url)
        mp.setattr(drop_mod, "create_async_engine", fake_engine)
        mp.setattr(subprocess, "run", fake_subprocess_run)
        with drop_mod._migration_server() as server:
            assert server.url == (
                "postgresql://tester:pw@127.0.0.1:5432/shared_base"
                "?prepared_statement_cache_size=0&ssl=disable"
            )
            await drop_mod._run_round_trip(server.url)

    assert len(engine_urls) == 2
    admin_args = _effective_asyncpg_connect_args(engine_urls[0])
    disposable_engine_args = _effective_asyncpg_connect_args(engine_urls[1])
    assert admin_args["database"] == "shared_base"
    assert admin_args["prepared_statement_cache_size"] == 0
    assert admin_args["ssl"] == "disable"
    assert disposable_engine_args["database"].startswith("oauth_drop_test_")
    assert disposable_engine_args["prepared_statement_cache_size"] == 0
    assert disposable_engine_args["ssl"] == "disable"

    assert len(alembic_envs) == 4
    resolved_alembic_url = _resolve_alembic_env_url(alembic_envs[0])
    alembic_args = _effective_asyncpg_connect_args(resolved_alembic_url)
    assert alembic_args["database"] == disposable_engine_args["database"]
    assert alembic_args["prepared_statement_cache_size"] == 0
    assert alembic_args["ssl"] == "disable"


@pytest.mark.asyncio
async def test_sqlalchemy_asyncpg_dialect_consumes_prepared_statement_cache_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw_url = (
        "postgresql://tester:pw@127.0.0.1:5432/shared_base"
        "?prepared_statement_cache_size=0&ssl=disable"
    )
    normalized = drop_mod._normalize_server_url(raw_url)
    captured_driver_kwargs: list[dict[str, Any]] = []

    async def fake_asyncpg_connect(*args: Any, **kwargs: Any) -> Any:
        assert args == ()
        _ASYNCPG_CONNECT_SIG.bind(**kwargs)
        captured_driver_kwargs.append(dict(kwargs))
        raise RuntimeError("intercepted before network")

    monkeypatch.setattr(asyncpg, "connect", fake_asyncpg_connect)
    engine = create_async_engine(drop_mod._to_async_url(normalized), poolclass=NullPool)
    try:
        with pytest.raises(RuntimeError, match="intercepted before network"):
            async with engine.connect():
                pass
    finally:
        await engine.dispose()

    assert len(captured_driver_kwargs) == 1
    assert captured_driver_kwargs[0]["database"] == "shared_base"
    assert captured_driver_kwargs[0]["ssl"] == "disable"
    assert "prepared_statement_cache_size" not in captured_driver_kwargs[0]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("bad_url", "forbidden_tokens"),
    [
        (
            "postgresql://tester:p?database=S3CR3T_PW@127.0.0.1:5432/shared_base",
            ("S3CR3T_PW", "shared_base", "127.0.0.1"),
        ),
        (
            "postgresql://tester:p?dbname=S3CR3T_PW@127.0.0.1:5432/",
            ("S3CR3T_PW", "127.0.0.1"),
        ),
        (
            "postgresql://tester:S3CR3T_PW@127.0.0.1:5432/shared_base?database=S3CR3T_DB",
            ("S3CR3T_PW", "S3CR3T_DB", "shared_base"),
        ),
        (
            "postgresql://tester:S3CR3T_PW@127.0.0.1:5432/shared_base?prepared_statement_cache_size=S3CR3T_VAL",
            ("S3CR3T_PW", "S3CR3T_VAL"),
        ),
        (
            "postgresql://tester:S3CR3T_PW@127.0.0.1:5432/shared_base?prepared_statement_cache_size=-99991",
            ("S3CR3T_PW", "-99991"),
        ),
        (
            "postgresql://tester:S3CR3T_PW@127.0.0.1:5432/shared_base?S3CR3T_KEY=1",
            ("S3CR3T_PW", "S3CR3T_KEY"),
        ),
        (
            "postgresql://tester:S3CR3T_PW@127.0.0.1:5432/shared_base?S3CR3T_KEY=",
            ("S3CR3T_PW", "S3CR3T_KEY"),
        ),
        (
            "postgresql://tester:S3CR3T_PW@127.0.0.1:5432/shared_base?S3CR3T_KEY",
            ("S3CR3T_PW", "S3CR3T_KEY"),
        ),
        (
            "postgresql://tester:S3CR3T_PW@127.0.0.1:5432/shared_base?dsn=postgresql://owner:S3CR3T_DSN@127.0.0.1:5432/owner",
            ("S3CR3T_PW", "S3CR3T_DSN"),
        ),
        (
            "postgresql://tester:S3CR3T_PW@127.0.0.1:S3CR3T_PORT/shared_base",
            ("S3CR3T_PW", "S3CR3T_PORT"),
        ),
        (
            "mysql+S3CR3T_DRV://tester:S3CR3T_PW@127.0.0.1:5432/shared_base",
            ("S3CR3T_PW", "S3CR3T_DRV"),
        ),
        (
            "postgresql://tester:S3CR3T_PW@127.0.0.1:5432/shared_base?ssl=S3CR3T_VAL",
            ("S3CR3T_PW", "S3CR3T_VAL"),
        ),
        (
            "postgresql://tester:S3CR3T_PW@127.0.0.1:5432/shared_base?command_timeout=S3CR3T_VAL",
            ("S3CR3T_PW", "S3CR3T_VAL"),
        ),
        (
            "postgresql://tester:S3CR3T_PW@127.0.0.1:5432/shared_base?timeout=30",
            ("S3CR3T_PW", "30"),
        ),
        (
            "postgresql://tester:S3CR3T\uff0fPW@127.0.0.1:5432/shared_base",
            ("S3CR3T\uff0fPW", "S3CR3T", "127.0.0.1", "tester"),
        ),
        (
            "postgresql://tester:S3CR3T\uff0fPW@127.0.0.1:5432/shared_base?ssl=disable",
            ("S3CR3T\uff0fPW", "S3CR3T", "127.0.0.1", "tester"),
        ),
        (
            "postgresql://tester:S3CR3T[PW]@S3CR3T_HOST:5432/shared_base",
            ("S3CR3T", "S3CR3T_HOST", "tester"),
        ),
    ],
)
async def test_url_validation_errors_never_leak_passwords_or_url_values(
    monkeypatch: pytest.MonkeyPatch,
    bad_url: str,
    forbidden_tokens: tuple[str, ...],
) -> None:
    engine_calls: list[str] = []

    def fail_if_called(url: str, **_kwargs: Any) -> Any:
        engine_calls.append(url)
        pytest.fail(f"create_async_engine must not be called for invalid URL: {url}")

    monkeypatch.setattr(drop_mod, "create_async_engine", fail_if_called)

    def assert_sanitized(exc: BaseException) -> None:
        assert str(exc)
        rendered = str(exc) + "\n" + "".join(traceback.format_exception(exc))
        assert exc.__cause__ is None
        if exc.__context__ is not None:
            assert exc.__suppress_context__ is True
        for token in forbidden_tokens:
            assert token not in rendered

    with pytest.raises(ValueError) as norm_exc:
        drop_mod._normalize_server_url(bad_url)
    assert_sanitized(norm_exc.value)

    if "\uff0f" in bad_url or "[" in bad_url:
        assert str(norm_exc.value) == "Invalid PostgreSQL server URL"

        with pytest.raises(ValueError) as raw_exc:
            drop_mod._raw_query_items(bad_url)
        assert_sanitized(raw_exc.value)
        assert str(raw_exc.value) == "Invalid PostgreSQL server URL"

        with pytest.raises(ValueError) as val_exc:
            drop_mod._validate_asyncpg_url(bad_url)
        assert_sanitized(val_exc.value)
        assert str(val_exc.value) == "Invalid PostgreSQL server URL"

    with pytest.raises(ValueError) as disp_exc:
        async with drop_mod._disposable_database(bad_url):
            pytest.fail("body must not run for invalid URL")
    assert_sanitized(disp_exc.value)

    monkeypatch.setenv("MIGRATION_TEST_DATABASE_URL", bad_url)
    with pytest.raises(ValueError) as srv_exc, drop_mod._migration_server():
        pytest.fail("server context must not yield for invalid URL")
    assert_sanitized(srv_exc.value)

    assert engine_calls == []


def _run_pytest_subprocess(
    *args: str,
    env_overrides: dict[str, str] | None = None,
    pythonpath_entries: tuple[Path, ...] = (),
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env.pop("MIGRATION_TEST_DATABASE_URL", None)
    env.pop("PYTEST_CURRENT_TEST", None)
    env["DOCKER_HOST"] = "unix:///nonexistent/docker.sock"
    if env_overrides:
        env.update(env_overrides)
    if pythonpath_entries:
        existing = env.get("PYTHONPATH", "")
        prefix = os.pathsep.join(str(p) for p in (*pythonpath_entries, REPO_ROOT))
        env["PYTHONPATH"] = f"{prefix}{os.pathsep}{existing}" if existing else prefix
    return subprocess.run(
        [sys.executable, "-m", "pytest", "--no-cov", "-o", "addopts=", *args],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


def _parse_setup_plan_fixtures(stdout: str) -> dict[str, set[str]]:
    fixtures_by_nodeid: dict[str, set[str]] = {}
    for line in stdout.splitlines():
        match = re.match(
            r"^\s*(tests/\S+)\s+\(fixtures used:\s*([^)]+)\)\s*$",
            line,
        )
        if match:
            nodeid = match.group(1)
            fixtures = {
                name.strip() for name in match.group(2).split(",") if name.strip()
            }
            fixtures_by_nodeid[nodeid] = fixtures
    return fixtures_by_nodeid


def test_migration_server_repr_and_str_hide_url_and_credentials() -> None:
    external = drop_mod._MigrationServer(
        url="postgresql://tester:S3CR3T_REPR_PW@127.0.0.1:5432/shared_base?ssl=disable",
        is_ephemeral=False,
    )
    ephemeral = drop_mod._MigrationServer(
        url="postgresql://pguser:S3CR3T_EPH_PW@127.0.0.1:54321/testdb",
        is_ephemeral=True,
    )

    assert repr(external) == "_MigrationServer(is_ephemeral=False)"
    assert str(external) == "_MigrationServer(is_ephemeral=False)"
    assert repr(ephemeral) == "_MigrationServer(is_ephemeral=True)"
    assert str(ephemeral) == "_MigrationServer(is_ephemeral=True)"

    for rendered in (repr(external), str(external), repr(ephemeral), str(ephemeral)):
        for secret in (
            "S3CR3T_REPR_PW",
            "S3CR3T_EPH_PW",
            "tester",
            "pguser",
            "127.0.0.1",
            "shared_base",
            "testdb",
            "postgresql://",
        ):
            assert secret not in rendered

    assert external.url.endswith("/shared_base?ssl=disable")
    assert external == drop_mod._MigrationServer(
        url=external.url,
        is_ephemeral=False,
    )
    assert external != drop_mod._MigrationServer(
        url="postgresql://other:pw@127.0.0.1:5432/other_db",
        is_ephemeral=False,
    )


@pytest.mark.parametrize(
    ("bad_url", "forbidden_tokens"),
    [
        (
            "postgresql://tester:S3CR3T\uff0fPW@127.0.0.1:5432/shared_base",
            ("S3CR3T\uff0fPW", "S3CR3T", "127.0.0.1", "tester", "shared_base"),
        ),
        (
            "postgresql://tester:S3CR3T[PW]@S3CR3T_HOST:5432/shared_base",
            ("S3CR3T", "S3CR3T_HOST", "tester", "shared_base"),
        ),
        (
            "postgresql://tester:S3CR3T_PW@127.0.0.1:5432/shared_base?S3CR3T_KEY=S3CR3T_VAL",
            (
                "S3CR3T_PW",
                "S3CR3T_KEY",
                "S3CR3T_VAL",
                "127.0.0.1",
                "tester",
                "shared_base",
            ),
        ),
    ],
)
def test_pytest_rendered_fixture_failure_never_leaks_invalid_migration_url(
    bad_url: str,
    forbidden_tokens: tuple[str, ...],
) -> None:
    proc = _run_pytest_subprocess(
        "-vv",
        "--tb=long",
        "--showlocals",
        "tests/integration/test_oauth_accounts_drop_migration.py"
        "::test_oauth_accounts_drop_migration_round_trip",
        env_overrides={"MIGRATION_TEST_DATABASE_URL": bad_url},
    )
    output = f"{proc.stdout}\n{proc.stderr}"

    assert proc.returncode != 0
    assert "Invalid PostgreSQL server URL" in output
    assert "_normalize_server_url" not in output
    assert "_raw_query_items" not in output
    assert "postgres_container" not in output
    assert "redis_container" not in output
    for token in forbidden_tokens:
        assert token not in output


def test_pytest_rendered_test_failure_with_valid_migration_server_hides_url(
    tmp_path: Path,
) -> None:
    test_file = tmp_path / "test_valid_server_failure.py"
    test_file.write_text(
        "from tests.integration.test_oauth_accounts_drop_migration import (\n"
        "    _MigrationServer,\n"
        "    migration_server_fixture,\n"
        ")\n\n"
        "migration_server = migration_server_fixture\n\n\n"
        "def test_fails_while_holding_valid_server(\n"
        "    migration_server: _MigrationServer,\n"
        ") -> None:\n"
        "    assert migration_server.is_ephemeral\n",
        encoding="utf-8",
    )

    proc = _run_pytest_subprocess(
        "-p",
        "no:cacheprovider",
        "-vv",
        "--tb=long",
        "--showlocals",
        str(test_file),
        env_overrides={
            "MIGRATION_TEST_DATABASE_URL": (
                "postgresql://tester:S3CR3T_VALID_PW@127.0.0.1:5432/shared_base?ssl=disable"
            )
        },
        pythonpath_entries=(REPO_ROOT,),
    )
    output = f"{proc.stdout}\n{proc.stderr}"

    assert proc.returncode != 0
    assert "_MigrationServer(is_ephemeral=False)" in output
    for secret in (
        "S3CR3T_VALID_PW",
        "tester",
        "127.0.0.1",
        "shared_base",
        "postgresql://",
    ):
        assert secret not in output


def test_external_migration_tests_do_not_resolve_conftest_container_fixtures_and_preserve_suite_cleanup() -> (
    None
):
    migration_nodeids = (
        "tests/integration/test_oauth_accounts_drop_migration.py::test_oauth_accounts_drop_migration_round_trip",
        "tests/integration/test_oauth_accounts_drop_migration.py::test_oauth_accounts_drop_migration_is_repeatable_on_reused_server_url",
        "tests/integration/test_oauth_accounts_drop_migration.py::test_oauth_accounts_drop_migration_ignores_inherited_migration_database_url",
        "tests/integration/test_oauth_accounts_drop_migration.py::test_oauth_accounts_drop_migration_force_drops_live_target_and_preserves_sibling",
        "tests/integration/test_oauth_accounts_drop_migration.py::test_oauth_accounts_drop_migration_refuses_non_empty_table",
    )
    forbidden_fixtures = {
        "postgres_container",
        "redis_container",
        "test_engine",
        "db_session",
        "redis_client",
    }
    ext_env = {
        "MIGRATION_TEST_DATABASE_URL": (
            "postgresql://tester:pw@127.0.0.1:5432/shared_base?ssl=disable"
        )
    }

    isolated_proc = _run_pytest_subprocess(
        "--setup-plan",
        "tests/integration/test_oauth_accounts_drop_migration.py",
        env_overrides=ext_env,
    )
    assert isolated_proc.returncode == 0, isolated_proc.stdout + isolated_proc.stderr
    for forbidden in forbidden_fixtures:
        assert forbidden not in isolated_proc.stdout
    isolated_fixtures = _parse_setup_plan_fixtures(isolated_proc.stdout)
    for nodeid in migration_nodeids:
        assert nodeid in isolated_fixtures
        assert "migration_server" in isolated_fixtures[nodeid]
        assert isolated_fixtures[nodeid].isdisjoint(forbidden_fixtures)

    mixed_proc = _run_pytest_subprocess(
        "--setup-plan",
        "tests/integration/test_oauth_accounts_drop_migration.py",
        "tests/integration/test_pilot_run_reader.py",
        env_overrides=ext_env,
    )
    assert mixed_proc.returncode == 0, mixed_proc.stdout + mixed_proc.stderr
    mixed_fixtures = _parse_setup_plan_fixtures(mixed_proc.stdout)
    for nodeid in migration_nodeids:
        assert nodeid in mixed_fixtures
        assert "migration_server" in mixed_fixtures[nodeid]
        assert mixed_fixtures[nodeid].isdisjoint(forbidden_fixtures)

    normal_nodeid = (
        "tests/integration/test_pilot_run_reader.py"
        "::test_reader_returns_the_terminal_usage_and_wall_time"
    )
    assert normal_nodeid in mixed_fixtures
    assert {
        "cleanup_database",
        "cleanup_redis",
        "db_session",
        "test_engine",
        "postgres_container",
        "redis_client",
        "redis_container",
    } <= mixed_fixtures[normal_nodeid]


def test_external_migration_tests_execute_without_starting_any_container_fixtures(
    tmp_path: Path,
) -> None:
    plugin_file = tmp_path / "external_pg_fake_plugin.py"
    plugin_file.write_text(
        "from __future__ import annotations\n"
        "import functools\n"
        "from pathlib import Path\n"
        "import subprocess\n"
        "from types import SimpleNamespace\n"
        "from typing import Any\n\n"
        "import asyncpg\n"
        "import sqlalchemy.ext.asyncio as sa_asyncio\n"
        "from tests.integration import conftest as integration_conftest\n"
        "from tests.integration import container_lifecycle\n"
        "from tests.integration import test_oauth_accounts_drop_migration as drop_mod\n"
        "from tests.unit.test_oauth_accounts_drop_migration_harness import (\n"
        "    _FakeAlembicPopen,\n"
        "    _FakeAsyncEngine,\n"
        "    _FakeAsyncpgConnection,\n"
        ")\n\n\n"
        "def _forbid_container(*_args: Any, **_kwargs: Any) -> Any:\n"
        "    raise AssertionError('container fixture must not run in external-server mode')\n\n\n"
        "def pytest_configure() -> None:\n"
        "    container_lifecycle.managed_postgres_container = _forbid_container  # type: ignore[assignment]\n"
        "    container_lifecycle.managed_redis_container = _forbid_container  # type: ignore[assignment]\n"
        "    integration_conftest.managed_postgres_container = _forbid_container  # type: ignore[assignment]\n"
        "    integration_conftest.managed_redis_container = _forbid_container  # type: ignore[assignment]\n"
        "    drop_mod.managed_postgres_container = _forbid_container  # type: ignore[assignment]\n\n"
        "    executed: list[tuple[str, str, dict[str, Any] | None]] = []\n"
        "    disposed: list[str] = []\n"
        "    dropped_dbs: set[str] = set()\n"
        "    oauth_rows_by_db: dict[str, int] = {}\n"
        "    oauth_records_by_db: dict[str, list[tuple[Any, Any]]] = {}\n"
        "    revisions_by_db: dict[str, str] = {}\n"
        "    pending_lock_dbs: set[str] = set()\n\n"
        "    def fake_engine(url: str, **kwargs: Any) -> _FakeAsyncEngine:\n"
        "        return _FakeAsyncEngine(\n"
        "            url,\n"
        "            kwargs,\n"
        "            executed,\n"
        "            disposed,\n"
        "            existing_roles={'cerebro_app', 'cerebro_maint'},\n"
        "            dropped_dbs=dropped_dbs,\n"
        "            oauth_rows_by_db=oauth_rows_by_db,\n"
        "            oauth_records_by_db=oauth_records_by_db,\n"
        "            revisions_by_db=revisions_by_db,\n"
        "        )\n\n"
        "    real_asyncpg_connect = asyncpg.connect\n\n"
        "    @functools.wraps(real_asyncpg_connect)\n"
        "    async def fake_asyncpg_connect(dsn: str | None = None, *_args: Any, **_kwargs: Any) -> _FakeAsyncpgConnection:\n"
        "        url = dsn or ''\n"
        "        db_name = url.rsplit('/', 1)[-1].split('?', 1)[0]\n"
        "        return _FakeAsyncpgConnection(\n"
        "            db_name,\n"
        "            oauth_rows_by_db=oauth_rows_by_db,\n"
        "            oauth_records_by_db=oauth_records_by_db,\n"
        "            revisions_by_db=revisions_by_db,\n"
        "            pending_lock_dbs=pending_lock_dbs,\n"
        "        )\n\n"
        "    real_run = subprocess.run\n"
        "    real_popen = subprocess.Popen\n\n"
        "    def fake_run(cmd: Any, *args: Any, **kwargs: Any) -> Any:\n"
        "        if isinstance(cmd, list) and cmd and Path(str(cmd[0])).name == 'alembic':\n"
        "            env = kwargs.get('env') or {}\n"
        "            db_url = env.get('MIGRATION_DATABASE_URL') or env.get('DATABASE_URL') or ''\n"
        "            db_name = db_url.rsplit('/', 1)[-1].split('?', 1)[0]\n"
        "            if '--sql' in cmd:\n"
        "                return SimpleNamespace(\n"
        "                    returncode=0,\n"
        "                    stdout='BEGIN;\\nDROP TABLE oauth_accounts;\\nCOMMIT;\\n',\n"
        "                    stderr='',\n"
        "                )\n"
        "            target = str(cmd[-1])\n"
        "            if 'upgrade' in cmd and target == drop_mod.DROP_REVISION:\n"
        "                rows = oauth_rows_by_db.get(db_name, 0)\n"
        "                if rows > 0:\n"
        "                    return SimpleNamespace(\n"
        "                        returncode=1,\n"
        "                        stdout='',\n"
        "                        stderr=f'RuntimeError: Refusing to drop oauth_accounts: found {rows} row(s).',\n"
        "                    )\n"
        "            if 'upgrade' in cmd or 'downgrade' in cmd:\n"
        "                revisions_by_db[db_name] = target\n"
        "            return SimpleNamespace(returncode=0, stdout='', stderr='')\n"
        "        return real_run(cmd, *args, **kwargs)\n\n"
        "    def fake_popen(cmd: Any, *args: Any, **kwargs: Any) -> Any:\n"
        "        if isinstance(cmd, list) and cmd and Path(str(cmd[0])).name == 'alembic':\n"
        "            env = kwargs.get('env') or {}\n"
        "            db_url = env.get('MIGRATION_DATABASE_URL') or env.get('DATABASE_URL') or ''\n"
        "            db_name = db_url.rsplit('/', 1)[-1].split('?', 1)[0]\n"
        "            return _FakeAlembicPopen(\n"
        "                db_name,\n"
        "                oauth_rows_by_db=oauth_rows_by_db,\n"
        "                revisions_by_db=revisions_by_db,\n"
        "                pending_lock_dbs=pending_lock_dbs,\n"
        "            )\n"
        "        return real_popen(cmd, *args, **kwargs)\n\n"
        "    sa_asyncio.create_async_engine = fake_engine  # type: ignore[assignment]\n"
        "    drop_mod.create_async_engine = fake_engine  # type: ignore[assignment]\n"
        "    asyncpg.connect = fake_asyncpg_connect  # type: ignore[assignment]\n"
        "    drop_mod.asyncpg.connect = fake_asyncpg_connect  # type: ignore[assignment]\n"
        "    subprocess.run = fake_run  # type: ignore[assignment]\n"
        "    subprocess.Popen = fake_popen  # type: ignore[assignment]\n",
        encoding="utf-8",
    )

    proc = _run_pytest_subprocess(
        "-p",
        "external_pg_fake_plugin",
        "tests/integration/test_oauth_accounts_drop_migration.py",
        env_overrides={
            "MIGRATION_TEST_DATABASE_URL": (
                "postgresql://tester:S3CR3T_EXT_PW@127.0.0.1:5432/shared_base?ssl=disable"
            )
        },
        pythonpath_entries=(tmp_path,),
    )
    output = f"{proc.stdout}\n{proc.stderr}"

    assert proc.returncode == 0, output
    assert "7 passed" in output
    assert "S3CR3T_EXT_PW" not in output


@pytest.mark.asyncio
async def test_url_helpers_are_compatible_with_sqlalchemy_2_1_0_make_url_signature(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SQLAlchemy 2.1.0..2.1.5 make_url does not accept keep_blank_values."""
    real_make_url = make_url
    engine_calls: list[str] = []

    def sa_2_1_0_make_url(name_or_url: Any) -> Any:
        return real_make_url(name_or_url)

    def fail_if_called(url: str, **_kwargs: Any) -> Any:
        engine_calls.append(url)
        pytest.fail(f"create_async_engine must not be called for invalid URL: {url}")

    monkeypatch.setattr(drop_mod, "make_url", sa_2_1_0_make_url)
    monkeypatch.setattr(drop_mod, "create_async_engine", fail_if_called)

    valid_url = (
        "postgresql://tester:p#w@127.0.0.1:5432/shared_base"
        "?dbname=shared_base&prepared_statement_cache_size=0"
        "&command_timeout=10&ssl=disable"
    )
    normalized = drop_mod._normalize_server_url(valid_url)
    assert normalized == (
        "postgresql://tester:p%23w@127.0.0.1:5432/shared_base"
        "?command_timeout=10&prepared_statement_cache_size=0&ssl=disable"
    )
    assert drop_mod._effective_asyncpg_database(normalized) == "shared_base"
    disposable = drop_mod._with_database(normalized, "oauth_drop_test_deadbeef1234")
    assert (
        drop_mod._effective_asyncpg_database(disposable)
        == "oauth_drop_test_deadbeef1234"
    )
    assert drop_mod._to_async_url(disposable).startswith("postgresql+asyncpg://")

    for bad_url in (
        "postgresql://tester:p#w@127.0.0.1:5432/shared_base?unknown_opt=",
        "postgresql://tester:p#w@127.0.0.1:5432/shared_base?unknown_opt",
        "postgresql://tester:p#w@127.0.0.1:5432/shared_base?prepared_statement_cache_size=",
        "postgresql://tester:p#w@127.0.0.1:5432/shared_base?prepared_statement_cache_size",
        "postgresql://tester:p#w@127.0.0.1:5432/shared_base?database=",
        "postgresql://tester:p#w@127.0.0.1:5432/shared_base?dbname",
        "postgresql://tester:p#w@127.0.0.1:5432/shared_base?database=other",
        "postgresql://tester:pw@127.0.0.1:5432/shared_base?prepared_statement_cache_size=0&prepared_statement_cache_size=",
        "postgresql://tester:pw@127.0.0.1:5432/shared_base?=",
        "postgresql://tester:pw@127.0.0.1:5432/shared_base?=val",
    ):
        with pytest.raises(ValueError):
            drop_mod._normalize_server_url(bad_url)
        with pytest.raises(ValueError):
            drop_mod._validate_asyncpg_url(bad_url)
        if "database" not in bad_url.lower() and "dbname" not in bad_url.lower():
            disposable_bad = drop_mod._with_database(
                bad_url, "oauth_drop_test_0123456789ab"
            )
            with pytest.raises(ValueError):
                drop_mod._validate_asyncpg_url(disposable_bad)
        with pytest.raises(ValueError):
            async with drop_mod._disposable_database(bad_url):
                pytest.fail("body must not run for invalid URL")

    assert engine_calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad_url",
    [
        "postgresql://tester:pw@127.0.0.1:5432/shared_base?timeout=30",
        "postgresql://tester:pw@127.0.0.1:5432/shared_base?timeout=30.5",
        "postgresql://tester:pw@127.0.0.1:5432/shared_base?statement_cache_size=0",
        "postgresql://tester:pw@127.0.0.1:5432/shared_base?statement_cache_size=100",
        "postgresql://tester:pw@127.0.0.1:5432/shared_base?max_cached_statement_lifetime=300",
        "postgresql://tester:pw@127.0.0.1:5432/shared_base?max_cacheable_statement_size=15360",
        "postgresql://tester:pw@127.0.0.1:5432/shared_base?prepared_statement_cache_size=0&timeout=30",
        "postgresql://tester:pw@127.0.0.1:5432/shared_base?prepared_statement_cache_size=0&statement_cache_size=0",
        "postgresql://tester:pw@127.0.0.1:5432/shared_base?direct_tls=true",
        "postgresql://tester:pw@127.0.0.1:5432/shared_base?direct_tls=false",
        "postgresql://tester:pw@127.0.0.1:5432/shared_base?server_settings=application_name=test",
        "postgresql://tester:pw@127.0.0.1:5432/shared_base?loop=default",
        "postgresql://tester:pw@127.0.0.1:5432/shared_base?connection_class=Connection",
        "postgresql://tester:pw@127.0.0.1:5432/shared_base?record_class=Record",
        "postgresql://tester:pw@127.0.0.1:5432/shared_base?service=my_service",
        "postgresql://tester:pw@127.0.0.1:5432/shared_base?servicefile=/tmp/pg_service.conf",
        "postgresql://tester:pw@127.0.0.1:5432/shared_base?host=other.invalid",
        "postgresql://tester:pw@127.0.0.1:5432/shared_base?port=5432",
        "postgresql://tester:pw@127.0.0.1:5432/shared_base?user=other",
        "postgresql://tester:pw@127.0.0.1:5432/shared_base?password=other",
        "postgresql://tester:pw@127.0.0.1:5432/shared_base?ssl=bogus",
        "postgresql://tester:pw@127.0.0.1:5432/shared_base?ssl=disable&ssl=require",
        "postgresql://tester:pw@127.0.0.1:5432/shared_base?command_timeout=0",
        "postgresql://tester:pw@127.0.0.1:5432/shared_base?command_timeout=-5",
        "postgresql://tester:pw@127.0.0.1:5432/shared_base?command_timeout=abc",
        "postgresql://tester:pw@127.0.0.1:5432/shared_base?command_timeout=nan",
        "postgresql://tester:pw@127.0.0.1:5432/shared_base?command_timeout=inf",
        "postgresql://tester:pw@127.0.0.1:5432/shared_base?command_timeout=10&command_timeout=20",
        "postgresql://tester:pw@127.0.0.1:5432/shared_base?target_session_attrs=bogus",
        "postgresql://tester:pw@127.0.0.1:5432/shared_base?target_session_attrs=any&target_session_attrs=read-write",
        "postgresql://tester:pw@127.0.0.1:5432/shared_base?gsslib=bogus",
        "postgresql://tester:pw@127.0.0.1:5432/shared_base?krbsrvname=a&krbsrvname=b",
        "postgresql://tester:pw@127.0.0.1:5432/shared_base?passfile=/tmp/a&passfile=/tmp/b",
    ],
)
async def test_non_string_or_invalid_asyncpg_url_options_rejected_before_engine(
    monkeypatch: pytest.MonkeyPatch,
    bad_url: str,
) -> None:
    engine_calls: list[str] = []

    def fail_if_called(url: str, **_kwargs: Any) -> Any:
        engine_calls.append(url)
        pytest.fail(f"create_async_engine must not be called for invalid URL: {url}")

    monkeypatch.setattr(drop_mod, "create_async_engine", fail_if_called)

    with pytest.raises(ValueError):
        drop_mod._normalize_server_url(bad_url)

    with pytest.raises(ValueError):
        drop_mod._validate_asyncpg_url(bad_url)

    with pytest.raises(ValueError):
        async with drop_mod._disposable_database(bad_url):
            pytest.fail("body must not run for invalid asyncpg URL option")

    monkeypatch.setenv("MIGRATION_TEST_DATABASE_URL", bad_url)
    with pytest.raises(ValueError), drop_mod._migration_server():
        pytest.fail("server context must not yield for invalid asyncpg URL option")

    assert engine_calls == []


@pytest.mark.asyncio
async def test_normalized_disposable_and_alembic_urls_reach_real_asyncpg_driver_boundary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Admin, disposable, and Alembic URLs must pass real asyncpg.connect validation."""

    class _DriverBoundaryReachedError(RuntimeError):
        pass

    raw_url = (
        "postgresql://tester:p#w@127.0.0.1:1/shared_base"
        "?dbname=shared_base&prepared_statement_cache_size=0"
        "&command_timeout=10&target_session_attrs=read-write"
        "&gsslib=gssapi&krbsrvname=postgres&passfile=/tmp/pgpass&ssl=disable"
    )
    normalized = drop_mod._normalize_server_url(raw_url)
    disposable_db = "oauth_drop_test_0123456789ab"
    disposable = drop_mod._with_database(normalized, disposable_db)
    alembic_url = _resolve_alembic_env_url(drop_mod._alembic_env(disposable))

    captured: list[tuple[Any, Any]] = []

    async def stop_before_socket(
        *,
        params: Any,
        config: Any,
        **_kwargs: Any,
    ) -> Any:
        captured.append((params, config))
        raise _DriverBoundaryReachedError("reached asyncpg socket boundary")

    monkeypatch.setattr(asyncpg.connect_utils, "_connect_addr", stop_before_socket)

    admin_engine = create_async_engine(
        drop_mod._to_async_url(normalized),
        isolation_level="AUTOCOMMIT",
        poolclass=NullPool,
    )
    disposable_engine = create_async_engine(
        drop_mod._to_async_url(disposable),
        poolclass=NullPool,
    )
    alembic_engine = async_engine_from_config(
        {"sqlalchemy.url": alembic_url},
        prefix="sqlalchemy.",
        poolclass=NullPool,
    )
    try:
        for engine in (admin_engine, disposable_engine, alembic_engine):
            with pytest.raises(_DriverBoundaryReachedError):
                async with engine.connect():
                    pass
    finally:
        await admin_engine.dispose()
        await disposable_engine.dispose()
        await alembic_engine.dispose()

    assert [params.database for params, _ in captured] == [
        "shared_base",
        disposable_db,
        disposable_db,
    ]
    for params, config in captured:
        assert params.password == "p#w"
        assert params.sslmode == asyncpg.connect_utils.SSLMode.disable
        assert (
            params.target_session_attrs
            == asyncpg.connect_utils.SessionAttribute.read_write
        )
        assert params.gsslib == "gssapi"
        assert params.krbsrvname == "postgres"
        assert config.command_timeout == 10.0

    # Confirm raw string numeric options genuinely fail at the real asyncpg boundary
    for raw_bad_query in ("timeout=30", "statement_cache_size=0"):
        bad_engine = create_async_engine(
            f"postgresql+asyncpg://tester:pw@127.0.0.1:1/shared_base?{raw_bad_query}",
            poolclass=NullPool,
        )
        try:
            with pytest.raises(TypeError):
                async with bad_engine.connect():
                    pass
        finally:
            await bad_engine.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad_url",
    [
        "postgresql://tester:p#w@127.0.0.1:5432/shared_base?database=other",
        "postgresql://u#1:pw@127.0.0.1:5432/shared_base?database=other",
        "postgresql://tester:pw@127.0.0.1#alias:5432/shared_base?database=other",
        "postgresql://tester:p#w@127.0.0.1:5432/shared_base?dbname=other",
        "postgresql://tester:p#w@127.0.0.1:5432/shared_base?DATABASE=other",
        "postgresql://tester:p#w@127.0.0.1:5432/shared_base?database=shared_base&database=other",
        "postgresql://tester:p#w@127.0.0.1:5432/shared_base?dsn=postgresql://owner:pw@127.0.0.1:5432/owner",
        "postgresql://tester:p#w@127.0.0.1:5432/shared_base?database=",
        "postgresql://tester:p#w@127.0.0.1:5432/shared_base?dbname",
        "postgresql://tester:pw@127.0.0.1:5432/shared_base?database=shared_base#other",
        "postgresql://tester:pw@127.0.0.1:5432/shared_base#?database=other",
        "postgresql://tester:p?database=other@127.0.0.1:5432/shared_base",
    ],
)
async def test_literal_hash_authority_with_conflicting_routing_keys_rejected_before_engine(
    monkeypatch: pytest.MonkeyPatch,
    bad_url: str,
) -> None:
    engine_calls: list[str] = []

    def fail_if_called(url: str, **_kwargs: Any) -> Any:
        engine_calls.append(url)
        pytest.fail(f"create_async_engine must not be called for invalid URL: {url}")

    monkeypatch.setattr(drop_mod, "create_async_engine", fail_if_called)

    with pytest.raises(ValueError):
        drop_mod._normalize_server_url(bad_url)

    with pytest.raises(ValueError):
        async with drop_mod._disposable_database(bad_url):
            pytest.fail("body must not run for conflicting URL")

    monkeypatch.setenv("MIGRATION_TEST_DATABASE_URL", bad_url)
    with pytest.raises(ValueError), drop_mod._migration_server():
        pytest.fail("server context must not yield for conflicting URL")

    assert engine_calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad_url",
    [
        "postgresql://tester:pw@127.0.0.1:5432/shared_base?unknown_opt=",
        "postgresql://tester:pw@127.0.0.1:5432/shared_base?unknown_opt",
        "postgresql://tester:pw@127.0.0.1:5432/shared_base?sslmode=",
        "postgresql://tester:pw@127.0.0.1:5432/shared_base?sslmode",
        "postgresql://tester:pw@127.0.0.1:5432/shared_base?prepared_statement_cache_size=0&unknown_opt=",
        "postgresql://tester:pw@127.0.0.1:5432/shared_base?prepared_statement_cache_size=0&unknown_opt",
        "postgresql://tester:pw@127.0.0.1:5432/shared_base?prepared_statement_cache_size",
        "postgresql://tester:pw@127.0.0.1:5432/shared_base?prepared_statement_cache_size=0&prepared_statement_cache_size=",
        "postgresql://tester:pw@127.0.0.1:5432/shared_base?ssl=disable&unknown_opt=",
        "postgresql://tester:pw@127.0.0.1:5432/shared_base?ssl=disable&unknown_opt",
        "postgresql://tester:pw@127.0.0.1:5432/shared_base?ssl=",
        "postgresql://tester:pw@127.0.0.1:5432/shared_base?ssl",
        "postgresql://tester:pw@127.0.0.1:5432/shared_base?timeout=",
        "postgresql://tester:pw@127.0.0.1:5432/shared_base?=",
        "postgresql://tester:pw@127.0.0.1:5432/shared_base?=val",
        "postgresql://tester:pw@127.0.0.1:5432/shared_base?database=shared_base&database=",
        "postgresql://tester:pw@127.0.0.1:5432/shared_base?database=shared_base&database",
        "postgresql://tester:p#w@127.0.0.1:5432/shared_base?unknown_opt=",
        "postgresql://tester:p#w@127.0.0.1:5432/shared_base?unknown_opt",
        "postgresql://tester:p#w@127.0.0.1:5432/shared_base?prepared_statement_cache_size=",
        "postgresql://tester:p#w@127.0.0.1:5432/shared_base?prepared_statement_cache_size",
    ],
)
async def test_blank_and_bare_query_options_rejected_before_normalization_and_engine(
    monkeypatch: pytest.MonkeyPatch,
    bad_url: str,
) -> None:
    engine_calls: list[str] = []

    def fail_if_called(url: str, **_kwargs: Any) -> Any:
        engine_calls.append(url)
        pytest.fail(f"create_async_engine must not be called for invalid URL: {url}")

    monkeypatch.setattr(drop_mod, "create_async_engine", fail_if_called)

    with pytest.raises(ValueError):
        drop_mod._normalize_server_url(bad_url)

    with pytest.raises(ValueError):
        drop_mod._validate_asyncpg_url(bad_url)

    if "database" not in bad_url.lower():
        disposable = drop_mod._with_database(bad_url, "oauth_drop_test_0123456789ab")
        with pytest.raises(ValueError):
            drop_mod._validate_asyncpg_url(disposable)

    with pytest.raises(ValueError):
        async with drop_mod._disposable_database(bad_url):
            pytest.fail("body must not run for invalid query option URL")

    monkeypatch.setenv("MIGRATION_TEST_DATABASE_URL", bad_url)
    with pytest.raises(ValueError), drop_mod._migration_server():
        pytest.fail("server context must not yield for invalid query option URL")

    assert engine_calls == []


@pytest.mark.parametrize(
    ("raw_url", "expected_url", "expected_kwargs"),
    [
        (
            "postgresql://tester:p#w@127.0.0.1:5432/shared_base?prepared_statement_cache_size=0&ssl=disable",
            "postgresql://tester:p%23w@127.0.0.1:5432/shared_base?prepared_statement_cache_size=0&ssl=disable",
            {"password": "p#w", "prepared_statement_cache_size": 0, "ssl": "disable"},
        ),
        (
            "postgresql://tester:p#w@127.0.0.1:5432/shared_base?database=shared_base&prepared_statement_cache_size=0&ssl=disable&command_timeout=10",
            "postgresql://tester:p%23w@127.0.0.1:5432/shared_base?command_timeout=10&prepared_statement_cache_size=0&ssl=disable",
            {
                "password": "p#w",
                "prepared_statement_cache_size": 0,
                "ssl": "disable",
                "command_timeout": "10",
            },
        ),
        (
            "postgresql://tester:pw@127.0.0.1:5432/shared_base?prepared_statement_cache_size=0&command_timeout=10&target_session_attrs=read-write&gsslib=gssapi&ssl=disable",
            "postgresql://tester:pw@127.0.0.1:5432/shared_base?command_timeout=10&gsslib=gssapi&prepared_statement_cache_size=0&ssl=disable&target_session_attrs=read-write",
            {
                "password": "pw",
                "prepared_statement_cache_size": 0,
                "command_timeout": "10",
                "target_session_attrs": "read-write",
                "gsslib": "gssapi",
                "ssl": "disable",
            },
        ),
    ],
)
def test_literal_hash_authority_and_known_asyncpg_options_preserved_when_unambiguous(
    raw_url: str,
    expected_url: str,
    expected_kwargs: dict[str, Any],
) -> None:
    normalized = drop_mod._normalize_server_url(raw_url)
    assert normalized == expected_url

    validated = drop_mod._validate_asyncpg_url(normalized)
    assert validated["database"] == "shared_base"
    for key, expected in expected_kwargs.items():
        assert validated[key] == expected

    disposable = drop_mod._with_database(normalized, "oauth_drop_test_0123456789ab")
    disposable_args = _effective_asyncpg_connect_args(
        drop_mod._to_async_url(disposable)
    )
    assert disposable_args["database"] == "oauth_drop_test_0123456789ab"
    for key, expected in expected_kwargs.items():
        assert disposable_args[key] == expected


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
    ("existing_roles", "expected_missing"),
    [
        (set(), ("cerebro_app", "cerebro_maint")),
        ({"cerebro_app"}, ("cerebro_maint",)),
        ({"cerebro_maint"}, ("cerebro_app",)),
    ],
)
async def test_external_disposable_database_requires_both_roles_before_create(
    monkeypatch: pytest.MonkeyPatch,
    existing_roles: set[str],
    expected_missing: tuple[str, ...],
) -> None:
    base_url = "postgresql://tester:pw@127.0.0.1:5432/shared_base_db?ssl=disable"
    executed: list[tuple[str, str, dict[str, Any] | None]] = []
    disposed: list[str] = []

    def fake_engine(url: str, **kwargs: Any) -> _FakeAsyncEngine:
        return _FakeAsyncEngine(
            url, kwargs, executed, disposed, existing_roles=existing_roles
        )

    monkeypatch.setattr(drop_mod, "create_async_engine", fake_engine)

    with pytest.raises(RuntimeError) as exc_info:
        async with drop_mod._disposable_database(base_url):
            pytest.fail("body must not run when required external roles are missing")

    message = str(exc_info.value)
    for role in expected_missing:
        assert role in message
    sqls = [sql for _, sql, _ in executed]
    assert any("FROM pg_roles" in sql for sql in sqls)
    assert all("CREATE DATABASE" not in sql for sql in sqls)
    assert all("DROP DATABASE" not in sql for sql in sqls)
    assert all("DROP ROLE" not in sql for sql in sqls)
    assert all("pg_advisory_lock" not in sql for sql in sqls)
    assert len(disposed) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("raise_in_body", [False, True])
async def test_external_disposable_database_never_drops_roles_or_uses_advisory_lock(
    monkeypatch: pytest.MonkeyPatch,
    raise_in_body: bool,
) -> None:
    base_url = "postgresql://tester:pw@127.0.0.1:5432/shared_base_db?ssl=disable"
    executed: list[tuple[str, str, dict[str, Any] | None]] = []
    disposed: list[str] = []

    def fake_engine(url: str, **kwargs: Any) -> _FakeAsyncEngine:
        return _FakeAsyncEngine(
            url,
            kwargs,
            executed,
            disposed,
            existing_roles={"cerebro_app", "cerebro_maint"},
        )

    monkeypatch.setattr(drop_mod, "create_async_engine", fake_engine)

    if raise_in_body:
        with pytest.raises(RuntimeError, match="boom"):
            async with drop_mod._disposable_database(base_url) as disposable_url:
                db_name = urlsplit(disposable_url).path.lstrip("/")
                raise RuntimeError("boom")
    else:
        async with drop_mod._disposable_database(base_url) as disposable_url:
            db_name = urlsplit(disposable_url).path.lstrip("/")

    sqls = [sql for _, sql, _ in executed]
    roles_idx = next(i for i, sql in enumerate(sqls) if "FROM pg_roles" in sql)
    create_idx = next(
        i for i, sql in enumerate(sqls) if f'CREATE DATABASE "{db_name}"' in sql
    )
    drop_db_idx = next(
        i
        for i, sql in enumerate(sqls)
        if f'DROP DATABASE IF EXISTS "{db_name}" WITH (FORCE)' in sql
    )
    assert roles_idx < create_idx < drop_db_idx
    assert all("DROP ROLE" not in sql for sql in sqls)
    assert all("pg_advisory_lock" not in sql for sql in sqls)
    assert all("pg_advisory_unlock" not in sql for sql in sqls)
    assert len(disposed) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("raise_in_body", [False, True])
async def test_ephemeral_disposable_database_allows_role_creation_without_role_cleanup(
    monkeypatch: pytest.MonkeyPatch,
    raise_in_body: bool,
) -> None:
    base_url = "postgresql://tester:pw@127.0.0.1:5432/ephemeral_base_db"
    executed: list[tuple[str, str, dict[str, Any] | None]] = []
    disposed: list[str] = []

    def fake_engine(url: str, **kwargs: Any) -> _FakeAsyncEngine:
        return _FakeAsyncEngine(url, kwargs, executed, disposed, existing_roles=set())

    monkeypatch.setattr(drop_mod, "create_async_engine", fake_engine)

    if raise_in_body:
        with pytest.raises(RuntimeError, match="ephemeral boom"):
            async with drop_mod._disposable_database(
                base_url, allow_role_creation=True
            ) as disposable_url:
                db_name = urlsplit(disposable_url).path.lstrip("/")
                raise RuntimeError("ephemeral boom")
    else:
        async with drop_mod._disposable_database(
            base_url, allow_role_creation=True
        ) as disposable_url:
            db_name = urlsplit(disposable_url).path.lstrip("/")

    sqls = [sql for _, sql, _ in executed]
    create_idx = next(
        i for i, sql in enumerate(sqls) if f'CREATE DATABASE "{db_name}"' in sql
    )
    drop_db_idx = next(
        i
        for i, sql in enumerate(sqls)
        if f'DROP DATABASE IF EXISTS "{db_name}" WITH (FORCE)' in sql
    )
    assert create_idx < drop_db_idx
    assert all("DROP ROLE" not in sql for sql in sqls)
    assert all("pg_advisory_lock" not in sql for sql in sqls)
    assert all("pg_advisory_unlock" not in sql for sql in sqls)
    assert len(disposed) == 1


def test_migration_server_fixture_distinguishes_external_and_ephemeral_servers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    container_started = False

    class _FakeContainer:
        username = "pguser"
        password = "pgpassword"
        dbname = "testdb"

        def get_container_host_ip(self) -> str:
            return "127.0.0.1"

        def get_exposed_port(self, _port: int) -> int:
            return 54321

    @contextmanager
    def fake_managed_postgres_container(**_kwargs: Any) -> Iterator[_FakeContainer]:
        nonlocal container_started
        container_started = True
        yield _FakeContainer()

    monkeypatch.setattr(
        drop_mod, "managed_postgres_container", fake_managed_postgres_container
    )

    monkeypatch.setenv(
        "MIGRATION_TEST_DATABASE_URL",
        "postgresql://ext:pw@127.0.0.1:5432/ext_db?dbname=ext_db&ssl=disable",
    )
    with drop_mod._migration_server() as external_server:
        assert external_server == drop_mod._MigrationServer(
            url="postgresql://ext:pw@127.0.0.1:5432/ext_db?ssl=disable",
            is_ephemeral=False,
        )
    assert not container_started

    monkeypatch.delenv("MIGRATION_TEST_DATABASE_URL", raising=False)
    with drop_mod._migration_server() as ephemeral_server:
        assert ephemeral_server == drop_mod._MigrationServer(
            url="postgresql://pguser:pgpassword@127.0.0.1:54321/testdb",
            is_ephemeral=True,
        )
    assert container_started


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
        return _FakeAsyncEngine(
            url,
            kwargs,
            executed,
            disposed,
            existing_roles={"cerebro_app", "cerebro_maint"},
        )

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
            url,
            kwargs,
            executed,
            disposed,
            fail_on_sql="CREATE DATABASE",
            existing_roles={"cerebro_app", "cerebro_maint"},
        )

    monkeypatch.setattr(drop_mod, "create_async_engine", fake_engine)

    with pytest.raises(RuntimeError, match="injected query failure"):
        async with drop_mod._disposable_database(base_url):
            pytest.fail("body must not run when CREATE DATABASE fails")

    assert all("DROP DATABASE" not in sql for _, sql, _ in executed)
    assert all("DROP ROLE" not in sql for _, sql, _ in executed)
    assert all("pg_advisory_lock" not in sql for _, sql, _ in executed)
    assert len(disposed) == 1


@pytest.mark.asyncio
async def test_integration_entrypoints_delegate_with_conflicting_env_and_live_force_drop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw_server_url = (
        "postgresql://tester:pw@127.0.0.1:5432/reused_server_db?dbname=reused_server_db"
    )
    server = drop_mod._MigrationServer(url=raw_server_url, is_ephemeral=False)
    executed: list[tuple[str, str, dict[str, Any] | None]] = []
    disposed: list[str] = []
    dropped_dbs: set[str] = set()
    events: list[tuple[str, str | None, str]] = []
    alembic_envs: list[dict[str, str]] = []

    def fake_engine(url: str, **kwargs: Any) -> _FakeAsyncEngine:
        return _FakeAsyncEngine(
            url,
            kwargs,
            executed,
            disposed,
            existing_roles={"cerebro_app", "cerebro_maint"},
            dropped_dbs=dropped_dbs,
            events=events,
        )

    def fake_subprocess_run(_cmd: list[str], **kwargs: Any) -> SimpleNamespace:
        alembic_envs.append(dict(kwargs["env"]))
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(drop_mod, "create_async_engine", fake_engine)
    monkeypatch.setattr(subprocess, "run", fake_subprocess_run)

    await drop_mod.test_oauth_accounts_drop_migration_ignores_inherited_migration_database_url(
        server, monkeypatch
    )
    assert len(alembic_envs) == 4
    for env in alembic_envs:
        assert env["DATABASE_URL"] == env["MIGRATION_DATABASE_URL"]
        assert "ALEMBIC_CONFIG" not in env
        assert "owner_never_touch" not in env["MIGRATION_DATABASE_URL"]
        assert "reused_server_db" not in env["DATABASE_URL"]

    await (
        drop_mod.test_oauth_accounts_drop_migration_is_repeatable_on_reused_server_url(
            server
        )
    )
    assert len(alembic_envs) == 12
    distinct_dbs = {urlsplit(e["DATABASE_URL"]).path.lstrip("/") for e in alembic_envs}
    assert len(distinct_dbs) == 3
    assert "reused_server_db" not in distinct_dbs

    # Force-drop live test must keep target backend open while DROP DATABASE ... WITH (FORCE) runs
    executed.clear()
    disposed.clear()
    dropped_dbs.clear()
    events.clear()

    await drop_mod.test_oauth_accounts_drop_migration_force_drops_live_target_and_preserves_sibling(
        server
    )

    assert len(dropped_dbs) == 1
    target_db = next(iter(dropped_dbs))
    target_open_idx = next(
        i
        for i, (kind, db, detail) in enumerate(events)
        if kind == "sql" and db == target_db and "pg_backend_pid()" in detail
    )
    force_drop_idx = next(
        i
        for i, (kind, _db, detail) in enumerate(events)
        if kind == "sql"
        and f'DROP DATABASE IF EXISTS "{target_db}" WITH (FORCE)' in detail
    )
    target_close_idx = next(
        i
        for i, (kind, db, _detail) in enumerate(events)
        if kind == "close" and db == target_db
    )
    target_dispose_idx = next(
        i
        for i, (kind, db, _detail) in enumerate(events)
        if kind == "dispose" and db == target_db
    )
    sibling_pid_indices = [
        i
        for i, (kind, db, detail) in enumerate(events)
        if kind == "sql" and db == "reused_server_db" and "pg_backend_pid()" in detail
    ]
    assert target_open_idx < force_drop_idx < target_close_idx
    assert force_drop_idx < target_dispose_idx
    assert len(sibling_pid_indices) >= 2
    assert sibling_pid_indices[0] < force_drop_idx < sibling_pid_indices[-1]
    assert all(
        "DROP ROLE" not in detail for kind, _db, detail in events if kind == "sql"
    )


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

    assert len(expected_all_tables) == 43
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
    assert f"{len(expected_direct_base)} tables extend `Base` directly" in base_section

    tenancy_section = _extract_markdown_section(doc, "Tenancy in the data layer")
    assert len(expected_tenant_tables) == 37
    assert "Thirty-seven tables carry an `organization_id` column" in tenancy_section


def _load_oauth_drop_migration_module() -> Any:
    path = REPO_ROOT / "alembic" / "versions" / "e2b4d6f8a1c3_drop_oauth_accounts.py"
    spec = importlib.util.spec_from_file_location("oauth_drop_migration_mod", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _create_sqlite_oauth_accounts_schema(conn: sa.Connection) -> None:
    conn.execute(
        sa.text(
            "CREATE TABLE oauth_accounts ("
            "id TEXT PRIMARY KEY, "
            "user_id TEXT NOT NULL, "
            "provider TEXT NOT NULL, "
            "provider_email TEXT, "
            "access_token_expires_at TEXT, "
            "is_active INTEGER NOT NULL, "
            "deleted_at TEXT)"
        )
    )
    for ddl in (
        "CREATE INDEX ix_oauth_accounts_user_id ON oauth_accounts (user_id)",
        "CREATE INDEX ix_oauth_accounts_provider ON oauth_accounts (provider)",
        "CREATE INDEX ix_oauth_accounts_is_active ON oauth_accounts (is_active)",
        "CREATE INDEX ix_oauth_accounts_deleted_at ON oauth_accounts (deleted_at)",
        "CREATE INDEX idx_oauth_account_user_provider ON oauth_accounts (user_id, provider, is_active)",
        "CREATE INDEX idx_oauth_account_token_expiry ON oauth_accounts (access_token_expires_at)",
        "CREATE INDEX idx_oauth_account_provider_email ON oauth_accounts (provider, provider_email)",
    ):
        conn.execute(sa.text(ddl))


@pytest.mark.parametrize("row_count", [1, 2])
def test_upgrade_refuses_non_empty_oauth_accounts_in_online_mode(
    row_count: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    migration = _load_oauth_drop_migration_module()
    engine = sa.create_engine("sqlite:///:memory:")
    executed_sql: list[str] = []
    real_execute = migration.op.execute

    def record_execute(sqltext: Any, *args: Any, **kwargs: Any) -> Any:
        executed_sql.append(str(sqltext))
        if str(sqltext).strip().upper() == "DROP TYPE OAUTH_PROVIDER":
            return None
        return real_execute(sqltext, *args, **kwargs)

    try:
        with engine.begin() as conn:
            _create_sqlite_oauth_accounts_schema(conn)
            for idx in range(row_count):
                conn.execute(
                    sa.text(
                        "INSERT INTO oauth_accounts "
                        "(id, user_id, provider, is_active) "
                        "VALUES (:id, :uid, 'google', 1)"
                    ),
                    {"id": f"oa-{idx}", "uid": f"u-{idx}"},
                )

            ctx = MigrationContext.configure(connection=conn)
            monkeypatch.setattr(migration.op, "execute", record_execute)
            with Operations.context(ctx), pytest.raises(RuntimeError) as exc_info:
                migration.upgrade()

            message = str(exc_info.value)
            assert "oauth_accounts" in message
            assert re.search(rf"\b{row_count}\s+row", message), message
            assert executed_sql == []

            remaining_rows = conn.execute(
                sa.text("SELECT count(*) FROM oauth_accounts")
            ).scalar_one()
            assert remaining_rows == row_count
            indexes = {
                row[0]
                for row in conn.execute(
                    sa.text(
                        "SELECT name FROM sqlite_master "
                        "WHERE type = 'index' AND tbl_name = 'oauth_accounts'"
                    )
                )
            }
            assert {
                "ix_oauth_accounts_user_id",
                "ix_oauth_accounts_provider",
                "ix_oauth_accounts_is_active",
                "ix_oauth_accounts_deleted_at",
                "idx_oauth_account_user_provider",
                "idx_oauth_account_token_expiry",
                "idx_oauth_account_provider_email",
            } <= indexes
    finally:
        engine.dispose()


def test_upgrade_drops_empty_oauth_accounts_in_online_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    migration = _load_oauth_drop_migration_module()
    engine = sa.create_engine("sqlite:///:memory:")
    executed_sql: list[str] = []
    real_execute = migration.op.execute

    def record_execute(sqltext: Any, *args: Any, **kwargs: Any) -> Any:
        executed_sql.append(str(sqltext))
        if str(sqltext).strip().upper() == "DROP TYPE OAUTH_PROVIDER":
            return None
        return real_execute(sqltext, *args, **kwargs)

    try:
        with engine.begin() as conn:
            _create_sqlite_oauth_accounts_schema(conn)
            ctx = MigrationContext.configure(connection=conn)
            monkeypatch.setattr(migration.op, "execute", record_execute)
            with Operations.context(ctx):
                migration.upgrade()

            table_exists = conn.execute(
                sa.text(
                    "SELECT count(*) FROM sqlite_master "
                    "WHERE type = 'table' AND name = 'oauth_accounts'"
                )
            ).scalar_one()
            assert table_exists == 0
            assert executed_sql == ["DROP TYPE oauth_provider"]
    finally:
        engine.dispose()


def test_upgrade_in_offline_sql_mode_emits_postgres_empty_guard_before_first_drop() -> (
    None
):
    migration = _load_oauth_drop_migration_module()
    buffer = io.StringIO()
    ctx = MigrationContext.configure(
        dialect_name="postgresql",
        opts={"as_sql": True, "output_buffer": buffer},
    )
    with Operations.context(ctx):
        migration.upgrade()

    sql = buffer.getvalue()
    guard_match = re.search(
        r"DO\s+\$\$.*?LOCK\s+TABLE\s+oauth_accounts\s+IN\s+ACCESS\s+EXCLUSIVE\s+MODE\s*;.*?SELECT\s+count\(\*\).*?FROM\s+oauth_accounts.*?RAISE\s+EXCEPTION.*?\$\$",
        sql,
        flags=re.IGNORECASE | re.DOTALL,
    )
    assert guard_match is not None, sql
    first_drop_match = re.search(
        r"^\s*DROP\s+(?:INDEX|TABLE|TYPE)\b",
        sql,
        flags=re.IGNORECASE | re.MULTILINE,
    )
    assert first_drop_match is not None, sql
    assert guard_match.end() < first_drop_match.start(), sql
    assert "e2b4d6f8a1c3" in guard_match.group(0)
    assert "DROP TABLE oauth_accounts" in sql
    assert "DROP TYPE oauth_provider" in sql


def test_upgrade_online_postgresql_locks_oauth_accounts_access_exclusive_before_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    migration = _load_oauth_drop_migration_module()
    executed_sql: list[str] = []

    class _FakeScalarResult:
        def scalar_one(self) -> int:
            return 1

    class _FakeConnection:
        def execute(self, statement: Any, *_args: Any, **_kwargs: Any) -> Any:
            executed_sql.append(str(statement))
            return _FakeScalarResult()

    class _FakeDialect:
        name = "postgresql"

    class _FakeContext:
        as_sql = False
        dialect = _FakeDialect()

    monkeypatch.setattr(migration.op, "get_context", _FakeContext)
    monkeypatch.setattr(migration.op, "get_bind", _FakeConnection)
    monkeypatch.setattr(
        migration.op,
        "execute",
        lambda sqltext, *_a, **_kw: executed_sql.append(str(sqltext)),
    )

    with pytest.raises(RuntimeError, match="1 row"):
        migration.upgrade()

    assert len(executed_sql) == 2, executed_sql
    assert re.fullmatch(
        r"LOCK\s+TABLE\s+oauth_accounts\s+IN\s+ACCESS\s+EXCLUSIVE\s+MODE",
        executed_sql[0].strip(),
        flags=re.IGNORECASE,
    ), executed_sql
    assert re.search(
        r"SELECT\s+count\(\*\)\s+FROM\s+oauth_accounts",
        executed_sql[1],
        flags=re.IGNORECASE,
    ), executed_sql


def test_upgrade_in_offline_sql_mode_rejects_non_postgresql_dialect() -> None:
    migration = _load_oauth_drop_migration_module()
    buffer = io.StringIO()
    ctx = MigrationContext.configure(
        dialect_name="sqlite",
        opts={"as_sql": True, "output_buffer": buffer},
    )
    with Operations.context(ctx), pytest.raises(RuntimeError, match="postgresql"):
        migration.upgrade()


def test_persistence_doc_documents_oauth_drop_row_count_guard() -> None:
    doc = PERSISTENCE_DOC.read_text(encoding="utf-8")
    migrations_section = _extract_markdown_section(doc, "Migrations")
    assert "e2b4d6f8a1c3" in migrations_section
    assert "RuntimeError" in migrations_section
    assert "RAISE EXCEPTION" in migrations_section
    assert "--sql" in migrations_section
    assert "emits no data check" not in migrations_section


def test_persistence_doc_migration_inventory_chains_oauth_drop_after_parent() -> None:
    doc = PERSISTENCE_DOC.read_text(encoding="utf-8")
    migrations_section = _extract_markdown_section(doc, "Migrations")
    script = ScriptDirectory.from_config(Config(str(REPO_ROOT / "alembic.ini")))
    heads = script.get_heads()
    assert len(heads) == 1, heads
    head_revision = heads[0]
    assert f"has a single head, `{head_revision}`:" in migrations_section
    revisions = _extract_first_column_backtick_tables(migrations_section)
    assert revisions[-1] == head_revision
    parent_idx = revisions.index("c3d4e5f6a7b8")
    assert revisions[parent_idx : parent_idx + 3] == [
        "c3d4e5f6a7b8",
        "e2b4d6f8a1c3",
        "f4c8a2e6b9d1",
    ]


class _RefusalFakeConn:
    def __init__(self, captured_tokens: list[str] | None = None) -> None:
        self._captured_tokens = captured_tokens

    async def __aenter__(self) -> _RefusalFakeConn:
        return self

    async def __aexit__(self, *_args: Any) -> None:
        return None

    async def execute(
        self, _statement: Any, params: dict[str, Any] | None = None
    ) -> Any:
        if self._captured_tokens is not None and params and "token" in params:
            self._captured_tokens.append(str(params["token"]))
        return _FakeResult([])

    async def scalar(self, statement: Any) -> Any:
        sql = str(statement)
        if "alembic_version" in sql:
            return drop_mod.PARENT_REVISION
        if "to_regclass" in sql:
            return "oauth_accounts"
        if "FROM oauth_accounts" in sql or "pg_type" in sql:
            return 1
        return 0


class _RefusalFakeEngine:
    def __init__(self, captured_tokens: list[str] | None = None) -> None:
        self._captured_tokens = captured_tokens

    def begin(self) -> _RefusalFakeConn:
        return _RefusalFakeConn(self._captured_tokens)

    def connect(self) -> _RefusalFakeConn:
        return _RefusalFakeConn(self._captured_tokens)

    async def dispose(self) -> None:
        return None


def _patch_refusal_test_runtime(
    monkeypatch: pytest.MonkeyPatch,
    *,
    disposable_url: str,
    run_alembic_raw: Any,
    captured_tokens: list[str] | None = None,
) -> None:
    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def _fake_disposable_db(*_args: Any, **_kwargs: Any) -> Any:
        yield disposable_url

    async def _noop_absent(_conn: Any) -> None:
        return None

    monkeypatch.setattr(drop_mod, "_disposable_database", _fake_disposable_db)
    monkeypatch.setattr(
        drop_mod,
        "create_async_engine",
        lambda *_a, **_kw: _RefusalFakeEngine(captured_tokens),
    )
    monkeypatch.setattr(drop_mod, "_run_alembic", lambda *_a, **_kw: "")
    monkeypatch.setattr(drop_mod, "_run_alembic_raw", run_alembic_raw)
    monkeypatch.setattr(drop_mod, "_assert_oauth_schema_absent", _noop_absent)


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", ["stdout", "stderr"])
@pytest.mark.parametrize(
    "leak_kind",
    ["access_token", "database_url", "async_database_url"],
)
async def test_refusal_test_rejects_credential_disclosure_without_echoing_output(
    monkeypatch: pytest.MonkeyPatch,
    stream: str,
    leak_kind: str,
) -> None:
    disposable_url = "postgresql://migrator:super-secret-db-pass@db.internal:5432/oauth_drop_test_123456789abc"
    async_url = drop_mod._to_async_url(disposable_url)
    captured_tokens: list[str] = []

    def _fake_run_alembic_raw(
        _url: str, *_args: str
    ) -> subprocess.CompletedProcess[str]:
        assert captured_tokens, "Expected test to insert a seeded access_token"
        leaked_map = {
            "access_token": captured_tokens[0],
            "database_url": disposable_url,
            "async_database_url": async_url,
        }
        leaked_payload = (
            "RuntimeError: Refusing to drop oauth_accounts: table contains 1 row(s). "
            f"leaked={leaked_map[leak_kind]}"
        )
        stdout, stderr = (
            (leaked_payload, "") if stream == "stdout" else ("", leaked_payload)
        )
        return subprocess.CompletedProcess(
            args=["alembic"], returncode=1, stdout=stdout, stderr=stderr
        )

    _patch_refusal_test_runtime(
        monkeypatch,
        disposable_url=disposable_url,
        run_alembic_raw=_fake_run_alembic_raw,
        captured_tokens=captured_tokens,
    )

    with pytest.raises(AssertionError) as exc_info:
        await drop_mod.test_oauth_accounts_drop_migration_refuses_non_empty_table(
            drop_mod._MigrationServer(url=disposable_url, is_ephemeral=True)
        )

    failure_text = str(exc_info.value)
    assert captured_tokens[0] not in failure_text
    assert disposable_url not in failure_text
    assert async_url not in failure_text
    assert "super-secret-db-pass" not in failure_text
    assert "leaked=" not in failure_text


@pytest.mark.asyncio
async def test_refusal_test_failure_message_does_not_echo_captured_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    disposable_url = "postgresql://migrator:super-secret-db-pass@db.internal:5432/oauth_drop_test_abcdef123456"

    def _fake_run_alembic_raw(
        _url: str, *_args: str
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            args=["alembic"],
            returncode=0,
            stdout=f"unexpected-stdout-marker {disposable_url}",
            stderr="unexpected-stderr-marker placeholder-token",
        )

    _patch_refusal_test_runtime(
        monkeypatch,
        disposable_url=disposable_url,
        run_alembic_raw=_fake_run_alembic_raw,
    )

    with pytest.raises(AssertionError) as exc_info:
        await drop_mod.test_oauth_accounts_drop_migration_refuses_non_empty_table(
            drop_mod._MigrationServer(url=disposable_url, is_ephemeral=True)
        )

    failure_text = str(exc_info.value)
    assert "unexpected-stdout-marker" not in failure_text
    assert "unexpected-stderr-marker" not in failure_text
    assert disposable_url not in failure_text
    assert "super-secret-db-pass" not in failure_text
    assert "placeholder-token" not in failure_text
