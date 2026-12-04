"""Real-PostgreSQL round-trip verification for dropping ``oauth_accounts``.

Built exclusively with ``alembic upgrade`` (never ``Base.metadata.create_all``)
so the downgrade is compared directly against the live parent revision's schema.
"""

from __future__ import annotations

import inspect
import os
import subprocess
import sys
import uuid
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import parse_qsl, urlsplit

import asyncpg
import pytest
from sqlalchemy import text
from sqlalchemy.engine import URL, make_url
from sqlalchemy.exc import ArgumentError, DBAPIError
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine, create_async_engine
from sqlalchemy.pool import NullPool

from tests.integration.container_lifecycle import managed_postgres_container

pytestmark = [pytest.mark.integration, pytest.mark.slow]

REPO_ROOT = Path(__file__).resolve().parents[2]
ALEMBIC = Path(sys.executable).parent / "alembic"
ALEMBIC_CONFIG = REPO_ROOT / "alembic.ini"
PARENT_REVISION = "a1f4c8e2d9b7"
DROP_REVISION = "e2b4d6f8a1c3"
_DB_NAME_QUERY_KEYS = frozenset({"database", "dbname"})
_DB_OVERRIDE_QUERY_KEYS = _DB_NAME_QUERY_KEYS | frozenset({"dsn"})
_SQLALCHEMY_ASYNCPG_URL_OPTIONS = frozenset({"prepared_statement_cache_size"})
_MIGRATION_CREATED_ROLES: tuple[str, ...] = ("cerebro_app", "cerebro_maint")
_ASYNCPG_CONNECT_SIGNATURE = inspect.signature(asyncpg.connect)


@dataclass(frozen=True)
class _MigrationServer:
    url: str
    is_ephemeral: bool = False


@dataclass(frozen=True)
class _OAuthTableSnapshot:
    columns: tuple[tuple[str, str, int | None, str, str | None, str | None], ...]
    enum_labels: tuple[str, ...]
    constraints: tuple[tuple[str, str, str], ...]
    indexes: tuple[tuple[str, str], ...]


def _alembic_env(url: str) -> dict[str, str]:
    env = os.environ.copy()
    env.pop("ALEMBIC_CONFIG", None)
    env["DATABASE_URL"] = url
    env["MIGRATION_DATABASE_URL"] = url
    return env


def _to_async_url(url: str) -> str:
    return (
        make_url(url, keep_blank_values=True)
        .set(drivername="postgresql+asyncpg")
        .render_as_string(hide_password=False)
    )


def _query_items(raw_url: str, parsed: URL) -> tuple[tuple[str, str], ...]:
    items: list[tuple[str, str]] = []
    for key, value in parsed.query.items():
        if isinstance(value, tuple):
            items.extend((key, item) for item in value)
        else:
            items.append((key, value))
    seen = set(items)
    for raw_key, raw_val in parse_qsl(urlsplit(raw_url).query, keep_blank_values=True):
        pair = (raw_key, raw_val)
        if pair not in seen:
            items.append(pair)
            seen.add(pair)
    return tuple(items)


def _validate_query_items(query_items: tuple[tuple[str, str], ...]) -> None:
    for raw_key, raw_val in query_items:
        if not raw_val.strip():
            raise ValueError(
                f"Invalid URL query option {raw_key!r}: value cannot be empty"
            )


def _validate_dialect_options(dialect_kwargs: dict[str, object]) -> None:
    if "prepared_statement_cache_size" in dialect_kwargs:
        cache_size = dialect_kwargs["prepared_statement_cache_size"]
        if not isinstance(cache_size, int) or cache_size < 0:
            raise ValueError(
                "Invalid SQLAlchemy asyncpg option "
                f"'prepared_statement_cache_size': {cache_size!r}"
            )


def _validate_asyncpg_url(url: str) -> dict[str, object]:
    parsed = make_url(url, keep_blank_values=True).set(drivername="postgresql+asyncpg")
    _validate_query_items(_query_items(url, parsed))
    try:
        args, connect_kwargs = parsed.get_dialect()().create_connect_args(parsed)
    except (ArgumentError, TypeError, ValueError) as exc:
        raise ValueError(
            f"Unsupported asyncpg connection option in URL: {exc}"
        ) from exc

    driver_kwargs = dict(connect_kwargs)
    dialect_kwargs = {
        key: driver_kwargs.pop(key)
        for key in _SQLALCHEMY_ASYNCPG_URL_OPTIONS
        if key in driver_kwargs
    }
    _validate_dialect_options(dialect_kwargs)
    try:
        _ASYNCPG_CONNECT_SIGNATURE.bind(*args, **driver_kwargs)
    except TypeError as exc:
        raise ValueError(
            f"Unsupported asyncpg connection option in URL: {exc}"
        ) from exc
    return dict(connect_kwargs)


def _normalize_server_url(raw_url: str) -> str:
    parsed = make_url(raw_url, keep_blank_values=True)
    backend = parsed.drivername.split("+", 1)[0]
    if backend not in {"postgres", "postgresql"}:
        raise ValueError(f"Expected a PostgreSQL URL, got driver {parsed.drivername!r}")

    candidates: list[str] = []
    if parsed.database:
        candidates.append(parsed.database)

    query_items = _query_items(raw_url, parsed)
    for raw_key, raw_val in query_items:
        lowered = raw_key.lower()
        if lowered == "dsn":
            raise ValueError(
                "Ambiguous server URL: query parameter 'dsn' is not allowed"
            )
        if lowered in _DB_NAME_QUERY_KEYS:
            if not raw_val.strip():
                raise ValueError(
                    f"Ambiguous server URL: empty database query parameter {raw_key!r}"
                )
            candidates.append(raw_val)

    distinct_dbs = dict.fromkeys(candidates)
    if not distinct_dbs:
        raise ValueError("Server URL must specify a database name")
    if len(distinct_dbs) > 1:
        raise ValueError(
            f"Ambiguous server URL: conflicting database targets {tuple(distinct_dbs)!r}"
        )

    resolved_db = next(iter(distinct_dbs))
    override_keys = tuple(
        key for key in parsed.query if key.lower() in _DB_OVERRIDE_QUERY_KEYS
    )
    if override_keys:
        parsed = parsed.difference_update_query(override_keys)
    normalized = parsed.set(
        drivername="postgresql",
        database=resolved_db,
    ).render_as_string(hide_password=False)
    _validate_asyncpg_url(normalized)
    return normalized


def _with_database(base_url: str, db_name: str) -> str:
    parsed = make_url(base_url, keep_blank_values=True)
    override_keys = tuple(
        key for key in parsed.query if key.lower() in _DB_OVERRIDE_QUERY_KEYS
    )
    if override_keys:
        parsed = parsed.difference_update_query(override_keys)
    return parsed.set(
        drivername="postgresql",
        database=db_name,
    ).render_as_string(hide_password=False)


def _effective_asyncpg_database(url: str) -> str | None:
    connect_kwargs = _validate_asyncpg_url(url)
    database = connect_kwargs.get("database")
    return str(database) if database is not None else None


async def _existing_migration_roles(connection: AsyncConnection) -> set[str]:
    rows = await connection.execute(
        text(
            "SELECT rolname FROM pg_roles "
            "WHERE rolname IN ('cerebro_app', 'cerebro_maint')"
        )
    )
    return {str(row[0]) for row in rows}


@asynccontextmanager
async def _disposable_database(
    base_url: str,
    *,
    allow_role_creation: bool = False,
) -> AsyncIterator[str]:
    normalized_base_url = _normalize_server_url(base_url)
    base_db = make_url(normalized_base_url).database
    assert base_db is not None

    db_name = f"oauth_drop_test_{uuid.uuid4().hex[:12]}"
    disposable_url = _with_database(normalized_base_url, db_name)
    assert _effective_asyncpg_database(disposable_url) == db_name
    assert db_name != base_db
    assert db_name != _effective_asyncpg_database(normalized_base_url)

    admin_engine = create_async_engine(
        _to_async_url(normalized_base_url),
        isolation_level="AUTOCOMMIT",
        poolclass=NullPool,
    )
    try:
        async with admin_engine.connect() as admin_conn:
            if not allow_role_creation:
                existing_roles = await _existing_migration_roles(admin_conn)
                missing_roles = sorted(set(_MIGRATION_CREATED_ROLES) - existing_roles)
                if missing_roles:
                    missing_list = ", ".join(missing_roles)
                    raise RuntimeError(
                        "External migration test server is missing required "
                        f"cluster roles: {missing_list}. Pre-create them "
                        "before running against MIGRATION_TEST_DATABASE_URL."
                    )
            await admin_conn.execute(text(f'CREATE DATABASE "{db_name}"'))
            try:
                yield disposable_url
            finally:
                await admin_conn.execute(
                    text(f'DROP DATABASE IF EXISTS "{db_name}" WITH (FORCE)')
                )
    finally:
        await admin_engine.dispose()


def _run_alembic(url: str, *args: str) -> str:
    result = subprocess.run(
        [str(ALEMBIC), "-c", str(ALEMBIC_CONFIG), *args],
        cwd=REPO_ROOT,
        env=_alembic_env(url),
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"
    return result.stdout


async def _snapshot_oauth_accounts(connection: AsyncConnection) -> _OAuthTableSnapshot:
    col_rows = await connection.execute(
        text(
            "SELECT c.column_name, c.udt_name, c.character_maximum_length, "
            "c.is_nullable, c.column_default, col_description(cls.oid, c.ordinal_position) "
            "FROM information_schema.columns c "
            "JOIN pg_class cls ON cls.relname = c.table_name "
            "JOIN pg_namespace ns ON ns.oid = cls.relnamespace AND ns.nspname = c.table_schema "
            "WHERE c.table_schema = 'public' AND c.table_name = 'oauth_accounts' "
            "ORDER BY c.ordinal_position"
        )
    )
    columns = tuple(
        (str(r[0]), str(r[1]), r[2], str(r[3]), r[4], r[5]) for r in col_rows
    )

    enum_rows = await connection.execute(
        text(
            "SELECT e.enumlabel FROM pg_enum e "
            "JOIN pg_type t ON t.oid = e.enumtypid "
            "WHERE t.typname = 'oauth_provider' "
            "ORDER BY e.enumsortorder"
        )
    )
    enum_labels = tuple(str(r[0]) for r in enum_rows)

    constraint_rows = await connection.execute(
        text(
            "SELECT conname, contype::text, pg_get_constraintdef(oid) "
            "FROM pg_constraint "
            "WHERE conrelid = 'public.oauth_accounts'::regclass "
            "ORDER BY conname"
        )
    )
    constraints = tuple((str(r[0]), str(r[1]), str(r[2])) for r in constraint_rows)

    index_rows = await connection.execute(
        text(
            "SELECT indexname, indexdef FROM pg_indexes "
            "WHERE schemaname = 'public' AND tablename = 'oauth_accounts' "
            "ORDER BY indexname"
        )
    )
    indexes = tuple((str(r[0]), str(r[1])) for r in index_rows)

    return _OAuthTableSnapshot(
        columns=columns,
        enum_labels=enum_labels,
        constraints=constraints,
        indexes=indexes,
    )


async def _assert_oauth_schema_absent(connection: AsyncConnection) -> None:
    assert (
        await connection.scalar(text("SELECT to_regclass('public.oauth_accounts')"))
        is None
    )
    assert (
        await connection.scalar(
            text("SELECT count(*) FROM pg_type WHERE typname = 'oauth_provider'")
        )
        == 0
    )
    assert (
        await connection.scalar(
            text(
                "SELECT count(*) FROM pg_attribute a "
                "JOIN pg_type t ON a.atttypid = t.oid "
                "WHERE t.typname = 'oauth_provider'"
            )
        )
        == 0
    )
    remaining_indexes = [
        row[0]
        for row in await connection.execute(
            text(
                "SELECT indexname FROM pg_indexes "
                "WHERE schemaname = 'public' "
                "AND (indexname LIKE 'idx_oauth_account_%' "
                "OR indexname LIKE 'ix_oauth_accounts_%')"
            )
        )
    ]
    assert remaining_indexes == []


@contextmanager
def _migration_server() -> Iterator[_MigrationServer]:
    url = os.environ.get("MIGRATION_TEST_DATABASE_URL")
    if url:
        yield _MigrationServer(url=_normalize_server_url(url), is_ephemeral=False)
        return

    with managed_postgres_container(image="postgres:16-alpine") as container:
        raw_url = (
            f"postgresql://{container.username}:{container.password}"
            f"@{container.get_container_host_ip()}:{container.get_exposed_port(5432)}"
            f"/{container.dbname}"
        )
        yield _MigrationServer(url=_normalize_server_url(raw_url), is_ephemeral=True)


@pytest.fixture(name="migration_server", scope="module")
def migration_server_fixture() -> Iterator[_MigrationServer]:
    with _migration_server() as server:
        yield server


async def _run_round_trip(
    server_database_url: str,
    *,
    allow_role_creation: bool = False,
) -> None:
    async with _disposable_database(
        server_database_url,
        allow_role_creation=allow_role_creation,
    ) as disposable_url:
        _run_alembic(disposable_url, "upgrade", PARENT_REVISION)

        engine = create_async_engine(_to_async_url(disposable_url), poolclass=NullPool)
        try:
            async with engine.connect() as conn:
                row_count = await conn.scalar(
                    text("SELECT count(*) FROM oauth_accounts")
                )
                assert row_count == 0

                other_type_refs = await conn.scalar(
                    text(
                        "SELECT count(*) FROM pg_attribute a "
                        "JOIN pg_type t ON a.atttypid = t.oid "
                        "JOIN pg_class c ON c.oid = a.attrelid "
                        "WHERE t.typname = 'oauth_provider' "
                        "AND c.relkind IN ('r', 'p', 'v', 'm', 'f') "
                        "AND c.relname <> 'oauth_accounts' "
                        "AND a.attnum > 0 AND NOT a.attisdropped"
                    )
                )
                assert other_type_refs == 0

                parent_snapshot = await _snapshot_oauth_accounts(conn)

            assert parent_snapshot.columns
            assert parent_snapshot.enum_labels
            col_defaults = {col[0]: col[4] for col in parent_snapshot.columns}
            assert col_defaults["first_connected_at"] == "now()"
            constraint_defs = {
                name: defn for name, _, defn in parent_snapshot.constraints
            }
            assert "uq_oauth_provider_user" in constraint_defs
            assert any(
                "FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE" in defn
                for defn in constraint_defs.values()
            )
            explicit_indexes = [
                name
                for name, _ in parent_snapshot.indexes
                if name.startswith(("idx_oauth_account_", "ix_oauth_accounts_"))
            ]
            assert len(explicit_indexes) == 7

            _run_alembic(disposable_url, "upgrade", DROP_REVISION)

            async with engine.connect() as conn:
                await _assert_oauth_schema_absent(conn)
                audit_labels = {
                    row[0]
                    for row in await conn.execute(
                        text(
                            "SELECT e.enumlabel FROM pg_enum e "
                            "JOIN pg_type t ON t.oid = e.enumtypid "
                            "WHERE t.typname = 'audit_event_type'"
                        )
                    )
                }
                assert {
                    "oauth_connected",
                    "oauth_disconnected",
                    "oauth_login",
                } <= audit_labels

            _run_alembic(disposable_url, "downgrade", PARENT_REVISION)

            async with engine.connect() as conn:
                downgraded_snapshot = await _snapshot_oauth_accounts(conn)

            assert downgraded_snapshot == parent_snapshot

            _run_alembic(disposable_url, "upgrade", DROP_REVISION)

            async with engine.connect() as conn:
                await _assert_oauth_schema_absent(conn)
        finally:
            await engine.dispose()


@pytest.mark.asyncio
async def test_oauth_accounts_drop_migration_round_trip(
    migration_server: _MigrationServer,
) -> None:
    await _run_round_trip(
        migration_server.url,
        allow_role_creation=migration_server.is_ephemeral,
    )


@pytest.mark.asyncio
async def test_oauth_accounts_drop_migration_is_repeatable_on_reused_server_url(
    migration_server: _MigrationServer,
) -> None:
    await _run_round_trip(
        migration_server.url,
        allow_role_creation=migration_server.is_ephemeral,
    )
    await _run_round_trip(
        migration_server.url,
        allow_role_creation=migration_server.is_ephemeral,
    )


@pytest.mark.asyncio
async def test_oauth_accounts_drop_migration_ignores_inherited_migration_database_url(
    migration_server: _MigrationServer,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(
        "MIGRATION_DATABASE_URL",
        "postgresql://owner:secret@127.0.0.1:1/owner_never_touch",
    )
    monkeypatch.setenv("ALEMBIC_CONFIG", "/nonexistent/evil-alembic.ini")
    await _run_round_trip(
        migration_server.url,
        allow_role_creation=migration_server.is_ephemeral,
    )


@pytest.mark.asyncio
async def test_oauth_accounts_drop_migration_force_drops_live_target_and_preserves_sibling(
    migration_server: _MigrationServer,
) -> None:
    normalized_url = _normalize_server_url(migration_server.url)
    sibling_engine = create_async_engine(
        _to_async_url(normalized_url),
        isolation_level="AUTOCOMMIT",
        poolclass=NullPool,
    )
    target_engine: AsyncEngine | None = None
    target_conn: AsyncConnection | None = None
    try:
        async with sibling_engine.connect() as sibling_conn:
            sibling_pid_before = await sibling_conn.scalar(
                text("SELECT pg_backend_pid()")
            )
            assert sibling_pid_before is not None
            roles_before = await _existing_migration_roles(sibling_conn)

            async with _disposable_database(
                normalized_url,
                allow_role_creation=migration_server.is_ephemeral,
            ) as disposable_url:
                target_db = make_url(disposable_url).database
                assert target_db is not None
                target_engine = create_async_engine(
                    _to_async_url(disposable_url),
                    isolation_level="AUTOCOMMIT",
                    poolclass=NullPool,
                )
                target_conn = await target_engine.connect()
                target_pid = await target_conn.scalar(text("SELECT pg_backend_pid()"))
                assert target_pid is not None
                assert target_pid != sibling_pid_before
                assert (
                    await target_conn.scalar(text("SELECT current_database()"))
                    == target_db
                )

            sibling_pid_after = await sibling_conn.scalar(
                text("SELECT pg_backend_pid()")
            )
            assert sibling_pid_after == sibling_pid_before
            assert (
                await sibling_conn.scalar(
                    text("SELECT count(*) FROM pg_database WHERE datname = :db"),
                    {"db": target_db},
                )
                == 0
            )
            assert (
                await sibling_conn.scalar(
                    text("SELECT count(*) FROM pg_stat_activity WHERE pid = :pid"),
                    {"pid": target_pid},
                )
                == 0
            )
            assert target_conn is not None
            with pytest.raises((DBAPIError, OSError)):
                await target_conn.scalar(text("SELECT 1"))

            roles_after = await _existing_migration_roles(sibling_conn)
            assert roles_after == roles_before
    finally:
        if target_conn is not None:
            with suppress(Exception):
                await target_conn.close()
        if target_engine is not None:
            with suppress(Exception):
                await target_engine.dispose()
        await sibling_engine.dispose()
