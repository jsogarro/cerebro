"""Real-PostgreSQL round-trip verification for dropping ``oauth_accounts``.

Built exclusively with ``alembic upgrade`` (never ``Base.metadata.create_all``)
so the downgrade is compared directly against the live parent revision's schema.
"""

from __future__ import annotations

import os
import subprocess
import sys
import uuid
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

import pytest
from sqlalchemy import text
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import AsyncConnection, create_async_engine
from sqlalchemy.pool import NullPool

from tests.integration.container_lifecycle import managed_postgres_container

pytestmark = [pytest.mark.integration, pytest.mark.slow]

REPO_ROOT = Path(__file__).resolve().parents[2]
ALEMBIC = Path(sys.executable).parent / "alembic"
ALEMBIC_CONFIG = REPO_ROOT / "alembic.ini"
PARENT_REVISION = "a1f4c8e2d9b7"
DROP_REVISION = "e2b4d6f8a1c3"
_DB_OVERRIDE_QUERY_KEYS = frozenset({"database", "dbname", "dsn"})
_MIGRATION_CREATED_ROLES: tuple[str, ...] = ("cerebro_app", "cerebro_maint")
_ROLE_CLEANUP_SQL: dict[str, str] = {
    "cerebro_app": (
        "DO $$\n"
        "BEGIN\n"
        "    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'cerebro_app') THEN\n"
        '        DROP ROLE "cerebro_app";\n'
        "    END IF;\n"
        "EXCEPTION\n"
        "    WHEN dependent_objects_still_exist\n"
        "      OR undefined_object\n"
        "      OR insufficient_privilege THEN\n"
        "        NULL;\n"
        "END\n"
        "$$"
    ),
    "cerebro_maint": (
        "DO $$\n"
        "BEGIN\n"
        "    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'cerebro_maint') THEN\n"
        '        DROP ROLE "cerebro_maint";\n'
        "    END IF;\n"
        "EXCEPTION\n"
        "    WHEN dependent_objects_still_exist\n"
        "      OR undefined_object\n"
        "      OR insufficient_privilege THEN\n"
        "        NULL;\n"
        "END\n"
        "$$"
    ),
}
_CLUSTER_ROLE_LOCK_ID = 640_911_804_211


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
        make_url(url)
        .set(drivername="postgresql+asyncpg")
        .render_as_string(hide_password=False)
    )


def _with_database(base_url: str, db_name: str) -> str:
    parsed = make_url(base_url)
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
    parsed = make_url(_to_async_url(url))
    _, connect_kwargs = parsed.get_dialect()().create_connect_args(parsed)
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


async def _cleanup_created_migration_roles(
    connection: AsyncConnection,
    preexisting_roles: set[str],
) -> None:
    for role in _MIGRATION_CREATED_ROLES:
        if role in preexisting_roles:
            continue
        await connection.execute(text(_ROLE_CLEANUP_SQL[role]))


@asynccontextmanager
async def _disposable_database(base_url: str) -> AsyncIterator[str]:
    db_name = f"oauth_drop_test_{uuid.uuid4().hex[:12]}"
    base_dbs = {
        name
        for name in (make_url(base_url).database, _effective_asyncpg_database(base_url))
        if name is not None
    }
    disposable_url = _with_database(base_url, db_name)
    assert _effective_asyncpg_database(disposable_url) == db_name
    assert db_name not in base_dbs

    admin_engine = create_async_engine(
        _to_async_url(base_url),
        isolation_level="AUTOCOMMIT",
        poolclass=NullPool,
    )
    created = False
    try:
        async with admin_engine.connect() as admin_conn:
            await admin_conn.execute(
                text("SELECT pg_advisory_lock(:lock_id)"),
                {"lock_id": _CLUSTER_ROLE_LOCK_ID},
            )
            try:
                preexisting_roles = await _existing_migration_roles(admin_conn)
                await admin_conn.execute(text(f'CREATE DATABASE "{db_name}"'))
                created = True
                yield disposable_url
            finally:
                try:
                    if created:
                        await admin_conn.execute(
                            text(f'DROP DATABASE IF EXISTS "{db_name}" WITH (FORCE)')
                        )
                        await _cleanup_created_migration_roles(
                            admin_conn, preexisting_roles
                        )
                finally:
                    await admin_conn.execute(
                        text("SELECT pg_advisory_unlock(:lock_id)"),
                        {"lock_id": _CLUSTER_ROLE_LOCK_ID},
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


@pytest.fixture(name="server_database_url", scope="module")
def server_database_url_fixture() -> Iterator[str]:
    url = os.environ.get("MIGRATION_TEST_DATABASE_URL")
    if url:
        yield url
        return

    with managed_postgres_container(image="postgres:16-alpine") as container:
        yield (
            f"postgresql://{container.username}:{container.password}"
            f"@{container.get_container_host_ip()}:{container.get_exposed_port(5432)}"
            f"/{container.dbname}"
        )


async def _run_round_trip(server_database_url: str) -> None:
    async with _disposable_database(server_database_url) as disposable_url:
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
    server_database_url: str,
) -> None:
    await _run_round_trip(server_database_url)


@pytest.mark.asyncio
async def test_oauth_accounts_drop_migration_is_repeatable_on_reused_server_url(
    server_database_url: str,
) -> None:
    await _run_round_trip(server_database_url)
    await _run_round_trip(server_database_url)


@pytest.mark.asyncio
async def test_oauth_accounts_drop_migration_ignores_inherited_migration_database_url(
    server_database_url: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(
        "MIGRATION_DATABASE_URL",
        "postgresql://owner:secret@127.0.0.1:1/owner_never_touch",
    )
    monkeypatch.setenv("ALEMBIC_CONFIG", "/nonexistent/evil-alembic.ini")
    await _run_round_trip(server_database_url)


@pytest.mark.asyncio
async def test_oauth_accounts_drop_migration_preserves_sibling_connection_and_cleans_roles(
    server_database_url: str,
) -> None:
    sibling_engine = create_async_engine(
        _to_async_url(server_database_url),
        isolation_level="AUTOCOMMIT",
        poolclass=NullPool,
    )
    try:
        async with sibling_engine.connect() as sibling_conn:
            pid_before = await sibling_conn.scalar(text("SELECT pg_backend_pid()"))
            assert pid_before is not None
            roles_before = await _existing_migration_roles(sibling_conn)

            await _run_round_trip(server_database_url)

            pid_after = await sibling_conn.scalar(text("SELECT pg_backend_pid()"))
            assert pid_after == pid_before
            roles_after = await _existing_migration_roles(sibling_conn)
            assert roles_after == roles_before
    finally:
        await sibling_engine.dispose()
