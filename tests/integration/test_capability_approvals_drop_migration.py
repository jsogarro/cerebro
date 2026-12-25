"""Real-PostgreSQL round-trip verification for dropping capability approvals.

Upgrades to the parent revision, captures the exact PostgreSQL schema for
``agent_capability_approvals`` and ``agent_tool_invocations.capability_approval_id``,
applies the drop migration, verifies every dropped object is gone while parent
tables remain intact, downgrades back to the parent revision, and verifies the
recreated schema matches the parent snapshot exactly.
"""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection, create_async_engine
from sqlalchemy.pool import NullPool
from testcontainers.postgres import PostgresContainer

from tests.integration.container_lifecycle import managed_postgres_container

pytestmark = [pytest.mark.integration, pytest.mark.slow]

REPO_ROOT = Path(__file__).resolve().parents[2]
ALEMBIC = Path(sys.executable).parent / "alembic"
ALEMBIC_CONFIG = REPO_ROOT / "alembic.ini"
PARENT_REVISION = "e2b4d6f8a1c3"
DROP_REVISION = "f4c8a2e6b9d1"


@dataclass(frozen=True)
class _ApprovalSchemaSnapshot:
    table_columns: tuple[tuple[str, str, int | None, str, str | None, str | None], ...]
    table_constraints: tuple[tuple[str, str, str], ...]
    table_indexes: tuple[tuple[str, str], ...]
    rls_flags: tuple[bool, bool]
    rls_policies: tuple[
        tuple[str, str, tuple[str, ...], str, str | None, str | None], ...
    ]
    invocation_column: tuple[str, str, int | None, str] | None
    invocation_constraints: tuple[tuple[str, str, str], ...]


def _run_alembic(url: str, *args: str) -> str:
    env = os.environ.copy()
    env.pop("ALEMBIC_CONFIG", None)
    env["DATABASE_URL"] = url
    env["MIGRATION_DATABASE_URL"] = url
    result = subprocess.run(
        [str(ALEMBIC), "-c", str(ALEMBIC_CONFIG), *args],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"
    return result.stdout


def _async_url(url: str) -> str:
    return url.replace("postgresql://", "postgresql+asyncpg://", 1)


async def _snapshot_approval_schema(conn: AsyncConnection) -> _ApprovalSchemaSnapshot:
    col_rows = await conn.execute(
        text(
            "SELECT c.column_name, c.udt_name, c.character_maximum_length, "
            "c.is_nullable, c.column_default, col_description(cls.oid, c.ordinal_position) "
            "FROM information_schema.columns c "
            "JOIN pg_class cls ON cls.relname = c.table_name "
            "JOIN pg_namespace ns ON ns.oid = cls.relnamespace AND ns.nspname = c.table_schema "
            "WHERE c.table_schema = 'public' AND c.table_name = 'agent_capability_approvals' "
            "ORDER BY c.ordinal_position"
        )
    )
    table_columns = tuple(
        (str(r[0]), str(r[1]), r[2], str(r[3]), r[4], r[5]) for r in col_rows
    )

    con_rows = await conn.execute(
        text(
            "SELECT conname, contype::text, pg_get_constraintdef(oid) "
            "FROM pg_constraint "
            "WHERE conrelid = 'public.agent_capability_approvals'::regclass "
            "ORDER BY conname"
        )
    )
    table_constraints = tuple((str(r[0]), str(r[1]), str(r[2])) for r in con_rows)

    idx_rows = await conn.execute(
        text(
            "SELECT indexname, indexdef FROM pg_indexes "
            "WHERE schemaname = 'public' AND tablename = 'agent_capability_approvals' "
            "ORDER BY indexname"
        )
    )
    table_indexes = tuple((str(r[0]), str(r[1])) for r in idx_rows)

    rls_row = (
        await conn.execute(
            text(
                "SELECT relrowsecurity, relforcerowsecurity FROM pg_class "
                "WHERE oid = 'public.agent_capability_approvals'::regclass"
            )
        )
    ).one()
    rls_flags = (bool(rls_row[0]), bool(rls_row[1]))

    pol_rows = await conn.execute(
        text(
            "SELECT policyname, permissive, roles, cmd, qual, with_check "
            "FROM pg_policies "
            "WHERE schemaname = 'public' AND tablename = 'agent_capability_approvals' "
            "ORDER BY policyname"
        )
    )
    rls_policies = tuple(
        (
            str(r[0]),
            str(r[1]),
            tuple(str(role) for role in r[2]),
            str(r[3]),
            r[4],
            r[5],
        )
        for r in pol_rows
    )

    inv_col_row = (
        await conn.execute(
            text(
                "SELECT column_name, udt_name, character_maximum_length, is_nullable "
                "FROM information_schema.columns "
                "WHERE table_schema = 'public' AND table_name = 'agent_tool_invocations' "
                "AND column_name = 'capability_approval_id'"
            )
        )
    ).one_or_none()
    invocation_column = (
        (str(inv_col_row[0]), str(inv_col_row[1]), inv_col_row[2], str(inv_col_row[3]))
        if inv_col_row is not None
        else None
    )

    inv_con_rows = await conn.execute(
        text(
            "SELECT conname, contype::text, pg_get_constraintdef(oid) "
            "FROM pg_constraint "
            "WHERE conrelid = 'public.agent_tool_invocations'::regclass "
            "AND conname IN ("
            "  'ck_agent_tool_invocation_deny_forbids_approval', "
            "  'agent_tool_invocations_capability_approval_id_fkey'"
            ") ORDER BY conname"
        )
    )
    invocation_constraints = tuple(
        (str(r[0]), str(r[1]), str(r[2])) for r in inv_con_rows
    )

    return _ApprovalSchemaSnapshot(
        table_columns=table_columns,
        table_constraints=table_constraints,
        table_indexes=table_indexes,
        rls_flags=rls_flags,
        rls_policies=rls_policies,
        invocation_column=invocation_column,
        invocation_constraints=invocation_constraints,
    )


async def _assert_approval_schema_absent(conn: AsyncConnection) -> None:
    assert (
        await conn.scalar(
            text("SELECT to_regclass('public.agent_capability_approvals')")
        )
        is None
    )
    assert (
        await conn.scalar(text("SELECT to_regclass('public.agent_capability_grants')"))
        is not None
    )
    assert (
        await conn.scalar(text("SELECT to_regclass('public.agent_tool_invocations')"))
        is not None
    )
    inv_col_count = await conn.scalar(
        text(
            "SELECT count(*) FROM information_schema.columns "
            "WHERE table_schema = 'public' AND table_name = 'agent_tool_invocations' "
            "AND column_name = 'capability_approval_id'"
        )
    )
    assert inv_col_count == 0
    inv_con_count = await conn.scalar(
        text(
            "SELECT count(*) FROM pg_constraint "
            "WHERE conrelid = 'public.agent_tool_invocations'::regclass "
            "AND conname IN ("
            "  'ck_agent_tool_invocation_deny_forbids_approval', "
            "  'agent_tool_invocations_capability_approval_id_fkey'"
            ")"
        )
    )
    assert inv_con_count == 0


@pytest.fixture(autouse=True)
def cleanup_database() -> None:
    """Isolate this module from conftest's Docker-backed Postgres cleanup fixture."""


@pytest.fixture(autouse=True)
def cleanup_redis() -> None:
    """Isolate this module from conftest's Docker-backed Redis cleanup fixture."""


@pytest.fixture(name="postgres_server", scope="module")
def postgres_server_fixture() -> Iterator[PostgresContainer]:
    with managed_postgres_container(image="pgvector/pgvector:pg16") as container:
        yield container


@pytest.mark.asyncio
async def test_capability_approvals_drop_migration_round_trip(
    postgres_server: PostgresContainer,
) -> None:
    url = (
        f"postgresql://{postgres_server.username}:{postgres_server.password}"
        f"@{postgres_server.get_container_host_ip()}:{postgres_server.get_exposed_port(5432)}"
        f"/{postgres_server.dbname}"
    )

    _run_alembic(url, "upgrade", PARENT_REVISION)

    engine = create_async_engine(_async_url(url), poolclass=NullPool)
    try:
        async with engine.connect() as conn:
            parent_snapshot = await _snapshot_approval_schema(conn)

        assert parent_snapshot.table_columns
        assert parent_snapshot.rls_flags == (True, True)
        assert len(parent_snapshot.rls_policies) == 1
        assert parent_snapshot.invocation_column == (
            "capability_approval_id",
            "varchar",
            255,
            "YES",
        )
        assert len(parent_snapshot.invocation_constraints) == 2

        _run_alembic(url, "upgrade", DROP_REVISION)

        async with engine.connect() as conn:
            await _assert_approval_schema_absent(conn)

        _run_alembic(url, "downgrade", PARENT_REVISION)

        async with engine.connect() as conn:
            downgraded_snapshot = await _snapshot_approval_schema(conn)

        assert downgraded_snapshot == parent_snapshot

        _run_alembic(url, "upgrade", DROP_REVISION)

        async with engine.connect() as conn:
            await _assert_approval_schema_absent(conn)
    finally:
        await engine.dispose()
