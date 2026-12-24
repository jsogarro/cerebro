"""The work-identity migration enforces what the ORM declares, including RLS and concurrency."""

from __future__ import annotations

import asyncio
import hashlib
import os
import subprocess
import sys
import uuid
from collections.abc import AsyncIterator, Iterator
from datetime import UTC, datetime
from pathlib import Path

import pytest
import pytest_asyncio
from sqlalchemy import CheckConstraint, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import (
    AsyncConnection,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from testcontainers.postgres import PostgresContainer

from src.core.acquisition.work_identity import WorkIdentifierKey
from src.models.db import *  # noqa: F403  (register every table on Base.metadata)
from src.models.db.base import Base
from src.models.db.work import Work, WorkIdentifier, WorkSnapshot, WorkSnapshotUnlink
from src.repositories.work_repository import WorkRepository
from tests.integration.container_lifecycle import managed_postgres_container

pytestmark = [pytest.mark.integration, pytest.mark.slow]

REPO_ROOT = Path(__file__).resolve().parents[2]
ALEMBIC = Path(sys.executable).parent / "alembic"
NEW_TABLES = (
    "works",
    "work_identifiers",
    "work_snapshots",
    "work_snapshot_unlinks",
)
PARENT_REVISION = "b2c3d4e5f6a7"
ORG_A = uuid.UUID("00000000-0000-0000-0000-0000000000aa")
ORG_B = uuid.UUID("00000000-0000-0000-0000-0000000000bb")
NOW = datetime(2026, 12, 24, tzinfo=UTC)


def _sha(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def _alembic(url: str, *args: str) -> str:
    result = subprocess.run(
        [str(ALEMBIC), *args],
        cwd=REPO_ROOT,
        env={**os.environ, "DATABASE_URL": url},
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"
    return result.stdout


@pytest.fixture(name="server", scope="module")
def server_fixture() -> Iterator[PostgresContainer]:
    with managed_postgres_container(image="postgres:16-alpine") as container:
        yield container


@pytest.fixture(name="url", scope="module")
def url_fixture(server: PostgresContainer) -> str:
    host, port = server.get_container_host_ip(), server.get_exposed_port(5432)
    return f"postgresql://{server.username}:{server.password}@{host}:{port}/{server.dbname}"


@pytest.fixture(name="migrated", scope="module")
def migrated_fixture(url: str) -> str:
    _alembic(url, "upgrade", "head")
    return url


@pytest_asyncio.fixture(name="connection")
async def connection_fixture(migrated: str) -> AsyncIterator[AsyncConnection]:
    engine = create_async_engine(
        migrated.replace("postgresql://", "postgresql+asyncpg://")
    )
    async with engine.connect() as connection:
        transaction = await connection.begin()
        try:
            yield connection
        finally:
            await transaction.rollback()
    await engine.dispose()


def test_there_is_exactly_one_head() -> None:
    heads = [
        line for line in _alembic("postgresql://x/y", "heads").splitlines() if line
    ]
    assert len(heads) == 1


async def test_every_orm_check_and_index_exists_in_the_migrated_database(
    connection: AsyncConnection,
) -> None:
    for table_name in NEW_TABLES:
        table = Base.metadata.tables[table_name]
        declared_checks = {
            constraint.name
            for constraint in table.constraints
            if isinstance(constraint, CheckConstraint) and constraint.name
        }
        checks = await connection.execute(
            text(
                "SELECT con.conname FROM pg_constraint con "
                "JOIN pg_class rel ON rel.oid = con.conrelid "
                "WHERE con.contype = 'c' AND rel.relname = :t"
            ),
            {"t": table_name},
        )
        assert declared_checks == {r[0] for r in checks}, table_name

        indexes = await connection.execute(
            text("SELECT indexname FROM pg_indexes WHERE tablename = :t"),
            {"t": table_name},
        )
        assert {index.name for index in table.indexes} <= {r[0] for r in indexes}


async def test_valid_rows_constraints_and_uniqueness(
    connection: AsyncConnection,
) -> None:
    await connection.execute(
        text("SELECT set_config('app.current_org_id', :org, true)"),
        {"org": str(ORG_A)},
    )
    async with AsyncSession(bind=connection, expire_on_commit=False) as session:
        work = Work(id=uuid.uuid4(), organization_id=ORG_A, created_at=NOW)
        session.add(work)
        await session.flush()

        session.add(
            WorkIdentifier(
                organization_id=ORG_A,
                work_id=work.id,
                scheme="doi",
                value="10.1000/valid",
                asserted_by_content_sha256=_sha("valid"),
                first_seen_at=NOW,
            )
        )
        session.add(
            WorkSnapshot(
                organization_id=ORG_A,
                work_id=work.id,
                content_sha256=_sha("valid"),
                provider="arxiv",
                source_uri="https://arxiv.org/abs/2401.00001",
                first_seen_run_id="run-1",
                first_seen_at=NOW,
            )
        )
        await session.flush()

        # Invalid scheme rejected
        with pytest.raises(IntegrityError, match="ck_work_identifiers_scheme"):
            async with session.begin_nested():
                session.add(
                    WorkIdentifier(
                        organization_id=ORG_A,
                        work_id=work.id,
                        scheme="isbn",
                        value="978-0-123456-47-2",
                        asserted_by_content_sha256=_sha("bad-scheme"),
                        first_seen_at=NOW,
                    )
                )
                await session.flush()

        # Empty identifier value rejected
        with pytest.raises(IntegrityError, match="ck_work_identifiers_value_present"):
            async with session.begin_nested():
                session.add(
                    WorkIdentifier(
                        organization_id=ORG_A,
                        work_id=work.id,
                        scheme="doi",
                        value="",
                        asserted_by_content_sha256=_sha("empty"),
                        first_seen_at=NOW,
                    )
                )
                await session.flush()

        # Short digest rejected on identifiers and snapshots
        with pytest.raises(IntegrityError, match="ck_work_identifiers_digest"):
            async with session.begin_nested():
                session.add(
                    WorkIdentifier(
                        organization_id=ORG_A,
                        work_id=work.id,
                        scheme="pmid",
                        value="12345",
                        asserted_by_content_sha256="short",
                        first_seen_at=NOW,
                    )
                )
                await session.flush()

        with pytest.raises(IntegrityError, match="ck_work_snapshots_digest"):
            async with session.begin_nested():
                session.add(
                    WorkSnapshot(
                        organization_id=ORG_A,
                        work_id=work.id,
                        content_sha256="short",
                        first_seen_at=NOW,
                    )
                )
                await session.flush()

        # Duplicate (organization_id, scheme, value) rejected
        with pytest.raises(
            IntegrityError, match="uq_work_identifiers_org_scheme_value"
        ):
            async with session.begin_nested():
                session.add(
                    WorkIdentifier(
                        organization_id=ORG_A,
                        work_id=work.id,
                        scheme="doi",
                        value="10.1000/valid",
                        asserted_by_content_sha256=_sha("dup"),
                        first_seen_at=NOW,
                    )
                )
                await session.flush()

        # Identical digest allowed on a second work, rejected twice on same work
        work2 = Work(id=uuid.uuid4(), organization_id=ORG_A, created_at=NOW)
        session.add(work2)
        await session.flush()
        session.add(
            WorkSnapshot(
                organization_id=ORG_A,
                work_id=work2.id,
                content_sha256=_sha("valid"),
                first_seen_at=NOW,
            )
        )
        await session.flush()

        with pytest.raises(IntegrityError, match="uq_work_snapshots_org_work_digest"):
            async with session.begin_nested():
                session.add(
                    WorkSnapshot(
                        organization_id=ORG_A,
                        work_id=work.id,
                        content_sha256=_sha("valid"),
                        first_seen_at=NOW,
                    )
                )
                await session.flush()

        # Persisted unlink decisions reject short digests and duplicates per org
        session.add(
            WorkSnapshotUnlink(
                organization_id=ORG_A,
                content_sha256=_sha("unlinked"),
                unlinked_at=NOW,
            )
        )
        await session.flush()

        with pytest.raises(IntegrityError, match="ck_work_snapshot_unlinks_digest"):
            async with session.begin_nested():
                session.add(
                    WorkSnapshotUnlink(
                        organization_id=ORG_A,
                        content_sha256="short",
                        unlinked_at=NOW,
                    )
                )
                await session.flush()

        with pytest.raises(
            IntegrityError, match="uq_work_snapshot_unlinks_org_digest"
        ):
            async with session.begin_nested():
                session.add(
                    WorkSnapshotUnlink(
                        organization_id=ORG_A,
                        content_sha256=_sha("unlinked"),
                        unlinked_at=NOW,
                    )
                )
                await session.flush()


async def test_all_three_tables_have_forced_tenant_rls_policies(
    connection: AsyncConnection,
) -> None:
    rows = await connection.execute(
        text(
            "SELECT tablename, policyname FROM pg_policies "
            "WHERE tablename = ANY(:tables)"
        ),
        {"tables": list(NEW_TABLES)},
    )
    assert {(r[0], r[1]) for r in rows} == {
        (t, f"tenant_isolation_{t}") for t in NEW_TABLES
    }

    forced = await connection.execute(
        text(
            "SELECT relname, relrowsecurity, relforcerowsecurity "
            "FROM pg_class WHERE relname = ANY(:tables)"
        ),
        {"tables": list(NEW_TABLES)},
    )
    assert {(r[0], r[1], r[2]) for r in forced} == {(t, True, True) for t in NEW_TABLES}


async def test_postgres_concurrent_resolve_same_new_doi_creates_one_work(
    migrated: str,
) -> None:
    """Two real PostgreSQL sessions racing on the same new DOI create one work."""
    engine = create_async_engine(
        migrated.replace("postgresql://", "postgresql+asyncpg://")
    )
    factory = async_sessionmaker(engine, expire_on_commit=False, autoflush=False)
    org = uuid.uuid4()
    barrier = asyncio.Event()
    entered = 0
    original_lookup = WorkRepository._lookup_identifiers

    async def _synchronized_lookup(
        self: WorkRepository,
        org_id: uuid.UUID,
        identifiers: tuple[WorkIdentifierKey, ...],
    ) -> dict[WorkIdentifierKey, uuid.UUID]:
        nonlocal entered
        result = await original_lookup(self, org_id, identifiers)
        if not result:
            entered += 1
            if entered >= 2:
                barrier.set()
            await asyncio.wait_for(barrier.wait(), timeout=5.0)
        return result

    async def _worker(label: str) -> uuid.UUID | None:
        async with factory() as session:
            await session.execute(
                text("SELECT set_config('app.current_org_id', :org, true)"),
                {"org": str(org)},
            )
            res = await WorkRepository(session, clock=lambda: NOW).resolve_work(
                record={
                    "source": "semantic_scholar",
                    "id": f"s2-{label}",
                    "doi": "10.1038/s41586-024-pgconc-1",
                },
                organization_id=org,
                content_sha256=_sha(f"pg-conc-{label}"),
                run_id=f"run-{label}",
            )
            await session.commit()
            return res.work_id

    WorkRepository._lookup_identifiers = _synchronized_lookup  # type: ignore[method-assign]
    try:
        w1, w2 = await asyncio.gather(_worker("a"), _worker("b"))
    finally:
        WorkRepository._lookup_identifiers = original_lookup  # type: ignore[method-assign]

    assert w1 is not None and w1 == w2
    async with factory() as session:
        await session.execute(
            text("SELECT set_config('app.current_org_id', :org, true)"),
            {"org": str(org)},
        )
        works = list(
            (await session.execute(select(Work).where(Work.organization_id == org)))
            .scalars()
            .all()
        )
        snaps = list(
            (
                await session.execute(
                    select(WorkSnapshot).where(WorkSnapshot.organization_id == org)
                )
            )
            .scalars()
            .all()
        )
        assert len(works) == 1
        assert len(snaps) == 2
        await session.execute(
            text("DELETE FROM works WHERE organization_id = :org"), {"org": org}
        )
        await session.commit()
    await engine.dispose()


async def test_downgrade_removes_all_three_tables(url: str) -> None:
    _alembic(url, "upgrade", "head")
    _alembic(url, "downgrade", PARENT_REVISION)
    engine = create_async_engine(url.replace("postgresql://", "postgresql+asyncpg://"))
    try:
        async with engine.connect() as connection:
            tables = await connection.execute(
                text("SELECT tablename FROM pg_tables WHERE schemaname='public'")
            )
            present = {r[0] for r in tables}
            for table_name in NEW_TABLES:
                assert table_name not in present
    finally:
        await engine.dispose()
    _alembic(url, "upgrade", "head")
