"""The work-citations migration enforces what the ORM declares, including RLS and constraints."""

from __future__ import annotations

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
from sqlalchemy import CheckConstraint, func, select, text
from sqlalchemy.exc import DBAPIError, IntegrityError
from sqlalchemy.ext.asyncio import (
    AsyncConnection,
    AsyncSession,
    create_async_engine,
)
from testcontainers.postgres import PostgresContainer

from src.core.contracts import Evidence, ProducerKind, TrustClassification
from src.models.db import *  # noqa: F403  (register every table on Base.metadata)
from src.models.db.base import Base
from src.models.db.work import Work, WorkCitation, WorkRelation
from src.repositories.evidence_repository import EvidenceRepository
from tests.integration.container_lifecycle import managed_postgres_container
from tests.integration.wave4_helpers import seed_artifact, seed_run_task_attempt

pytestmark = [pytest.mark.integration, pytest.mark.slow]

REPO_ROOT = Path(__file__).resolve().parents[2]
ALEMBIC = Path(sys.executable).parent / "alembic"
NEW_TABLES = (
    "work_citations",
    "work_relations",
)
PARENT_REVISION = "f4c8a2e6b9d1"
ORG_A = uuid.UUID("00000000-0000-0000-0000-0000000000c4")
ORG_B = uuid.UUID("00000000-0000-0000-0000-0000000000d4")
NOW = datetime(2026, 12, 25, tzinfo=UTC)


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


def _apply_roles(url: str) -> None:
    result = subprocess.run(
        [sys.executable, "docker/apply_roles.py"],
        cwd=REPO_ROOT,
        env={
            **os.environ,
            "DATABASE_URL": url,
            "ROLES_ADMIN_DATABASE_URL": url,
            "CEREBRO_MIGRATOR_PASSWORD": "migrator-pw",
            "CEREBRO_APP_PASSWORD": "app-pw",
            "CEREBRO_MAINT_PASSWORD": "maint-pw",
        },
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"


@pytest.fixture(name="server", scope="module")
def server_fixture() -> Iterator[PostgresContainer]:
    with managed_postgres_container(image="pgvector/pgvector:pg16") as container:
        yield container


@pytest.fixture(name="url", scope="module")
def url_fixture(server: PostgresContainer) -> str:
    host, port = server.get_container_host_ip(), server.get_exposed_port(5432)
    return f"postgresql://{server.username}:{server.password}@{host}:{port}/{server.dbname}"


@pytest.fixture(name="migrated", scope="module")
def migrated_fixture(url: str) -> str:
    _apply_roles(url)
    _alembic(url, "upgrade", "head")
    _apply_roles(url)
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


async def _seed_evidence(
    session: AsyncSession, *, org_id: uuid.UUID, label: str
) -> str:
    run_id = f"run-{label}"
    task_id = f"task-{label}"
    attempt_id = f"att-{label}"
    artifact_id = f"art-{label}"
    evidence_id = f"ev-{label}"
    digest = _sha(label)
    await seed_run_task_attempt(
        session,
        organization_id=org_id,
        run_id=run_id,
        task_id=task_id,
        attempt_id=attempt_id,
    )
    await seed_artifact(
        session,
        organization_id=org_id,
        artifact_id=artifact_id,
        run_id=run_id,
        content_sha256=digest,
    )
    await EvidenceRepository(session).record_evidence(
        Evidence(
            evidence_id=evidence_id,
            run_id=run_id,
            task_id=task_id,
            source_type="api_response",
            source_uri="https://doi.org/10.1000/a",
            snapshot_artifact_id=artifact_id,
            content_sha256=digest,
            locator="bytes:0-10",
            trust=TrustClassification.EXTERNAL_UNTRUSTED,
            producer_kind=ProducerKind.SYSTEM,
            acquired_at=NOW,
        ),
        organization_id=org_id,
    )
    await session.flush()
    return evidence_id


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


async def test_constraints_uniqueness_and_self_edge_checks(
    connection: AsyncConnection,
) -> None:
    await connection.execute(
        text("SELECT set_config('app.current_org_id', :org, true)"),
        {"org": str(ORG_A)},
    )
    async with AsyncSession(bind=connection, expire_on_commit=False) as session:
        ev_id = await _seed_evidence(session, org_id=ORG_A, label="cit-a")
        w1 = Work(id=uuid.uuid4(), organization_id=ORG_A, created_at=NOW)
        w2 = Work(id=uuid.uuid4(), organization_id=ORG_A, created_at=NOW)
        session.add_all([w1, w2])
        await session.flush()

        session.add(
            WorkCitation(
                organization_id=ORG_A,
                citing_work_id=w1.id,
                cited_work_id=w2.id,
                source="crossref",
                source_evidence_id=ev_id,
                recorded_at=NOW,
            )
        )
        session.add(
            WorkRelation(
                organization_id=ORG_A,
                work_id=w1.id,
                related_work_id=w2.id,
                relation="is_preprint_of",
                source_evidence_id=ev_id,
                recorded_at=NOW,
            )
        )
        await session.flush()

        # Self-edge rejected on work_citations
        with pytest.raises(IntegrityError, match="ck_work_citations_no_self_edge"):
            async with session.begin_nested():
                session.add(
                    WorkCitation(
                        organization_id=ORG_A,
                        citing_work_id=w1.id,
                        cited_work_id=w1.id,
                        source="crossref",
                        source_evidence_id=ev_id,
                        recorded_at=NOW,
                    )
                )
                await session.flush()

        # Non-crossref source rejected
        with pytest.raises(IntegrityError, match="ck_work_citations_source"):
            async with session.begin_nested():
                session.add(
                    WorkCitation(
                        organization_id=ORG_A,
                        citing_work_id=w2.id,
                        cited_work_id=w1.id,
                        source="openalex",
                        source_evidence_id=ev_id,
                        recorded_at=NOW,
                    )
                )
                await session.flush()

        # Duplicate citation edge rejected
        with pytest.raises(IntegrityError, match="uq_work_citations_org_citing_cited"):
            async with session.begin_nested():
                session.add(
                    WorkCitation(
                        organization_id=ORG_A,
                        citing_work_id=w1.id,
                        cited_work_id=w2.id,
                        source="crossref",
                        source_evidence_id=ev_id,
                        recorded_at=NOW,
                    )
                )
                await session.flush()

        # Invalid relation rejected
        with pytest.raises(IntegrityError, match="ck_work_relations_relation"):
            async with session.begin_nested():
                session.add(
                    WorkRelation(
                        organization_id=ORG_A,
                        work_id=w2.id,
                        related_work_id=w1.id,
                        relation="is_version_of",
                        source_evidence_id=ev_id,
                        recorded_at=NOW,
                    )
                )
                await session.flush()

        # Self-relation rejected
        with pytest.raises(IntegrityError, match="ck_work_relations_no_self_edge"):
            async with session.begin_nested():
                session.add(
                    WorkRelation(
                        organization_id=ORG_A,
                        work_id=w1.id,
                        related_work_id=w1.id,
                        relation="is_preprint_of",
                        source_evidence_id=ev_id,
                        recorded_at=NOW,
                    )
                )
                await session.flush()

        # Cross-tenant evidence provenance rejected on both edge tables
        ev_b = await _seed_evidence(session, org_id=ORG_B, label="cit-b")
        with pytest.raises(
            IntegrityError, match="fk_work_citations_source_evidence_org"
        ):
            async with session.begin_nested():
                session.add(
                    WorkCitation(
                        organization_id=ORG_A,
                        citing_work_id=w2.id,
                        cited_work_id=w1.id,
                        source="crossref",
                        source_evidence_id=ev_b,
                        recorded_at=NOW,
                    )
                )
                await session.flush()

        with pytest.raises(
            IntegrityError, match="fk_work_relations_source_evidence_org"
        ):
            async with session.begin_nested():
                session.add(
                    WorkRelation(
                        organization_id=ORG_A,
                        work_id=w2.id,
                        related_work_id=w1.id,
                        relation="is_preprint_of",
                        source_evidence_id=ev_b,
                        recorded_at=NOW,
                    )
                )
                await session.flush()


async def test_rls_enforces_tenant_isolation_for_cerebro_app(
    migrated: str,
) -> None:
    creds = migrated.split("://", 1)[1].split("@", 1)[0]
    app_url = migrated.replace("postgresql://", "postgresql+asyncpg://").replace(
        f"{creds}@",
        "cerebro_app:app-pw@",
    )
    engine = create_async_engine(app_url)
    try:
        async with engine.begin() as conn:
            await conn.execute(
                text("SELECT set_config('app.current_org_id', :org, true)"),
                {"org": str(ORG_A)},
            )
            async with AsyncSession(bind=conn, expire_on_commit=False) as session:
                ev_id = await _seed_evidence(session, org_id=ORG_A, label="rls-a")
                w1 = Work(id=uuid.uuid4(), organization_id=ORG_A, created_at=NOW)
                w2 = Work(id=uuid.uuid4(), organization_id=ORG_A, created_at=NOW)
                session.add_all([w1, w2])
                await session.flush()
                session.add(
                    WorkCitation(
                        organization_id=ORG_A,
                        citing_work_id=w1.id,
                        cited_work_id=w2.id,
                        source="crossref",
                        source_evidence_id=ev_id,
                        recorded_at=NOW,
                    )
                )
                session.add(
                    WorkRelation(
                        organization_id=ORG_A,
                        work_id=w1.id,
                        related_work_id=w2.id,
                        relation="is_preprint_of",
                        source_evidence_id=ev_id,
                        recorded_at=NOW,
                    )
                )
                await session.flush()

                # Switching to ORG_B sees zero rows from ORG_A.
                await conn.execute(
                    text("SELECT set_config('app.current_org_id', :org, true)"),
                    {"org": str(ORG_B)},
                )
                for model in (WorkCitation, WorkRelation):
                    count = (
                        await conn.execute(select(func.count()).select_from(model))
                    ).scalar_one()
                    assert count == 0, model.__tablename__

                # Cross-org insert is blocked by forced RLS.
                with pytest.raises(DBAPIError):
                    async with conn.begin_nested():
                        await conn.execute(
                            text(
                                "INSERT INTO work_citations ("
                                "id, organization_id, citing_work_id, cited_work_id, "
                                "source, source_evidence_id"
                                ") VALUES (:id, :org, :c1, :c2, 'crossref', :ev)"
                            ),
                            {
                                "id": uuid.uuid4(),
                                "org": ORG_A,
                                "c1": w2.id,
                                "c2": w1.id,
                                "ev": ev_id,
                            },
                        )
    finally:
        await engine.dispose()


def test_downgrade_and_upgrade_round_trip(migrated: str) -> None:
    _alembic(migrated, "downgrade", PARENT_REVISION)
    _alembic(migrated, "upgrade", "head")
    _apply_roles(migrated)
