"""Admission is atomic across sessions, and a background run carries its tenant context."""

import asyncio
import uuid
from collections.abc import AsyncIterator, Iterator
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
import pytest_asyncio
from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from testcontainers.postgres import PostgresContainer

from src.models.db.base import Base
from src.models.db.document_critique import DOCUMENT_CRITIQUES, DocumentCritique
from src.models.db.document_revision import DocumentRevision
from src.models.db.uploaded_document import UploadedDocument, UsageLedger
from src.models.db.user import User
from src.repositories.critique_repository import active_model_jobs
from src.services.document_jobs import (
    MODEL_ADMIT_LOCK,
    MODEL_JOB_KINDS,
    JobLimits,
    QuotaExceeded,
    admit,
    run_job,
)
from tests.integration.container_lifecycle import managed_postgres_container

pytestmark = [pytest.mark.integration, pytest.mark.slow]

Factory = async_sessionmaker[AsyncSession]
ORG, OTHER_ORG = uuid.uuid4(), uuid.uuid4()
USERS = {ORG: uuid.uuid4(), OTHER_ORG: uuid.uuid4()}


@pytest.fixture(name="server", scope="module")
def server_fixture() -> Iterator[PostgresContainer]:
    with managed_postgres_container(image="pgvector/pgvector:pg16") as container:
        yield container


@pytest_asyncio.fixture(name="factory")
async def factory_fixture(server: PostgresContainer) -> AsyncIterator[Factory]:
    url = (
        f"postgresql+asyncpg://{server.username}:{server.password}@"
        f"{server.get_container_host_ip()}:{server.get_exposed_port(5432)}/{server.dbname}"
    )
    engine = create_async_engine(url, pool_size=10)
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    async with sessions() as session:
        for user in USERS.values():
            session.add(
                User(
                    id=user,
                    email=f"{user}@example.com",
                    username=str(user),
                    hashed_password="x",
                )
            )
        await session.commit()
    yield sessions
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.drop_all)
    await engine.dispose()


async def document_for(factory: Factory, org: uuid.UUID) -> uuid.UUID:
    document_id = uuid.uuid4()
    async with factory() as session:
        session.add(
            UploadedDocument(
                id=document_id,
                organization_id=org,
                user_id=USERS[org],
                filename_enc="f",
                media_type="plain",
                source_sha256="s",
                text_sha256="t",
                char_count=5,
                pages=[],
                extractor_version="v",
                text_enc="x",
                declared_authors_enc="y",
                expires_at=datetime.now(UTC) + timedelta(days=1),
            )
        )
        await session.commit()
    return document_id


async def add_critique(
    session: AsyncSession,
    document_id: uuid.UUID,
    org: uuid.UUID,
    status: str = "queued",
) -> uuid.UUID:
    row = DocumentCritique(
        document_id=document_id,
        organization_id=org,
        user_id=USERS[org],
        status=status,
        model_id="m",
        temperature=0.2,
        prompt_versions={},
        consent_text_version="v",
        consent_text_sha256="0",
        consent_recorded_at=datetime.now(UTC),
        reserved_units=1,
        role_outcomes={},
        created_at=datetime.now(UTC),
    )
    session.add(row)
    await session.flush()
    return row.id


async def admit_critique(
    factory: Factory,
    document_id: uuid.UUID,
    limits: JobLimits,
    *,
    org: uuid.UUID = ORG,
    units: int = 10,
    kind: str = "critique",
    **kw: Any,
) -> bool:
    """The route's sequence: admit, insert the job row, commit."""
    async with factory() as session:
        try:
            await admit(
                session,
                kind=kind,
                organization_id=org,
                user_id=USERS[org],
                units=units,
                limits=limits,
                count_active=kw.pop("count_active", active_model_jobs),
                **kw,
            )
        except QuotaExceeded:
            await session.commit()
            return False
        await add_critique(session, document_id, org)
        await session.commit()
        return True


async def ledger_rows(factory: Factory) -> int:
    async with factory() as session:
        return int(
            await session.scalar(select(func.count()).select_from(UsageLedger)) or 0
        )


async def test_two_admissions_one_slot_below_the_concurrency_limit_admit_exactly_one(
    factory: Factory,
) -> None:
    document = await document_for(factory, ORG)
    limits = JobLimits(per_org_concurrent=2)
    assert await admit_critique(factory, document, limits)
    results = await asyncio.gather(
        *(admit_critique(factory, document, limits) for _ in range(2))
    )
    assert results.count(True) == 1


async def test_two_admissions_one_below_the_daily_limit_admit_exactly_one(
    factory: Factory,
) -> None:
    document = await document_for(factory, ORG)
    limits = JobLimits(per_user_daily=3)
    for _ in range(2):
        assert await admit_critique(factory, document, limits)
    results = await asyncio.gather(
        *(admit_critique(factory, document, limits) for _ in range(2))
    )
    assert results.count(True) == 1


async def test_two_admissions_whose_units_exceed_the_global_budget_admit_one(
    factory: Factory,
) -> None:
    document = await document_for(factory, ORG)
    limits = JobLimits(global_daily_units=15)
    results = await asyncio.gather(
        *(admit_critique(factory, document, limits) for _ in range(2))
    )
    assert results.count(True) == 1


async def test_deleting_the_job_and_document_does_not_reset_the_quota(
    factory: Factory,
) -> None:
    document = await document_for(factory, ORG)
    limits = JobLimits(per_user_daily=1)
    assert await admit_critique(factory, document, limits)
    async with factory() as session:
        for row in (await session.execute(select(DocumentCritique))).scalars():
            await session.delete(row)
        for doc in (await session.execute(select(UploadedDocument))).scalars():
            await session.delete(doc)
        await session.commit()
    fresh = await document_for(factory, ORG)
    assert not await admit_critique(factory, fresh, limits)


async def test_a_refused_admission_leaves_the_ledger_unchanged_even_if_the_session_commits(
    factory: Factory,
) -> None:
    document = await document_for(factory, ORG)
    limits = JobLimits(per_user_daily=1)
    assert await admit_critique(factory, document, limits)
    before = await ledger_rows(factory)
    assert not await admit_critique(factory, document, limits)
    assert await ledger_rows(factory) == before


async def test_a_global_count_limit_holds_across_orgs_admitting_concurrently(
    factory: Factory,
) -> None:
    documents = {org: await document_for(factory, org) for org in USERS}
    limits = JobLimits(global_daily_count=1)
    results = await asyncio.gather(
        *(admit_critique(factory, documents[org], limits, org=org) for org in USERS)
    )
    assert results.count(True) == 1


async def blocked_on_an_advisory_lock(
    factory: Factory, task: "asyncio.Task[bool]"
) -> bool:
    """True once a backend is waiting on an advisory lock; False if the task finishes first.

    Polls the server instead of sleeping, so the answer does not depend on how long
    the second connection takes to open.
    """
    async with factory() as probe:
        for _ in range(200):
            if task.done():
                return False
            waiting = await probe.scalar(
                text(
                    "SELECT count(*) FROM pg_locks "
                    "WHERE locktype = 'advisory' AND NOT granted"
                )
            )
            if waiting:
                return True
            await asyncio.sleep(0.1)
    return False


async def test_a_revision_admission_waits_for_a_critique_admission_holding_the_shared_lock(
    factory: Factory,
) -> None:
    """Deterministic: no race, only whether the second admission blocks at all."""
    document = await document_for(factory, ORG)
    shared: dict[str, Any] = {
        "lock": MODEL_ADMIT_LOCK,
        "budget_kinds": MODEL_JOB_KINDS,
    }
    async with factory() as holder:
        await admit(
            holder,
            kind="critique",
            organization_id=ORG,
            user_id=USERS[ORG],
            units=10,
            limits=JobLimits(),
            count_active=active_model_jobs,
            **shared,
        )
        waiting = asyncio.create_task(
            admit_critique(factory, document, JobLimits(), kind="revision", **shared)
        )
        blocked = await blocked_on_an_advisory_lock(factory, waiting)
        await holder.commit()
    assert await asyncio.wait_for(waiting, 10)
    assert blocked, "the revision admission did not wait for the shared lock"


async def test_admissions_under_different_locks_do_not_wait_for_each_other(
    factory: Factory,
) -> None:
    document = await document_for(factory, ORG)
    async with factory() as holder:
        await admit(
            holder,
            kind="critique",
            organization_id=ORG,
            user_id=USERS[ORG],
            units=10,
            limits=JobLimits(),
            count_active=active_model_jobs,
            lock="elsewhere",
        )
        assert await asyncio.wait_for(
            admit_critique(factory, document, JobLimits(), kind="revision"), 10
        )
        await holder.rollback()


async def test_revision_units_count_against_a_critiques_org_budget_not_its_user_limit(
    factory: Factory,
) -> None:
    document = await document_for(factory, ORG)
    async with factory() as session:
        for _ in range(5):
            session.add(
                UsageLedger(
                    organization_id=ORG, user_id=USERS[ORG], kind="revision", units=10
                )
            )
        await session.commit()
    shared = {"lock": MODEL_ADMIT_LOCK, "budget_kinds": MODEL_JOB_KINDS}
    assert await admit_critique(
        factory,
        document,
        JobLimits(per_user_daily=1, per_org_daily_units=100),
        **shared,
    )
    assert not await admit_critique(
        factory, document, JobLimits(per_org_daily_units=100), units=45, **shared
    )


async def test_the_background_session_carries_the_rows_tenant_context(
    factory: Factory,
) -> None:
    document = await document_for(factory, ORG)
    async with factory() as session:
        job_id = await add_critique(session, document, ORG)
        await session.commit()
    seen: list[str | None] = []

    async def work() -> None:
        return None

    async def persist(
        session: AsyncSession, result: None
    ) -> tuple[str, dict[str, Any]]:
        seen.append(
            await session.scalar(
                text("SELECT current_setting('app.current_org_id', true)")
            )
        )
        return "succeeded", {}

    await run_job(
        table=DOCUMENT_CRITIQUES,
        job_id=job_id,
        organization_id=ORG,
        created_at=datetime.now(UTC),
        deadline_s=30,
        session_factory=factory,
        semaphore=asyncio.Semaphore(1),
        work=work,
        persist=persist,
    )
    assert seen == [str(ORG)]
    async with factory() as session:
        assert (await session.get(DocumentCritique, job_id)).status == "succeeded"  # type: ignore[union-attr]


async def test_two_runs_of_one_row_run_work_once(factory: Factory) -> None:
    document = await document_for(factory, ORG)
    async with factory() as session:
        job_id = await add_critique(session, document, ORG)
        await session.commit()
    calls = 0

    async def work() -> None:
        nonlocal calls
        calls += 1
        await asyncio.sleep(0.05)

    async def persist(
        session: AsyncSession, result: None
    ) -> tuple[str, dict[str, Any]]:
        return "succeeded", {}

    await asyncio.gather(
        *(
            run_job(
                table=DOCUMENT_CRITIQUES,
                job_id=job_id,
                organization_id=ORG,
                created_at=datetime.now(UTC),
                deadline_s=30,
                session_factory=factory,
                semaphore=asyncio.Semaphore(1),
                work=work,
                persist=persist,
            )
            for _ in range(2)
        )
    )
    assert calls == 1


async def add_revision(
    session: AsyncSession, critique_id: uuid.UUID, org: uuid.UUID, age_s: float = 0
) -> None:
    created = datetime.now(UTC) - timedelta(seconds=age_s)
    session.add(
        DocumentRevision(
            critique_id=critique_id,
            organization_id=org,
            user_id=USERS[org],
            status="running",
            model_id="m",
            temperature=0.2,
            consent_text_version="v",
            consent_text_sha256="0",
            consent_recorded_at=created,
            reserved_units=1,
            counts={},
            created_at=created,
        )
    )


async def admit_revision(
    factory: Factory, critique_id: uuid.UUID, limits: JobLimits, **kw: Any
) -> bool:
    """The revision route's sequence: admit under the shared lock, insert, commit."""
    async with factory() as session:
        try:
            await admit(
                session,
                kind="revision",
                organization_id=ORG,
                user_id=USERS[ORG],
                units=10,
                limits=limits,
                count_active=active_model_jobs,
                lock=kw.pop("lock", MODEL_ADMIT_LOCK),
                budget_kinds=MODEL_JOB_KINDS,
            )
        except QuotaExceeded:
            await session.commit()
            return False
        await add_revision(session, critique_id, ORG)
        await session.commit()
        return True


async def test_a_critique_and_a_revision_race_for_the_last_org_slot_and_one_wins(
    factory: Factory,
) -> None:
    document = await document_for(factory, ORG)
    limits = JobLimits(per_org_concurrent=2)
    shared = {"lock": MODEL_ADMIT_LOCK, "budget_kinds": MODEL_JOB_KINDS}
    assert await admit_critique(factory, document, limits, **shared)
    async with factory() as session:
        critique_id = (await session.execute(select(DocumentCritique.id))).scalar_one()
    results = await asyncio.gather(
        admit_critique(factory, document, limits, **shared),
        admit_revision(factory, critique_id, limits),
    )
    assert results.count(True) == 1


async def test_an_admitted_revision_counts_toward_the_next_critique_admission(
    factory: Factory,
) -> None:
    document = await document_for(factory, ORG)
    limits = JobLimits(per_org_concurrent=2)
    assert await admit_critique(factory, document, limits)
    async with factory() as session:
        critique_id = (await session.execute(select(DocumentCritique.id))).scalar_one()
    assert await admit_revision(factory, critique_id, limits)
    assert not await admit_critique(factory, document, limits)


async def test_a_revision_older_than_its_deadline_is_stale_and_a_1100_s_one_is_not(
    factory: Factory,
) -> None:
    document = await document_for(factory, ORG)
    async with factory() as session:
        critique_id = await add_critique(session, document, ORG, status="succeeded")
        await add_revision(session, critique_id, ORG, age_s=1_100)
        await session.commit()
        now = datetime.now(UTC)
        assert await active_model_jobs(session, ORG, now) == 1
        await session.execute(
            DocumentRevision.__table__.update().values(
                created_at=now - timedelta(seconds=1_400)
            )
        )
        await session.commit()
        assert await active_model_jobs(session, ORG, now) == 0
