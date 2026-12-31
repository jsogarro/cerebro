"""The run read routes under the application role with row-level security forced.

The SQLite tests in ``tests/test_run_read_api.py`` prove the repository filters;
this proves the same routes on real Postgres as ``cerebro_app``, where the row
policies are enforced too, so a missing tenant GUC reads as an empty result
rather than another tenant's rows.
"""

import base64
import json
import uuid
from collections.abc import AsyncIterator, Iterator
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest
import pytest_asyncio
from sqlalchemy import text
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from testcontainers.postgres import PostgresContainer

from src.middleware.auth_middleware import get_jwt_service
from src.models.db.evaluation_result import AgentEvaluationResult
from src.models.db.session import get_session
from tests.integration.test_rls_roles import ALEMBIC, _apply_roles, _role_url, _run
from tests.test_run_read_api import (
    _JWT,
    CHILD_ROUTES,
    ORG_A,
    ORG_B,
    _as,
    _seed_provenance_run,
    _seed_run,
)

pytestmark = [
    pytest.mark.integration,
    pytest.mark.asyncio(loop_scope="module"),
]


@pytest.fixture(scope="module")
def admin_url() -> Iterator[str]:
    with PostgresContainer(image="pgvector/pgvector:pg16") as container:
        host, port = container.get_container_host_ip(), container.get_exposed_port(5432)
        url = (
            f"postgresql://{container.username}:{container.password}"
            f"@{host}:{port}/{container.dbname}"
        )
        _apply_roles(url)
        _run([str(ALEMBIC), "upgrade", "head"], url)
        _apply_roles(url)
        yield url


@pytest_asyncio.fixture(loop_scope="module", scope="module")
async def client(admin_url: str) -> AsyncIterator[httpx.AsyncClient]:
    from src.api.main import app

    admin = create_async_engine(
        admin_url.replace("postgresql://", "postgresql+asyncpg://")
    )
    async with async_sessionmaker(admin, expire_on_commit=False)() as seed:
        # The seed helper builds rows directly; skip FK ordering checks for it.
        await seed.execute(text("SET session_replication_role = replica"))
        await _seed_run(seed, ORG_A, "run-a", events=3, evaluate="passed")
        await _seed_run(seed, ORG_B, "run-b", events=3, evaluate="passed")
        seed.add(
            AgentEvaluationResult(
                evaluation_result_id="run-a-later-failure",
                run_id="run-a",
                organization_id=uuid.UUID(ORG_A),
                evaluator_id="claims.coverage",
                evaluator_version="1.0.0",
                dimension="claims.coverage",
                status="failed",
                subject_id="claim-2",
                deterministic=True,
                trigger="run.succeeded",
                completed_at=datetime(2026, 11, 2, tzinfo=UTC),
                recorded_at=datetime(2026, 11, 2, tzinfo=UTC),
            )
        )
        await seed.commit()

    app_engine = create_async_engine(_role_url(admin_url, "cerebro_app"))
    factory = async_sessionmaker(app_engine, expire_on_commit=False)

    async def session() -> AsyncIterator[object]:
        async with factory() as db:
            yield db
            await db.commit()

    app.dependency_overrides[get_jwt_service] = _JWT
    app.dependency_overrides[get_session] = session
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as http:
        yield http
    app.dependency_overrides.pop(get_jwt_service, None)
    app.dependency_overrides.pop(get_session, None)
    await app_engine.dispose()
    await admin.dispose()


@pytest.mark.parametrize(
    ("org", "own", "other"), [(ORG_A, "run-a", "run-b"), (ORG_B, "run-b", "run-a")]
)
async def test_each_organization_reads_only_its_own_run(
    client: httpx.AsyncClient, org: str, own: str, other: str
) -> None:
    listing = (await client.get("/api/v1/runs", headers=_as(org))).json()
    assert [r["run_id"] for r in listing["items"]] == [own]

    detail = await client.get(f"/api/v1/runs/{own}", headers=_as(org))
    assert detail.status_code == 200
    assert detail.json()["objective"] == f"objective of {own}"

    for route in CHILD_ROUTES:
        mine = await client.get(f"/api/v1/runs/{own}/{route}", headers=_as(org))
        assert mine.status_code == 200, (route, mine.text)
        assert other not in mine.text
        foreign = await client.get(f"/api/v1/runs/{other}/{route}", headers=_as(org))
        assert foreign.status_code == 404, (route, foreign.text)


async def test_a_foreign_run_reads_exactly_like_a_missing_one(
    client: httpx.AsyncClient,
) -> None:
    foreign = await client.get("/api/v1/runs/run-a", headers=_as(ORG_B))
    missing = await client.get("/api/v1/runs/no-such-run", headers=_as(ORG_B))
    assert (foreign.status_code, foreign.text) == (missing.status_code, missing.text)


async def test_forged_cursors_are_rejected_not_errors(
    client: httpx.AsyncClient,
) -> None:
    forged_event = base64.urlsafe_b64encode(
        json.dumps({"run_id": "run-a", "last_sequence": 2**70}).encode()
    ).decode()
    for url in (
        f"/api/v1/runs/run-a/event-history?cursor={forged_event}",
        "/api/v1/runs?cursor=not-a-cursor",
    ):
        response = await client.get(url, headers=_as(ORG_A))
        assert response.status_code == 400, (url, response.text)


async def test_evaluator_state_ignores_the_page_size(
    client: httpx.AsyncClient,
) -> None:
    one = (
        await client.get("/api/v1/runs/run-a/evaluations?limit=1", headers=_as(ORG_A))
    ).json()
    assert [s["status"] for s in one["evaluator_states"]] == ["failed"]


async def test_provenance_edge_precount_exact_under_postgres_rls(
    admin_url: str,
    client: httpx.AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sqlalchemy import update

    from src.core.claims import _provenance_loader, run_provenance
    from src.models.db.claim_support import AgentClaimSupport
    from src.models.db.evidence import AgentEvidence

    admin = create_async_engine(
        admin_url.replace("postgresql://", "postgresql+asyncpg://")
    )
    try:
        async with async_sessionmaker(admin, expire_on_commit=False)() as seed:
            await seed.execute(text("SET session_replication_role = replica"))
            await _seed_provenance_run(seed, ORG_A, "prov-rls-a")
            await _seed_provenance_run(
                seed,
                ORG_B,
                "prov-rls-b",
                upload_uri="uploaded-document://66666666-6666-6666-6666-666666666666",
            )
            # Bypass append-only triggers only for seeding unresolved JSON references.
            await seed.execute(
                update(AgentEvidence)
                .where(AgentEvidence.evidence_id == "prov-rls-a-ev-2")
                .values(
                    parent_evidence_ids=[
                        "prov-rls-a-ev-1",
                        "prov-rls-a-ev-1",
                        "prov-rls-a-ev-2",
                        "missing-parent-rls",
                        "prov-rls-b-ev-1",
                    ]
                )
            )
            await seed.execute(
                update(AgentClaimSupport)
                .where(AgentClaimSupport.claim_support_id == "prov-rls-a-cs-1")
                .values(
                    evidence_ids=[
                        "prov-rls-a-ev-1",
                        "prov-rls-a-ev-1",
                        "prov-rls-a-ev-2",
                        "missing-claim-ev-rls",
                        "prov-rls-b-ev-1",
                    ],
                    evidence_count=5,
                )
            )
            await seed.commit()
    finally:
        await admin.dispose()

    monkeypatch.setattr(run_provenance, "MAX_PROVENANCE_EDGES", 12)
    ok = await client.get("/api/v1/runs/prov-rls-a/provenance", headers=_as(ORG_A))
    assert ok.status_code == 200, ok.text
    assert "prov-rls-b" not in ok.text
    doc = ok.json()
    emitted = sum(
        len(doc.get(section, {}))
        for section in (
            "wasGeneratedBy",
            "wasDerivedFrom",
            "hadMember",
            "wasInfluencedBy",
            "wasAssociatedWith",
        )
    )
    assert emitted == 12

    called = False

    async def _fail_if_loaded(*args: object, **kwargs: object) -> list[object]:
        nonlocal called
        called = True
        raise AssertionError("SQL edge pre-count failed to short-circuit on Postgres")

    monkeypatch.setattr(run_provenance, "MAX_PROVENANCE_EDGES", 11)
    monkeypatch.setattr(_provenance_loader, "_load_latest_claims_sql", _fail_if_loaded)
    rejected = await client.get(
        "/api/v1/runs/prov-rls-a/provenance", headers=_as(ORG_A)
    )
    assert rejected.status_code == 413, rejected.text
    assert rejected.json()["error"]["details"]["counts"]["edges"] == 12
    assert not called


async def test_provenance_malformed_json_arrays_match_sql_edge_precount_under_postgres_rls(
    admin_url: str,
    client: httpx.AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from datetime import timedelta

    from sqlalchemy import update

    from src.core.claims import _provenance_loader, run_provenance
    from src.models.db.claim_support import AgentClaimSupport
    from src.models.db.evidence import AgentEvidence

    org_a = uuid.UUID(ORG_A)
    t0 = datetime(2026, 11, 1, tzinfo=UTC)
    admin = create_async_engine(
        admin_url.replace("postgresql://", "postgresql+asyncpg://")
    )
    try:
        async with async_sessionmaker(admin, expire_on_commit=False)() as seed:
            await seed.execute(text("SET session_replication_role = replica"))
            await _seed_provenance_run(
                seed,
                ORG_A,
                "prov-rls-mal",
                upload_uri="uploaded-document://77777777-7777-7777-7777-777777777777",
            )
            await seed.execute(
                update(AgentEvidence)
                .where(AgentEvidence.evidence_id == "prov-rls-mal-ev-2")
                .values(
                    parent_evidence_ids=[
                        "prov-rls-mal-ev-1",
                        {"nested": 1},
                        ["arr"],
                        123,
                        True,
                        None,
                        "prov-rls-mal-ev-1",
                    ]
                )
            )
            await seed.execute(
                update(AgentClaimSupport)
                .where(AgentClaimSupport.claim_support_id == "prov-rls-mal-cs-1")
                .values(
                    evidence_ids=[
                        "prov-rls-mal-ev-1",
                        {"nested": 2},
                        ["arr"],
                        456,
                        False,
                        None,
                        "prov-rls-mal-ev-2",
                    ],
                    evidence_count=7,
                )
            )
            seed.add_all(
                [
                    AgentEvidence(
                        evidence_id="prov-rls-mal-ev-dict",
                        run_id="prov-rls-mal",
                        task_id="prov-rls-mal-task",
                        organization_id=org_a,
                        source_type="search_result",
                        source_uri="https://papers.example.org/rls-mal-dict",
                        snapshot_artifact_id="prov-rls-mal-snap-2",
                        content_sha256="22" * 32,
                        locator="bytes:0-10",
                        locator_scheme="bytes",
                        locator_start=0,
                        locator_end=10,
                        trust="external_untrusted",
                        producer_kind="system",
                        parent_evidence_ids={"prov-rls-mal-ev-1": True},  # type: ignore[arg-type]
                        acquired_at=t0 + timedelta(seconds=40),
                    ),
                    AgentEvidence(
                        evidence_id="prov-rls-mal-ev-scalar",
                        run_id="prov-rls-mal",
                        task_id="prov-rls-mal-task",
                        organization_id=org_a,
                        source_type="search_result",
                        source_uri="https://papers.example.org/rls-mal-scalar",
                        snapshot_artifact_id="prov-rls-mal-snap-2",
                        content_sha256="22" * 32,
                        locator="bytes:11-20",
                        locator_scheme="bytes",
                        locator_start=11,
                        locator_end=20,
                        trust="external_untrusted",
                        producer_kind="system",
                        parent_evidence_ids=42,  # type: ignore[arg-type]
                        acquired_at=t0 + timedelta(seconds=41),
                    ),
                    AgentClaimSupport(
                        claim_support_id="prov-rls-mal-cs-dict",
                        run_id="prov-rls-mal",
                        artifact_id="prov-rls-mal-report-1",
                        claim_id="char:100-110",
                        organization_id=org_a,
                        claim_text="Dict claim",
                        status="supported",
                        evidence_ids={"prov-rls-mal-ev-1": True},  # type: ignore[arg-type]
                        evidence_count=1,
                        absent_evidence_reason=None,
                        evaluator_id="eval",
                        evaluator_version="1.0",
                        producer_kind="system",
                        explanation="ok",
                        evaluated_at=t0 + timedelta(minutes=3, seconds=10),
                        recorded_at=t0 + timedelta(minutes=3, seconds=10),
                    ),
                    AgentClaimSupport(
                        claim_support_id="prov-rls-mal-cs-scalar",
                        run_id="prov-rls-mal",
                        artifact_id="prov-rls-mal-report-1",
                        claim_id="char:111-120",
                        organization_id=org_a,
                        claim_text="Scalar claim",
                        status="supported",
                        evidence_ids=99,  # type: ignore[arg-type]
                        evidence_count=1,
                        absent_evidence_reason=None,
                        evaluator_id="eval",
                        evaluator_version="1.0",
                        producer_kind="system",
                        explanation="ok",
                        evaluated_at=t0 + timedelta(minutes=3, seconds=11),
                        recorded_at=t0 + timedelta(minutes=3, seconds=11),
                    ),
                ]
            )
            await seed.commit()
    finally:
        await admin.dispose()

    # Exact emitted edges: base 12 + 2 snapshot edges + 2 hadMember edges = 16.
    monkeypatch.setattr(run_provenance, "MAX_PROVENANCE_EDGES", 16)
    ok = await client.get("/api/v1/runs/prov-rls-mal/provenance", headers=_as(ORG_A))
    assert ok.status_code == 200, ok.text
    doc = ok.json()
    emitted = sum(
        len(doc.get(section, {}))
        for section in (
            "wasGeneratedBy",
            "wasDerivedFrom",
            "hadMember",
            "wasInfluencedBy",
            "wasAssociatedWith",
        )
    )
    assert emitted == 16

    called = False

    async def _fail_if_loaded(*args: object, **kwargs: object) -> list[object]:
        nonlocal called
        called = True
        raise AssertionError("SQL edge pre-count failed to short-circuit on Postgres")

    monkeypatch.setattr(run_provenance, "MAX_PROVENANCE_EDGES", 15)
    monkeypatch.setattr(_provenance_loader, "_load_latest_claims_sql", _fail_if_loaded)
    rejected = await client.get(
        "/api/v1/runs/prov-rls-mal/provenance", headers=_as(ORG_A)
    )
    assert rejected.status_code == 413, rejected.text
    assert rejected.json()["error"]["details"]["counts"]["edges"] == 16
    assert not called


async def test_provenance_service_preserves_caller_active_postgres_transaction_with_flushed_write(
    admin_url: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sqlalchemy import select
    from sqlalchemy.ext.asyncio import AsyncSession

    from src.api.services.run_read_service import RunNotFoundError, RunReadService
    from src.core.claims import run_provenance
    from src.core.claims._provenance_loader import ProvenanceTooLargeError
    from src.middleware.tenant_context import set_postgres_tenant_context
    from src.models.db.run_lifecycle import AgentRun
    from src.repositories.run_lifecycle_repository import RunLifecycleRepository

    admin = create_async_engine(
        admin_url.replace("postgresql://", "postgresql+asyncpg://")
    )
    try:
        async with async_sessionmaker(admin, expire_on_commit=False)() as seed:
            await seed.execute(text("SET session_replication_role = replica"))
            await _seed_provenance_run(
                seed,
                ORG_A,
                "prov-rls-caller-tx",
                upload_uri="uploaded-document://88888888-8888-8888-8888-888888888888",
            )
            await seed.commit()
    finally:
        await admin.dispose()

    app_engine = create_async_engine(_role_url(admin_url, "cerebro_app"))
    factory = async_sessionmaker(app_engine, expire_on_commit=False)
    org_a_uuid = uuid.UUID(ORG_A)
    t0 = datetime(2026, 11, 5, tzinfo=UTC)
    try:
        # Case A: Caller flushes a write in an active REPEATABLE READ PostgreSQL
        # transaction, then calls RunReadService.provenance() — transaction, write,
        # and flushed run visibility must survive on the same connection.
        async with factory() as sess:
            await sess.connection(
                execution_options={"isolation_level": "REPEATABLE READ"}
            )
            await set_postgres_tenant_context(sess, ORG_A)
            sess.add(
                AgentRun(
                    run_id="prov-rls-flushed-keep",
                    tenant_id=ORG_A,
                    organization_id=org_a_uuid,
                    workflow_definition_id="wf.caller",
                    workflow_definition_version="1.0",
                    routing_policy_id="rp.caller",
                    routing_policy_version="1.0",
                    idempotency_key="prov-rls-flushed-keep",
                    requested_by="caller-user",
                    status="running",
                    created_at=t0,
                    updated_at=t0,
                )
            )
            await sess.flush()
            assert sess.in_transaction()

            doc = await RunReadService(sess, ORG_A).provenance("prov-rls-caller-tx")
            assert (
                doc["activity"]["cerebro:run.prov-rls-caller-tx"]["cerebro:run_id"]
                == "prov-rls-caller-tx"
            )
            flushed_doc = await RunReadService(sess, ORG_A).provenance(
                "prov-rls-flushed-keep"
            )
            assert (
                flushed_doc["activity"]["cerebro:run.prov-rls-flushed-keep"][
                    "cerebro:run_id"
                ]
                == "prov-rls-flushed-keep"
            )
            assert sess.in_transaction(), (
                "RunReadService.provenance rolled back caller's active PG transaction"
            )
            await sess.commit()

        async with factory() as verify_db:
            await set_postgres_tenant_context(verify_db, ORG_A)
            persisted = (
                await verify_db.execute(
                    select(AgentRun.run_id).where(
                        AgentRun.run_id == "prov-rls-flushed-keep"
                    )
                )
            ).scalar_one_or_none()
            assert persisted == "prov-rls-flushed-keep", (
                "Flushed write was lost because RunReadService.provenance rolled back caller tx"
            )

        # Case B: Missing-run and oversized errors inside caller active transaction
        # still preserve caller's flushed write when caller catches the error.
        async with factory() as sess:
            await sess.connection(
                execution_options={"isolation_level": "REPEATABLE READ"}
            )
            await set_postgres_tenant_context(sess, ORG_A)
            sess.add(
                AgentRun(
                    run_id="prov-rls-flushed-after-err",
                    tenant_id=ORG_A,
                    organization_id=org_a_uuid,
                    workflow_definition_id="wf.caller",
                    workflow_definition_version="1.0",
                    routing_policy_id="rp.caller",
                    routing_policy_version="1.0",
                    idempotency_key="prov-rls-flushed-after-err",
                    requested_by="caller-user",
                    status="running",
                    created_at=t0,
                    updated_at=t0,
                )
            )
            await sess.flush()
            service = RunReadService(sess, ORG_A)
            with pytest.raises(RunNotFoundError):
                await service.provenance("prov-rls-no-such-run")
            assert sess.in_transaction()
            monkeypatch.setattr(run_provenance, "MAX_PROVENANCE_NODES", 1)
            try:
                with pytest.raises(ProvenanceTooLargeError):
                    await service.provenance("prov-rls-caller-tx")
            finally:
                monkeypatch.undo()
            assert sess.in_transaction()
            await sess.commit()

        async with factory() as verify_db:
            await set_postgres_tenant_context(verify_db, ORG_A)
            persisted_err = (
                await verify_db.execute(
                    select(AgentRun.run_id).where(
                        AgentRun.run_id == "prov-rls-flushed-after-err"
                    )
                )
            ).scalar_one_or_none()
            assert persisted_err == "prov-rls-flushed-after-err"

        # Case C: Fresh AsyncSession(bind=conn) inside outer REPEATABLE READ tx.
        async with app_engine.connect() as conn:
            await conn.execution_options(isolation_level="REPEATABLE READ")
            async with conn.begin():
                await conn.execute(
                    text("SELECT set_config('app.current_org_id', :org_id, true)"),
                    {"org_id": ORG_A},
                )
                async with AsyncSession(bind=conn, expire_on_commit=False) as sess:
                    sess.add(
                        AgentRun(
                            run_id="prov-rls-outer-conn",
                            tenant_id=ORG_A,
                            organization_id=org_a_uuid,
                            workflow_definition_id="wf.caller",
                            workflow_definition_version="1.0",
                            routing_policy_id="rp.caller",
                            routing_policy_version="1.0",
                            idempotency_key="prov-rls-outer-conn",
                            requested_by="caller-user",
                            status="running",
                            created_at=t0,
                            updated_at=t0,
                        )
                    )
                    await sess.flush()
                    doc = await RunReadService(sess, ORG_A).provenance(
                        "prov-rls-caller-tx"
                    )
                    assert (
                        doc["activity"]["cerebro:run.prov-rls-caller-tx"][
                            "cerebro:run_id"
                        ]
                        == "prov-rls-caller-tx"
                    )
                    outer_flushed = await RunReadService(sess, ORG_A).provenance(
                        "prov-rls-outer-conn"
                    )
                    assert (
                        outer_flushed["activity"]["cerebro:run.prov-rls-outer-conn"][
                            "cerebro:run_id"
                        ]
                        == "prov-rls-outer-conn"
                    )
                    assert conn.in_transaction()

        async with factory() as verify_db:
            await set_postgres_tenant_context(verify_db, ORG_A)
            persisted_outer = (
                await verify_db.execute(
                    select(AgentRun.run_id).where(
                        AgentRun.run_id == "prov-rls-outer-conn"
                    )
                )
            ).scalar_one_or_none()
            assert persisted_outer == "prov-rls-outer-conn"

        # Case D: Clean tenant_session(factory, ORG_A) (not in_transaction) opens
        # REPEATABLE READ with its after_begin RLS tenant context applied.
        from src.models.db.session import tenant_session

        observed: list[tuple[str, str | None]] = []
        orig_get_run = RunLifecycleRepository.get_run

        async def _inspect_get_run(
            self: RunLifecycleRepository,
            run_id: str,
            *,
            organization_id: object = None,
        ) -> object:
            iso = (
                await self.session.execute(text("SHOW transaction_isolation"))
            ).scalar_one()
            org_setting = (
                await self.session.execute(
                    text("SELECT current_setting('app.current_org_id', true)")
                )
            ).scalar_one()
            observed.append((str(iso), org_setting))
            return await orig_get_run(
                self,
                run_id,
                organization_id=organization_id,  # type: ignore[arg-type]
            )

        monkeypatch.setattr(RunLifecycleRepository, "get_run", _inspect_get_run)
        async with tenant_session(factory, ORG_A) as clean_sess:
            assert not clean_sess.in_transaction()
            doc = await RunReadService(clean_sess, ORG_A).provenance(
                "prov-rls-caller-tx"
            )
            assert (
                doc["activity"]["cerebro:run.prov-rls-caller-tx"]["cerebro:run_id"]
                == "prov-rls-caller-tx"
            )
        assert observed == [("repeatable read", ORG_A)]
    finally:
        await app_engine.dispose()


async def test_provenance_route_uses_repeatable_read_and_rls_snapshot_on_postgres(
    admin_url: str,
    client: httpx.AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sqlalchemy import update

    from src.models.db.run_lifecycle import AgentRun, AgentRunTask
    from src.repositories.run_lifecycle_repository import RunLifecycleRepository

    admin = create_async_engine(
        admin_url.replace("postgresql://", "postgresql+asyncpg://")
    )
    try:
        async with async_sessionmaker(admin, expire_on_commit=False)() as seed:
            await seed.execute(text("SET session_replication_role = replica"))
            await _seed_provenance_run(
                seed,
                ORG_A,
                "prov-rls-rr",
                upload_uri="uploaded-document://99999999-9999-9999-9999-999999999999",
            )
            await seed.execute(
                update(AgentRun)
                .where(AgentRun.run_id == "prov-rls-rr")
                .values(status="running")
            )
            await seed.execute(
                update(AgentRunTask)
                .where(AgentRunTask.run_id == "prov-rls-rr")
                .values(assigned_worker_type=None)
            )
            await seed.commit()

        observed: list[tuple[str, str | None]] = []
        committed_concurrent = False
        orig_get_run = RunLifecycleRepository.get_run

        async def _probe_and_mutate_get_run(
            self: RunLifecycleRepository,
            run_id: str,
            *,
            organization_id: object = None,
        ) -> object:
            nonlocal committed_concurrent
            run = await orig_get_run(
                self,
                run_id,
                organization_id=organization_id,  # type: ignore[arg-type]
            )
            iso = (
                await self.session.execute(text("SHOW transaction_isolation"))
            ).scalar_one()
            org_setting = (
                await self.session.execute(
                    text("SELECT current_setting('app.current_org_id', true)")
                )
            ).scalar_one()
            observed.append((str(iso), org_setting))
            if not committed_concurrent and run_id == "prov-rls-rr":
                committed_concurrent = True
                async with async_sessionmaker(admin, expire_on_commit=False)() as w:
                    await w.execute(
                        update(AgentRun)
                        .where(AgentRun.run_id == "prov-rls-rr")
                        .values(status="succeeded")
                    )
                    await w.execute(
                        update(AgentRunTask)
                        .where(AgentRunTask.run_id == "prov-rls-rr")
                        .values(assigned_worker_type="post_snapshot_worker")
                    )
                    await w.commit()
            return run

        monkeypatch.setattr(
            RunLifecycleRepository, "get_run", _probe_and_mutate_get_run
        )
        first = await client.get(
            "/api/v1/runs/prov-rls-rr/provenance", headers=_as(ORG_A)
        )
        assert first.status_code == 200, first.text
        assert observed == [("repeatable read", ORG_A)]
        first_doc = first.json()
        assert (
            first_doc["activity"]["cerebro:run.prov-rls-rr"]["cerebro:status"]
            == "running"
        )
        assert "agent" not in first_doc

        monkeypatch.setattr(RunLifecycleRepository, "get_run", orig_get_run)
        second = await client.get(
            "/api/v1/runs/prov-rls-rr/provenance", headers=_as(ORG_A)
        )
        assert second.status_code == 200, second.text
        second_doc = second.json()
        assert (
            second_doc["activity"]["cerebro:run.prov-rls-rr"]["cerebro:status"]
            == "succeeded"
        )
        assert set(second_doc["agent"]) == {
            "cerebro:agent.raw.post_5fsnapshot_5fworker"
        }

        foreign = await client.get(
            "/api/v1/runs/prov-rls-rr/provenance", headers=_as(ORG_B)
        )
        assert foreign.status_code == 404
    finally:
        await admin.dispose()


async def test_provenance_hydrates_fresh_snapshot_without_clobbering_caller_identity_map_on_postgres(
    admin_url: str,
) -> None:
    from sqlalchemy import select, update

    from src.api.services.run_read_service import RunReadService
    from src.core.claims import run_provenance
    from src.models.db.run_lifecycle import AgentRun, AgentRunTask

    admin = create_async_engine(
        admin_url.replace("postgresql://", "postgresql+asyncpg://")
    )
    try:
        async with async_sessionmaker(admin, expire_on_commit=False)() as seed:
            await seed.execute(text("SET session_replication_role = replica"))
            await _seed_provenance_run(
                seed,
                ORG_A,
                "prov-rls-stale",
                upload_uri="uploaded-document://aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa",
            )
            await seed.execute(
                update(AgentRun)
                .where(AgentRun.run_id == "prov-rls-stale")
                .values(status="running")
            )
            await seed.execute(
                update(AgentRunTask)
                .where(AgentRunTask.run_id == "prov-rls-stale")
                .values(assigned_worker_type=None)
            )
            await seed.commit()
    finally:
        await admin.dispose()

    from src.models.db.session import tenant_session

    app_engine = create_async_engine(_role_url(admin_url, "cerebro_app"))
    factory = async_sessionmaker(app_engine, expire_on_commit=False)
    try:
        async with tenant_session(factory, ORG_A) as sess:
            cached_run = (
                await sess.execute(
                    select(AgentRun).where(AgentRun.run_id == "prov-rls-stale")
                )
            ).scalar_one()
            cached_task = (
                await sess.execute(
                    select(AgentRunTask).where(AgentRunTask.run_id == "prov-rls-stale")
                )
            ).scalar_one()
            await sess.commit()
            assert cached_run.status == "running"
            assert cached_task.assigned_worker_type is None

            async with tenant_session(factory, ORG_A) as sess2:
                await sess2.execute(
                    update(AgentRun)
                    .where(AgentRun.run_id == "prov-rls-stale")
                    .values(status="succeeded")
                )
                await sess2.execute(
                    update(AgentRunTask)
                    .where(AgentRunTask.run_id == "prov-rls-stale")
                    .values(assigned_worker_type="pg_fresh_worker")
                )
                await sess2.commit()

            doc = await RunReadService(sess, ORG_A).provenance("prov-rls-stale")
            assert (
                doc["activity"]["cerebro:run.prov-rls-stale"]["cerebro:status"]
                == "succeeded"
            )
            assert set(doc["agent"]) == {"cerebro:agent.raw.pg_5ffresh_5fworker"}
            assert cached_run in sess
            assert cached_task in sess
            assert cached_run.status == "running"
            assert cached_task.assigned_worker_type is None

            records = await run_provenance.load_run_provenance_records(
                sess,
                run_id="prov-rls-stale",
                organization_id=ORG_A,
                max_nodes=14,
                max_edges=12,
            )
            assert records is not None
            assert records.run is not cached_run
            assert records.run.status == "succeeded"
            assert [t.assigned_worker_type for t in records.tasks] == [
                "pg_fresh_worker"
            ]
    finally:
        await app_engine.dispose()


async def test_provenance_direct_service_in_caller_read_committed_tx_does_not_mix_concurrent_commit_on_postgres(
    admin_url: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from datetime import UTC, datetime

    from sqlalchemy import select, update
    from sqlalchemy.ext.asyncio import AsyncSession

    from src.api.services.run_read_service import RunNotFoundError, RunReadService
    from src.middleware.tenant_context import set_postgres_tenant_context
    from src.models.db.run_lifecycle import AgentRun, AgentRunTask
    from src.repositories.run_lifecycle_repository import RunLifecycleRepository

    admin = create_async_engine(
        admin_url.replace("postgresql://", "postgresql+asyncpg://")
    )
    try:
        async with async_sessionmaker(admin, expire_on_commit=False)() as seed:
            await seed.execute(text("SET session_replication_role = replica"))
            for run_id, upload_uuid in (
                ("prov-rls-rc-direct", "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb"),
                ("prov-rls-rc-outer", "cccccccc-cccc-cccc-cccc-cccccccccccc"),
            ):
                await _seed_provenance_run(
                    seed,
                    ORG_A,
                    run_id,
                    upload_uri=f"uploaded-document://{upload_uuid}",
                )
                await seed.execute(
                    update(AgentRun)
                    .where(AgentRun.run_id == run_id)
                    .values(status="running")
                )
                await seed.execute(
                    update(AgentRunTask)
                    .where(AgentRunTask.run_id == run_id)
                    .values(assigned_worker_type=None)
                )
            await seed.commit()

        app_engine = create_async_engine(_role_url(admin_url, "cerebro_app"))
        factory = async_sessionmaker(app_engine, expire_on_commit=False)
        org_a_uuid = uuid.UUID(ORG_A)
        t0 = datetime(2026, 11, 5, tzinfo=UTC)
        try:
            orig_get_run = RunLifecycleRepository.get_run
            observed: list[tuple[str, str, str | None]] = []
            mutated_runs: set[str] = set()

            async def _probe_and_concurrently_commit(
                self: RunLifecycleRepository,
                run_id: str,
                *,
                organization_id: object = None,
            ) -> object:
                run = await orig_get_run(
                    self,
                    run_id,
                    organization_id=organization_id,  # type: ignore[arg-type]
                )
                iso = (
                    await self.session.execute(text("SHOW transaction_isolation"))
                ).scalar_one()
                org_setting = (
                    await self.session.execute(
                        text("SELECT current_setting('app.current_org_id', true)")
                    )
                ).scalar_one()
                observed.append((run_id, str(iso), org_setting))
                if run_id in {"prov-rls-rc-direct", "prov-rls-rc-outer"} and (
                    run_id not in mutated_runs
                ):
                    mutated_runs.add(run_id)
                    async with async_sessionmaker(admin, expire_on_commit=False)() as w:
                        await w.execute(
                            update(AgentRun)
                            .where(AgentRun.run_id == run_id)
                            .values(status="succeeded")
                        )
                        await w.execute(
                            update(AgentRunTask)
                            .where(AgentRunTask.run_id == run_id)
                            .values(assigned_worker_type="rc_post_commit_worker")
                        )
                        await w.commit()
                return run

            monkeypatch.setattr(
                RunLifecycleRepository, "get_run", _probe_and_concurrently_commit
            )

            from src.core.claims._provenance_loader import (
                ProvenanceSnapshotIsolationError,
            )

            # Case 1: Direct service in caller-owned active PG READ COMMITTED session
            # with a flushed write must FAIL CLOSED (never silently mix snapshots or
            # open an independent session) while preserving the caller tx and write.
            async with factory() as sess:
                await set_postgres_tenant_context(sess, ORG_A)
                caller_iso = (
                    await sess.execute(text("SHOW transaction_isolation"))
                ).scalar_one()
                assert str(caller_iso) == "read committed"
                sess.add(
                    AgentRun(
                        run_id="prov-rls-rc-flushed-keep",
                        tenant_id=ORG_A,
                        organization_id=org_a_uuid,
                        workflow_definition_id="wf.caller",
                        workflow_definition_version="1.0",
                        routing_policy_id="rp.caller",
                        routing_policy_version="1.0",
                        idempotency_key="prov-rls-rc-flushed-keep",
                        requested_by="caller-user",
                        status="running",
                        created_at=t0,
                        updated_at=t0,
                    )
                )
                await sess.flush()
                assert sess.in_transaction()

                with pytest.raises(ProvenanceSnapshotIsolationError):
                    await RunReadService(sess, ORG_A).provenance("prov-rls-rc-direct")
                assert sess.in_transaction()
                assert (
                    str(
                        (
                            await sess.execute(text("SHOW transaction_isolation"))
                        ).scalar_one()
                    )
                    == "read committed"
                )
                await sess.commit()

            assert observed == []

            async with factory() as verify_db:
                await set_postgres_tenant_context(verify_db, ORG_A)
                persisted = (
                    await verify_db.execute(
                        select(AgentRun.run_id).where(
                            AgentRun.run_id == "prov-rls-rc-flushed-keep"
                        )
                    )
                ).scalar_one_or_none()
                assert persisted == "prov-rls-rc-flushed-keep"

            # Case 2: Caller-owned outer app_engine.begin() (READ COMMITTED) +
            # AsyncSession(bind=conn) also fails closed while preserving outer tx/write.
            async with app_engine.begin() as conn:
                await conn.execute(
                    text("SELECT set_config('app.current_org_id', :org_id, true)"),
                    {"org_id": ORG_A},
                )
                async with AsyncSession(bind=conn, expire_on_commit=False) as sess:
                    sess.add(
                        AgentRun(
                            run_id="prov-rls-rc-outer-keep",
                            tenant_id=ORG_A,
                            organization_id=org_a_uuid,
                            workflow_definition_id="wf.caller",
                            workflow_definition_version="1.0",
                            routing_policy_id="rp.caller",
                            routing_policy_version="1.0",
                            idempotency_key="prov-rls-rc-outer-keep",
                            requested_by="caller-user",
                            status="running",
                            created_at=t0,
                            updated_at=t0,
                        )
                    )
                    await sess.flush()
                    with pytest.raises(ProvenanceSnapshotIsolationError):
                        await RunReadService(sess, ORG_A).provenance(
                            "prov-rls-rc-outer"
                        )
                    assert conn.in_transaction()

            assert observed == []

            async with factory() as verify_db:
                await set_postgres_tenant_context(verify_db, ORG_A)
                persisted_outer = (
                    await verify_db.execute(
                        select(AgentRun.run_id).where(
                            AgentRun.run_id == "prov-rls-rc-outer-keep"
                        )
                    )
                ).scalar_one_or_none()
                assert persisted_outer == "prov-rls-rc-outer-keep"

            # Case 3: Caller-owned active REPEATABLE READ session and outer connection
            # read one consistent snapshot on the SAME connection without mixing a
            # concurrent commit from another session.
            async with factory() as rr_sess:
                await rr_sess.connection(
                    execution_options={"isolation_level": "REPEATABLE READ"}
                )
                await set_postgres_tenant_context(rr_sess, ORG_A)
                doc = await RunReadService(rr_sess, ORG_A).provenance(
                    "prov-rls-rc-direct"
                )
                assert (
                    doc["activity"]["cerebro:run.prov-rls-rc-direct"]["cerebro:status"]
                    == "running"
                )
                assert "agent" not in doc

            assert ("prov-rls-rc-direct", "repeatable read", ORG_A) in observed

            async with app_engine.connect() as conn:
                await conn.execution_options(isolation_level="REPEATABLE READ")
                async with conn.begin():
                    await conn.execute(
                        text("SELECT set_config('app.current_org_id', :org_id, true)"),
                        {"org_id": ORG_A},
                    )
                    async with AsyncSession(bind=conn, expire_on_commit=False) as sess:
                        doc_outer = await RunReadService(sess, ORG_A).provenance(
                            "prov-rls-rc-outer"
                        )
                        assert (
                            doc_outer["activity"]["cerebro:run.prov-rls-rc-outer"][
                                "cerebro:status"
                            ]
                            == "running"
                        )
                        assert "agent" not in doc_outer

            assert ("prov-rls-rc-outer", "repeatable read", ORG_A) in observed

            # Subsequent clean tenant_session call sees the committed post-snapshot
            # state consistently, and RLS still hides the run from ORG_B.
            from src.models.db.session import tenant_session

            monkeypatch.setattr(RunLifecycleRepository, "get_run", orig_get_run)
            async with tenant_session(factory, ORG_A) as after_sess:
                doc_after = await RunReadService(after_sess, ORG_A).provenance(
                    "prov-rls-rc-direct"
                )
                assert (
                    doc_after["activity"]["cerebro:run.prov-rls-rc-direct"][
                        "cerebro:status"
                    ]
                    == "succeeded"
                )
                assert set(doc_after["agent"]) == {
                    "cerebro:agent.raw.rc_5fpost_5fcommit_5fworker"
                }

            async with tenant_session(factory, ORG_B) as foreign_sess:
                with pytest.raises(RunNotFoundError):
                    await RunReadService(foreign_sess, ORG_B).provenance(
                        "prov-rls-rc-direct"
                    )
        finally:
            await app_engine.dispose()
    finally:
        await admin.dispose()


async def test_provenance_direct_service_pg_same_connection_rls_uncommitted_writes_and_pool_limits(
    admin_url: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio
    from datetime import UTC, datetime

    from sqlalchemy import select, update

    from src.api.services.run_read_service import (
        RunNotFoundError,
        RunReadService,
    )
    from src.core.claims._provenance_loader import ProvenanceSnapshotIsolationError
    from src.middleware.tenant_context import set_postgres_tenant_context
    from src.models.db.run_lifecycle import AgentRun, AgentRunTask
    from src.models.db.session import tenant_session

    admin = create_async_engine(
        admin_url.replace("postgresql://", "postgresql+asyncpg://")
    )
    org_a_uuid = uuid.UUID(ORG_A)
    t0 = datetime(2026, 11, 6, tzinfo=UTC)
    try:
        async with async_sessionmaker(admin, expire_on_commit=False)() as seed:
            await seed.execute(text("SET session_replication_role = replica"))
            await _seed_provenance_run(
                seed,
                ORG_A,
                "prov-rls-sameconn-a",
                upload_uri="uploaded-document://dddddddd-dddd-dddd-dddd-dddddddddddd",
            )
            await _seed_provenance_run(
                seed,
                ORG_B,
                "prov-rls-sameconn-b",
                upload_uri="uploaded-document://eeeeeeee-eeee-eeee-eeee-eeeeeeeeeeee",
            )
            await seed.execute(
                update(AgentRun)
                .where(AgentRun.run_id == "prov-rls-sameconn-a")
                .values(status="running")
            )
            await seed.execute(
                update(AgentRunTask)
                .where(AgentRunTask.run_id == "prov-rls-sameconn-a")
                .values(assigned_worker_type=None)
            )
            await seed.commit()

        # 1) HIGH: Caller RLS scoped to ORG_A must NEVER switch to ORG_B.
        app_engine = create_async_engine(_role_url(admin_url, "cerebro_app"))
        factory = async_sessionmaker(app_engine, expire_on_commit=False)
        try:
            # 1a) Active READ COMMITTED session RLS-scoped to ORG_A -> fails closed,
            # RLS stays ORG_A, never reads ORG_B's run.
            async with factory() as sess:
                await set_postgres_tenant_context(sess, ORG_A)
                with pytest.raises(ProvenanceSnapshotIsolationError):
                    await RunReadService(sess, ORG_B).provenance("prov-rls-sameconn-b")
                current_org = (
                    await sess.execute(
                        text("SELECT current_setting('app.current_org_id', true)")
                    )
                ).scalar_one()
                assert current_org == ORG_A
                assert sess.in_transaction()

            # 1b) Active REPEATABLE READ session RLS-scoped to ORG_A -> raises
            # RunNotFoundError (never reads ORG_B's run), RLS stays ORG_A.
            async with factory() as sess:
                await sess.connection(
                    execution_options={"isolation_level": "REPEATABLE READ"}
                )
                await set_postgres_tenant_context(sess, ORG_A)
                with pytest.raises(RunNotFoundError):
                    await RunReadService(sess, ORG_B).provenance("prov-rls-sameconn-b")
                current_org = (
                    await sess.execute(
                        text("SELECT current_setting('app.current_org_id', true)")
                    )
                ).scalar_one()
                assert current_org == ORG_A

            # 1c) Clean tenant_session(ORG_A) (not yet in_transaction, after_begin sets ORG_A)
            # must NOT overwrite ORG_A with ORG_B.
            async with tenant_session(factory, ORG_A) as sess:
                assert not sess.in_transaction()
                with pytest.raises(RunNotFoundError):
                    await RunReadService(sess, ORG_B).provenance("prov-rls-sameconn-b")
                current_org = (
                    await sess.execute(
                        text("SELECT current_setting('app.current_org_id', true)")
                    )
                ).scalar_one()
                assert current_org == ORG_A

            # 2) MEDIUM: Same-connection REPEATABLE READ sees caller's flushed
            # uncommitted new run AND flushed uncommitted status/worker update while
            # remaining isolated from concurrent commits.
            async with factory() as sess:
                await sess.connection(
                    execution_options={"isolation_level": "REPEATABLE READ"}
                )
                await set_postgres_tenant_context(sess, ORG_A)
                sess.add(
                    AgentRun(
                        run_id="prov-rls-uncommitted-new",
                        tenant_id=ORG_A,
                        organization_id=org_a_uuid,
                        workflow_definition_id="wf.uncommitted",
                        workflow_definition_version="1.0",
                        routing_policy_id="rp.uncommitted",
                        routing_policy_version="1.0",
                        idempotency_key="prov-rls-uncommitted-new",
                        requested_by="caller-user",
                        status="running",
                        created_at=t0,
                        updated_at=t0,
                    )
                )
                await sess.execute(
                    update(AgentRun)
                    .where(AgentRun.run_id == "prov-rls-sameconn-a")
                    .values(status="succeeded")
                )
                await sess.execute(
                    update(AgentRunTask)
                    .where(AgentRunTask.run_id == "prov-rls-sameconn-a")
                    .values(assigned_worker_type="flushed_same_tx_worker")
                )
                await sess.flush()

                doc_new = await RunReadService(sess, ORG_A).provenance(
                    "prov-rls-uncommitted-new"
                )
                assert (
                    doc_new["activity"]["cerebro:run.prov-rls-uncommitted-new"][
                        "cerebro:run_id"
                    ]
                    == "prov-rls-uncommitted-new"
                )

                doc_upd = await RunReadService(sess, ORG_A).provenance(
                    "prov-rls-sameconn-a"
                )
                assert (
                    doc_upd["activity"]["cerebro:run.prov-rls-sameconn-a"][
                        "cerebro:status"
                    ]
                    == "succeeded"
                )
                assert set(doc_upd["agent"]) == {
                    "cerebro:agent.raw.flushed_5fsame_5ftx_5fworker"
                }
                await sess.rollback()
        finally:
            await app_engine.dispose()

        # 3) MEDIUM: Pool capacity 1 fails closed on active READ COMMITTED (never
        # silently falls back to mixed READ COMMITTED snapshots), preserves caller tx
        # and flushed writes, and succeeds on clean / REPEATABLE READ paths.
        pool1_engine = create_async_engine(
            _role_url(admin_url, "cerebro_app"),
            pool_size=1,
            max_overflow=0,
            pool_timeout=2,
        )
        pool1_factory = async_sessionmaker(pool1_engine, expire_on_commit=False)
        try:
            async with pool1_factory() as sess:
                await set_postgres_tenant_context(sess, ORG_A)
                sess.add(
                    AgentRun(
                        run_id="prov-rls-pool1-keep",
                        tenant_id=ORG_A,
                        organization_id=org_a_uuid,
                        workflow_definition_id="wf.pool1",
                        workflow_definition_version="1.0",
                        routing_policy_id="rp.pool1",
                        routing_policy_version="1.0",
                        idempotency_key="prov-rls-pool1-keep",
                        requested_by="caller-user",
                        status="running",
                        created_at=t0,
                        updated_at=t0,
                    )
                )
                await sess.flush()
                with pytest.raises(ProvenanceSnapshotIsolationError):
                    await RunReadService(sess, ORG_A).provenance("prov-rls-sameconn-a")
                assert sess.in_transaction()
                await sess.commit()

            async with pool1_factory() as verify_db:
                await set_postgres_tenant_context(verify_db, ORG_A)
                kept = (
                    await verify_db.execute(
                        select(AgentRun.run_id).where(
                            AgentRun.run_id == "prov-rls-pool1-keep"
                        )
                    )
                ).scalar_one_or_none()
                assert kept == "prov-rls-pool1-keep"

            # Clean tenant_session works at pool capacity 1 in REPEATABLE READ.
            async with tenant_session(pool1_factory, ORG_A) as clean_sess:
                doc_p1 = await RunReadService(clean_sess, ORG_A).provenance(
                    "prov-rls-sameconn-a"
                )
                assert (
                    doc_p1["activity"]["cerebro:run.prov-rls-sameconn-a"][
                        "cerebro:status"
                    ]
                    == "running"
                )
        finally:
            await pool1_engine.dispose()

        # 4) MEDIUM: Two concurrent callers at pool capacity 2 never deadlock.
        pool2_engine = create_async_engine(
            _role_url(admin_url, "cerebro_app"),
            pool_size=2,
            max_overflow=0,
            pool_timeout=2,
        )
        pool2_factory = async_sessionmaker(pool2_engine, expire_on_commit=False)
        try:
            # 4a) Two concurrent active READ COMMITTED callers holding both slots
            # both fail closed immediately without deadlocking and preserve writes.
            rc_ready = asyncio.Event()
            rc_entered = 0

            async def _rc_caller(write_id: str) -> None:
                nonlocal rc_entered
                async with pool2_factory() as sess:
                    await set_postgres_tenant_context(sess, ORG_A)
                    sess.add(
                        AgentRun(
                            run_id=write_id,
                            tenant_id=ORG_A,
                            organization_id=org_a_uuid,
                            workflow_definition_id="wf.pool2",
                            workflow_definition_version="1.0",
                            routing_policy_id="rp.pool2",
                            routing_policy_version="1.0",
                            idempotency_key=write_id,
                            requested_by="caller-user",
                            status="running",
                            created_at=t0,
                            updated_at=t0,
                        )
                    )
                    await sess.flush()
                    rc_entered += 1
                    if rc_entered == 2:
                        rc_ready.set()
                    await rc_ready.wait()
                    with pytest.raises(ProvenanceSnapshotIsolationError):
                        await RunReadService(sess, ORG_A).provenance(
                            "prov-rls-sameconn-a"
                        )
                    assert sess.in_transaction()
                    await sess.commit()

            await asyncio.wait_for(
                asyncio.gather(
                    _rc_caller("prov-rls-pool2-rc-1"),
                    _rc_caller("prov-rls-pool2-rc-2"),
                ),
                timeout=10,
            )

            # 4b) Two concurrent active REPEATABLE READ callers holding both slots
            # both succeed concurrently without deadlocking.
            rr_ready = asyncio.Event()
            rr_entered = 0

            async def _rr_caller() -> dict[str, object]:
                nonlocal rr_entered
                async with pool2_factory() as sess:
                    await sess.connection(
                        execution_options={"isolation_level": "REPEATABLE READ"}
                    )
                    await set_postgres_tenant_context(sess, ORG_A)
                    rr_entered += 1
                    if rr_entered == 2:
                        rr_ready.set()
                    await rr_ready.wait()
                    return await RunReadService(sess, ORG_A).provenance(
                        "prov-rls-sameconn-a"
                    )

            docs = await asyncio.wait_for(
                asyncio.gather(_rr_caller(), _rr_caller()),
                timeout=10,
            )
            assert len(docs) == 2
            for doc in docs:
                assert (
                    doc["activity"]["cerebro:run.prov-rls-sameconn-a"]["cerebro:run_id"]
                    == "prov-rls-sameconn-a"
                )
        finally:
            await pool2_engine.dispose()
    finally:
        await admin.dispose()


async def test_provenance_unscoped_tenant_session_stays_deny_all_and_direct_loader_rejects_read_committed_on_postgres(
    admin_url: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from datetime import UTC, datetime

    from sqlalchemy import select
    from sqlalchemy.ext.asyncio import AsyncSession

    from src.api.services.run_read_service import (
        RunNotFoundError,
        RunReadService,
    )
    from src.core.claims._provenance_loader import ProvenanceSnapshotIsolationError
    from src.core.claims.run_provenance import load_run_provenance_records
    from src.middleware.tenant_context import set_postgres_tenant_context
    from src.models.db.run_lifecycle import AgentRun
    from src.models.db.session import tenant_session
    from src.repositories.run_lifecycle_repository import RunLifecycleRepository

    admin = create_async_engine(
        admin_url.replace("postgresql://", "postgresql+asyncpg://")
    )
    org_a_uuid = uuid.UUID(ORG_A)
    t0 = datetime(2026, 11, 7, tzinfo=UTC)
    try:
        async with async_sessionmaker(admin, expire_on_commit=False)() as seed:
            await seed.execute(text("SET session_replication_role = replica"))
            await _seed_provenance_run(
                seed,
                ORG_A,
                "prov-rls-unscoped-a",
                upload_uri="uploaded-document://abababab-abab-abab-abab-abababababab",
            )
            await _seed_provenance_run(
                seed,
                ORG_B,
                "prov-rls-unscoped-b",
                upload_uri="uploaded-document://cdcdcdcd-cdcd-cdcd-cdcd-cdcdcdcdcdcd",
            )
            await seed.commit()

        app_engine = create_async_engine(_role_url(admin_url, "cerebro_app"))
        factory = async_sessionmaker(app_engine, expire_on_commit=False)
        try:
            # 1) HIGH: Explicit deny-all tenant_session(factory, None) must NEVER
            # install ORG_B on the session and must admit zero ORG_B rows.
            async with tenant_session(factory, None) as deny_sess:
                assert not deny_sess.in_transaction()
                with pytest.raises(RunNotFoundError):
                    await RunReadService(deny_sess, ORG_B).provenance(
                        "prov-rls-unscoped-b"
                    )
                current_org = (
                    await deny_sess.execute(
                        text("SELECT current_setting('app.current_org_id', true)")
                    )
                ).scalar_one_or_none()
                assert not (current_org or "").strip(), (
                    f"tenant_session(factory, None) leaked org context: {current_org!r}"
                )

            # Raw unscoped factory() session also remains deny-all and installs nothing.
            async with factory() as raw_sess:
                with pytest.raises(RunNotFoundError):
                    await RunReadService(raw_sess, ORG_B).provenance(
                        "prov-rls-unscoped-b"
                    )
                current_org = (
                    await raw_sess.execute(
                        text("SELECT current_setting('app.current_org_id', true)")
                    )
                ).scalar_one_or_none()
                assert not (current_org or "").strip()

            # Direct load_run_provenance_records on tenant_session(factory, None) returns None.
            async with tenant_session(factory, None) as deny_loader_sess:
                loaded_none = await load_run_provenance_records(
                    deny_loader_sess,
                    run_id="prov-rls-unscoped-b",
                    organization_id=ORG_B,
                )
                assert loaded_none is None
                current_org = (
                    await deny_loader_sess.execute(
                        text("SELECT current_setting('app.current_org_id', true)")
                    )
                ).scalar_one_or_none()
                assert not (current_org or "").strip()

            # Positive control: tenant_session(factory, ORG_A) reads ORG_A in REPEATABLE READ
            # during the actual loader snapshot and leaves no open transaction on exit.
            observed_snapshot_isolations: list[str] = []
            orig_get_run = RunLifecycleRepository.get_run

            async def _observe_first_read_isolation(
                self: RunLifecycleRepository,
                run_id: str,
                *,
                organization_id: object = None,
            ) -> object:
                iso = (
                    await self.session.execute(text("SHOW transaction_isolation"))
                ).scalar_one()
                observed_snapshot_isolations.append(str(iso))
                return await orig_get_run(
                    self,
                    run_id,
                    organization_id=organization_id,  # type: ignore[arg-type]
                )

            with monkeypatch.context() as obs_mp:
                obs_mp.setattr(
                    RunLifecycleRepository, "get_run", _observe_first_read_isolation
                )
                async with tenant_session(factory, ORG_A) as scoped_sess:
                    doc_a = await RunReadService(scoped_sess, ORG_A).provenance(
                        "prov-rls-unscoped-a"
                    )
                    assert (
                        doc_a["activity"]["cerebro:run.prov-rls-unscoped-a"][
                            "cerebro:run_id"
                        ]
                        == "prov-rls-unscoped-a"
                    )
                    assert observed_snapshot_isolations == ["repeatable read"]
                    assert not scoped_sess.in_transaction()

            # 2) MEDIUM: Direct load_run_provenance_records() inside an active PG
            # READ COMMITTED transaction must fail closed BEFORE first data read
            # without rolling back the caller transaction or losing flushed writes.
            data_reads: list[str] = []

            async def _spy_get_run(
                self: RunLifecycleRepository,
                run_id: str,
                *,
                organization_id: object = None,
            ) -> object:
                data_reads.append(run_id)
                return await orig_get_run(
                    self,
                    run_id,
                    organization_id=organization_id,  # type: ignore[arg-type]
                )

            monkeypatch.setattr(RunLifecycleRepository, "get_run", _spy_get_run)

            async with factory() as rc_sess:
                await set_postgres_tenant_context(rc_sess, ORG_A)
                rc_sess.add(
                    AgentRun(
                        run_id="prov-rls-loader-rc-keep",
                        tenant_id=ORG_A,
                        organization_id=org_a_uuid,
                        workflow_definition_id="wf.loader",
                        workflow_definition_version="1.0",
                        routing_policy_id="rp.loader",
                        routing_policy_version="1.0",
                        idempotency_key="prov-rls-loader-rc-keep",
                        requested_by="caller-user",
                        status="running",
                        created_at=t0,
                        updated_at=t0,
                    )
                )
                await rc_sess.flush()
                assert rc_sess.in_transaction()

                with pytest.raises(ProvenanceSnapshotIsolationError):
                    await load_run_provenance_records(
                        rc_sess,
                        run_id="prov-rls-unscoped-a",
                        organization_id=ORG_A,
                    )
                assert data_reads == [], (
                    "load_run_provenance_records performed a data read on active READ COMMITTED"
                )
                assert rc_sess.in_transaction()
                await rc_sess.commit()

            async with tenant_session(factory, ORG_A) as verify_db:
                kept = (
                    await verify_db.execute(
                        select(AgentRun.run_id).where(
                            AgentRun.run_id == "prov-rls-loader-rc-keep"
                        )
                    )
                ).scalar_one_or_none()
                assert kept == "prov-rls-loader-rc-keep"

            # Outer READ COMMITTED app_engine.begin() + AsyncSession(bind=conn) also fails closed.
            async with app_engine.begin() as conn:
                await conn.execute(
                    text("SELECT set_config('app.current_org_id', :org_id, true)"),
                    {"org_id": ORG_A},
                )
                async with AsyncSession(
                    bind=conn, expire_on_commit=False
                ) as outer_sess:
                    outer_sess.add(
                        AgentRun(
                            run_id="prov-rls-loader-outer-keep",
                            tenant_id=ORG_A,
                            organization_id=org_a_uuid,
                            workflow_definition_id="wf.loader",
                            workflow_definition_version="1.0",
                            routing_policy_id="rp.loader",
                            routing_policy_version="1.0",
                            idempotency_key="prov-rls-loader-outer-keep",
                            requested_by="caller-user",
                            status="running",
                            created_at=t0,
                            updated_at=t0,
                        )
                    )
                    await outer_sess.flush()
                    with pytest.raises(ProvenanceSnapshotIsolationError):
                        await load_run_provenance_records(
                            outer_sess,
                            run_id="prov-rls-unscoped-a",
                            organization_id=ORG_A,
                        )
                    assert data_reads == []
                    assert conn.in_transaction()

            async with tenant_session(factory, ORG_A) as verify_db:
                kept_outer = (
                    await verify_db.execute(
                        select(AgentRun.run_id).where(
                            AgentRun.run_id == "prov-rls-loader-outer-keep"
                        )
                    )
                ).scalar_one_or_none()
                assert kept_outer == "prov-rls-loader-outer-keep"

            # Direct load_run_provenance_records() inside active REPEATABLE READ succeeds.
            async with factory() as rr_sess:
                await rr_sess.connection(
                    execution_options={"isolation_level": "REPEATABLE READ"}
                )
                await set_postgres_tenant_context(rr_sess, ORG_A)
                loaded_rr = await load_run_provenance_records(
                    rr_sess,
                    run_id="prov-rls-unscoped-a",
                    organization_id=ORG_A,
                )
                assert loaded_rr is not None
                assert loaded_rr.run.run_id == "prov-rls-unscoped-a"
                assert data_reads == ["prov-rls-unscoped-a"]
        finally:
            await app_engine.dispose()
    finally:
        await admin.dispose()


async def test_provenance_cancellation_cleans_up_loader_tx_and_preserves_caller_tx_on_postgres(
    admin_url: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio
    from datetime import UTC, datetime

    from sqlalchemy import select

    from src.core.claims.run_provenance import load_run_provenance_records
    from src.middleware.tenant_context import set_postgres_tenant_context
    from src.models.db.run_lifecycle import AgentRun
    from src.models.db.session import tenant_session
    from src.repositories.run_lifecycle_repository import RunLifecycleRepository

    admin = create_async_engine(
        admin_url.replace("postgresql://", "postgresql+asyncpg://")
    )
    org_a_uuid = uuid.UUID(ORG_A)
    t0 = datetime(2026, 11, 7, tzinfo=UTC)
    try:
        async with async_sessionmaker(admin, expire_on_commit=False)() as seed:
            await seed.execute(text("SET session_replication_role = replica"))
            await _seed_provenance_run(
                seed,
                ORG_A,
                "prov-rls-cancel-target",
                upload_uri="uploaded-document://eeeeeeee-eeee-eeee-eeee-eeeeeeeeeeee",
            )
            await _seed_provenance_run(
                seed,
                ORG_A,
                "prov-rls-cancel-other",
                upload_uri="uploaded-document://ffffffff-ffff-ffff-ffff-ffffffffffff",
            )
            await seed.commit()

        app_engine = create_async_engine(_role_url(admin_url, "cerebro_app"))
        factory = async_sessionmaker(app_engine, expire_on_commit=False)
        orig_get_run = RunLifecycleRepository.get_run
        try:
            # 1) Loader-owned REPEATABLE READ snapshot cancelled mid-load rolls back
            # cleanly and preserves unrelated caller-loaded identity-map objects.
            entered = asyncio.Event()
            armed = [True]

            async def _cancel_on_get_run(
                self: RunLifecycleRepository,
                run_id: str,
                *,
                organization_id: object = None,
            ) -> object:
                if armed[0] and run_id == "prov-rls-cancel-target":
                    armed[0] = False
                    entered.set()
                    await asyncio.Future()
                return await orig_get_run(
                    self,
                    run_id,
                    organization_id=organization_id,  # type: ignore[arg-type]
                )

            with monkeypatch.context() as mp:
                mp.setattr(RunLifecycleRepository, "get_run", _cancel_on_get_run)

                async with tenant_session(factory, ORG_A) as sess:
                    other = (
                        await sess.execute(
                            select(AgentRun).where(
                                AgentRun.run_id == "prov-rls-cancel-other"
                            )
                        )
                    ).scalar_one()
                    await sess.commit()
                    assert not sess.in_transaction()

                    task = asyncio.create_task(
                        load_run_provenance_records(
                            sess,
                            run_id="prov-rls-cancel-target",
                            organization_id=ORG_A,
                        )
                    )
                    await asyncio.wait_for(entered.wait(), timeout=5.0)
                    task.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await task

                    assert not sess.in_transaction()
                    assert other in sess
                    assert other.status == "succeeded"

                    loaded = await load_run_provenance_records(
                        sess,
                        run_id="prov-rls-cancel-target",
                        organization_id=ORG_A,
                    )
                    assert loaded is not None
                    assert loaded.run.run_id == "prov-rls-cancel-target"
                    assert not sess.in_transaction()

            # 2) Caller-owned REPEATABLE READ transaction cancelled mid-load is NOT
            # rolled back, so flushed writes survive and commit cleanly.
            entered.clear()
            armed[0] = True
            with monkeypatch.context() as mp:
                mp.setattr(RunLifecycleRepository, "get_run", _cancel_on_get_run)

                async with factory() as rr_sess:
                    await rr_sess.connection(
                        execution_options={"isolation_level": "REPEATABLE READ"}
                    )
                    await set_postgres_tenant_context(rr_sess, ORG_A)
                    rr_sess.add(
                        AgentRun(
                            run_id="prov-rls-cancel-keep",
                            tenant_id=ORG_A,
                            organization_id=org_a_uuid,
                            workflow_definition_id="wf.cancel",
                            workflow_definition_version="1.0",
                            routing_policy_id="rp.cancel",
                            routing_policy_version="1.0",
                            idempotency_key="prov-rls-cancel-keep",
                            requested_by="caller-user",
                            status="running",
                            created_at=t0,
                            updated_at=t0,
                        )
                    )
                    await rr_sess.flush()

                    task = asyncio.create_task(
                        load_run_provenance_records(
                            rr_sess,
                            run_id="prov-rls-cancel-target",
                            organization_id=ORG_A,
                        )
                    )
                    await asyncio.wait_for(entered.wait(), timeout=5.0)
                    task.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await task

                    assert rr_sess.in_transaction()
                    await rr_sess.commit()

            async with tenant_session(factory, ORG_A) as verify_db:
                kept = (
                    await verify_db.execute(
                        select(AgentRun.run_id).where(
                            AgentRun.run_id == "prov-rls-cancel-keep"
                        )
                    )
                ).scalar_one_or_none()
                assert kept == "prov-rls-cancel-keep"

            # 3) Caller-owned REPEATABLE READ transaction cancelled INSIDE asyncpg
            # driver execution joins the in-flight read without invalidating the
            # connection, so follow-up queries and commit succeed cleanly.
            from sqlalchemy.dialects.postgresql.asyncpg import AsyncAdapt_asyncpg_cursor

            driver_entered = asyncio.Event()
            driver_release = asyncio.Event()
            driver_armed = [True]
            orig_prepare_and_execute = AsyncAdapt_asyncpg_cursor._prepare_and_execute

            async def _paused_prepare_and_execute(
                self: object, operation: object, parameters: object
            ) -> object:
                if driver_armed[0] and "FROM agent_runs" in str(operation):
                    driver_armed[0] = False
                    driver_entered.set()
                    await asyncio.wait_for(driver_release.wait(), timeout=5.0)
                return await orig_prepare_and_execute(self, operation, parameters)

            with monkeypatch.context() as mp:
                mp.setattr(
                    AsyncAdapt_asyncpg_cursor,
                    "_prepare_and_execute",
                    _paused_prepare_and_execute,
                )

                async with factory() as rr_sess2:
                    await rr_sess2.connection(
                        execution_options={"isolation_level": "REPEATABLE READ"}
                    )
                    await set_postgres_tenant_context(rr_sess2, ORG_A)
                    rr_sess2.add(
                        AgentRun(
                            run_id="prov-rls-cancel-driver-keep",
                            tenant_id=ORG_A,
                            organization_id=org_a_uuid,
                            workflow_definition_id="wf.cancel",
                            workflow_definition_version="1.0",
                            routing_policy_id="rp.cancel",
                            routing_policy_version="1.0",
                            idempotency_key="prov-rls-cancel-driver-keep",
                            requested_by="caller-driver",
                            status="running",
                            created_at=t0,
                            updated_at=t0,
                        )
                    )
                    await rr_sess2.flush()

                    task_drv = asyncio.create_task(
                        load_run_provenance_records(
                            rr_sess2,
                            run_id="prov-rls-cancel-target",
                            organization_id=ORG_A,
                        )
                    )
                    await asyncio.wait_for(driver_entered.wait(), timeout=5.0)
                    task_drv.cancel()
                    await asyncio.sleep(0.02)
                    assert not task_drv.done()
                    driver_release.set()
                    with pytest.raises(asyncio.CancelledError):
                        await task_drv

                    assert rr_sess2.in_transaction()
                    seen_in_tx = (
                        await rr_sess2.execute(
                            select(AgentRun.run_id).where(
                                AgentRun.run_id == "prov-rls-cancel-driver-keep"
                            )
                        )
                    ).scalar_one()
                    assert seen_in_tx == "prov-rls-cancel-driver-keep"
                    await rr_sess2.commit()

            async with tenant_session(factory, ORG_A) as verify_db2:
                kept_drv = (
                    await verify_db2.execute(
                        select(AgentRun.run_id).where(
                            AgentRun.run_id == "prov-rls-cancel-driver-keep"
                        )
                    )
                ).scalar_one_or_none()
                assert kept_drv == "prov-rls-cancel-driver-keep"
        finally:
            await app_engine.dispose()
    finally:
        await admin.dispose()


async def test_citation_handle_resolution_enforces_postgres_rls_and_no_store(
    admin_url: str,
    client: httpx.AsyncClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """N4: on-demand citation handle resolution respects Postgres RLS and no-store."""
    import hashlib

    from src.api.services import evidence_service
    from src.core.acquisition.snapshots import FilesystemSnapshotStore
    from src.core.claims.research_report import (
        INVENTORY_VERSION_METADATA_KEY,
        REPORT_INVENTORY_VERSION,
        REPORT_VERSION_METADATA_KEY,
        build_citation_handle,
        build_worker_report_findings,
        canonical_json,
        stamp_v2_report_payload,
    )
    from src.core.config import settings
    from src.core.contracts.redaction import snapshot_digest
    from src.models.db.artifact import AgentArtifact
    from src.models.db.evidence import AgentEvidence
    from src.models.db.run_config_snapshot import AgentRunConfigSnapshot
    from src.models.db.run_lifecycle import AgentRun, AgentRunTask
    from src.services.prompts.agent_prompts import get_report_version_pin

    store = FilesystemSnapshotStore(root=tmp_path)
    prefix = b"R" * (evidence_service.MAX_EXCERPT_CHARS + 120)
    later = b"RLS_VERIFIED_LATER_PASSAGE: effect=0.42"
    raw = prefix + later
    snap_uri = store.put(raw)
    snap_sha = snapshot_digest(raw)
    p_start = len(prefix)
    p_end = p_start + len(later)
    p_locator = f"bytes:{p_start}-{p_end}"
    p_sha = snapshot_digest(later)

    run_id = "run-rls-cite-a"
    ev_id = "ev-rls-cite-a"
    snap_id = "snap-rls-cite-a"
    report_id = "report-rls-cite-a"
    org_a_uuid = uuid.UUID(ORG_A)

    raw_payload = {
        "literature_review": {
            "report_version": "v2",
            "report_findings": build_worker_report_findings(
                [
                    {
                        "finding": "Later passage reports effect=0.42.",
                        "refs": [ev_id],
                        "evidence_ids": [ev_id],
                        "passage_tokens": ["S1:P2"],
                        "passage_bindings": [
                            {
                                "token": "S1:P2",
                                "source_index": 1,
                                "passage_index": 2,
                                "source_ref": ev_id,
                                "evidence_id": ev_id,
                                "snapshot_id": snap_id,
                                "locator": p_locator,
                                "excerpt_sha256": p_sha,
                                "is_upload": False,
                                "document_id": None,
                            }
                        ],
                        "unresolved_refs": [],
                    }
                ]
            ),
        }
    }
    raw_json = canonical_json(stamp_v2_report_payload(raw_payload))
    report_digest = hashlib.sha256(raw_json.encode("utf-8")).hexdigest()
    handle = build_citation_handle(
        artifact_id=report_id,
        raw_artifact_sha256=report_digest,
        finding_ordinal=0,
        binding_index=0,
    )

    admin = create_async_engine(
        admin_url.replace("postgresql://", "postgresql+asyncpg://")
    )
    try:
        async with async_sessionmaker(admin, expire_on_commit=False)() as seed:
            await seed.execute(text("SET session_replication_role = replica"))
            now = datetime(2026, 12, 30, 12, 0, 0, tzinfo=UTC)
            seed.add_all(
                [
                    AgentRun(
                        run_id=run_id,
                        tenant_id=ORG_A,
                        organization_id=org_a_uuid,
                        workflow_definition_id="wf-rls-cite",
                        workflow_definition_version="1.0.0",
                        routing_policy_id="rp-rls-cite",
                        routing_policy_version="1.0.0",
                        idempotency_key=f"idem-{run_id}",
                        requested_by="user-a",
                        status="succeeded",
                    ),
                    AgentRunTask(
                        task_id=f"task-{run_id}",
                        run_id=run_id,
                        organization_id=org_a_uuid,
                        task_key="synthesis",
                        task_type="literature_review",
                        objective="Synthesize cited passage",
                        idempotency_key=f"task-idem-{run_id}",
                        status="succeeded",
                    ),
                    AgentRunConfigSnapshot(
                        config_snapshot_id=f"cfg-{run_id}",
                        run_id=run_id,
                        tenant_id=ORG_A,
                        organization_id=org_a_uuid,
                        authority_id="auth-1",
                        authority_version="1.0.0",
                        workflow_definition_id="wf-rls-cite",
                        workflow_definition_version="1.0.0",
                        routing_policy_id="rp-rls-cite",
                        routing_policy_version="1.0.0",
                        pinned_versions={
                            "components": [
                                get_report_version_pin("v2").model_dump(mode="json")
                            ]
                        },
                        configuration={},
                        content_sha256="c" * 64,
                        contract_schema_version="1.0.0",
                    ),
                    AgentArtifact(
                        artifact_id=snap_id,
                        run_id=run_id,
                        organization_id=org_a_uuid,
                        kind="source_snapshot",
                        media_type="text/plain",
                        status="final",
                        storage_uri=snap_uri,
                        content_sha256=snap_sha,
                        trust="external_untrusted",
                        producer="search-evidence-recorder",
                        producer_kind="system",
                    ),
                    AgentEvidence(
                        id=uuid.uuid4(),
                        evidence_id=ev_id,
                        run_id=run_id,
                        task_id=f"task-{run_id}",
                        organization_id=org_a_uuid,
                        source_type="search_result",
                        source_uri="https://arxiv.org/abs/2401.77777",
                        snapshot_artifact_id=snap_id,
                        content_sha256=snap_sha,
                        locator=f"bytes:0-{len(raw)}",
                        locator_scheme="bytes",
                        locator_start=0,
                        locator_end=len(raw),
                        trust="external_untrusted",
                        producer_kind="system",
                        parent_evidence_ids=[],
                        acquired_at=now,
                    ),
                    AgentArtifact(
                        artifact_id=report_id,
                        run_id=run_id,
                        organization_id=org_a_uuid,
                        kind="research_report",
                        media_type="application/json",
                        status="final",
                        storage_uri=f"inline://{report_id}",
                        content_sha256=report_digest,
                        trust="derived_untrusted",
                        producer="literature_review_agent",
                        producer_kind="system",
                        metadata_={
                            "content": raw_json,
                            REPORT_VERSION_METADATA_KEY: "v2",
                            INVENTORY_VERSION_METADATA_KEY: REPORT_INVENTORY_VERSION,
                        },
                    ),
                ]
            )
            await seed.commit()
    finally:
        await admin.dispose()

    monkeypatch.setattr(settings, "SOURCE_SNAPSHOT_DIR", str(tmp_path))

    # Owner resolves the later cited passage with no-store.
    own = await client.get(
        f"/api/v1/runs/{run_id}/evidence/{ev_id}/excerpt",
        params={"citation_handle": handle},
        headers=_as(ORG_A),
    )
    assert own.status_code == 200, own.text
    assert own.headers.get("cache-control") == "no-store"
    body = own.json()
    assert body["availability"] == "available"
    assert body["locator"] == p_locator
    assert body["excerpt"] == later.decode("utf-8")
    assert body["excerpt_sha256"] == p_sha

    # Ordinary read still returns the default prefix excerpt.
    ordinary = await client.get(
        f"/api/v1/runs/{run_id}/evidence/{ev_id}/excerpt",
        headers=_as(ORG_A),
    )
    assert ordinary.status_code == 200, ordinary.text
    assert ordinary.json()["excerpt"] == "R" * evidence_service.MAX_EXCERPT_CHARS

    # Foreign org gets 404 identical to missing run, with no-store.
    foreign = await client.get(
        f"/api/v1/runs/{run_id}/evidence/{ev_id}/excerpt",
        params={"citation_handle": handle},
        headers=_as(ORG_B),
    )
    missing = await client.get(
        f"/api/v1/runs/no-such-run/evidence/{ev_id}/excerpt",
        params={"citation_handle": handle},
        headers=_as(ORG_B),
    )
    assert foreign.status_code == 404
    assert foreign.headers.get("cache-control") == "no-store"
    assert (foreign.status_code, foreign.text) == (missing.status_code, missing.text)

    # Unknown handle on owned run returns unavailable with no fallback text.
    bad_handle = await client.get(
        f"/api/v1/runs/{run_id}/evidence/{ev_id}/excerpt",
        params={"citation_handle": "ch_" + "0" * 24},
        headers=_as(ORG_A),
    )
    assert bad_handle.status_code == 200, bad_handle.text
    assert bad_handle.headers.get("cache-control") == "no-store"
    assert bad_handle.json()["availability"] == "unavailable"
    assert bad_handle.json()["excerpt"] is None
