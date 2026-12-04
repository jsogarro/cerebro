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
    with PostgresContainer(image="postgres:16-alpine") as container:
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
        # Case A: Caller flushes a write in an active PostgreSQL transaction, then
        # calls RunReadService.provenance() — transaction and write must survive.
        async with factory() as sess:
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

        # Case C: Fresh AsyncSession(bind=conn) inside outer app_engine.begin().
        async with app_engine.begin() as conn:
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
                doc = await RunReadService(sess, ORG_A).provenance("prov-rls-caller-tx")
                assert (
                    doc["activity"]["cerebro:run.prov-rls-caller-tx"]["cerebro:run_id"]
                    == "prov-rls-caller-tx"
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

        # Case D: Clean direct session (not in_transaction) still opens
        # REPEATABLE READ with RLS tenant context set.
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
        async with factory() as clean_sess:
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
    from src.middleware.tenant_context import set_postgres_tenant_context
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

    app_engine = create_async_engine(_role_url(admin_url, "cerebro_app"))
    factory = async_sessionmaker(app_engine, expire_on_commit=False)
    try:
        async with factory() as sess:
            await set_postgres_tenant_context(sess, ORG_A)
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

            async with factory() as sess2:
                await set_postgres_tenant_context(sess2, ORG_A)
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

            # Case 1: Direct service in caller-owned active PG READ COMMITTED session
            # with a flushed write must see one consistent snapshot (never mixing old
            # run status with new post-commit worker) while preserving the caller tx.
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

                doc = await RunReadService(sess, ORG_A).provenance("prov-rls-rc-direct")
                assert (
                    doc["activity"]["cerebro:run.prov-rls-rc-direct"]["cerebro:status"]
                    == "running"
                )
                assert "agent" not in doc, (
                    "Direct service in caller READ COMMITTED mixed old run with new child rows"
                )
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

            assert ("prov-rls-rc-direct", "repeatable read", ORG_A) in observed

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
            # AsyncSession(bind=conn) also reads a consistent REPEATABLE READ snapshot
            # while preserving the outer transaction and its flushed write.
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
                    doc_outer = await RunReadService(sess, ORG_A).provenance(
                        "prov-rls-rc-outer"
                    )
                    assert (
                        doc_outer["activity"]["cerebro:run.prov-rls-rc-outer"][
                            "cerebro:status"
                        ]
                        == "running"
                    )
                    assert "agent" not in doc_outer, (
                        "Outer READ COMMITTED conn mixed old run with new child rows"
                    )
                    assert conn.in_transaction()

            assert ("prov-rls-rc-outer", "repeatable read", ORG_A) in observed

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

            # Subsequent call sees the committed post-snapshot state consistently,
            # and RLS still hides the run from ORG_B on the isolated snapshot connection.
            monkeypatch.setattr(RunLifecycleRepository, "get_run", orig_get_run)
            async with factory() as after_sess:
                await set_postgres_tenant_context(after_sess, ORG_A)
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

            async with factory() as foreign_sess:
                await set_postgres_tenant_context(foreign_sess, ORG_B)
                with pytest.raises(RunNotFoundError):
                    await RunReadService(foreign_sess, ORG_B).provenance(
                        "prov-rls-rc-direct"
                    )
        finally:
            await app_engine.dispose()
    finally:
        await admin.dispose()
