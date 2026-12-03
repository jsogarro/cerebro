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
