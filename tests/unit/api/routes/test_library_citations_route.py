"""Unit tests for GET /api/v1/library/works/{work_id}/citations (L4 Test 7)."""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
import pytest_asyncio
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from sqlalchemy import event
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from src.api.routes import library_citations
from src.core.contracts import Evidence, ProducerKind, TrustClassification
from src.core.contracts.redaction import snapshot_digest
from src.middleware.tenant_context import TenantContext, get_tenant_context
from src.models.db.base import Base
from src.models.db.session import get_session
from src.models.db.work import Work, WorkCitation, WorkIdentifier
from src.repositories.evidence_repository import EvidenceRepository
from tests.fixtures.authenticated_caller import allow_authenticated
from tests.integration.wave4_helpers import seed_artifact, seed_run_task_attempt

ORG_A = uuid.UUID("00000000-0000-0000-0000-0000000000e1")
ORG_B = uuid.UUID("00000000-0000-0000-0000-0000000000e2")
BASE_TIME = datetime(2026, 12, 25, 12, 0, tzinfo=UTC)


@pytest_asyncio.fixture
async def session_factory() -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")

    @event.listens_for(engine.sync_engine, "connect")
    def _enable_sqlite_fks(dbapi_conn: Any, _record: Any) -> None:
        cursor = dbapi_conn.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    try:
        yield factory
    finally:
        await engine.dispose()


def _build_app(
    factory: async_sessionmaker[AsyncSession],
    *,
    org_id: uuid.UUID,
    authenticated: bool = True,
) -> FastAPI:
    app = FastAPI()
    app.include_router(library_citations.router, prefix="/api/v1")
    if authenticated:
        allow_authenticated(app)

    async def _override_session() -> AsyncIterator[AsyncSession]:
        async with factory() as session:
            yield session

    async def _override_tenant() -> TenantContext:
        return TenantContext(
            organization_id=str(org_id),
            user_id=str(uuid.uuid4()),
        )

    app.dependency_overrides[get_session] = _override_session
    app.dependency_overrides[get_tenant_context] = _override_tenant
    return app


async def _seed_evidence(
    session: AsyncSession, *, org_id: uuid.UUID, label: str
) -> str:
    run_id = f"run-{label}"
    task_id = f"task-{label}"
    attempt_id = f"att-{label}"
    artifact_id = f"art-{label}"
    evidence_id = f"ev-{label}"
    digest = snapshot_digest(label.encode("utf-8"))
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
            source_uri="https://doi.org/10.1000/seed",
            snapshot_artifact_id=artifact_id,
            content_sha256=digest,
            locator="bytes:0-10",
            trust=TrustClassification.EXTERNAL_UNTRUSTED,
            producer_kind=ProducerKind.SYSTEM,
            acquired_at=BASE_TIME,
        ),
        organization_id=org_id,
    )
    await session.flush()
    return evidence_id


async def _seed_work(
    session: AsyncSession,
    *,
    org_id: uuid.UUID,
    identifiers: list[tuple[str, str]],
) -> uuid.UUID:
    work = Work(id=uuid.uuid4(), organization_id=org_id, created_at=BASE_TIME)
    session.add(work)
    await session.flush()
    for scheme, value in identifiers:
        session.add(
            WorkIdentifier(
                id=uuid.uuid4(),
                organization_id=org_id,
                work_id=work.id,
                scheme=scheme,
                value=value,
                asserted_by_content_sha256=snapshot_digest(
                    f"{scheme}:{value}".encode()
                ),
                first_seen_at=BASE_TIME,
            )
        )
    await session.flush()
    return work.id


@pytest.mark.asyncio
async def test_citations_route_both_directions_paging_and_identifiers_only(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    """Test 7: both directions (cites & cited_by), keyset paging, work ids and identifiers only."""
    async with session_factory() as session:
        ev_id = await _seed_evidence(session, org_id=ORG_A, label="route-a")
        hub = await _seed_work(
            session, org_id=ORG_A, identifiers=[("doi", "10.1000/hub")]
        )
        cited_ids = [
            await _seed_work(
                session,
                org_id=ORG_A,
                identifiers=[
                    ("doi", f"10.1000/cited-{i}"),
                    ("arxiv", f"2401.0000{i}"),
                ],
            )
            for i in range(3)
        ]
        citer_ids = [
            await _seed_work(
                session,
                org_id=ORG_A,
                identifiers=[("doi", f"10.1000/citer-{i}")],
            )
            for i in range(2)
        ]
        for idx, cited in enumerate(cited_ids):
            session.add(
                WorkCitation(
                    id=uuid.uuid4(),
                    organization_id=ORG_A,
                    citing_work_id=hub,
                    cited_work_id=cited,
                    source="crossref",
                    source_evidence_id=ev_id,
                    recorded_at=BASE_TIME + timedelta(seconds=idx),
                )
            )
        for idx, citer in enumerate(citer_ids):
            session.add(
                WorkCitation(
                    id=uuid.uuid4(),
                    organization_id=ORG_A,
                    citing_work_id=citer,
                    cited_work_id=hub,
                    source="crossref",
                    source_evidence_id=ev_id,
                    recorded_at=BASE_TIME + timedelta(seconds=10 + idx),
                )
            )
        await session.commit()

    app = _build_app(session_factory, org_id=ORG_A)
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        # direction=cites with limit=2 -> page 1 (2 items, has_more=True) then page 2 (1 item)
        r1 = await client.get(
            f"/api/v1/library/works/{hub}/citations",
            params={"direction": "cites", "limit": 2},
        )
        assert r1.status_code == 200
        assert r1.headers.get("cache-control") == "no-store"
        body1 = r1.json()
        assert body1["work_id"] == str(hub)
        assert body1["direction"] == "cites"
        assert body1["has_more"] is True
        assert isinstance(body1["next_cursor"], str) and body1["next_cursor"]
        assert len(body1["items"]) == 2
        for item in body1["items"]:
            assert set(item.keys()) == {"work_id", "identifiers"}

        r2 = await client.get(
            f"/api/v1/library/works/{hub}/citations",
            params={
                "direction": "cites",
                "limit": 2,
                "cursor": body1["next_cursor"],
            },
        )
        assert r2.status_code == 200
        body2 = r2.json()
        assert body2["has_more"] is False
        assert body2["next_cursor"] is None
        assert len(body2["items"]) == 1

        all_cited_returned = [
            item["work_id"] for item in [*body1["items"], *body2["items"]]
        ]
        assert all_cited_returned == [str(w) for w in cited_ids]
        assert body1["items"][0]["identifiers"] == [
            {"scheme": "arxiv", "value": "2401.00000"},
            {"scheme": "doi", "value": "10.1000/cited-0"},
        ]

        # Incoming citations for hub.
        r_by = await client.get(
            f"/api/v1/library/works/{hub}/citations",
            params={"direction": "cited_by"},
        )
        assert r_by.status_code == 200
        body_by = r_by.json()
        assert body_by["direction"] == "cited_by"
        assert [item["work_id"] for item in body_by["items"]] == [
            str(w) for w in citer_ids
        ]
        assert body_by["has_more"] is False

        # Invalid cursor -> 400
        r_bad_cursor = await client.get(
            f"/api/v1/library/works/{hub}/citations",
            params={"direction": "cites", "cursor": "not-base64!!!"},
        )
        assert r_bad_cursor.status_code == 400

        # Invalid direction -> 422
        r_bad_dir = await client.get(
            f"/api/v1/library/works/{hub}/citations",
            params={"direction": "both"},
        )
        assert r_bad_dir.status_code == 422


@pytest.mark.asyncio
async def test_citations_route_unknown_and_cross_tenant_work_returns_404(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    """Test 7: unknown work_id and another organization's work_id both return 404."""
    async with session_factory() as session:
        other_work = await _seed_work(
            session, org_id=ORG_B, identifiers=[("doi", "10.1000/org-b")]
        )
        await session.commit()

    app = _build_app(session_factory, org_id=ORG_A)
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        r_unknown = await client.get(
            f"/api/v1/library/works/{uuid.uuid4()}/citations",
            params={"direction": "cites"},
        )
        assert r_unknown.status_code == 404

        r_cross = await client.get(
            f"/api/v1/library/works/{other_work}/citations",
            params={"direction": "cites"},
        )
        assert r_cross.status_code == 404
