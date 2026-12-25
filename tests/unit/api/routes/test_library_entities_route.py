"""Unit tests for GET /api/v1/library/works/{work_id}/entities (L6 Step 8)."""

from __future__ import annotations

import hashlib
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
import pytest_asyncio
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from sqlalchemy import event
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from src.api.routes.library import router as library_router
from src.core.acquisition.sources import SourceType
from src.middleware.auth_middleware import get_current_token
from src.middleware.tenant_context import TenantContext, get_tenant_context
from src.models.db.base import Base
from src.models.db.library_passage import EMBEDDING_DIMENSIONS, LibraryPassage
from src.models.db.passage_entity import PassageEntity
from src.models.db.session import get_session
from src.models.db.work import Work, WorkSnapshot

pytestmark = pytest.mark.unit


def _unit_vec() -> list[float]:
    vec = [0.0] * EMBEDDING_DIMENSIONS
    vec[0] = 1.0
    return vec


@pytest_asyncio.fixture
async def session_factory(
    tmp_path: Path,
) -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path}/route_entities.db")

    @event.listens_for(engine.sync_engine, "connect")
    def _enable_sqlite_fks(dbapi_conn: Any, _conn_record: Any) -> None:
        cursor = dbapi_conn.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    factory = async_sessionmaker(engine, expire_on_commit=False)
    try:
        yield factory
    finally:
        await engine.dispose()


def _make_app(
    factory: async_sessionmaker[AsyncSession],
    *,
    org_id: uuid.UUID,
) -> FastAPI:
    app = FastAPI()
    app.include_router(library_router, prefix="/api/v1")

    async def _override_session() -> AsyncIterator[AsyncSession]:
        async with factory() as session:
            yield session

    async def _override_token() -> dict[str, Any]:
        return {"sub": str(uuid.uuid4()), "organization_id": str(org_id)}

    async def _override_tenant() -> TenantContext:
        return TenantContext(
            organization_id=org_id,
            user_id=uuid.uuid4(),
        )

    app.dependency_overrides[get_session] = _override_session
    app.dependency_overrides[get_current_token] = _override_token
    app.dependency_overrides[get_tenant_context] = _override_tenant
    return app


@pytest.mark.asyncio
async def test_work_entities_route_groups_counts_and_404_on_unknown_or_foreign_work(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    """Step 8: grouped by type with counts; unknown or other-tenant work -> 404."""
    org_a = uuid.uuid4()
    org_b = uuid.uuid4()
    work_a = uuid.uuid4()
    work_b = uuid.uuid4()
    digest_1 = hashlib.sha256(b"paper-1").hexdigest()
    digest_2 = hashlib.sha256(b"paper-2").hexdigest()
    now = datetime.now(UTC)

    async with session_factory() as session:
        session.add_all(
            [
                Work(id=work_a, organization_id=org_a, created_at=now),
                Work(id=work_b, organization_id=org_b, created_at=now),
                WorkSnapshot(
                    organization_id=org_a,
                    work_id=work_a,
                    content_sha256=digest_1,
                    first_seen_at=now,
                ),
                WorkSnapshot(
                    organization_id=org_b,
                    work_id=work_b,
                    content_sha256=digest_2,
                    first_seen_at=now,
                ),
            ]
        )
        p1 = LibraryPassage(
            id=uuid.uuid4(),
            organization_id=org_a,
            content_sha256=digest_1,
            locator="bytes:0-100",
            passage_sha256=digest_1,
            source_type=SourceType.SEARCH_RESULT.value,
            embedding=_unit_vec(),
            embedding_space="test@v1",
            document_id=None,
        )
        p2 = LibraryPassage(
            id=uuid.uuid4(),
            organization_id=org_a,
            content_sha256=digest_1,
            locator="bytes:100-200",
            passage_sha256=hashlib.sha256(b"paper-1-p2").hexdigest(),
            source_type=SourceType.SEARCH_RESULT.value,
            embedding=_unit_vec(),
            embedding_space="test@v1",
            document_id=None,
        )
        session.add_all([p1, p2])
        await session.flush()

        session.add_all(
            [
                PassageEntity(
                    organization_id=org_a,
                    passage_id=p1.id,
                    type="method",
                    start=0,
                    end=4,
                    surface_sha256=hashlib.sha256(b"BERT").hexdigest(),
                    normalized="bert",
                    extractor="deepseek:deepseek-chat",
                    extractor_version="v1",
                ),
                PassageEntity(
                    organization_id=org_a,
                    passage_id=p2.id,
                    type="method",
                    start=10,
                    end=14,
                    surface_sha256=hashlib.sha256(b"BERT").hexdigest(),
                    normalized="bert",
                    extractor="deepseek:deepseek-chat",
                    extractor_version="v1",
                ),
                PassageEntity(
                    organization_id=org_a,
                    passage_id=p1.id,
                    type="dataset",
                    start=12,
                    end=21,
                    surface_sha256=hashlib.sha256(b"SQuAD 2.0").hexdigest(),
                    normalized="squad 2.0",
                    extractor="deepseek:deepseek-chat",
                    extractor_version="v1",
                ),
            ]
        )
        await session.commit()

    app = _make_app(session_factory, org_id=org_a)
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        ok = await client.get(f"/api/v1/library/works/{work_a}/entities")
        assert ok.status_code == 200
        assert ok.headers.get("cache-control") == "no-store"
        body = ok.json()
        assert body["work_id"] == str(work_a)
        assert body["total_mentions"] == 3
        assert body["groups"]["method"] == {
            "count": 2,
            "entities": [{"normalized": "bert", "count": 2}],
        }
        assert body["groups"]["dataset"] == {
            "count": 1,
            "entities": [{"normalized": "squad 2.0", "count": 1}],
        }
        assert body["groups"]["metric"] == {"count": 0, "entities": []}
        assert body["groups"]["task"] == {"count": 0, "entities": []}

        # Unknown work -> 404
        missing = await client.get(f"/api/v1/library/works/{uuid.uuid4()}/entities")
        assert missing.status_code == 404

        # Another organization's work -> 404
        foreign = await client.get(f"/api/v1/library/works/{work_b}/entities")
        assert foreign.status_code == 404
