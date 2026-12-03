"""Real-Postgres HTTP tests for GET /api/v1/reports report_type filtering."""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import UUID, uuid4

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from testcontainers.postgres import PostgresContainer

from src.auth.models import TokenPayload
from src.middleware.auth_middleware import get_jwt_service
from src.middleware.tenant_context import TenantContext, get_tenant_context
from src.models.db.base import Base
from src.models.db.generated_report import GeneratedReport, ReportFormat
from src.models.db.research_project import ResearchProject
from src.models.db.session import get_session
from src.models.db.user import User
from src.repositories.report_repository import ReportRepository
from src.services.report_config import ReportSettings
from tests.integration.container_lifecycle import managed_postgres_container

pytestmark = [pytest.mark.integration]


class _JWT:
    def __init__(self, user_id: UUID, org_id: UUID) -> None:
        self._user_id = user_id
        self._org_id = org_id

    async def validate_token(self, token: str) -> TokenPayload:
        now = datetime.now(UTC)
        return TokenPayload(
            sub=str(self._user_id),
            email="report-filter@example.com",
            organization_id=str(self._org_id),
            jti="jti-report-filter",
            iat=now,
            exp=now + timedelta(minutes=5),
        )


@pytest.fixture(name="pg_server", scope="module")
def pg_server_fixture() -> Iterator[PostgresContainer]:
    with managed_postgres_container(image="postgres:16-alpine") as container:
        yield container


@pytest.fixture(name="pg_engine")
async def pg_engine_fixture(
    pg_server: PostgresContainer,
) -> AsyncIterator[AsyncEngine]:
    url = (
        f"postgresql+asyncpg://{pg_server.username}:{pg_server.password}@"
        f"{pg_server.get_container_host_ip()}:{pg_server.get_exposed_port(5432)}/{pg_server.dbname}"
    )
    engine = create_async_engine(url, echo=False)
    tables = [
        User.__table__,
        ResearchProject.__table__,
        GeneratedReport.__table__,
        ReportFormat.__table__,
    ]
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.drop_all, tables=tables)
        await connection.run_sync(Base.metadata.create_all, tables=tables)
    try:
        yield engine
    finally:
        async with engine.begin() as connection:
            await connection.run_sync(Base.metadata.drop_all, tables=tables)
        await engine.dispose()


@pytest.fixture
async def pg_reports_env(
    pg_engine: AsyncEngine,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> AsyncIterator[tuple[AsyncClient, async_sessionmaker[AsyncSession], UUID, UUID]]:
    from src.api.main import app

    user_id = uuid4()
    org_id = uuid4()
    factory = async_sessionmaker(pg_engine, class_=AsyncSession, expire_on_commit=False)

    async with factory() as seed_session:
        seed_session.add(
            User(
                id=user_id,
                email=f"report-filter-{user_id.hex[:8]}@example.com",
                username=f"rf_{user_id.hex[:8]}",
                hashed_password="not-used-in-jwt-override",
                organization_id=org_id,
                is_active=True,
                is_verified=True,
            )
        )
        await seed_session.commit()

    report_settings = ReportSettings(report_storage_path=str(tmp_path / "storage"))
    monkeypatch.setattr(
        "src.api.routes.reports.create_report_settings", lambda: report_settings
    )

    async def override_session() -> AsyncIterator[AsyncSession]:
        async with factory() as db_session:
            yield db_session

    async def override_tenant() -> TenantContext:
        return TenantContext(user_id=str(user_id), organization_id=str(org_id))

    jwt_validator = _JWT(user_id, org_id)

    app.dependency_overrides[get_session] = override_session
    app.dependency_overrides[get_tenant_context] = override_tenant
    app.dependency_overrides[get_jwt_service] = lambda: jwt_validator
    try:
        transport = ASGITransport(app=app)
        async with AsyncClient(
            transport=transport,
            base_url="http://test",
            headers={"Authorization": "Bearer pg-test-token"},
        ) as client:
            yield client, factory, user_id, org_id
    finally:
        for dependency in (get_session, get_tenant_context, get_jwt_service):
            app.dependency_overrides.pop(dependency, None)


async def test_list_reports_filters_rows_and_total_count_by_report_type(
    pg_reports_env: tuple[AsyncClient, async_sessionmaker[AsyncSession], UUID, UUID],
) -> None:
    client, factory, user_id, org_id = pg_reports_env

    async with factory() as session:
        repo = ReportRepository(session)
        exec_report = await repo.create_report(
            title="Executive Brief",
            report_type="executive_summary",
            query="Summarize key findings",
            user_id=user_id,
            organization_id=org_id,
            generation_status="completed",
        )
        comp_report = await repo.create_report(
            title="Comprehensive Study",
            report_type="comprehensive",
            query="Deep dive analysis",
            user_id=user_id,
            organization_id=org_id,
            generation_status="completed",
        )
        await session.commit()

    response = await client.get(
        "/api/v1/reports", params={"report_type": "executive_summary"}
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["total_count"] == 1
    assert body["has_more"] is False
    assert [r["id"] for r in body["reports"]] == [str(exec_report.id)]
    assert [r["report_type"] for r in body["reports"]] == ["executive_summary"]

    comp_response = await client.get(
        "/api/v1/reports", params={"report_type": "comprehensive"}
    )
    assert comp_response.status_code == 200, comp_response.text
    comp_body = comp_response.json()
    assert comp_body["total_count"] == 1
    assert [r["id"] for r in comp_body["reports"]] == [str(comp_report.id)]

    all_response = await client.get("/api/v1/reports")
    assert all_response.status_code == 200, all_response.text
    all_body = all_response.json()
    assert all_body["total_count"] == 2
    assert {r["id"] for r in all_body["reports"]} == {
        str(exec_report.id),
        str(comp_report.id),
    }


async def test_list_reports_unknown_report_type_returns_empty_list_not_500(
    pg_reports_env: tuple[AsyncClient, async_sessionmaker[AsyncSession], UUID, UUID],
) -> None:
    client, factory, user_id, org_id = pg_reports_env

    async with factory() as session:
        repo = ReportRepository(session)
        await repo.create_report(
            title="Existing Report",
            report_type="comprehensive",
            query="Existing query",
            user_id=user_id,
            organization_id=org_id,
            generation_status="completed",
        )
        await session.commit()

    response = await client.get("/api/v1/reports", params={"report_type": "nope"})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["reports"] == []
    assert body["total_count"] == 0
    assert body["has_more"] is False
