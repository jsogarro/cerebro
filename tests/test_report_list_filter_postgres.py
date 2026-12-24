"""Real-Postgres HTTP tests for GET /api/v1/reports report_type filtering."""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import UUID, uuid4

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import event
from sqlalchemy import inspect as sa_inspect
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
from src.repositories.report_repository import ReportFormatRepository, ReportRepository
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
            device_id=None,
            mfa=False,
        )


@pytest.fixture(name="pg_server", scope="module")
def pg_server_fixture() -> Iterator[PostgresContainer]:
    with managed_postgres_container(image="pgvector/pgvector:pg16") as container:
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
        Base.metadata.tables[User.__tablename__],
        Base.metadata.tables[ResearchProject.__tablename__],
        Base.metadata.tables[GeneratedReport.__tablename__],
        Base.metadata.tables[ReportFormat.__tablename__],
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
    other_user_id = uuid4()
    other_org_id = uuid4()
    base_time = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)
    newest_json = b'{"report": "exec-newest"}'
    newest_pdf = b"%PDF-1.4\nexec-newest"
    oldest_json = b'{"report": "exec-oldest"}'

    async with factory() as session:
        session.add(
            User(
                id=other_user_id,
                email=f"other-user-{other_user_id.hex[:8]}@example.com",
                username=f"ou_{other_user_id.hex[:8]}",
                hashed_password="not-used-in-jwt-override",
                organization_id=org_id,
                is_active=True,
                is_verified=True,
            )
        )
        await session.flush()

        repo = ReportRepository(session)
        format_repo = ReportFormatRepository(session)

        exec_oldest = await repo.create_report(
            title="Executive Brief 1",
            report_type="executive_summary",
            query="Summarize key findings 1",
            user_id=user_id,
            organization_id=org_id,
            generation_status="completed",
            created_at=base_time,
        )
        exec_middle = await repo.create_report(
            title="Executive Brief 2",
            report_type="executive_summary",
            query="Summarize key findings 2",
            user_id=user_id,
            organization_id=org_id,
            generation_status="completed",
            created_at=base_time + timedelta(minutes=1),
        )
        exec_newest = await repo.create_report(
            title="Executive Brief 3",
            report_type="executive_summary",
            query="Summarize key findings 3",
            user_id=user_id,
            organization_id=org_id,
            generation_status="completed",
            created_at=base_time + timedelta(minutes=2),
        )
        exec_failed = await repo.create_report(
            title="Executive Brief Failed",
            report_type="executive_summary",
            query="Failed summary",
            user_id=user_id,
            organization_id=org_id,
            generation_status="failed",
            created_at=base_time + timedelta(minutes=3),
        )
        comp_report = await repo.create_report(
            title="Comprehensive Study",
            report_type="comprehensive",
            query="Deep dive analysis",
            user_id=user_id,
            organization_id=org_id,
            generation_status="completed",
            created_at=base_time + timedelta(minutes=4),
        )
        # Same org, different owner: catches dropped user_id predicate.
        await repo.create_report(
            title="Other Owner Executive Brief",
            report_type="executive_summary",
            query="Another owner's report",
            user_id=other_user_id,
            organization_id=org_id,
            generation_status="completed",
            created_at=base_time + timedelta(minutes=5),
        )
        # Same user_id, different org: catches dropped organization_id predicate.
        await repo.create_report(
            title="Other Tenant Executive Brief",
            report_type="executive_summary",
            query="Another tenant's report",
            user_id=user_id,
            organization_id=other_org_id,
            generation_status="completed",
            created_at=base_time + timedelta(minutes=6),
        )

        await format_repo.create_format(
            exec_newest.id,
            "json",
            "application/json",
            newest_json,
            organization_id=org_id,
            user_id=user_id,
            file_extension=".json",
        )
        await format_repo.create_format(
            exec_newest.id,
            "pdf",
            "application/pdf",
            newest_pdf,
            organization_id=org_id,
            user_id=user_id,
            file_extension=".pdf",
            encoding="binary",
        )
        await format_repo.create_format(
            exec_oldest.id,
            "json",
            "application/json",
            oldest_json,
            organization_id=org_id,
            user_id=user_id,
            file_extension=".json",
        )
        await session.commit()

    page1 = await client.get(
        "/api/v1/reports",
        params={
            "report_type": "executive_summary",
            "status_filter": "completed",
            "page": 1,
            "page_size": 2,
        },
    )
    assert page1.status_code == 200, page1.text
    page1_body = page1.json()
    assert page1_body["total_count"] == 3
    assert page1_body["page"] == 1
    assert page1_body["page_size"] == 2
    assert page1_body["has_more"] is True
    assert [r["id"] for r in page1_body["reports"]] == [
        str(exec_newest.id),
        str(exec_middle.id),
    ]
    assert [r["report_type"] for r in page1_body["reports"]] == [
        "executive_summary",
        "executive_summary",
    ]
    newest_item = page1_body["reports"][0]
    assert newest_item["formats_generated"] == ["json", "pdf"]
    assert newest_item["download_urls"] == {
        "json": f"/api/v1/reports/{exec_newest.id}/download/json",
        "pdf": f"/api/v1/reports/{exec_newest.id}/download/pdf",
    }

    json_download = await client.get(newest_item["download_urls"]["json"])
    assert json_download.status_code == 200, json_download.text
    assert json_download.content == newest_json

    pdf_download = await client.get(newest_item["download_urls"]["pdf"])
    assert pdf_download.status_code == 200, pdf_download.text
    assert pdf_download.content == newest_pdf

    page2 = await client.get(
        "/api/v1/reports",
        params={
            "report_type": "executive_summary",
            "status_filter": "completed",
            "page": 2,
            "page_size": 2,
        },
    )
    assert page2.status_code == 200, page2.text
    page2_body = page2.json()
    assert page2_body["total_count"] == 3
    assert page2_body["page"] == 2
    assert page2_body["page_size"] == 2
    assert page2_body["has_more"] is False
    assert [r["id"] for r in page2_body["reports"]] == [str(exec_oldest.id)]
    assert page2_body["reports"][0]["formats_generated"] == ["json"]
    assert page2_body["reports"][0]["download_urls"] == {
        "json": f"/api/v1/reports/{exec_oldest.id}/download/json",
    }

    failed_response = await client.get(
        "/api/v1/reports",
        params={"report_type": "executive_summary", "status_filter": "failed"},
    )
    assert failed_response.status_code == 200, failed_response.text
    failed_body = failed_response.json()
    assert failed_body["total_count"] == 1
    assert failed_body["has_more"] is False
    assert [r["id"] for r in failed_body["reports"]] == [str(exec_failed.id)]

    comp_response = await client.get(
        "/api/v1/reports", params={"report_type": "comprehensive"}
    )
    assert comp_response.status_code == 200, comp_response.text
    comp_body = comp_response.json()
    assert comp_body["total_count"] == 1
    assert [r["id"] for r in comp_body["reports"]] == [str(comp_report.id)]

    expected_caller_ids = {
        str(exec_oldest.id),
        str(exec_middle.id),
        str(exec_newest.id),
        str(exec_failed.id),
        str(comp_report.id),
    }
    all_response = await client.get("/api/v1/reports")
    assert all_response.status_code == 200, all_response.text
    all_body = all_response.json()
    assert all_body["total_count"] == 5
    assert {r["id"] for r in all_body["reports"]} == expected_caller_ids

    empty_filter_response = await client.get(
        "/api/v1/reports", params={"report_type": ""}
    )
    assert empty_filter_response.status_code == 200, empty_filter_response.text
    empty_filter_body = empty_filter_response.json()
    assert empty_filter_body["total_count"] == 5
    assert {r["id"] for r in empty_filter_body["reports"]} == expected_caller_ids


async def test_list_reports_projects_only_format_metadata_not_export_payloads(
    pg_engine: AsyncEngine,
    pg_reports_env: tuple[AsyncClient, async_sessionmaker[AsyncSession], UUID, UUID],
) -> None:
    client, factory, user_id, org_id = pg_reports_env

    async with factory() as session:
        repo = ReportRepository(session)
        format_repo = ReportFormatRepository(session)
        report = await repo.create_report(
            title="Projection Check Report",
            report_type="comprehensive",
            query="Verify list query excludes export payloads",
            user_id=user_id,
            organization_id=org_id,
            generation_status="completed",
        )
        await format_repo.create_format(
            report.id,
            "json",
            "application/json",
            b'{"body": "large-text-payload"}',
            organization_id=org_id,
            user_id=user_id,
            file_extension=".json",
        )
        await format_repo.create_format(
            report.id,
            "pdf",
            "application/pdf",
            b"%PDF-1.4\nlarge-binary-payload",
            organization_id=org_id,
            user_id=user_id,
            file_extension=".pdf",
            encoding="binary",
        )
        await session.commit()

    executed_sql: list[str] = []

    def _capture_sql(
        _conn: object,
        _cursor: object,
        statement: str,
        _parameters: object,
        _context: object,
        _executemany: bool,
    ) -> None:
        executed_sql.append(statement)

    event.listen(pg_engine.sync_engine, "before_cursor_execute", _capture_sql)
    try:
        http_response = await client.get("/api/v1/reports")
        assert http_response.status_code == 200, http_response.text
        item = http_response.json()["reports"][0]
        assert item["formats_generated"] == ["json", "pdf"]
        assert item["download_urls"] == {
            "json": f"/api/v1/reports/{report.id}/download/json",
            "pdf": f"/api/v1/reports/{report.id}/download/pdf",
        }

        async with factory() as session:
            reports = await ReportRepository(session).get_by_user_id(
                user_id, organization_id=org_id
            )
            assert len(reports) == 1
            loaded_formats = reports[0].formats
            assert [fmt.format_type for fmt in loaded_formats] == ["json", "pdf"]
            for fmt in loaded_formats:
                unloaded = sa_inspect(fmt).unloaded
                assert "format_type" not in unloaded
                assert "content_text" in unloaded
                assert "content_binary" in unloaded
    finally:
        event.remove(pg_engine.sync_engine, "before_cursor_execute", _capture_sql)

    format_queries = [sql for sql in executed_sql if "FROM report_formats" in sql]
    assert format_queries, (
        f"Expected selectinload query on report_formats, saw: {executed_sql}"
    )
    for sql in format_queries:
        assert "format_type" in sql
        assert "content_text" not in sql
        assert "content_binary" not in sql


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


async def test_list_reports_excludes_soft_deleted_formats_and_advertises_only_live_downloads(
    pg_engine: AsyncEngine,
    pg_reports_env: tuple[AsyncClient, async_sessionmaker[AsyncSession], UUID, UUID],
) -> None:
    client, factory, user_id, org_id = pg_reports_env
    live_markdown = b"# Live Report\n"

    async with factory() as session:
        repo = ReportRepository(session)
        format_repo = ReportFormatRepository(session)
        report = await repo.create_report(
            title="Live And Soft-Deleted Formats Report",
            report_type="comprehensive",
            query="List should advertise only live formats",
            user_id=user_id,
            organization_id=org_id,
            generation_status="completed",
        )
        await format_repo.create_format(
            report.id,
            "markdown",
            "text/markdown",
            live_markdown,
            organization_id=org_id,
            user_id=user_id,
            file_extension=".md",
        )
        deleted_json = await format_repo.create_format(
            report.id,
            "json",
            "application/json",
            b'{"deleted": true}',
            organization_id=org_id,
            user_id=user_id,
            file_extension=".json",
        )
        deleted_json.soft_delete()
        await session.commit()

    executed_sql: list[str] = []

    def _capture_sql(
        _conn: object,
        _cursor: object,
        statement: str,
        _parameters: object,
        _context: object,
        _executemany: bool,
    ) -> None:
        executed_sql.append(statement)

    event.listen(pg_engine.sync_engine, "before_cursor_execute", _capture_sql)
    try:
        list_response = await client.get("/api/v1/reports")
        assert list_response.status_code == 200, list_response.text
        list_body = list_response.json()
        assert list_body["total_count"] == 1
        item = list_body["reports"][0]
        assert item["formats_generated"] == ["markdown"]
        assert item["download_urls"] == {
            "markdown": f"/api/v1/reports/{report.id}/download/markdown",
        }

        detail_response = await client.get(f"/api/v1/reports/{report.id}")
        assert detail_response.status_code == 200, detail_response.text
        detail_body = detail_response.json()
        assert detail_body["formats_generated"] == ["markdown"]
        assert detail_body["download_urls"] == {
            "markdown": f"/api/v1/reports/{report.id}/download/markdown",
        }

        async with factory() as session:
            reports = await ReportRepository(session).get_by_user_id(
                user_id, organization_id=org_id
            )
            assert len(reports) == 1
            loaded_formats = reports[0].formats
            assert [fmt.format_type for fmt in loaded_formats] == ["markdown"]
            unloaded = sa_inspect(loaded_formats[0]).unloaded
            assert "format_type" not in unloaded
            assert "content_text" in unloaded
            assert "content_binary" in unloaded

        async with factory() as session:
            detail_report = await ReportRepository(session).get_report_with_formats(
                report.id, organization_id=org_id, user_id=user_id
            )
            assert detail_report is not None
            detail_formats = detail_report.formats
            assert [fmt.format_type for fmt in detail_formats] == ["markdown"]
            detail_unloaded = sa_inspect(detail_formats[0]).unloaded
            assert "format_type" not in detail_unloaded
            assert "content_text" in detail_unloaded
            assert "content_binary" in detail_unloaded
    finally:
        event.remove(pg_engine.sync_engine, "before_cursor_execute", _capture_sql)

    format_queries = [sql for sql in executed_sql if "FROM report_formats" in sql]
    assert format_queries, (
        f"Expected selectinload query on report_formats, saw: {executed_sql}"
    )
    for sql in format_queries:
        assert "format_type" in sql
        assert "deleted_at" in sql
        assert "content_text" not in sql
        assert "content_binary" not in sql

    live_download = await client.get(item["download_urls"]["markdown"])
    assert live_download.status_code == 200, live_download.text
    assert live_download.content == live_markdown

    deleted_download = await client.get(f"/api/v1/reports/{report.id}/download/json")
    assert deleted_download.status_code == 404, deleted_download.text


async def test_list_reports_report_type_filter_uses_exact_case_sensitive_match(
    pg_reports_env: tuple[AsyncClient, async_sessionmaker[AsyncSession], UUID, UUID],
) -> None:
    client, factory, user_id, org_id = pg_reports_env

    async with factory() as session:
        repo = ReportRepository(session)
        report = await repo.create_report(
            title="Lowercase Comprehensive Report",
            report_type="comprehensive",
            query="Verify case-sensitive report_type filter",
            user_id=user_id,
            organization_id=org_id,
            generation_status="completed",
        )
        await session.commit()

    exact_response = await client.get(
        "/api/v1/reports", params={"report_type": "comprehensive"}
    )
    assert exact_response.status_code == 200, exact_response.text
    exact_body = exact_response.json()
    assert exact_body["total_count"] == 1
    assert [r["id"] for r in exact_body["reports"]] == [str(report.id)]

    uppercase_response = await client.get(
        "/api/v1/reports", params={"report_type": "COMPREHENSIVE"}
    )
    assert uppercase_response.status_code == 200, uppercase_response.text
    uppercase_body = uppercase_response.json()
    assert uppercase_body["reports"] == []
    assert uppercase_body["total_count"] == 0
    assert uppercase_body["has_more"] is False


async def test_search_reports_returns_matching_report_with_live_formats(
    pg_reports_env: tuple[AsyncClient, async_sessionmaker[AsyncSession], UUID, UUID],
) -> None:
    client, factory, user_id, org_id = pg_reports_env

    async with factory() as session:
        repo = ReportRepository(session)
        format_repo = ReportFormatRepository(session)
        report = await repo.create_report(
            title="Quantum Computing Outlook",
            report_type="comprehensive",
            query="Summarize quantum advances",
            user_id=user_id,
            organization_id=org_id,
            generation_status="completed",
        )
        await format_repo.create_format(
            report.id,
            "markdown",
            "text/markdown",
            b"# Quantum Outlook\n",
            organization_id=org_id,
            user_id=user_id,
            file_extension=".md",
        )
        deleted_json = await format_repo.create_format(
            report.id,
            "json",
            "application/json",
            b'{"deleted": true}',
            organization_id=org_id,
            user_id=user_id,
            file_extension=".json",
        )
        deleted_json.soft_delete()
        await session.commit()

    response = await client.post(
        "/api/v1/reports/search",
        json={"search_term": "Quantum"},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["total_count"] == 1
    item = body["reports"][0]
    assert item["id"] == str(report.id)
    assert item["formats_generated"] == ["markdown"]
    assert item["download_urls"] == {
        "markdown": f"/api/v1/reports/{report.id}/download/markdown",
    }


async def test_list_and_search_reports_paginate_deterministically_when_created_at_ties(
    pg_reports_env: tuple[AsyncClient, async_sessionmaker[AsyncSession], UUID, UUID],
) -> None:
    client, factory, user_id, org_id = pg_reports_env
    tied_time = datetime(2026, 12, 10, 12, 0, tzinfo=UTC)
    low_id = UUID("10000000-0000-0000-0000-00000000000a")
    mid_id = UUID("20000000-0000-0000-0000-00000000000b")
    high_id = UUID("30000000-0000-0000-0000-00000000000c")

    async with factory() as session:
        repo = ReportRepository(session)
        # Insert out of ID order with identical timestamps so physical heap order
        # differs from deterministic (created_at DESC, id DESC) order.
        for report_id, label in (
            (mid_id, "Tied Report Mid"),
            (low_id, "Tied Report Low"),
            (high_id, "Tied Report High"),
        ):
            await repo.create_report(
                id=report_id,
                title=label,
                report_type="comprehensive",
                query="Tied timestamp pagination",
                user_id=user_id,
                organization_id=org_id,
                generation_status="completed",
                created_at=tied_time,
            )
        await session.commit()

    expected_ids = [str(high_id), str(mid_id), str(low_id)]

    list_ids: list[str] = []
    for page in (1, 2, 3):
        resp = await client.get(
            "/api/v1/reports", params={"page": page, "page_size": 1}
        )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["total_count"] == 3
        assert len(body["reports"]) == 1
        list_ids.append(body["reports"][0]["id"])
    assert list_ids == expected_ids

    search_ids: list[str] = []
    for offset in (0, 1, 2):
        resp = await client.post(
            "/api/v1/reports/search",
            json={"search_term": "Tied Report", "limit": 1, "offset": offset},
        )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["total_count"] == 3
        assert len(body["reports"]) == 1
        search_ids.append(body["reports"][0]["id"])
    assert search_ids == expected_ids
