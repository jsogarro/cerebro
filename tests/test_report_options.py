"""Tests for N5 report options: include_methodology, removed fields/settings, minimums."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import event
from sqlalchemy import inspect as sa_inspect
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from src.api.routes.reports import CreateReportRequest
from src.auth.models import TokenPayload
from src.middleware.auth_middleware import get_jwt_service
from src.middleware.tenant_context import TenantContext, get_tenant_context
from src.models.db.base import Base
from src.models.db.generated_report import GeneratedReport, ReportFormat
from src.models.db.session import get_session
from src.models.report import ReportGenerationRequest, ReportType
from src.repositories.report_repository import ReportFormatRepository, ReportRepository
from src.services.report_config import ReportQualityConfig, ReportSettings

USER_ID = uuid4()
ORG_ID = uuid4()

REMOVED_REPORT_SETTINGS = (
    "max_report_size_mb",
    "default_format",
    "default_citation_style",
    "custom_css_path",
    "generation_timeout_seconds",
    "max_concurrent_generations",
    "template_cache_ttl_seconds",
    "min_word_count",
    "min_sources",
)

EXPECTED_QUALITY_MINIMUMS: dict[ReportType, tuple[int, int]] = {
    ReportType.EXECUTIVE_SUMMARY: (300, 3),
    ReportType.LITERATURE_REVIEW: (1500, 15),
    ReportType.METHODOLOGY_REPORT: (800, 5),
    ReportType.SYNTHESIS_REPORT: (1000, 8),
    ReportType.ACADEMIC_PAPER: (2500, 20),
    ReportType.COMPREHENSIVE: (2000, 10),
}


class _JWT:
    async def validate_token(self, token: str) -> TokenPayload:
        now = datetime.now(UTC)
        return TokenPayload(
            sub=str(USER_ID),
            email="reports-options@example.com",
            organization_id=str(ORG_ID),
            jti="jti-report-options",
            iat=now,
            exp=now + timedelta(minutes=5),
            device_id=None,
            mfa=False,
        )


@pytest.fixture
async def reports_client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[AsyncClient]:
    """HTTP client wired to a real in-memory DB and real report services."""
    from src.api.main import app

    db_file = tmp_path / "reports_options.db"
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_file}")
    async with engine.begin() as connection:
        await connection.run_sync(
            Base.metadata.create_all,
            tables=[
                Base.metadata.tables[GeneratedReport.__tablename__],
                Base.metadata.tables[ReportFormat.__tablename__],
            ],
        )
    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    storage_dir = tmp_path / "storage"
    report_settings = ReportSettings(report_storage_path=str(storage_dir))
    monkeypatch.setattr(
        "src.api.routes.reports.create_report_settings", lambda: report_settings
    )
    monkeypatch.setattr("src.api.routes.reports.get_session_factory", lambda: factory)

    async def override_session() -> AsyncIterator[AsyncSession]:
        async with factory() as db_session:
            yield db_session

    async def override_tenant() -> TenantContext:
        return TenantContext(user_id=str(USER_ID), organization_id=str(ORG_ID))

    app.dependency_overrides[get_session] = override_session
    app.dependency_overrides[get_tenant_context] = override_tenant
    app.dependency_overrides[get_jwt_service] = _JWT
    try:
        transport = ASGITransport(app=app)
        async with AsyncClient(
            transport=transport,
            base_url="http://test",
            headers={"Authorization": "Bearer test-token"},
        ) as client:
            yield client
    finally:
        for dependency in (get_session, get_tenant_context, get_jwt_service):
            app.dependency_overrides.pop(dependency, None)
        await engine.dispose()


async def _generate_and_download_json(
    client: AsyncClient, *, include_methodology: bool
) -> dict[str, Any]:
    response = await client.post(
        "/api/v1/reports/generate",
        json={
            "title": "Comprehensive Methodology Toggle",
            "query": "Does include_methodology toggle the methodology section?",
            "domains": ["AI"],
            "report_type": "comprehensive",
            "formats": ["json"],
            "include_methodology": include_methodology,
            "workflow_data": {
                "aggregated_results": {
                    "methodologies": {
                        "recommended_approaches": ["Systematic review"],
                        "statistical_methods": ["Meta-analysis"],
                    }
                }
            },
        },
    )
    assert response.status_code == 202, response.text
    report_id = response.json()["id"]

    status_resp = await client.get(f"/api/v1/reports/{report_id}")
    assert status_resp.status_code == 200
    status_body = status_resp.json()
    assert status_body["generation_status"] == "completed"

    download_url = status_body["download_urls"]["json"]
    assert download_url == f"/api/v1/reports/{report_id}/download/json"
    download = await client.get(download_url)
    assert download.status_code == 200
    payload: dict[str, Any] = json.loads(download.content.decode("utf-8"))
    return payload


async def test_generate_report_honours_include_methodology_end_to_end(
    reports_client: AsyncClient,
) -> None:
    with_methodology = await _generate_and_download_json(
        reports_client, include_methodology=True
    )
    without_methodology = await _generate_and_download_json(
        reports_client, include_methodology=False
    )

    with_titles = [section["title"] for section in with_methodology["sections"]]
    without_titles = [section["title"] for section in without_methodology["sections"]]

    assert "Methodology" in with_titles
    methodology_idx = with_titles.index("Methodology")
    assert methodology_idx > 0
    assert methodology_idx < len(with_titles) - 1
    assert without_titles == [title for title in with_titles if title != "Methodology"]


async def test_notify_completion_field_is_removed_and_post_uses_existing_extra_policy(
    reports_client: AsyncClient,
) -> None:
    assert "notify_completion" not in CreateReportRequest.model_fields
    assert "notify_completion" not in ReportGenerationRequest.model_fields

    # CreateReportRequest uses Pydantic BaseModel's default extra policy ("ignore").
    assert CreateReportRequest.model_config.get("extra") is None
    parsed = CreateReportRequest.model_validate(
        {
            "title": "Extra field policy check",
            "query": "Is notify_completion ignored?",
            "notify_completion": True,
        }
    )
    assert not hasattr(parsed, "notify_completion")

    response = await reports_client.post(
        "/api/v1/reports/generate",
        json={
            "title": "Extra field HTTP check",
            "query": "Is notify_completion ignored over HTTP?",
            "formats": ["json"],
            "notify_completion": True,
        },
    )
    assert response.status_code == 202


async def test_list_reports_projects_only_format_metadata_not_payloads(
    tmp_path: Path,
) -> None:
    db_file = tmp_path / "projection_check.db"
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_file}")
    async with engine.begin() as connection:
        await connection.run_sync(
            Base.metadata.create_all,
            tables=[
                Base.metadata.tables[GeneratedReport.__tablename__],
                Base.metadata.tables[ReportFormat.__tablename__],
            ],
        )
    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    async with factory() as session:
        repo = ReportRepository(session)
        format_repo = ReportFormatRepository(session)
        report = await repo.create_report(
            title="Projection Report",
            report_type="comprehensive",
            query="Does list avoid loading export payloads?",
            user_id=USER_ID,
            organization_id=ORG_ID,
            generation_status="completed",
        )
        await format_repo.create_format(
            report.id,
            "json",
            "application/json",
            b'{"body": "text-payload"}',
            organization_id=ORG_ID,
            user_id=USER_ID,
            file_extension=".json",
        )
        await format_repo.create_format(
            report.id,
            "pdf",
            "application/pdf",
            b"%PDF-1.4\nbinary-payload",
            organization_id=ORG_ID,
            user_id=USER_ID,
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

    event.listen(engine.sync_engine, "before_cursor_execute", _capture_sql)
    try:
        async with factory() as session:
            reports = await ReportRepository(session).get_by_user_id(
                USER_ID, organization_id=ORG_ID
            )
            assert len(reports) == 1
            formats = reports[0].formats
            assert [fmt.format_type for fmt in formats] == ["json", "pdf"]
            for fmt in formats:
                unloaded = sa_inspect(fmt).unloaded
                assert "format_type" not in unloaded
                assert "content_text" in unloaded
                assert "content_binary" in unloaded
    finally:
        event.remove(engine.sync_engine, "before_cursor_execute", _capture_sql)
        await engine.dispose()

    format_queries = [sql for sql in executed_sql if "FROM report_formats" in sql]
    assert format_queries
    for sql in format_queries:
        assert "format_type" in sql
        assert "content_text" not in sql
        assert "content_binary" not in sql


async def test_list_reports_excludes_soft_deleted_formats_and_keeps_projection(
    tmp_path: Path,
) -> None:
    db_file = tmp_path / "soft_deleted_formats.db"
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_file}")
    async with engine.begin() as connection:
        await connection.run_sync(
            Base.metadata.create_all,
            tables=[
                Base.metadata.tables[GeneratedReport.__tablename__],
                Base.metadata.tables[ReportFormat.__tablename__],
            ],
        )
    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    async with factory() as session:
        repo = ReportRepository(session)
        format_repo = ReportFormatRepository(session)
        report = await repo.create_report(
            title="Live And Deleted Formats Report",
            report_type="comprehensive",
            query="Does list exclude soft-deleted formats while keeping projection?",
            user_id=USER_ID,
            organization_id=ORG_ID,
            generation_status="completed",
        )
        await format_repo.create_format(
            report.id,
            "markdown",
            "text/markdown",
            b"# Live Markdown\n",
            organization_id=ORG_ID,
            user_id=USER_ID,
            file_extension=".md",
        )
        deleted_json = await format_repo.create_format(
            report.id,
            "json",
            "application/json",
            b'{"deleted": true}',
            organization_id=ORG_ID,
            user_id=USER_ID,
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

    event.listen(engine.sync_engine, "before_cursor_execute", _capture_sql)
    try:
        async with factory() as session:
            reports = await ReportRepository(session).get_by_user_id(
                USER_ID, organization_id=ORG_ID
            )
            assert len(reports) == 1
            formats = reports[0].formats
            assert [fmt.format_type for fmt in formats] == ["markdown"]
            unloaded = sa_inspect(formats[0]).unloaded
            assert "format_type" not in unloaded
            assert "content_text" in unloaded
            assert "content_binary" in unloaded
    finally:
        event.remove(engine.sync_engine, "before_cursor_execute", _capture_sql)
        await engine.dispose()

    format_queries = [sql for sql in executed_sql if "FROM report_formats" in sql]
    assert format_queries
    for sql in format_queries:
        assert "format_type" in sql
        assert "deleted_at" in sql
        assert "content_text" not in sql
        assert "content_binary" not in sql


def test_dead_report_settings_are_removed() -> None:
    remaining = set(ReportSettings.model_fields) & set(REMOVED_REPORT_SETTINGS)
    assert remaining == set()


def test_quality_minimums_table_covers_every_report_type() -> None:
    assert set(EXPECTED_QUALITY_MINIMUMS) == set(ReportType)


@pytest.mark.parametrize(
    ("report_type", "expected_words", "expected_sources"),
    [
        (report_type, words, sources)
        for report_type, (words, sources) in EXPECTED_QUALITY_MINIMUMS.items()
    ],
)
def test_quality_minimums_unchanged_for_each_report_type(
    report_type: ReportType,
    expected_words: int,
    expected_sources: int,
) -> None:
    quality_config = ReportQualityConfig(ReportSettings())

    assert quality_config.get_min_word_count(report_type) == expected_words
    assert quality_config.get_min_sources(report_type) == expected_sources
