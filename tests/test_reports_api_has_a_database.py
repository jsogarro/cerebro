"""Regression tests for the mounted reports API database wiring."""

import importlib.util
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

from fastapi import BackgroundTasks
from sqlalchemy import event, inspect
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.orm import sessionmaker

from src.api.routes.reports import (
    CreateReportRequest,
    ReportResponse,
    ReportSearchRequest,
    download_report,
    generate_report,
    get_report,
    get_report_services,
    get_report_statistics,
    search_reports,
    verify_report_integrity,
)
from src.middleware.tenant_context import TenantContext
from src.models.db.base import Base
from src.models.db.generated_report import GeneratedReport, ReportFormat
from src.repositories.report_repository import (
    ReportFormatRepository,
    ReportRepository,
)
from src.services.report_config import ReportSettings
from src.services.report_storage import ReportStorageService


async def test_report_services_are_bound_to_the_request_session(tmp_path, monkeypatch):
    """The mounted reports factory must build real session-backed services."""
    settings = ReportSettings(report_storage_path=str(tmp_path))
    monkeypatch.setattr(
        "src.api.routes.reports.create_report_settings", lambda: settings
    )

    async with AsyncSession() as session:
        generator, storage_service, report_repo, format_repo = get_report_services(
            session
        )

    assert generator is not None
    assert isinstance(report_repo, ReportRepository)
    assert isinstance(format_repo, ReportFormatRepository)
    assert isinstance(storage_service, ReportStorageService)
    assert report_repo.session is session
    assert format_repo.session is session
    assert storage_service.report_repo is report_repo
    assert storage_service.format_repo is format_repo


async def test_generate_route_persists_real_pending_report(tmp_path, monkeypatch):
    """The mounted route returns the durable row it queues for generation."""
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async_session = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    async with engine.begin() as connection:
        await connection.run_sync(
            Base.metadata.create_all,
            tables=[GeneratedReport.__table__, ReportFormat.__table__],
        )

    settings = ReportSettings(report_storage_path=str(tmp_path))
    monkeypatch.setattr(
        "src.api.routes.reports.create_report_settings", lambda: settings
    )
    user_id = uuid4()
    organization_id = uuid4()
    request = CreateReportRequest(
        title="Durable report",
        query="Which reports are durable?",
        workflow_data={
            "title": "caller cannot replace this",
            "query": "caller cannot replace this",
        },
    )

    async with async_session() as session:
        background_tasks = BackgroundTasks()
        response = await generate_report(
            request,
            background_tasks,
            session,
            TenantContext(str(user_id), str(organization_id)),
        )

        assert isinstance(response, ReportResponse)
        assert response.id != UUID("00000000-0000-0000-0000-000000000000")
        assert response.created_at != "2024-01-01T00:00:00Z"
        assert response.generation_status == "pending"
        assert len(background_tasks.tasks) == 1
        assert background_tasks.tasks[0].args[1] == response.id

        persisted = await session.get(GeneratedReport, response.id)
        assert persisted is not None
        assert persisted.organization_id == organization_id
        assert persisted.user_id == user_id
        assert persisted.title == request.title
        assert persisted.query == request.query

    await engine.dispose()


async def test_statistics_route_uses_the_request_session_and_tenant_scope(
    tmp_path, monkeypatch
):
    """The mounted statistics handler uses the live session-backed factory."""
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async_session = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    async with engine.begin() as connection:
        await connection.run_sync(
            Base.metadata.create_all,
            tables=[GeneratedReport.__table__, ReportFormat.__table__],
        )

    settings = ReportSettings(report_storage_path=str(tmp_path))
    monkeypatch.setattr(
        "src.api.routes.reports.create_report_settings", lambda: settings
    )
    user_id = uuid4()
    organization_id = uuid4()
    report_dir = tmp_path / str(uuid4())
    report_dir.mkdir()
    report_file = report_dir / "report.html"
    report_file.write_bytes(b"request session report")

    async with async_session() as session:
        report_repo = ReportRepository(session)
        report = await report_repo.create_report(
            title="Request-backed report",
            report_type="comprehensive",
            query="request session",
            user_id=user_id,
            organization_id=organization_id,
            generation_status="completed",
            storage_path=str(report_dir),
        )
        report_dir.rename(tmp_path / str(report.id))
        report.storage_path = str(tmp_path / str(report.id))
        await session.commit()

        response = await get_report_statistics(
            user_id=None,
            days=30,
            session=session,
            tenant_context=TenantContext(str(user_id), str(organization_id)),
        )

    await engine.dispose()

    assert response.total_reports == 1
    assert response.storage_statistics["total_files"] == 1


async def test_report_repository_scopes_reads_search_stats_and_deletes_by_tenant():
    """Foreign tenant rows remain indistinguishable from missing report IDs."""
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async_session = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    async with engine.begin() as connection:
        await connection.run_sync(
            Base.metadata.create_all,
            tables=[GeneratedReport.__table__, ReportFormat.__table__],
        )

    first_user = uuid4()
    second_user = uuid4()
    first_org = uuid4()
    second_org = uuid4()
    async with async_session() as session:
        report_repo = ReportRepository(session)
        format_repo = ReportFormatRepository(session)
        first_report = await report_repo.create_report(
            title="First tenant report",
            report_type="comprehensive",
            query="tenant isolation",
            user_id=first_user,
            organization_id=first_org,
            generation_status="completed",
            formats_generated=[],
        )
        second_report = await report_repo.create_report(
            title="Second tenant report",
            report_type="comprehensive",
            query="tenant isolation",
            user_id=second_user,
            organization_id=second_org,
            generation_status="completed",
            formats_generated=[],
        )
        await format_repo.create_format(
            first_report.id,
            "html",
            "text/html",
            b"first tenant",
            file_extension=".html",
            organization_id=first_org,
            user_id=first_user,
        )
        await session.commit()

        assert (
            await report_repo.get_report_with_formats(
                first_report.id,
                organization_id=first_org,
                user_id=first_user,
            )
        ) is not None
        assert (
            await report_repo.get_report_with_formats(
                first_report.id,
                organization_id=second_org,
                user_id=second_user,
            )
        ) is None
        assert (
            await format_repo.get_by_report_and_format(
                first_report.id,
                "html",
                organization_id=second_org,
                user_id=second_user,
            )
        ) is None

        reports, total_count = await report_repo.search_reports(
            "tenant isolation",
            user_id=first_user,
            organization_id=first_org,
        )
        assert [report.id for report in reports] == [first_report.id]
        assert total_count == 1

        stats = await report_repo.get_report_statistics(
            user_id=first_user,
            organization_id=first_org,
        )
        assert stats["total_reports"] == 1

        assert (
            await report_repo.delete_report(
                first_report.id,
                organization_id=second_org,
                user_id=second_user,
            )
            is False
        )
        assert (
            await report_repo.get_report_with_formats(
                first_report.id,
                organization_id=first_org,
                user_id=first_user,
            )
        ) is not None
        assert (
            await report_repo.get_report_with_formats(
                second_report.id,
                organization_id=second_org,
                user_id=second_user,
            )
        ) is not None

    await engine.dispose()


def _load_migration(filename: str):
    """Load a migration without relying on versions being a package."""
    path = next(Path(__file__).parents[1].glob(f"alembic/versions/{filename}"))
    spec = importlib.util.spec_from_file_location(f"migration_{path.stem}", path)
    assert spec is not None and spec.loader is not None
    migration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(migration)
    return migration


def _load_reports_migration():
    return _load_migration("c4a8d1e2f307_add_generated_report_tables.py")


def _load_report_indexes_migration():
    return _load_migration("d9a3c5e7b1f4_add_report_filter_indexes.py")


async def test_reports_migration_matches_models_and_downgrades_cleanly():
    """The new migration creates the declared shape and removes both tables."""
    migration = _load_reports_migration()
    indexes_migration = _load_report_indexes_migration()
    assert migration.down_revision == "7b1e4c9d2a08"
    assert indexes_migration.down_revision == "f3b8a6d2c4e1"

    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as connection:
        await connection.run_sync(_run_migration_upgrade, migration)
        await connection.run_sync(_run_migration_upgrade, indexes_migration)

        def inspect_schema(sync_connection):
            database_inspector = inspect(sync_connection)
            for model in (GeneratedReport, ReportFormat):
                table_name = model.__tablename__
                model_columns = {
                    column.name: column.nullable for column in model.__table__.columns
                }
                database_columns = {
                    column["name"]: column["nullable"]
                    for column in database_inspector.get_columns(table_name)
                }
                assert database_columns == model_columns

                model_indexes = {
                    index.name: tuple(column.name for column in index.columns)
                    for index in model.__table__.indexes
                }
                database_indexes = {
                    index["name"]: tuple(index["column_names"])
                    for index in database_inspector.get_indexes(table_name)
                }
                assert database_indexes == model_indexes

            model_foreign_keys = {
                (
                    foreign_key.parent.name,
                    foreign_key.target_fullname,
                    foreign_key.ondelete,
                )
                for model in (GeneratedReport, ReportFormat)
                for column in model.__table__.columns
                for foreign_key in column.foreign_keys
            }
            database_foreign_keys = {
                (
                    foreign_key["constrained_columns"][0],
                    f"{foreign_key['referred_table']}.{foreign_key['referred_columns'][0]}",
                    foreign_key["options"].get("ondelete"),
                )
                for table_name in ("generated_reports", "report_formats")
                for foreign_key in database_inspector.get_foreign_keys(table_name)
            }
            assert database_foreign_keys == model_foreign_keys

        await connection.run_sync(inspect_schema)
        await connection.run_sync(_run_migration_downgrade, indexes_migration)
        await connection.run_sync(_run_migration_downgrade, migration)
        await connection.run_sync(
            lambda sync_connection: assert_report_tables_absent(sync_connection)
        )
    await engine.dispose()


def _run_migration_upgrade(sync_connection, migration) -> None:
    """Run one revision inside an Alembic operations context."""
    from alembic.migration import MigrationContext
    from alembic.operations import Operations

    context = MigrationContext.configure(sync_connection)
    with Operations.context(context):
        migration.upgrade()


def _run_migration_downgrade(sync_connection, migration) -> None:
    """Run the matching downgrade inside an Alembic operations context."""
    from alembic.migration import MigrationContext
    from alembic.operations import Operations

    context = MigrationContext.configure(sync_connection)
    with Operations.context(context):
        migration.downgrade()


def assert_report_tables_absent(sync_connection) -> None:
    """Assert the migration removes both report tables."""
    database_inspector = inspect(sync_connection)
    assert not database_inspector.has_table("generated_reports")
    assert not database_inspector.has_table("report_formats")


def test_reports_migration_column_types_and_server_defaults_match_models():
    """Types and server defaults agree with the ORM as Postgres would build them.

    The SQLite round trip above cannot see this: SQLite reflects every UUID
    column as NUMERIC and drops length on some types, so the comparison is
    made on the columns the migration declares, compiled for Postgres.
    """
    from types import SimpleNamespace

    from sqlalchemy.dialects import postgresql

    migration = _load_reports_migration()
    declared: dict[str, dict[str, Any]] = {}
    migration.op = SimpleNamespace(
        create_table=lambda name, *items, **_: declared.setdefault(
            name, {item.name: item for item in items if hasattr(item, "type")}
        ),
        create_index=lambda *_, **__: None,
    )
    migration.upgrade()

    dialect = postgresql.dialect()

    def shape(column: Any) -> tuple[str, str | None]:
        default = column.server_default
        return (
            column.type.compile(dialect=dialect),
            None if default is None else str(default.arg.compile(dialect=dialect)),
        )

    for model in (GeneratedReport, ReportFormat):
        migration_columns = declared[model.__tablename__]
        assert set(migration_columns) == {c.name for c in model.__table__.columns}
        for column in model.__table__.columns:
            assert shape(migration_columns[column.name]) == shape(column), (
                f"{model.__tablename__}.{column.name}"
            )


def test_report_filter_columns_are_indexed():
    """Repository filters on project, user and report FK must have an index."""

    def index_columns(model):
        return {
            tuple(column.name for column in index.columns)
            for index in model.__table__.indexes
        }

    assert {
        ("organization_id", "project_id", "created_at"),
        ("organization_id", "user_id", "created_at"),
    } <= index_columns(GeneratedReport)
    assert ("report_id",) in index_columns(ReportFormat)


async def test_search_route_eager_loads_live_formats_in_fresh_session(
    tmp_path, monkeypatch
):
    """POST /search must eager-load only live formats so response serialization does not raise MissingGreenlet."""
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async_session = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    async with engine.begin() as connection:
        await connection.run_sync(
            Base.metadata.create_all,
            tables=[GeneratedReport.__table__, ReportFormat.__table__],
        )

    settings = ReportSettings(report_storage_path=str(tmp_path))
    monkeypatch.setattr(
        "src.api.routes.reports.create_report_settings", lambda: settings
    )
    user_id = uuid4()
    organization_id = uuid4()

    async with async_session() as seed_session:
        report_repo = ReportRepository(seed_session)
        format_repo = ReportFormatRepository(seed_session)
        report = await report_repo.create_report(
            title="Quantum Computing Outlook",
            report_type="comprehensive",
            query="Summarize quantum advances",
            user_id=user_id,
            organization_id=organization_id,
            generation_status="completed",
        )
        await format_repo.create_format(
            report.id,
            "markdown",
            "text/markdown",
            b"# Quantum Outlook\n",
            file_extension=".md",
            organization_id=organization_id,
            user_id=user_id,
        )
        deleted_json = await format_repo.create_format(
            report.id,
            "json",
            "application/json",
            b'{"deleted": true}',
            file_extension=".json",
            organization_id=organization_id,
            user_id=user_id,
        )
        deleted_json.soft_delete()
        await seed_session.commit()

    async with async_session() as request_session:
        response = await search_reports(
            ReportSearchRequest(search_term="Quantum"),
            session=request_session,
            tenant_context=TenantContext(str(user_id), str(organization_id)),
        )

    await engine.dispose()

    assert response.total_count == 1
    assert len(response.reports) == 1
    item = response.reports[0]
    assert item.id == report.id
    assert item.formats_generated == ["markdown"]
    assert item.download_urls == {
        "markdown": f"/api/v1/reports/{report.id}/download/markdown",
    }


async def test_report_detail_excludes_soft_deleted_formats(tmp_path, monkeypatch):
    """GET /{report_id} must not advertise soft-deleted report formats."""
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async_session = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    async with engine.begin() as connection:
        await connection.run_sync(
            Base.metadata.create_all,
            tables=[GeneratedReport.__table__, ReportFormat.__table__],
        )

    settings = ReportSettings(report_storage_path=str(tmp_path))
    monkeypatch.setattr(
        "src.api.routes.reports.create_report_settings", lambda: settings
    )
    user_id = uuid4()
    organization_id = uuid4()

    async with async_session() as seed_session:
        report_repo = ReportRepository(seed_session)
        format_repo = ReportFormatRepository(seed_session)
        report = await report_repo.create_report(
            title="Report Detail Formats",
            report_type="comprehensive",
            query="Detail should exclude soft-deleted formats",
            user_id=user_id,
            organization_id=organization_id,
            generation_status="completed",
        )
        await format_repo.create_format(
            report.id,
            "markdown",
            "text/markdown",
            b"# Live\n",
            file_extension=".md",
            organization_id=organization_id,
            user_id=user_id,
        )
        deleted_json = await format_repo.create_format(
            report.id,
            "json",
            "application/json",
            b'{"deleted": true}',
            file_extension=".json",
            organization_id=organization_id,
            user_id=user_id,
        )
        deleted_json.soft_delete()
        await seed_session.commit()

    async with async_session() as request_session:
        detail = await get_report(
            report.id,
            session=request_session,
            tenant_context=TenantContext(str(user_id), str(organization_id)),
        )

    await engine.dispose()

    assert detail.formats_generated == ["markdown"]
    assert detail.download_urls == {
        "markdown": f"/api/v1/reports/{report.id}/download/markdown",
    }


async def test_report_queries_order_by_id_as_secondary_sort_key_on_created_at_ties():
    """Every created_at ordering must break ties with GeneratedReport.id DESC."""
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async_session = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    async with engine.begin() as connection:
        await connection.run_sync(
            Base.metadata.create_all,
            tables=[GeneratedReport.__table__, ReportFormat.__table__],
        )

    user_id = uuid4()
    organization_id = uuid4()
    project_id = uuid4()
    tied_time = datetime(2026, 12, 10, 12, 0, tzinfo=UTC)
    low_id = UUID("10000000-0000-0000-0000-00000000000a")
    mid_id = UUID("20000000-0000-0000-0000-00000000000b")
    high_id = UUID("30000000-0000-0000-0000-00000000000c")

    async with async_session() as seed_session:
        repo = ReportRepository(seed_session)
        for report_id, label in (
            (mid_id, "Tied Mid"),
            (low_id, "Tied Low"),
            (high_id, "Tied High"),
        ):
            await repo.create_report(
                id=report_id,
                project_id=project_id,
                title=label,
                report_type="comprehensive",
                query="Tied timestamp query",
                user_id=user_id,
                organization_id=organization_id,
                generation_status="completed",
                is_public=True,
                created_at=tied_time,
            )
        await seed_session.commit()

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
        async with async_session() as session:
            repo = ReportRepository(session)
            expected_ids = [high_id, mid_id, low_id]

            paged_ids = [
                (
                    await repo.get_by_user_id(
                        user_id,
                        limit=1,
                        offset=offset,
                        organization_id=organization_id,
                    )
                )[0].id
                for offset in (0, 1, 2)
            ]
            assert paged_ids == expected_ids

            search_ids = [
                (
                    await repo.search_reports(
                        "Tied",
                        user_id=user_id,
                        limit=1,
                        offset=offset,
                        organization_id=organization_id,
                    )
                )[0][0].id
                for offset in (0, 1, 2)
            ]
            assert search_ids == expected_ids

            assert [
                r.id
                for r in await repo.get_by_project_id(
                    project_id, organization_id=organization_id, user_id=user_id
                )
            ] == expected_ids
            assert [
                r.id
                for r in await repo.get_public_reports(organization_id=organization_id)
            ] == expected_ids
            assert [
                r.id
                for r in await repo.get_reports_by_status(
                    "completed", organization_id=organization_id, user_id=user_id
                )
            ] == expected_ids
            await repo.get_failed_reports(
                organization_id=organization_id, user_id=user_id
            )
    finally:
        event.remove(engine.sync_engine, "before_cursor_execute", _capture_sql)

    await engine.dispose()

    ordered_queries = [
        sql
        for sql in executed_sql
        if "ORDER BY generated_reports.created_at DESC" in sql
    ]
    assert len(ordered_queries) >= 6
    for sql in ordered_queries:
        assert (
            "ORDER BY generated_reports.created_at DESC, generated_reports.id DESC"
            in sql
        )


async def test_verify_report_integrity_returns_ok_for_valid_markdown_in_fresh_session(
    tmp_path, monkeypatch
):
    """GET /{report_id}/integrity must load file_path/file_hash without MissingGreenlet."""
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async_session = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    async with engine.begin() as connection:
        await connection.run_sync(
            Base.metadata.create_all,
            tables=[GeneratedReport.__table__, ReportFormat.__table__],
        )

    settings = ReportSettings(report_storage_path=str(tmp_path))
    monkeypatch.setattr(
        "src.api.routes.reports.create_report_settings", lambda: settings
    )
    user_id = uuid4()
    organization_id = uuid4()
    markdown_bytes = b"# Integrity Report\n\nAll sections verified.\n"
    markdown_file = tmp_path / "integrity.md"
    markdown_file.write_bytes(markdown_bytes)

    async with async_session() as seed_session:
        report_repo = ReportRepository(seed_session)
        format_repo = ReportFormatRepository(seed_session)
        report = await report_repo.create_report(
            title="Integrity Check Report",
            report_type="comprehensive",
            query="Verify markdown report integrity",
            user_id=user_id,
            organization_id=organization_id,
            generation_status="completed",
        )
        await format_repo.create_format(
            report.id,
            "markdown",
            "text/markdown",
            markdown_bytes,
            file_path=str(markdown_file),
            file_extension=".md",
            organization_id=organization_id,
            user_id=user_id,
        )
        deleted_json = await format_repo.create_format(
            report.id,
            "json",
            "application/json",
            b'{"deleted": true}',
            file_path=str(tmp_path / "missing-deleted.json"),
            file_extension=".json",
            organization_id=organization_id,
            user_id=user_id,
        )
        deleted_json.soft_delete()
        await seed_session.commit()

    async with async_session() as request_session:
        integrity = await verify_report_integrity(
            report.id,
            session=request_session,
            tenant_context=TenantContext(str(user_id), str(organization_id)),
        )

    await engine.dispose()

    assert integrity["status"] == "ok", integrity
    assert integrity["formats_checked"] == 1
    assert integrity["formats_valid"] == 1
    assert integrity["formats_invalid"] == []
    assert integrity["missing_files"] == []
    assert integrity["errors"] == []


async def test_download_report_reads_file_path_in_fresh_session(tmp_path, monkeypatch):
    """Disk-backed report formats expose file_path on detail load and stream via download."""
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async_session = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    async with engine.begin() as connection:
        await connection.run_sync(
            Base.metadata.create_all,
            tables=[GeneratedReport.__table__, ReportFormat.__table__],
        )

    settings = ReportSettings(report_storage_path=str(tmp_path))
    monkeypatch.setattr(
        "src.api.routes.reports.create_report_settings", lambda: settings
    )
    user_id = uuid4()
    organization_id = uuid4()
    markdown_bytes = b"# Disk-backed Report\n\nServed from file_path.\n"
    markdown_file = tmp_path / "disk_report.md"
    markdown_file.write_bytes(markdown_bytes)

    async with async_session() as seed_session:
        report_repo = ReportRepository(seed_session)
        format_repo = ReportFormatRepository(seed_session)
        report = await report_repo.create_report(
            title="Disk Download Report",
            report_type="comprehensive",
            query="Download markdown from file_path",
            user_id=user_id,
            organization_id=organization_id,
            generation_status="completed",
        )
        fmt = await format_repo.create_format(
            report.id,
            "markdown",
            "text/markdown",
            markdown_bytes,
            file_path=str(markdown_file),
            file_extension=".md",
            organization_id=organization_id,
            user_id=user_id,
        )
        fmt.content_text = None
        fmt.content_binary = None
        await seed_session.commit()

    async with async_session() as request_session:
        loaded = await ReportRepository(request_session).get_report_with_formats(
            report.id,
            organization_id=organization_id,
            user_id=user_id,
        )
        assert loaded is not None
        assert len(loaded.formats) == 1
        assert loaded.formats[0].file_path == str(markdown_file)

        response = await download_report(
            report.id,
            "markdown",
            session=request_session,
            tenant_context=TenantContext(str(user_id), str(organization_id)),
        )
        body = b"".join([chunk async for chunk in response.body_iterator])

    await engine.dispose()

    assert response.status_code == 200
    assert body == markdown_bytes
