"""Migration, schema, constraint, isolation, and RLS role tests for ``library_passages``."""

from __future__ import annotations

import os
import subprocess
import sys
import uuid
from collections.abc import AsyncIterator, Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
import pytest_asyncio
from sqlalchemy import CheckConstraint, text
from sqlalchemy.exc import DBAPIError, IntegrityError
from sqlalchemy.ext.asyncio import (
    AsyncConnection,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from testcontainers.postgres import PostgresContainer

from src.models.db.base import Base
from src.models.db.library_passage import EMBEDDING_DIMENSIONS, LibraryPassage
from src.models.db.session import tenant_session
from src.models.db.uploaded_document import UploadedDocument
from src.models.db.user import User
from src.repositories.library_passage_repository import (
    LibraryPassageRepository,
    PublicPassageRecord,
    UploadPassageRecord,
)
from src.repositories.uploaded_document_repository import UploadedDocumentRepository
from tests.integration.container_lifecycle import managed_postgres_container

pytestmark = [pytest.mark.integration, pytest.mark.slow]

REPO_ROOT = Path(__file__).resolve().parents[2]
ALEMBIC = Path(sys.executable).parent / "alembic"
TABLE_NAME = "library_passages"
PREVIOUS_HEAD = "b2c3d4e5f6a7"
PASSWORDS = {
    "cerebro_migrator": "migrator-pw",
    "cerebro_app": "app-pw",
    "cerebro_maint": "maint-pw",
}


@pytest_asyncio.fixture(autouse=True)
async def cleanup_database() -> AsyncIterator[None]:
    yield


@pytest_asyncio.fixture(autouse=True)
async def cleanup_redis() -> AsyncIterator[None]:
    yield


def _unit_vec(seed: float = 1.0) -> list[float]:
    vec = [0.0] * EMBEDDING_DIMENSIONS
    vec[0] = seed
    return vec


def _alembic(url: str, *args: str, **env: str) -> str:
    result = subprocess.run(
        [str(ALEMBIC), *args],
        cwd=REPO_ROOT,
        env={**os.environ, "DATABASE_URL": url, **env},
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"
    return result.stdout


def _apply_roles(url: str) -> None:
    result = subprocess.run(
        [sys.executable, "docker/apply_roles.py"],
        cwd=REPO_ROOT,
        env={
            **os.environ,
            "ROLES_ADMIN_DATABASE_URL": url,
            "CEREBRO_MIGRATOR_PASSWORD": PASSWORDS["cerebro_migrator"],
            "CEREBRO_APP_PASSWORD": PASSWORDS["cerebro_app"],
            "CEREBRO_MAINT_PASSWORD": PASSWORDS["cerebro_maint"],
        },
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"


def _role_url(admin_url: str, role: str) -> str:
    rest = admin_url.split("@", 1)[1]
    return f"postgresql+asyncpg://{role}:{PASSWORDS[role]}@{rest}"


@pytest.fixture(name="server", scope="module")
def server_fixture() -> Iterator[PostgresContainer]:
    with managed_postgres_container(image="pgvector/pgvector:pg16") as container:
        yield container


@pytest.fixture(name="url", scope="module")
def url_fixture(server: PostgresContainer) -> str:
    host, port = server.get_container_host_ip(), server.get_exposed_port(5432)
    return f"postgresql://{server.username}:{server.password}@{host}:{port}/{server.dbname}"


@pytest.fixture(name="migrated", scope="module")
def migrated_fixture(url: str) -> str:
    _apply_roles(url)
    migrator_sync = _role_url(url, "cerebro_migrator").replace("+asyncpg", "")
    _alembic(url, "upgrade", "head", MIGRATION_DATABASE_URL=migrator_sync)
    _apply_roles(url)
    return url


@pytest_asyncio.fixture(name="connection")
async def connection_fixture(migrated: str) -> AsyncIterator[AsyncConnection]:
    engine = create_async_engine(
        migrated.replace("postgresql://", "postgresql+asyncpg://")
    )
    async with engine.connect() as connection:
        transaction = await connection.begin()
        try:
            yield connection
        finally:
            await transaction.rollback()
    await engine.dispose()


def test_single_alembic_head_chains_on_previous_head() -> None:
    heads = [
        line for line in _alembic("postgresql://x/y", "heads").splitlines() if line
    ]
    assert len(heads) == 1
    assert PREVIOUS_HEAD in _alembic("postgresql://x/y", "history")


async def test_vector_extension_and_embedding_column_dimensions(
    connection: AsyncConnection,
) -> None:
    ext = await connection.scalar(
        text("SELECT extname FROM pg_extension WHERE extname = 'vector'")
    )
    assert ext == "vector"

    col_type = await connection.scalar(
        text(
            "SELECT format_type(a.atttypid, a.atttypmod) "
            "FROM pg_attribute a "
            "JOIN pg_class c ON c.oid = a.attrelid "
            "WHERE c.relname = 'library_passages' AND a.attname = 'embedding'"
        )
    )
    assert col_type == f"vector({EMBEDDING_DIMENSIONS})"

    # No text or tsvector columns exist on library_passages.
    cols = {
        row[0]: row[1]
        for row in (
            await connection.execute(
                text(
                    "SELECT column_name, udt_name FROM information_schema.columns "
                    "WHERE table_schema = 'public' AND table_name = 'library_passages'"
                )
            )
        ).all()
    }
    assert "text" not in cols
    assert "passage_text" not in cols
    assert "filename" not in cols
    assert "tsvector" not in cols.values()


async def test_create_all_succeeds_on_fresh_pgvector_container_and_sqlite(
    tmp_path: Path,
) -> None:
    # Fresh Postgres container with NO init script and NO Alembic.
    with managed_postgres_container(image="pgvector/pgvector:pg16") as fresh:
        host, port = fresh.get_container_host_ip(), fresh.get_exposed_port(5432)
        async_url = (
            f"postgresql+asyncpg://{fresh.username}:{fresh.password}"
            f"@{host}:{port}/{fresh.dbname}"
        )
        pg_engine = create_async_engine(async_url)
        try:
            async with pg_engine.begin() as conn:
                await conn.run_sync(Base.metadata.create_all)
            async with pg_engine.connect() as conn:
                ext = await conn.scalar(
                    text("SELECT extname FROM pg_extension WHERE extname = 'vector'")
                )
                assert ext == "vector"
        finally:
            await pg_engine.dispose()

    # SQLite in-memory/file database.
    sqlite_engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path}/schema.db")
    try:
        async with sqlite_engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
    finally:
        await sqlite_engine.dispose()


async def test_orm_checks_and_indexes_exist_in_migrated_database(
    connection: AsyncConnection,
) -> None:
    table = Base.metadata.tables[TABLE_NAME]
    declared_checks = {
        c.name for c in table.constraints if isinstance(c, CheckConstraint) and c.name
    }
    declared_indexes = {idx.name for idx in table.indexes if idx.name}
    found_checks = {
        r[0]
        for r in (
            await connection.execute(
                text(
                    "SELECT con.conname FROM pg_constraint con "
                    "JOIN pg_class rel ON rel.oid = con.conrelid "
                    "WHERE rel.relname = 'library_passages'"
                )
            )
        ).all()
    }
    found_indexes = {
        r[0]
        for r in (
            await connection.execute(
                text(
                    "SELECT indexname FROM pg_indexes "
                    "WHERE schemaname = 'public' AND tablename = 'library_passages'"
                )
            )
        ).all()
    }
    assert declared_checks and declared_checks <= found_checks
    assert declared_indexes and declared_indexes <= found_indexes


async def _seed_user_and_doc(
    session: AsyncSession,
    *,
    org_id: uuid.UUID,
    text_sha: str,
    expires_at: datetime,
) -> uuid.UUID:
    user_id = uuid.uuid4()
    doc_id = uuid.uuid4()
    session.add(
        User(
            id=user_id,
            email=f"{user_id}@example.com",
            username=f"u-{user_id.hex[:12]}",
            hashed_password="x",
            organization_id=org_id,
        )
    )
    await session.flush()
    session.add(
        UploadedDocument(
            id=doc_id,
            organization_id=org_id,
            user_id=user_id,
            filename_enc="enc:v1:name",
            media_type="plain",
            source_sha256=text_sha,
            text_sha256=text_sha,
            char_count=10,
            page_count=1,
            pages=[[1, 0, 10]],
            extractor_version="plain-1",
            invisible_chars_removed=0,
            text_enc="enc:v1:body",
            declared_authors_enc="enc:v1:[]",
            expires_at=expires_at,
        )
    )
    await session.flush()
    return doc_id


async def test_constraints_and_isolation_on_postgres(
    connection: AsyncConnection,
) -> None:
    org_id = uuid.uuid4()
    digest = "a" * 64
    p_digest = "b" * 64
    vec = _unit_vec(1.0)
    space = "model@rev1"

    async with AsyncSession(bind=connection, expire_on_commit=False) as session:
        doc_a = await _seed_user_and_doc(
            session,
            org_id=org_id,
            text_sha=digest,
            expires_at=datetime.now(UTC) + timedelta(days=1),
        )
        doc_b = await _seed_user_and_doc(
            session,
            org_id=org_id,
            text_sha=digest,
            expires_at=datetime.now(UTC) + timedelta(days=1),
        )

        # Upload row with null document_id refused.
        with pytest.raises(IntegrityError):
            async with session.begin_nested():
                session.add(
                    LibraryPassage(
                        organization_id=org_id,
                        content_sha256=digest,
                        locator="char:0-10",
                        passage_sha256=p_digest,
                        source_type="uploaded_document",
                        embedding=vec,
                        embedding_space=space,
                        document_id=None,
                    )
                )
                await session.flush()

        # Public row with non-null document_id refused.
        with pytest.raises(IntegrityError):
            async with session.begin_nested():
                session.add(
                    LibraryPassage(
                        organization_id=org_id,
                        content_sha256=digest,
                        locator="bytes:0-10",
                        passage_sha256=p_digest,
                        source_type="academic_paper",
                        embedding=vec,
                        embedding_space=space,
                        document_id=doc_a,
                    )
                )
                await session.flush()

        # Null source_type refused.
        with pytest.raises(IntegrityError):
            async with session.begin_nested():
                await session.execute(
                    text(
                        "INSERT INTO library_passages "
                        "(id, organization_id, content_sha256, locator, passage_sha256, "
                        "source_type, embedding, embedding_space) "
                        "VALUES (:id, :org, :c, 'bytes:0-10', :p, NULL, :e, :s)"
                    ),
                    {
                        "id": str(uuid.uuid4()),
                        "org": str(org_id),
                        "c": digest,
                        "p": p_digest,
                        "e": "[" + ",".join(str(x) for x in vec) + "]",
                        "s": space,
                    },
                )

        # Locator with heading annotation segment refused.
        with pytest.raises(IntegrityError):
            async with session.begin_nested():
                session.add(
                    LibraryPassage(
                        organization_id=org_id,
                        content_sha256=digest,
                        locator="bytes:0-10|heading:Intro",
                        passage_sha256=p_digest,
                        source_type="academic_paper",
                        embedding=vec,
                        embedding_space=space,
                        document_id=None,
                    )
                )
                await session.flush()

        # Direct SQL inserts must enforce strictly increasing endpoints and
        # exact lowercase schemes on PostgreSQL as well.
        vec_literal = "[" + ",".join(str(x) for x in vec) + "]"
        for bad_locator in (
            "char:9-2",
            "bytes:8-8",
            "CHAR:1-2",
            "BYTES:0-1",
            "Line:1-2",
            "line:0-2",
            "bytes:01-2",
            "bytes:0-02",
            "bytes:10-9",
            "char:0-0",
            "bytes:abc-def",
            "bytes:0-10|heading:Intro",
        ):
            with pytest.raises(IntegrityError):
                async with session.begin_nested():
                    await session.execute(
                        text(
                            "INSERT INTO library_passages "
                            "(id, organization_id, content_sha256, locator, passage_sha256, "
                            "source_type, embedding, embedding_space) "
                            "VALUES (:id, :org, :c, :loc, :p, 'academic_paper', :e, :s)"
                        ),
                        {
                            "id": str(uuid.uuid4()),
                            "org": str(org_id),
                            "c": digest,
                            "loc": bad_locator,
                            "p": p_digest,
                            "e": vec_literal,
                            "s": space,
                        },
                    )

        for good_locator in ("bytes:0-1", "char:9-10", "line:1-2", "bytes:100-1000"):
            async with session.begin_nested():
                await session.execute(
                    text(
                        "INSERT INTO library_passages "
                        "(id, organization_id, content_sha256, locator, passage_sha256, "
                        "source_type, embedding, embedding_space) "
                        "VALUES (:id, :org, :c, :loc, :p, 'academic_paper', :e, :s)"
                    ),
                    {
                        "id": str(uuid.uuid4()),
                        "org": str(org_id),
                        "c": digest,
                        "loc": good_locator,
                        "p": p_digest,
                        "e": vec_literal,
                        "s": "model@locator-check",
                    },
                )

        # Two uploads and one public source with identical bytes hold three separate rows;
        # deleting one upload leaves the other two.
        repo = LibraryPassageRepository(session)
        await repo.upsert_public_passages(
            [
                PublicPassageRecord(
                    content_sha256=digest,
                    locator="bytes:0-10",
                    passage_sha256=p_digest,
                    source_type="academic_paper",
                    embedding=vec,
                    embedding_space=space,
                    first_seen_run_id=None,
                )
            ],
            organization_id=org_id,
        )
        await repo.upsert_upload_passages(
            [
                UploadPassageRecord(
                    content_sha256=digest,
                    locator="bytes:0-10",
                    passage_sha256=p_digest,
                    embedding=vec,
                    embedding_space=space,
                )
            ],
            organization_id=org_id,
            document_id=doc_a,
        )
        await repo.upsert_upload_passages(
            [
                UploadPassageRecord(
                    content_sha256=digest,
                    locator="bytes:0-10",
                    passage_sha256=p_digest,
                    embedding=vec,
                    embedding_space=space,
                )
            ],
            organization_id=org_id,
            document_id=doc_b,
        )

        # Space separation: second embedding_space coexists and filters cleanly.
        await repo.upsert_public_passages(
            [
                PublicPassageRecord(
                    content_sha256=digest,
                    locator="bytes:0-10",
                    passage_sha256=p_digest,
                    source_type="academic_paper",
                    embedding=_unit_vec(-1.0),
                    embedding_space="model@rev2",
                    first_seen_run_id=None,
                )
            ],
            organization_id=org_id,
        )
        space1 = await repo.list_passages(organization_id=org_id, embedding_space=space)
        space2 = await repo.list_passages(
            organization_id=org_id, embedding_space="model@rev2"
        )
        assert len(space1) == 3
        assert len(space2) == 1
        assert all(r.embedding_space == space for r in space1)
        assert all(r.embedding_space == "model@rev2" for r in space2)

        # Delete doc_a -> leaves public row + doc_b row intact.
        await session.execute(
            text("DELETE FROM uploaded_documents WHERE id = :id"), {"id": str(doc_a)}
        )
        remaining = await repo.list_passages(
            organization_id=org_id, embedding_space=space
        )
        assert len(remaining) == 2
        assert {r.document_id for r in remaining} == {None, doc_b}


async def test_rls_app_role_and_purge_role_on_postgres(migrated: str) -> None:
    admin_engine = create_async_engine(
        migrated.replace("postgresql://", "postgresql+asyncpg://")
    )
    app_engine = create_async_engine(_role_url(migrated, "cerebro_app"))
    maint_engine = create_async_engine(_role_url(migrated, "cerebro_maint"))
    org_a = uuid.uuid4()
    org_b = uuid.uuid4()
    digest = "c" * 64
    p_digest = "d" * 64
    space = "model@rls"

    try:
        # Verify FORCE RLS and policy on pg_class / pg_policies.
        async with admin_engine.connect() as conn:
            rls_row = (
                await conn.execute(
                    text(
                        "SELECT relrowsecurity, relforcerowsecurity FROM pg_class "
                        "WHERE relname = 'library_passages'"
                    )
                )
            ).one()
            assert rls_row == (True, True)
            policies = {
                r[0]
                for r in (
                    await conn.execute(
                        text(
                            "SELECT policyname FROM pg_policies "
                            "WHERE schemaname = 'public' AND tablename = 'library_passages'"
                        )
                    )
                ).all()
            }
            assert policies == {"tenant_isolation_library_passages"}

            # Purge role (cerebro_maint) has NO direct table privilege on library_passages.
            has_priv = await conn.scalar(
                text(
                    "SELECT has_table_privilege('cerebro_maint', 'public.library_passages', 'SELECT') "
                    "OR has_table_privilege('cerebro_maint', 'public.library_passages', 'DELETE') "
                    "OR has_table_privilege('cerebro_maint', 'public.library_passages', 'INSERT') "
                    "OR has_table_privilege('cerebro_maint', 'public.library_passages', 'UPDATE')"
                )
            )
            assert has_priv is False

        # Seed expired doc in org_a and live doc in org_b, plus passages for both.
        admin_factory = async_sessionmaker(admin_engine, expire_on_commit=False)
        async with admin_factory() as s:
            doc_a = await _seed_user_and_doc(
                s,
                org_id=org_a,
                text_sha=digest,
                expires_at=datetime.now(UTC) - timedelta(hours=1),
            )
            doc_b = await _seed_user_and_doc(
                s,
                org_id=org_b,
                text_sha=digest,
                expires_at=datetime.now(UTC) + timedelta(days=5),
            )
            await s.commit()

        app_factory = async_sessionmaker(app_engine, expire_on_commit=False)
        async with tenant_session(app_factory, org_a) as s:
            await LibraryPassageRepository(s).upsert_upload_passages(
                [
                    UploadPassageRecord(
                        content_sha256=digest,
                        locator="char:0-10",
                        passage_sha256=p_digest,
                        embedding=_unit_vec(1.0),
                        embedding_space=space,
                    )
                ],
                organization_id=org_a,
                document_id=doc_a,
            )
            await s.commit()

        async with tenant_session(app_factory, org_b) as s:
            await LibraryPassageRepository(s).upsert_upload_passages(
                [
                    UploadPassageRecord(
                        content_sha256=digest,
                        locator="char:0-10",
                        passage_sha256=p_digest,
                        embedding=_unit_vec(1.0),
                        embedding_space=space,
                    )
                ],
                organization_id=org_b,
                document_id=doc_b,
            )
            await s.commit()

        # App role scoped to org_a sees ONLY org_a's row.
        async with tenant_session(app_factory, org_a) as s:
            rows_a = await LibraryPassageRepository(s).list_passages(
                organization_id=org_a, embedding_space=space
            )
            all_visible = list(
                (
                    await s.execute(
                        text("SELECT organization_id FROM library_passages")
                    )
                ).scalars()
            )
            assert len(rows_a) == 1
            assert all_visible == [org_a]

        # Purge role cannot SELECT library_passages directly...
        maint_factory = async_sessionmaker(maint_engine, expire_on_commit=False)
        async with maint_factory() as s:
            with pytest.raises(DBAPIError):
                await s.execute(text("SELECT count(*) FROM library_passages"))
            await s.rollback()

        # ...yet running purge_expired (cascade_only=True on Postgres) removes org_a's passage!
        async with maint_factory() as s:
            purged = await UploadedDocumentRepository(s, None).purge_expired(
                datetime.now(UTC)
            )
            await s.commit()
            assert int(purged) >= 1

        async with tenant_session(app_factory, org_a) as s:
            assert (
                await LibraryPassageRepository(s).list_passages(
                    organization_id=org_a, embedding_space=space
                )
                == []
            )
        async with tenant_session(app_factory, org_b) as s:
            rows_b = await LibraryPassageRepository(s).list_passages(
                organization_id=org_b, embedding_space=space
            )
            assert len(rows_b) == 1
    finally:
        # Clean up committed test rows so module-scoped DB stays clean.
        async with admin_engine.begin() as conn:
            await conn.execute(
                text("DELETE FROM library_passages WHERE organization_id IN (:a, :b)"),
                {"a": str(org_a), "b": str(org_b)},
            )
            await conn.execute(
                text(
                    "DELETE FROM uploaded_documents WHERE organization_id IN (:a, :b)"
                ),
                {"a": str(org_a), "b": str(org_b)},
            )
            await conn.execute(
                text("DELETE FROM users WHERE organization_id IN (:a, :b)"),
                {"a": str(org_a), "b": str(org_b)},
            )
        await maint_engine.dispose()
        await app_engine.dispose()
        await admin_engine.dispose()
