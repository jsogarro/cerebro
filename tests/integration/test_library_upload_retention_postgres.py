"""Real-Postgres integration tests for upload passage retention and delete locking."""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import uuid
from collections.abc import AsyncIterator, Iterator, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
import pytest_asyncio
from cryptography.fernet import Fernet
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import (
    async_sessionmaker,
    create_async_engine,
)
from testcontainers.postgres import PostgresContainer

from src.core.acquisition.pdf_text import ExtractedText, PageSpan
from src.core.contracts.redaction import snapshot_digest
from src.core.library.embedder import DEFAULT_EMBEDDING_SPACE, EMBEDDING_DIMENSIONS
from src.core.library.ingestion import IngestionOptions, ingest_document
from src.core.memory_encryption import MemoryEncryption
from src.models.db.session import tenant_session
from src.models.db.user import User
from src.repositories.library_passage_repository import LibraryPassageRepository
from src.repositories.uploaded_document_repository import UploadedDocumentRepository
from tests.integration.container_lifecycle import managed_postgres_container

pytestmark = [pytest.mark.integration, pytest.mark.slow]

REPO_ROOT = Path(__file__).resolve().parents[2]
ALEMBIC = Path(sys.executable).parent / "alembic"
KEY = Fernet.generate_key().decode()
PASSWORDS = {
    "cerebro_migrator": "migrator-pw",
    "cerebro_app": "app-pw",
    "cerebro_maint": "maint-pw",
}


class _StubEmbedder:
    embedding_space = DEFAULT_EMBEDDING_SPACE

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [[1.0] + [0.0] * (EMBEDDING_DIMENSIONS - 1) for _ in texts]


@pytest_asyncio.fixture(autouse=True)
async def cleanup_database() -> AsyncIterator[None]:
    yield


@pytest_asyncio.fixture(autouse=True)
async def cleanup_redis() -> AsyncIterator[None]:
    yield


def _run(command: list[str], url: str, **env: str) -> None:
    result = subprocess.run(
        command,
        cwd=REPO_ROOT,
        env={**os.environ, "DATABASE_URL": url, **env},
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"


def _apply_roles(url: str) -> None:
    _run(
        [sys.executable, "docker/apply_roles.py"],
        url,
        ROLES_ADMIN_DATABASE_URL=url,
        CEREBRO_MIGRATOR_PASSWORD=PASSWORDS["cerebro_migrator"],
        CEREBRO_APP_PASSWORD=PASSWORDS["cerebro_app"],
        CEREBRO_MAINT_PASSWORD=PASSWORDS["cerebro_maint"],
    )


def _role_url(admin_url: str, role: str) -> str:
    rest = admin_url.split("@", 1)[1]
    return f"postgresql+asyncpg://{role}:{PASSWORDS[role]}@{rest}"


@pytest.fixture(name="pg_server", scope="module")
def pg_server_fixture() -> Iterator[PostgresContainer]:
    with managed_postgres_container(image="pgvector/pgvector:pg16") as container:
        yield container


@pytest.fixture(name="admin_url", scope="module")
def admin_url_fixture(pg_server: PostgresContainer) -> str:
    host, port = pg_server.get_container_host_ip(), pg_server.get_exposed_port(5432)
    return (
        f"postgresql://{pg_server.username}:{pg_server.password}"
        f"@{host}:{port}/{pg_server.dbname}"
    )


@pytest.fixture(name="migrated_url", scope="module")
def migrated_url_fixture(admin_url: str) -> str:
    _apply_roles(admin_url)
    migrator_sync = _role_url(admin_url, "cerebro_migrator").replace("+asyncpg", "")
    _run(
        [str(ALEMBIC), "upgrade", "head"],
        admin_url,
        MIGRATION_DATABASE_URL=migrator_sync,
    )
    _apply_roles(admin_url)
    return admin_url


async def test_retention_purge_cascade_removes_passages_as_purge_role(
    migrated_url: str,
) -> None:
    admin_engine = create_async_engine(
        migrated_url.replace("postgresql://", "postgresql+asyncpg://")
    )
    app_engine = create_async_engine(_role_url(migrated_url, "cerebro_app"))
    maint_engine = create_async_engine(_role_url(migrated_url, "cerebro_maint"))
    org_id = uuid.uuid4()
    user_id = uuid.uuid4()
    cipher = MemoryEncryption(KEY)
    body = "Retention purge test upload body."
    digest = snapshot_digest(body.encode("utf-8"))

    try:
        admin_factory = async_sessionmaker(admin_engine, expire_on_commit=False)
        app_factory = async_sessionmaker(app_engine, expire_on_commit=False)
        maint_factory = async_sessionmaker(maint_engine, expire_on_commit=False)

        async with admin_factory() as s:
            s.add(
                User(
                    id=user_id,
                    email=f"{user_id}@example.com",
                    username=f"u-{user_id.hex[:12]}",
                    hashed_password="x",
                    organization_id=org_id,
                )
            )
            await s.commit()

        async with tenant_session(app_factory, org_id) as s:
            doc = await UploadedDocumentRepository(s, cipher).create(
                organization_id=org_id,
                user_id=user_id,
                filename="purge.pdf",
                media_type="pdf",
                extracted=ExtractedText(
                    text=body,
                    pages=(PageSpan(page=1, start=0, end=len(body)),),
                    text_sha256=digest,
                    source_sha256=digest,
                ),
                extractor_version="pypdf-7.4.1/normalizer-1",
                invisible_chars_removed=0,
                declared_authors=[],
                expires_at=datetime.now(UTC) + timedelta(hours=1),
                page_count=1,
            )
            await s.commit()

        res = await ingest_document(
            doc.id,
            organization_id=org_id,
            session_factory=app_factory,
            options=IngestionOptions(embedder=_StubEmbedder(), cipher=cipher),
        )
        assert res.passages_stored == 1

        # Expire the document and verify cerebro_maint has no direct access to library_passages.
        async with admin_engine.begin() as conn:
            await conn.execute(
                text("UPDATE uploaded_documents SET expires_at = :past WHERE id = :id"),
                {"past": datetime.now(UTC) - timedelta(minutes=5), "id": str(doc.id)},
            )

        async with maint_factory() as s:
            with pytest.raises(DBAPIError):
                await s.execute(text("SELECT 1 FROM library_passages LIMIT 1"))
            await s.rollback()

        async with maint_factory() as s:
            purged = await UploadedDocumentRepository(s, None).purge_expired(
                datetime.now(UTC)
            )
            await s.commit()
            assert int(purged) >= 1

        async with tenant_session(app_factory, org_id) as s:
            rows = await LibraryPassageRepository(s).list_passages(
                organization_id=org_id,
                embedding_space=DEFAULT_EMBEDDING_SPACE,
                document_id=doc.id,
            )
            assert rows == []
    finally:
        async with admin_engine.begin() as conn:
            await conn.execute(
                text("DELETE FROM library_passages WHERE organization_id = :org"),
                {"org": str(org_id)},
            )
            await conn.execute(
                text("DELETE FROM uploaded_documents WHERE organization_id = :org"),
                {"org": str(org_id)},
            )
            await conn.execute(
                text("DELETE FROM users WHERE id = :uid"), {"uid": str(user_id)}
            )
        await maint_engine.dispose()
        await app_engine.dispose()
        await admin_engine.dispose()


async def test_concurrent_delete_waits_for_ingestion_parent_lock_leaving_zero_rows(
    migrated_url: str,
) -> None:
    admin_engine = create_async_engine(
        migrated_url.replace("postgresql://", "postgresql+asyncpg://")
    )
    app_engine = create_async_engine(_role_url(migrated_url, "cerebro_app"))
    org_id = uuid.uuid4()
    user_id = uuid.uuid4()
    cipher = MemoryEncryption(KEY)
    body = "Concurrent lock serialization test upload body."
    digest = snapshot_digest(body.encode("utf-8"))

    try:
        admin_factory = async_sessionmaker(admin_engine, expire_on_commit=False)
        app_factory = async_sessionmaker(app_engine, expire_on_commit=False)

        async with admin_factory() as s:
            s.add(
                User(
                    id=user_id,
                    email=f"{user_id}@example.com",
                    username=f"u-{user_id.hex[:12]}",
                    hashed_password="x",
                    organization_id=org_id,
                )
            )
            await s.commit()

        async with tenant_session(app_factory, org_id) as s:
            doc = await UploadedDocumentRepository(s, cipher).create(
                organization_id=org_id,
                user_id=user_id,
                filename="race.pdf",
                media_type="pdf",
                extracted=ExtractedText(
                    text=body,
                    pages=(PageSpan(page=1, start=0, end=len(body)),),
                    text_sha256=digest,
                    source_sha256=digest,
                ),
                extractor_version="pypdf-7.4.1/normalizer-1",
                invisible_chars_removed=0,
                declared_authors=[],
                expires_at=datetime.now(UTC) + timedelta(days=1),
                page_count=1,
            )
            await s.commit()

        locked_ready = asyncio.Event()
        release_ingest = asyncio.Event()
        delete_finished = asyncio.Event()

        async def _hold_between_check_and_upsert() -> None:
            locked_ready.set()
            await release_ingest.wait()

        async def _run_delete() -> bool:
            async with tenant_session(app_factory, org_id) as s:
                deleted = await UploadedDocumentRepository(s, None).delete(
                    doc.id, organization_id=org_id, user_id=user_id
                )
                await s.commit()
                delete_finished.set()
                return deleted

        ingest_task = asyncio.create_task(
            ingest_document(
                doc.id,
                organization_id=org_id,
                session_factory=app_factory,
                options=IngestionOptions(
                    embedder=_StubEmbedder(),
                    cipher=cipher,
                    on_after_lock=_hold_between_check_and_upsert,
                ),
            )
        )
        await locked_ready.wait()

        delete_task = asyncio.create_task(_run_delete())
        # While ingestion holds the parent FOR UPDATE lock, delete must wait.
        await asyncio.sleep(0.25)
        assert not delete_finished.is_set()

        release_ingest.set()
        ingest_res, deleted_ok = await asyncio.gather(ingest_task, delete_task)
        assert ingest_res.passages_stored == 1
        assert deleted_ok is True

        # After both finish: zero rows remain, and neither raised an error.
        async with tenant_session(app_factory, org_id) as s:
            remaining = await LibraryPassageRepository(s).list_passages(
                organization_id=org_id,
                embedding_space=DEFAULT_EMBEDDING_SPACE,
                document_id=doc.id,
            )
            assert remaining == []
    finally:
        async with admin_engine.begin() as conn:
            await conn.execute(
                text("DELETE FROM library_passages WHERE organization_id = :org"),
                {"org": str(org_id)},
            )
            await conn.execute(
                text("DELETE FROM uploaded_documents WHERE organization_id = :org"),
                {"org": str(org_id)},
            )
            await conn.execute(
                text("DELETE FROM users WHERE id = :uid"), {"uid": str(user_id)}
            )
        await app_engine.dispose()
        await admin_engine.dispose()


async def test_large_upload_batches_above_asyncpg_param_limit_in_fenced_tx(
    migrated_url: str,
) -> None:
    admin_engine = create_async_engine(
        migrated_url.replace("postgresql://", "postgresql+asyncpg://")
    )
    app_engine = create_async_engine(_role_url(migrated_url, "cerebro_app"))
    org_id = uuid.uuid4()
    user_id = uuid.uuid4()
    cipher = MemoryEncryption(KEY)
    body = ("a" * 449 + ". ") * 4000
    digest = snapshot_digest(body.encode("utf-8"))

    try:
        admin_factory = async_sessionmaker(admin_engine, expire_on_commit=False)
        app_factory = async_sessionmaker(app_engine, expire_on_commit=False)

        async with admin_factory() as s:
            s.add(
                User(
                    id=user_id,
                    email=f"{user_id}@example.com",
                    username=f"u-{user_id.hex[:12]}",
                    hashed_password="x",
                    organization_id=org_id,
                )
            )
            await s.commit()

        async with tenant_session(app_factory, org_id) as s:
            doc = await UploadedDocumentRepository(s, cipher).create(
                organization_id=org_id,
                user_id=user_id,
                filename="large.txt",
                media_type="plain",
                extracted=ExtractedText(
                    text=body,
                    pages=(PageSpan(page=1, start=0, end=len(body)),),
                    text_sha256=digest,
                    source_sha256=digest,
                ),
                extractor_version="plain-1",
                invisible_chars_removed=0,
                declared_authors=[],
                expires_at=datetime.now(UTC) + timedelta(days=1),
                page_count=1,
            )
            await s.commit()

        res = await ingest_document(
            doc.id,
            organization_id=org_id,
            session_factory=app_factory,
            options=IngestionOptions(embedder=_StubEmbedder(), cipher=cipher),
        )
        assert res.passages_stored >= 3500

        async with tenant_session(app_factory, org_id) as s:
            stored = await LibraryPassageRepository(s).existing_upload_locators(
                organization_id=org_id,
                document_id=doc.id,
                embedding_space=DEFAULT_EMBEDDING_SPACE,
            )
            assert len(stored) == res.passages_stored
    finally:
        async with admin_engine.begin() as conn:
            await conn.execute(
                text("DELETE FROM library_passages WHERE organization_id = :org"),
                {"org": str(org_id)},
            )
            await conn.execute(
                text("DELETE FROM uploaded_documents WHERE organization_id = :org"),
                {"org": str(org_id)},
            )
            await conn.execute(
                text("DELETE FROM users WHERE id = :uid"), {"uid": str(user_id)}
            )
        await app_engine.dispose()
        await admin_engine.dispose()
