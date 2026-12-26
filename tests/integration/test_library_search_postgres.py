"""Real-Postgres pgvector integration test for ``LibraryPassageRepository.search_nearest``."""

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
from cryptography.fernet import Fernet
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from testcontainers.postgres import PostgresContainer

from src.core.acquisition.pdf_text import ExtractedText, PageSpan
from src.core.contracts.redaction import snapshot_digest
from src.core.library.embedder import DEFAULT_EMBEDDING_SPACE, EMBEDDING_DIMENSIONS
from src.core.library.search import (
    LIBRARY_ENTITY_MATCH_BOOST,
    extract_query_entity_candidates,
)
from src.core.memory_encryption import MemoryEncryption
from src.models.db.library_passage import LibraryPassage
from src.models.db.session import tenant_session
from src.models.db.user import User
from src.repositories.library_passage_repository import (
    LibraryPassageRepository,
    NearestSearchOptions,
    PublicPassageRecord,
    UploadPassageRecord,
)
from src.repositories.passage_entity_repository import (
    PassageEntityRecord,
    PassageEntityRepository,
)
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


def _extracted(text: str) -> ExtractedText:
    return ExtractedText(text, (PageSpan(1, 0, len(text)),), "a" * 64, "b" * 64)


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


def _unit_vec(index: int, secondary: float = 0.0) -> list[float]:
    vec = [0.0] * EMBEDDING_DIMENSIONS
    vec[index] = 1.0
    if secondary:
        vec[(index + 1) % EMBEDDING_DIMENSIONS] = secondary
    norm = sum(x * x for x in vec) ** 0.5
    return [x / norm for x in vec]


async def test_pgvector_search_nearest_filters_space_type_owner_expiry_and_cutoff(
    migrated_url: str,
) -> None:
    admin_engine = create_async_engine(
        migrated_url.replace("postgresql://", "postgresql+asyncpg://")
    )
    app_engine = create_async_engine(_role_url(migrated_url, "cerebro_app"))
    org_id = uuid.uuid4()
    other_org_id = uuid.uuid4()
    owner_id = uuid.uuid4()
    other_user_id = uuid.uuid4()
    cipher = MemoryEncryption(KEY)
    now = datetime.now(UTC)

    try:
        admin_factory = async_sessionmaker(admin_engine, expire_on_commit=False)
        app_factory = async_sessionmaker(app_engine, expire_on_commit=False)

        async with admin_factory() as s:
            for uid, oid in (
                (owner_id, org_id),
                (other_user_id, org_id),
            ):
                s.add(
                    User(
                        id=uid,
                        email=f"{uid}@example.com",
                        username=f"u-{uid.hex[:12]}",
                        hashed_password="x",
                        organization_id=oid,
                    )
                )
            await s.commit()

        q_vec = _unit_vec(0)
        high_vec = _unit_vec(0, 0.1)
        low_vec = _unit_vec(1)

        pub_sha = snapshot_digest(b"public-match")
        pub_low_sha = snapshot_digest(b"public-low")
        pub_other_space_sha = snapshot_digest(b"public-other-space")
        pub_paper_sha = snapshot_digest(b"public-academic-paper")
        other_org_sha = snapshot_digest(b"other-org-public")

        async with tenant_session(app_factory, org_id) as s:
            doc_repo = UploadedDocumentRepository(s, cipher)
            owner_doc = await doc_repo.create(
                organization_id=org_id,
                user_id=owner_id,
                filename="owner.txt",
                media_type="plain",
                extracted=_extracted("Owner secret upload passage."),
                extractor_version="test-1",
                invisible_chars_removed=0,
                declared_authors=[],
                expires_at=now + timedelta(days=7),
            )
            expired_doc = await doc_repo.create(
                organization_id=org_id,
                user_id=owner_id,
                filename="expired.txt",
                media_type="plain",
                extracted=_extracted("Expired owner upload passage."),
                extractor_version="test-1",
                invisible_chars_removed=0,
                declared_authors=[],
                expires_at=now - timedelta(hours=1),
            )
            other_doc = await doc_repo.create(
                organization_id=org_id,
                user_id=other_user_id,
                filename="other.txt",
                media_type="plain",
                extracted=_extracted("Other user upload passage."),
                extractor_version="test-1",
                invisible_chars_removed=0,
                declared_authors=[],
                expires_at=now + timedelta(days=7),
            )

            repo = LibraryPassageRepository(s)
            await repo.upsert_public_passages(
                [
                    PublicPassageRecord(
                        content_sha256=pub_sha,
                        locator="bytes:0-20",
                        passage_sha256=pub_sha,
                        source_type="search_result",
                        embedding=high_vec,
                        embedding_space=DEFAULT_EMBEDDING_SPACE,
                    ),
                    PublicPassageRecord(
                        content_sha256=pub_low_sha,
                        locator="bytes:0-20",
                        passage_sha256=pub_low_sha,
                        source_type="search_result",
                        embedding=low_vec,
                        embedding_space=DEFAULT_EMBEDDING_SPACE,
                    ),
                    PublicPassageRecord(
                        content_sha256=pub_other_space_sha,
                        locator="bytes:0-20",
                        passage_sha256=pub_other_space_sha,
                        source_type="search_result",
                        embedding=q_vec,
                        embedding_space="other/model@rev1",
                    ),
                    PublicPassageRecord(
                        content_sha256=pub_paper_sha,
                        locator="bytes:0-20",
                        passage_sha256=pub_paper_sha,
                        source_type="academic_paper",
                        embedding=q_vec,
                        embedding_space=DEFAULT_EMBEDDING_SPACE,
                    ),
                ],
                organization_id=org_id,
            )
            for doc in (owner_doc, expired_doc, other_doc):
                await repo.upsert_upload_passages(
                    [
                        UploadPassageRecord(
                            content_sha256=doc.text_sha256,
                            locator="char:0-20",
                            passage_sha256=doc.text_sha256,
                            embedding=q_vec,
                            embedding_space=DEFAULT_EMBEDDING_SPACE,
                        )
                    ],
                    organization_id=org_id,
                    document_id=doc.id,
                )
            await s.commit()

        async with tenant_session(app_factory, other_org_id) as s:
            await LibraryPassageRepository(s).upsert_public_passages(
                [
                    PublicPassageRecord(
                        content_sha256=other_org_sha,
                        locator="bytes:0-20",
                        passage_sha256=other_org_sha,
                        source_type="search_result",
                        embedding=q_vec,
                        embedding_space=DEFAULT_EMBEDDING_SPACE,
                    )
                ],
                organization_id=other_org_id,
            )
            await s.commit()

        async with tenant_session(app_factory, org_id) as s:
            hits = await LibraryPassageRepository(s).search_nearest(
                organization_id=org_id,
                query_embedding=q_vec,
                embedding_space=DEFAULT_EMBEDDING_SPACE,
                options=NearestSearchOptions(
                    k=10,
                    similarity_cutoff=0.45,
                    requester_user_id=owner_id,
                    include_uploads=True,
                    now=now,
                ),
            )

        kinds_and_shas = {(h.kind, h.content_sha256, h.document_id) for h in hits}
        assert ("public", pub_sha, None) in kinds_and_shas
        assert ("upload", owner_doc.text_sha256, owner_doc.id) in kinds_and_shas
        assert len(hits) == 2
        assert all(h.score >= 0.45 for h in hits)
        assert hits[0].score >= hits[1].score
    finally:
        await app_engine.dispose()
        await admin_engine.dispose()


async def test_pgvector_search_nearest_entity_boost_and_tenant_isolation(
    migrated_url: str,
) -> None:
    app_engine = create_async_engine(_role_url(migrated_url, "cerebro_app"))
    org_id = uuid.uuid4()
    other_org_id = uuid.uuid4()
    q_vec = _unit_vec(0)

    try:
        app_factory = async_sessionmaker(app_engine, expire_on_commit=False)
        digests = sorted(snapshot_digest(f"pg-entity-{i}".encode()) for i in range(6))
        # Target is lexicographically last so without boost it misses k=3 at equal similarity.
        target_sha = digests[-1]
        other_org_sha = snapshot_digest(b"pg-entity-other-org")

        async with tenant_session(app_factory, org_id) as s:
            lp_repo = LibraryPassageRepository(s)
            await lp_repo.upsert_public_passages(
                [
                    PublicPassageRecord(
                        content_sha256=sha,
                        locator="bytes:0-20",
                        passage_sha256=sha,
                        source_type="search_result",
                        embedding=q_vec,
                        embedding_space=DEFAULT_EMBEDDING_SPACE,
                    )
                    for sha in digests
                ],
                organization_id=org_id,
            )
            target_pid = await s.scalar(
                select(LibraryPassage.id).where(
                    LibraryPassage.organization_id == org_id,
                    LibraryPassage.content_sha256 == target_sha,
                )
            )
            assert target_pid is not None
            await PassageEntityRepository(s).upsert_entities(
                [
                    PassageEntityRecord(
                        passage_id=target_pid,
                        type="dataset",
                        start=0,
                        end=10,
                        surface_sha256=snapshot_digest(b"ImageNet-C"),
                        normalized="imagenet-c",
                        extractor="stub",
                        extractor_version="l6-v1",
                    )
                ],
                organization_id=org_id,
            )
            await s.commit()

        async with tenant_session(app_factory, other_org_id) as s:
            await LibraryPassageRepository(s).upsert_public_passages(
                [
                    PublicPassageRecord(
                        content_sha256=other_org_sha,
                        locator="bytes:0-20",
                        passage_sha256=other_org_sha,
                        source_type="search_result",
                        embedding=q_vec,
                        embedding_space=DEFAULT_EMBEDDING_SPACE,
                    )
                ],
                organization_id=other_org_id,
            )
            other_pid = await s.scalar(
                select(LibraryPassage.id).where(
                    LibraryPassage.organization_id == other_org_id,
                    LibraryPassage.content_sha256 == other_org_sha,
                )
            )
            assert other_pid is not None
            await PassageEntityRepository(s).upsert_entities(
                [
                    PassageEntityRecord(
                        passage_id=other_pid,
                        type="dataset",
                        start=0,
                        end=10,
                        surface_sha256=snapshot_digest(b"ImageNet-C"),
                        normalized="imagenet-c",
                        extractor="stub",
                        extractor_version="l6-v1",
                    )
                ],
                organization_id=other_org_id,
            )
            await s.commit()

        async with tenant_session(app_factory, org_id) as s:
            matched_ids = await PassageEntityRepository(
                s
            ).find_passage_ids_matching_entities(
                extract_query_entity_candidates("robustness on ImageNet-C"),
                organization_id=org_id,
            )
            assert matched_ids == frozenset({target_pid})

            boosted = await LibraryPassageRepository(s).search_nearest(
                query_embedding=q_vec,
                organization_id=org_id,
                embedding_space=DEFAULT_EMBEDDING_SPACE,
                options=NearestSearchOptions(
                    k=3,
                    similarity_cutoff=0.45,
                    entity_match_passage_ids=matched_ids,
                    entity_match_boost=LIBRARY_ENTITY_MATCH_BOOST,
                ),
            )
            unboosted = await LibraryPassageRepository(s).search_nearest(
                query_embedding=q_vec,
                organization_id=org_id,
                embedding_space=DEFAULT_EMBEDDING_SPACE,
                options=NearestSearchOptions(
                    k=3,
                    similarity_cutoff=0.45,
                ),
            )

        assert boosted[0].content_sha256 == target_sha
        assert boosted[0].score == pytest.approx(1.0, abs=1e-6)
        assert target_sha not in {h.content_sha256 for h in unboosted}
    finally:
        await app_engine.dispose()
