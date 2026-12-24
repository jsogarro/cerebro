"""Unit tests for upload passage ingestion, deletion fence, cancellation, and CLI."""

from __future__ import annotations

import asyncio
import logging
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest
from click.testing import CliRunner
from cryptography.fernet import Fernet
from sqlalchemy import select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from src.api.main import app
from src.api.routes import documents as documents_routes
from src.api.routes import users as users_routes
from src.auth.models import TokenPayload
from src.cli.main import cli
from src.core.acquisition.pdf_text import ExtractedText, PageSpan
from src.core.acquisition.resolution import resolve
from src.core.config import settings
from src.core.contracts.locators import parse_locator
from src.core.contracts.redaction import REDACTION_MARKER, snapshot_digest
from src.core.library.embedder import DEFAULT_EMBEDDING_SPACE, EMBEDDING_DIMENSIONS
from src.core.library.ingestion import (
    IngestionOptions,
    ingest_document,
    ingest_pending_uploads,
)
from src.core.memory_encryption import MemoryEncryption
from src.middleware.auth_middleware import get_jwt_service
from src.middleware.tenant_context import TenantContext, get_tenant_context
from src.models.db.base import Base
from src.models.db.library_passage import LibraryPassage
from src.models.db.session import get_session
from src.models.db.uploaded_document import UploadedDocument
from src.models.db.user import User
from src.repositories.library_passage_repository import (
    LibraryPassageRepository,
    PublicPassageRecord,
    UploadPassageRecord,
)
from src.repositories.uploaded_document_repository import UploadedDocumentRepository

KEY = Fernet.generate_key().decode()


class _StubEmbedder:
    def __init__(self, embedding_space: str = DEFAULT_EMBEDDING_SPACE) -> None:
        self.embedding_space = embedding_space
        self.received_texts: list[str] = []

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        self.received_texts.extend(texts)
        out: list[list[float]] = []
        for idx, _ in enumerate(texts):
            vec = [0.0] * EMBEDDING_DIMENSIONS
            vec[idx % EMBEDDING_DIMENSIONS] = 1.0
            out.append(vec)
        return out


class _SpyCipher(MemoryEncryption):
    def __init__(self, key: str) -> None:
        super().__init__(key)
        self.decrypt_calls = 0

    def decrypt_text(self, value: str) -> str:
        self.decrypt_calls += 1
        return super().decrypt_text(value)


async def _make_db(
    tmp_path: Path, name: str = "upload_lib.db"
) -> tuple[async_sessionmaker[AsyncSession], Any]:
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path}/{name}")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    return async_sessionmaker(engine, expire_on_commit=False), engine


async def _seed_user(
    session: AsyncSession, *, org_id: uuid.UUID, user_id: uuid.UUID | None = None
) -> User:
    uid = user_id or uuid.uuid4()
    user = User(
        id=uid,
        email=f"{uid}@example.com",
        username=f"u-{uid.hex[:12]}",
        hashed_password="x",
        organization_id=org_id,
    )
    session.add(user)
    await session.flush()
    return user


async def _seed_upload(
    session: AsyncSession,
    *,
    cipher: MemoryEncryption,
    org_id: uuid.UUID,
    user_id: uuid.UUID,
    text_body: str,
    pages: tuple[PageSpan, ...],
    filename: str = "secret_manuscript_title_9911.pdf",
    expires_at: datetime | None = None,
    text_sha256_override: str | None = None,
) -> UploadedDocument:
    actual_sha = snapshot_digest(text_body.encode("utf-8"))
    extracted = ExtractedText(
        text=text_body,
        pages=pages,
        text_sha256=text_sha256_override or actual_sha,
        source_sha256=actual_sha,
    )
    return await UploadedDocumentRepository(session, cipher).create(
        organization_id=org_id,
        user_id=user_id,
        filename=filename,
        media_type="pdf",
        extracted=extracted,
        extractor_version="pypdf-7.4.1/normalizer-1",
        invisible_chars_removed=0,
        declared_authors=["Author One"],
        expires_at=expires_at or (datetime.now(UTC) + timedelta(days=30)),
        page_count=len(pages),
    )


@pytest.mark.asyncio
async def test_upload_ingest_multibyte_pages_redaction_digest_and_no_text_or_logs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret = "UPLOAD_CONFIGURED_SECRET_777777"
    monkeypatch.setattr(settings, "GEMINI_API_KEY", secret)
    monkeypatch.setattr(settings, "DOCUMENT_ENCRYPTION_KEY", KEY)

    sentinel = "SENTINEL_UPLOAD_BODY_PHRASE_88888"
    filename = "CONFIDENTIAL_FILENAME_XYZ_12345.pdf"
    page1 = f"Page one café {sentinel} with {secret} here. Page one end."
    page2 = "Page two 日本語 λ-calculus sentence one. Page two concludes."
    full_text = f"{page1}\n{page2}"
    pages = (
        PageSpan(page=1, start=0, end=len(page1)),
        PageSpan(page=2, start=len(page1) + 1, end=len(full_text)),
    )

    cipher = MemoryEncryption(KEY)
    factory, engine = await _make_db(tmp_path)
    org_id = uuid.uuid4()

    try:
        async with factory() as s:
            user = await _seed_user(s, org_id=org_id)
            doc = await _seed_upload(
                s,
                cipher=cipher,
                org_id=org_id,
                user_id=user.id,
                text_body=full_text,
                pages=pages,
                filename=filename,
            )
            bad_doc = await _seed_upload(
                s,
                cipher=cipher,
                org_id=org_id,
                user_id=user.id,
                text_body="Tampered body text.",
                pages=(PageSpan(page=1, start=0, end=19),),
                text_sha256_override="f" * 64,
            )
            await s.commit()

        embedder = _StubEmbedder()
        with caplog.at_level(logging.DEBUG):
            result = await ingest_document(
                doc.id,
                organization_id=org_id,
                session_factory=factory,
                options=IngestionOptions(
                    embedder=embedder,
                    cipher=cipher,
                    max_chars=55,
                    overlap_chars=15,
                ),
            )

        assert result.passages_stored >= 2
        assert result.digest_mismatch == 0
        assert result.skipped_deleted == 0
        # Embedder received redacted text, never the configured secret.
        assert embedder.received_texts
        assert all(secret not in t for t in embedder.received_texts)
        assert any(REDACTION_MARKER in t for t in embedder.received_texts)

        async with factory() as s:
            rows = await LibraryPassageRepository(s).list_passages(
                organization_id=org_id,
                embedding_space=DEFAULT_EMBEDDING_SPACE,
                document_id=doc.id,
            )
            assert len(rows) == result.passages_stored
            encoded_full = full_text.encode("utf-8")
            for row in rows:
                assert row.document_id == doc.id
                assert row.content_sha256 == doc.text_sha256
                assert row.first_seen_run_id is None
                assert row.source_type == "uploaded_document"
                parsed = parse_locator(row.locator)
                assert parsed.canonical.scheme == "char"
                assert parsed.annotations == ()
                # Never crosses page boundary (len(page1) is separator).
                assert not (
                    parsed.canonical.start < len(page1)
                    and parsed.canonical.end > len(page1) + 1
                )
                resolved_bytes = resolve(row.locator, encoded_full)
                assert snapshot_digest(resolved_bytes) == row.passage_sha256

            # Sentinel and filename absent from every table dump and logs.
            for table_name, table_obj in Base.metadata.tables.items():
                dumped = "\n".join(
                    str(r) for r in (await s.execute(select(table_obj))).all()
                )
                assert sentinel not in dumped, f"sentinel leaked in {table_name}"
                assert filename not in dumped, f"filename leaked in {table_name}"

        assert sentinel not in caplog.text
        assert filename not in caplog.text

        # Digest mismatch yields zero rows and counts digest_mismatch.
        bad_embedder = _StubEmbedder()
        bad_res = await ingest_document(
            bad_doc.id,
            organization_id=org_id,
            session_factory=factory,
            options=IngestionOptions(embedder=bad_embedder, cipher=cipher),
        )
        assert bad_res.passages_stored == 0
        assert bad_res.digest_mismatch == 1
        assert bad_embedder.received_texts == []
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_user_delete_removes_passages_in_transaction_and_rollback_restores_both(
    tmp_path: Path,
) -> None:
    cipher = MemoryEncryption(KEY)
    factory, engine = await _make_db(tmp_path)
    org_id = uuid.uuid4()

    try:
        async with factory() as s:
            user = await _seed_user(s, org_id=org_id)
            doc = await _seed_upload(
                s,
                cipher=cipher,
                org_id=org_id,
                user_id=user.id,
                text_body="Upload text for transactional delete check.",
                pages=(PageSpan(page=1, start=0, end=43),),
            )
            await s.commit()

        await ingest_document(
            doc.id,
            organization_id=org_id,
            session_factory=factory,
            options=IngestionOptions(embedder=_StubEmbedder(), cipher=cipher),
        )

        # Delete inside transaction; before commit, passages are gone. Rollback restores both!
        async with factory() as s:
            deleted = await UploadedDocumentRepository(s, None).delete(
                doc.id, organization_id=org_id, user_id=user.id
            )
            assert deleted is True
            before_commit = await LibraryPassageRepository(s).list_passages(
                organization_id=org_id,
                embedding_space=DEFAULT_EMBEDDING_SPACE,
                document_id=doc.id,
            )
            assert before_commit == []
            await s.rollback()

        async with factory() as s:
            doc_still_there = await s.scalar(
                select(UploadedDocument).where(UploadedDocument.id == doc.id)
            )
            rows_restored = await LibraryPassageRepository(s).list_passages(
                organization_id=org_id,
                embedding_space=DEFAULT_EMBEDDING_SPACE,
                document_id=doc.id,
            )
            assert doc_still_there is not None
            assert len(rows_restored) == 1

        # Commit removes both permanently.
        async with factory() as s:
            assert (
                await UploadedDocumentRepository(s, None).delete(
                    doc.id, organization_id=org_id, user_id=user.id
                )
                is True
            )
            await s.commit()

        async with factory() as s:
            assert (
                await LibraryPassageRepository(s).list_passages(
                    organization_id=org_id,
                    embedding_space=DEFAULT_EMBEDDING_SPACE,
                    document_id=doc.id,
                )
                == []
            )
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_gdpr_erasure_removes_user_passage_rows_in_transaction(
    tmp_path: Path,
) -> None:
    cipher = MemoryEncryption(KEY)
    factory, engine = await _make_db(tmp_path)
    org_id = uuid.uuid4()

    try:
        async with factory() as s:
            user = await _seed_user(s, org_id=org_id)
            doc = await _seed_upload(
                s,
                cipher=cipher,
                org_id=org_id,
                user_id=user.id,
                text_body="Upload text erased during account erasure.",
                pages=(PageSpan(page=1, start=0, end=42),),
            )
            await s.commit()

        await ingest_document(
            doc.id,
            organization_id=org_id,
            session_factory=factory,
            options=IngestionOptions(embedder=_StubEmbedder(), cipher=cipher),
        )

        async with factory() as s:
            deleted, prefixes = await users_routes.erase_user_documents(s, user.id)
            assert deleted == 1
            assert f"library-ingest:{doc.id}" in prefixes
            assert (
                await LibraryPassageRepository(s).list_passages(
                    organization_id=org_id,
                    embedding_space=DEFAULT_EMBEDDING_SPACE,
                    document_id=doc.id,
                )
                == []
            )
            await s.commit()
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_late_write_deleted_or_expired_stores_nothing(tmp_path: Path) -> None:
    cipher = MemoryEncryption(KEY)
    factory, engine = await _make_db(tmp_path)
    org_id = uuid.uuid4()

    try:
        async with factory() as s:
            user = await _seed_user(s, org_id=org_id)
            doc_del = await _seed_upload(
                s,
                cipher=cipher,
                org_id=org_id,
                user_id=user.id,
                text_body="Document deleted while embedding is in flight.",
                pages=(PageSpan(page=1, start=0, end=46),),
            )
            doc_exp = await _seed_upload(
                s,
                cipher=cipher,
                org_id=org_id,
                user_id=user.id,
                text_body="Document expired while embedding is in flight.",
                pages=(PageSpan(page=1, start=0, end=46),),
            )
            await s.commit()

        async def _delete_before_lock() -> None:
            async with factory() as s:
                await UploadedDocumentRepository(s, None).delete(
                    doc_del.id, organization_id=org_id, user_id=user.id
                )
                await s.commit()

        res_del = await ingest_document(
            doc_del.id,
            organization_id=org_id,
            session_factory=factory,
            options=IngestionOptions(
                embedder=_StubEmbedder(),
                cipher=cipher,
                on_before_lock=_delete_before_lock,
            ),
        )
        assert res_del.passages_stored == 0
        assert res_del.skipped_deleted == 1

        async def _expire_before_lock() -> None:
            async with factory() as s:
                row = await s.scalar(
                    select(UploadedDocument).where(UploadedDocument.id == doc_exp.id)
                )
                assert row is not None
                row.expires_at = datetime.now(UTC) - timedelta(seconds=5)
                await s.commit()

        res_exp = await ingest_document(
            doc_exp.id,
            organization_id=org_id,
            session_factory=factory,
            options=IngestionOptions(
                embedder=_StubEmbedder(),
                cipher=cipher,
                on_before_lock=_expire_before_lock,
            ),
        )
        assert res_exp.passages_stored == 0
        assert res_exp.skipped_deleted == 1

        async with factory() as s:
            assert (
                await LibraryPassageRepository(s).list_passages(
                    organization_id=org_id, embedding_space=DEFAULT_EMBEDDING_SPACE
                )
                == []
            )
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_expired_document_never_calls_decrypt_or_embedder_on_either_caller(
    tmp_path: Path,
) -> None:
    setup_cipher = MemoryEncryption(KEY)
    factory, engine = await _make_db(tmp_path)
    org_id = uuid.uuid4()

    try:
        async with factory() as s:
            user = await _seed_user(s, org_id=org_id)
            expired_doc = await _seed_upload(
                s,
                cipher=setup_cipher,
                org_id=org_id,
                user_id=user.id,
                text_body="Already expired upload that must never be decrypted.",
                pages=(PageSpan(page=1, start=0, end=52),),
                expires_at=datetime.now(UTC) - timedelta(minutes=10),
            )
            await s.commit()

        spy_cipher = _SpyCipher(KEY)
        embedder = _StubEmbedder()

        # Caller 1: direct ingest_document
        direct_res = await ingest_document(
            expired_doc.id,
            organization_id=org_id,
            session_factory=factory,
            options=IngestionOptions(embedder=embedder, cipher=spy_cipher),
        )
        assert direct_res.passages_stored == 0
        assert direct_res.skipped_deleted == 1
        assert spy_cipher.decrypt_calls == 0
        assert embedder.received_texts == []

        # Caller 2: backfill --uploads
        backfill_res = await ingest_pending_uploads(
            organization_id=org_id,
            session_factory=factory,
            options=IngestionOptions(embedder=embedder, cipher=spy_cipher),
        )
        assert backfill_res == []
        assert spy_cipher.decrypt_calls == 0
        assert embedder.received_texts == []
    finally:
        await engine.dispose()


class _FakeAudit:
    async def log_event(self, **_kw: Any) -> str:
        return "audit"

    async def flush_buffer(self) -> None:
        return None


def _make_fake_jwt(user_id: uuid.UUID, org_id: uuid.UUID) -> Any:
    class _FakeJWT:
        async def validate_token(self, token: str) -> TokenPayload:
            now = datetime.now(UTC)
            return TokenPayload(
                sub=str(user_id),
                email="u@example.com",
                organization_id=str(org_id),
                jti="jti",
                iat=now,
                exp=now + timedelta(minutes=5),
            )

        async def revoke_all_user_tokens(self, _uid: str) -> None:
            return None

    return _FakeJWT


def _install_app_overrides(
    *,
    factory: async_sessionmaker[AsyncSession],
    user_id: uuid.UUID,
    org_id: uuid.UUID,
    jobs: set[asyncio.Task[None]],
) -> dict[str, Any]:
    saved = {
        "overrides": dict(app.dependency_overrides),
        "jobs": getattr(app.state, "document_jobs", None),
        "audit": getattr(app.state, "audit_logger", None),
        "purge": getattr(app.state, "document_purge_active", True),
    }

    async def override_session() -> Any:
        async with factory() as session:
            yield session
            await session.commit()

    async def override_tenant() -> TenantContext:
        return TenantContext(user_id=str(user_id), organization_id=str(org_id))

    app.state.document_jobs = jobs
    app.state.audit_logger = _FakeAudit()
    app.state.document_purge_active = True
    app.dependency_overrides[get_session] = override_session
    app.dependency_overrides[get_tenant_context] = override_tenant
    app.dependency_overrides[get_jwt_service] = _make_fake_jwt(user_id, org_id)
    app.dependency_overrides[documents_routes.get_upload_library_session_factory] = (
        lambda: factory
    )
    return saved


def _restore_app_overrides(saved: dict[str, Any]) -> None:
    app.dependency_overrides.clear()
    app.dependency_overrides.update(saved["overrides"])
    if saved["jobs"] is not None:
        app.state.document_jobs = saved["jobs"]
    if saved["audit"] is not None:
        app.state.audit_logger = saved["audit"]
    app.state.document_purge_active = saved["purge"]


@pytest.mark.asyncio
async def test_user_delete_and_erasure_cancel_running_ingestion_task(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "DOCUMENT_UPLOADS_ENABLED", True)
    monkeypatch.setattr(settings, "DOCUMENT_ENCRYPTION_KEY", KEY)

    cipher = MemoryEncryption(KEY)
    factory, engine = await _make_db(tmp_path)
    org_id = uuid.uuid4()
    user_id = uuid.uuid4()
    jobs: set[asyncio.Task[None]] = set()
    saved = _install_app_overrides(
        factory=factory, user_id=user_id, org_id=org_id, jobs=jobs
    )

    try:
        async with factory() as s:
            await _seed_user(s, org_id=org_id, user_id=user_id)
            doc1 = await _seed_upload(
                s,
                cipher=cipher,
                org_id=org_id,
                user_id=user_id,
                text_body="Doc one for user delete cancellation.",
                pages=(PageSpan(page=1, start=0, end=37),),
            )
            doc2 = await _seed_upload(
                s,
                cipher=cipher,
                org_id=org_id,
                user_id=user_id,
                text_body="Doc two for GDPR erasure cancellation.",
                pages=(PageSpan(page=1, start=0, end=38),),
            )
            await s.commit()

        started1 = asyncio.Event()
        started2 = asyncio.Event()
        cancelled_ids: list[uuid.UUID] = []

        async def _hang(doc_id: uuid.UUID, gate: asyncio.Event) -> None:
            gate.set()
            try:
                await asyncio.sleep(60)
            except asyncio.CancelledError:
                cancelled_ids.append(doc_id)
                raise

        t1 = asyncio.create_task(
            _hang(doc1.id, started1), name=f"library-ingest:{doc1.id}"
        )
        t2 = asyncio.create_task(
            _hang(doc2.id, started2), name=f"library-ingest:{doc2.id}"
        )
        jobs.update({t1, t2})
        t1.add_done_callback(jobs.discard)
        t2.add_done_callback(jobs.discard)
        await started1.wait()
        await started2.wait()

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test"
        ) as client:
            resp_del = await client.delete(
                f"/api/v1/documents/{doc1.id}",
                headers={"Authorization": "Bearer tok"},
            )
            assert resp_del.status_code == 204
            assert doc1.id in cancelled_ids
            assert t1.cancelled()
            assert not t2.done()

            resp_gdpr = await client.delete(
                f"/api/v1/users/{user_id}/gdpr",
                headers={"Authorization": "Bearer tok"},
            )
            assert resp_gdpr.status_code == 200
            assert doc2.id in cancelled_ids
            assert t2.cancelled()
    finally:
        _restore_app_overrides(saved)
        await engine.dispose()


@pytest.mark.asyncio
async def test_constraints_and_isolation_on_sqlite(tmp_path: Path) -> None:
    cipher = MemoryEncryption(KEY)
    factory, engine = await _make_db(tmp_path)
    org_id = uuid.uuid4()
    digest = "a" * 64
    p_digest = "b" * 64
    vec = [1.0] + [0.0] * (EMBEDDING_DIMENSIONS - 1)
    space = "model@sqlite"

    try:
        async with factory() as s:
            user = await _seed_user(s, org_id=org_id)
            doc_a = await _seed_upload(
                s,
                cipher=cipher,
                org_id=org_id,
                user_id=user.id,
                text_body="Identical text bytes.",
                pages=(PageSpan(page=1, start=0, end=21),),
            )
            doc_b = await _seed_upload(
                s,
                cipher=cipher,
                org_id=org_id,
                user_id=user.id,
                text_body="Identical text bytes.",
                pages=(PageSpan(page=1, start=0, end=21),),
            )
            await s.commit()

        async with factory() as s:
            # Upload row with null document_id refused.
            with pytest.raises(IntegrityError):
                async with s.begin_nested():
                    s.add(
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
                    await s.flush()

            # Public row with non-null document_id refused.
            with pytest.raises(IntegrityError):
                async with s.begin_nested():
                    s.add(
                        LibraryPassage(
                            organization_id=org_id,
                            content_sha256=digest,
                            locator="bytes:0-10",
                            passage_sha256=p_digest,
                            source_type="academic_paper",
                            embedding=vec,
                            embedding_space=space,
                            document_id=doc_a.id,
                        )
                    )
                    await s.flush()

            # Null source_type refused.
            with pytest.raises(IntegrityError):
                async with s.begin_nested():
                    await s.execute(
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

            # Locator with heading segment refused.
            with pytest.raises(IntegrityError):
                async with s.begin_nested():
                    s.add(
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
                    await s.flush()

            # Direct SQL inserts must reject non-increasing endpoints, uppercase schemes,
            # leading zeros, and 0-based line locators without relying on repository checks.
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
                with pytest.raises(IntegrityError, match=r".+"):
                    async with s.begin_nested():
                        await s.execute(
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

            for good_locator in (
                "bytes:0-1",
                "char:9-10",
                "line:1-2",
                "bytes:100-1000",
            ):
                async with s.begin_nested():
                    await s.execute(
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

            # Two uploads and one public source with identical bytes hold three separate rows.
            repo = LibraryPassageRepository(s)
            await repo.upsert_public_passages(
                [
                    PublicPassageRecord(
                        content_sha256=digest,
                        locator="bytes:0-10",
                        passage_sha256=p_digest,
                        source_type="academic_paper",
                        embedding=vec,
                        embedding_space=space,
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
                document_id=doc_a.id,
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
                document_id=doc_b.id,
            )
            await s.commit()

        # Deleting doc_a leaves doc_b and public source intact.
        async with factory() as s:
            await UploadedDocumentRepository(s, None).delete(
                doc_a.id, organization_id=org_id, user_id=user.id
            )
            await s.commit()

        async with factory() as s:
            remaining = await LibraryPassageRepository(s).list_passages(
                organization_id=org_id, embedding_space=space
            )
            assert len(remaining) == 2
            assert {r.document_id for r in remaining} == {None, doc_b.id}
    finally:
        await engine.dispose()


def test_cli_library_pull_model_and_ingest_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.cli.commands import library as library_cli

    monkeypatch.setattr(
        library_cli,
        "pull_embedding_model",
        lambda *, model_name, revision: f"{model_name}@{revision}",
    )
    runner = CliRunner()
    res = runner.invoke(cli, ["library", "pull-model"])
    assert res.exit_code == 0, res.output
    assert DEFAULT_EMBEDDING_SPACE in res.output

    # Missing mode flag fails with exit code 1.
    res_none = runner.invoke(cli, ["library", "ingest"])
    assert res_none.exit_code != 0


def test_cli_library_help_imports_without_server_secret_key() -> None:
    import os
    import subprocess
    import sys

    env = {key: value for key, value in os.environ.items() if key != "SECRET_KEY"}
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from src.cli.main import cli; cli(['library', '--help'])",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "pull-model" in result.stdout
    assert "ingest" in result.stdout


@pytest.mark.asyncio
async def test_post_documents_schedules_background_library_ingest_task(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "DOCUMENT_UPLOADS_ENABLED", True)
    monkeypatch.setattr(settings, "DOCUMENT_ENCRYPTION_KEY", KEY)

    factory, engine = await _make_db(tmp_path)
    org_id = uuid.uuid4()
    user_id = uuid.uuid4()
    scheduled_names: list[str] = []
    ingested_docs: list[uuid.UUID] = []
    ingested_event = asyncio.Event()

    async def fake_ingest_document(document_id: uuid.UUID, **_kwargs: Any) -> Any:
        task = asyncio.current_task()
        if task is not None:
            scheduled_names.append(task.get_name())
        ingested_docs.append(document_id)
        ingested_event.set()
        return None

    monkeypatch.setattr(documents_routes, "ingest_document", fake_ingest_document)
    saved = _install_app_overrides(
        factory=factory, user_id=user_id, org_id=org_id, jobs=set()
    )

    try:
        async with factory() as s:
            await _seed_user(s, org_id=org_id, user_id=user_id)
            await s.commit()

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test"
        ) as client:
            resp = await client.post(
                "/api/v1/documents",
                headers={"Authorization": "Bearer tok"},
                files={
                    "file": (
                        "note.txt",
                        b"Uploaded note body for library.",
                        "text/plain",
                    )
                },
            )
            assert resp.status_code == 201, resp.text
            doc_id = uuid.UUID(resp.json()["id"])

        await asyncio.wait_for(ingested_event.wait(), timeout=5.0)
        assert ingested_docs == [doc_id]
        assert scheduled_names == [f"library-ingest:{doc_id}"]
    finally:
        _restore_app_overrides(saved)
        await engine.dispose()


@pytest.mark.asyncio
async def test_upload_preparation_scans_full_text_once_and_runs_off_event_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    from src.core.contracts import redaction as redaction_mod
    from src.core.library import ingestion as ingestion_mod

    secret = "MULTI_WINDOW_SECRET_VALUE_99999"
    bearer = "Bearer eyJhbGciOiJIUzI1NiJ9.payload123456.signature7890"
    monkeypatch.setattr(settings, "GEMINI_API_KEY", secret)
    monkeypatch.setattr(settings, "DOCUMENT_ENCRYPTION_KEY", KEY)

    sentences = [
        f"Sentence {i} notes alpha measurement with {secret if i == 2 else 'plain'} data."
        for i in range(1, 9)
    ]
    sentences.append(f"Header carries {bearer} inside a later window.")
    body = " ".join(sentences)

    cipher = MemoryEncryption(KEY)
    factory, engine = await _make_db(tmp_path, name="prep_offload.db")
    org_id = uuid.uuid4()

    full_doc_scans = 0
    real_sensitive_spans = redaction_mod.sensitive_spans

    def _counting_sensitive_spans(
        text_arg: str, *, known_secret_values: frozenset[str] = frozenset()
    ) -> list[tuple[int, int]]:
        nonlocal full_doc_scans
        if text_arg == body:
            full_doc_scans += 1
        return real_sensitive_spans(text_arg, known_secret_values=known_secret_values)

    monkeypatch.setattr(redaction_mod, "sensitive_spans", _counting_sensitive_spans)

    loop_thread = threading.current_thread()
    prep_threads: list[threading.Thread] = []
    prep_entered = threading.Event()
    allow_prep_finish = threading.Event()
    real_prepare = ingestion_mod._prepare_upload_windows

    def _blocking_prepare(*args: Any, **kwargs: Any) -> Any:
        prep_threads.append(threading.current_thread())
        prep_entered.set()
        allow_prep_finish.wait(timeout=2.0)
        return real_prepare(*args, **kwargs)

    monkeypatch.setattr(ingestion_mod, "_prepare_upload_windows", _blocking_prepare)

    try:
        async with factory() as s:
            user = await _seed_user(s, org_id=org_id)
            doc = await _seed_upload(
                s,
                cipher=cipher,
                org_id=org_id,
                user_id=user.id,
                text_body=body,
                pages=(PageSpan(page=1, start=0, end=len(body)),),
            )
            await s.commit()

        embedder = _StubEmbedder()
        ingest_task = asyncio.create_task(
            ingest_document(
                doc.id,
                organization_id=org_id,
                session_factory=factory,
                options=IngestionOptions(
                    embedder=embedder,
                    cipher=cipher,
                    max_chars=120,
                    overlap_chars=20,
                ),
            )
        )

        # Wait until worker thread enters preparation, then verify the event loop
        # remains responsive while preparation is blocked.
        for _ in range(200):
            if prep_entered.is_set():
                break
            await asyncio.sleep(0.01)
        assert prep_entered.is_set()

        loop_ticked = False

        async def _heartbeat() -> None:
            nonlocal loop_ticked
            await asyncio.sleep(0)
            loop_ticked = True

        await asyncio.wait_for(_heartbeat(), timeout=1.0)
        assert loop_ticked is True
        allow_prep_finish.set()

        result = await asyncio.wait_for(ingest_task, timeout=5.0)
        assert result.passages_stored >= 4
        assert prep_threads and prep_threads[0] is not loop_thread
        assert full_doc_scans == 1
        assert all(secret not in t for t in embedder.received_texts)
        assert all("signature7890" not in t for t in embedder.received_texts)
        assert any(REDACTION_MARKER in t for t in embedder.received_texts)

        # Boundary check: redact_text_spans matches redact_text_span even when a
        # known secret straddles a window boundary or touches a Bearer prefix.
        boundary_text = f"xx{secret}Bearer tok_abcdef1234567890 end"
        split_idx = boundary_text.index(secret) + len(secret) // 2
        bearer_start = boundary_text.index("Bearer")
        ranges = [
            (0, split_idx),
            (split_idx, len(boundary_text)),
            (bearer_start, len(boundary_text)),
        ]
        batch = redaction_mod.redact_text_spans(
            boundary_text, ranges, known_secret_values=frozenset({secret})
        )
        single = [
            redaction_mod.redact_text_span(
                boundary_text, s, e, known_secret_values=frozenset({secret})
            )
            for s, e in ranges
        ]
        assert batch == single
        assert all("tok_abcdef1234567890" not in out for out in batch)
    finally:
        allow_prep_finish.set()
        await engine.dispose()


@pytest.mark.asyncio
async def test_upserts_batch_above_driver_parameter_limit(tmp_path: Path) -> None:
    from sqlalchemy import event

    cipher = MemoryEncryption(KEY)
    factory, engine = await _make_db(tmp_path, name="batch_upsert.db")
    org_id = uuid.uuid4()
    digest = "a" * 64
    p_digest = "b" * 64
    vec = [1.0] + [0.0] * (EMBEDDING_DIMENSIONS - 1)
    space = "model@batch"
    row_count = 4000
    insert_param_counts: list[int] = []

    def _record_params(
        _conn: Any,
        _cursor: Any,
        statement: str,
        parameters: Any,
        _context: Any,
        _executemany: bool,
    ) -> None:
        if "INSERT INTO library_passages" in statement:
            insert_param_counts.append(len(parameters))

    event.listen(engine.sync_engine, "before_cursor_execute", _record_params)

    try:
        async with factory() as s:
            user = await _seed_user(s, org_id=org_id)
            doc = await _seed_upload(
                s,
                cipher=cipher,
                org_id=org_id,
                user_id=user.id,
                text_body="Batch upsert document body.",
                pages=(PageSpan(page=1, start=0, end=27),),
            )
            await s.commit()

        upload_records = [
            UploadPassageRecord(
                content_sha256=digest,
                locator=f"char:{i}-{i + 1}",
                passage_sha256=p_digest,
                embedding=vec,
                embedding_space=space,
            )
            for i in range(row_count)
        ]
        public_records = [
            PublicPassageRecord(
                content_sha256=digest,
                locator=f"bytes:{i}-{i + 1}",
                passage_sha256=p_digest,
                source_type="academic_paper",
                embedding=vec,
                embedding_space=space,
            )
            for i in range(row_count)
        ]

        async with factory() as s:
            repo = LibraryPassageRepository(s)
            inserted_upload = await repo.upsert_upload_passages(
                upload_records,
                organization_id=org_id,
                document_id=doc.id,
            )
            inserted_public = await repo.upsert_public_passages(
                public_records,
                organization_id=org_id,
            )
            await s.commit()

        assert inserted_upload == row_count
        assert inserted_public == row_count
        assert insert_param_counts
        assert max(insert_param_counts) <= 32_767
        assert len(insert_param_counts) >= 4

        # Retry is idempotent across all batches.
        async with factory() as s:
            repo = LibraryPassageRepository(s)
            assert (
                await repo.upsert_upload_passages(
                    upload_records,
                    organization_id=org_id,
                    document_id=doc.id,
                )
                == 0
            )
            assert (
                await repo.upsert_public_passages(
                    public_records,
                    organization_id=org_id,
                )
                == 0
            )
            rows = await repo.list_passages(
                organization_id=org_id,
                embedding_space=space,
            )
            assert len(rows) == row_count * 2
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_post_documents_cancellation_waits_for_commit_before_session_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "DOCUMENT_UPLOADS_ENABLED", True)
    monkeypatch.setattr(settings, "DOCUMENT_ENCRYPTION_KEY", KEY)

    factory, engine = await _make_db(tmp_path, name="cancel_commit.db")
    org_id = uuid.uuid4()
    user_id = uuid.uuid4()
    events: list[str] = []
    commit_entered = asyncio.Event()
    release_commit = asyncio.Event()
    ingested_event = asyncio.Event()
    ingested_docs: list[uuid.UUID] = []

    async def fake_ingest_document(document_id: uuid.UUID, **_kwargs: Any) -> Any:
        ingested_docs.append(document_id)
        ingested_event.set()
        return None

    monkeypatch.setattr(documents_routes, "ingest_document", fake_ingest_document)
    saved = _install_app_overrides(
        factory=factory, user_id=user_id, org_id=org_id, jobs=set()
    )

    commit_count = 0

    async def instrumented_session() -> Any:
        nonlocal commit_count
        async with factory() as session:
            real_commit = session.commit
            real_close = session.close

            async def _commit() -> None:
                nonlocal commit_count
                commit_count += 1
                if commit_count == 2:
                    events.append("commit_started")
                    commit_entered.set()
                    await release_commit.wait()
                    await real_commit()
                    events.append("commit_finished")
                    return
                await real_commit()

            async def _close() -> None:
                events.append("session_closed")
                await real_close()

            session.commit = _commit  # type: ignore[method-assign]
            session.close = _close  # type: ignore[method-assign]
            try:
                yield session
                await session.commit()
            except Exception:
                await session.rollback()
                raise
            finally:
                await session.close()

    app.dependency_overrides[get_session] = instrumented_session

    try:
        async with factory() as s:
            await _seed_user(s, org_id=org_id, user_id=user_id)
            await s.commit()

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test"
        ) as client:
            req_task = asyncio.create_task(
                client.post(
                    "/api/v1/documents",
                    headers={"Authorization": "Bearer tok"},
                    files={
                        "file": (
                            "cancel.txt",
                            b"Upload cancelled while committing.",
                            "text/plain",
                        )
                    },
                )
            )
            await asyncio.wait_for(commit_entered.wait(), timeout=5.0)
            req_task.cancel()
            for _ in range(5):
                await asyncio.sleep(0.01)

            assert "session_closed" not in events
            release_commit.set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(req_task, timeout=5.0)

        await asyncio.wait_for(ingested_event.wait(), timeout=5.0)
        assert events.index("commit_finished") < events.index("session_closed")
        assert len(ingested_docs) == 1
    finally:
        release_commit.set()
        _restore_app_overrides(saved)
        await engine.dispose()
