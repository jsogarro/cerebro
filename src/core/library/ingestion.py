"""Idempotent passage ingestion for public run evidence and uploaded documents."""

from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import select
from structlog import get_logger

from src.core.acquisition.passages import (
    DEFAULT_OVERLAP_CHARS,
    DEFAULT_WINDOW_CHARS,
    passage_windows,
)
from src.core.acquisition.resolution import locate
from src.core.acquisition.service import SourceAcquisitionService
from src.core.acquisition.snapshots import (
    UPLOADED_DOCUMENT_URI_PREFIX,
    FilesystemSnapshotStore,
    SnapshotIntegrityError,
    SnapshotNotFoundError,
    SnapshotStore,
    SourcePurgedError,
)
from src.core.acquisition.sources import SourceType
from src.core.claims.run_citations import evidence_from_row
from src.core.config import settings
from src.core.contracts.redaction import redact_text_span, snapshot_digest
from src.core.library.embedder import (
    DEFAULT_EMBEDDING_SPACE,
    EmbedderUnavailableError,
    PassageEmbedder,
    default_embedder,
)
from src.core.memory_encryption import MemoryEncryption, document_cipher
from src.core.secret_settings import configured_secret_map
from src.core.tools.secrets import MappingSecretProvider, SecretProvider
from src.models.db.session import tenant_session
from src.models.db.uploaded_document import UploadedDocument
from src.repositories.artifact_repository import ArtifactRepository
from src.repositories.evidence_repository import EvidenceRepository
from src.repositories.library_passage_repository import (
    LibraryPassageRepository,
    PublicPassageRecord,
    UploadPassageRecord,
)
from src.repositories.tenant_scope import normalize_organization_id
from src.repositories.uploaded_document_repository import UploadedDocumentRepository
from src.services.document_fence import AsyncHook, lock_documents

logger = get_logger()

SessionFactory = Callable[[], Any]


@dataclass(frozen=True, slots=True)
class RunIngestionResult:
    """Outcome summary for one run's public evidence ingestion."""

    run_id: str
    passages_stored: int = 0
    passages_skipped_existing: int = 0
    skipped_upload: int = 0
    embedder_unavailable: int = 0
    incomplete: bool = False
    embedding_space: str = DEFAULT_EMBEDDING_SPACE


@dataclass(frozen=True, slots=True)
class DocumentIngestionResult:
    """Outcome summary for one uploaded document's passage ingestion."""

    document_id: uuid.UUID
    passages_stored: int = 0
    passages_skipped_existing: int = 0
    skipped_deleted: int = 0
    digest_mismatch: int = 0
    embedder_unavailable: int = 0
    embedding_space: str = DEFAULT_EMBEDDING_SPACE


def _aware(moment: datetime) -> datetime:
    return moment if moment.tzinfo else moment.replace(tzinfo=UTC)


def _default_snapshot_store() -> FilesystemSnapshotStore:
    return FilesystemSnapshotStore(root=Path(settings.SOURCE_SNAPSHOT_DIR))


def _default_secret_provider() -> SecretProvider:
    return MappingSecretProvider(configured_secret_map())


async def ingest_run(
    run_id: str,
    *,
    organization_id: uuid.UUID | str,
    session_factory: SessionFactory,
    deadline: float | None = None,
    embedder: PassageEmbedder | None = None,
    snapshot_store: SnapshotStore | None = None,
    secret_provider: SecretProvider | None = None,
    monotonic: Callable[[], float] = time.monotonic,
    max_chars: int = DEFAULT_WINDOW_CHARS,
    overlap_chars: int = DEFAULT_OVERLAP_CHARS,
) -> RunIngestionResult:
    """Ingest all public evidence of ``run_id`` into ``library_passages``.

    Idempotent and resumable: passages already stored for ``embedding_space``
    are skipped before calling the embedder, and work stops cleanly once
    ``deadline`` (monotonic seconds) is reached.
    """
    org_id = normalize_organization_id(organization_id)
    active_embedder = embedder if embedder is not None else default_embedder()
    store = snapshot_store if snapshot_store is not None else _default_snapshot_store()
    secrets = (
        secret_provider if secret_provider is not None else _default_secret_provider()
    )
    space = active_embedder.embedding_space

    async with tenant_session(session_factory, org_id) as session:
        evidence_rows = await EvidenceRepository(session).list_evidence_for_run(
            run_id, organization_id=org_id
        )

    passages_stored = 0
    passages_skipped_existing = 0
    skipped_upload = 0
    embedder_unavailable = 0

    public_rows = []
    for row in evidence_rows:
        if (
            row.source_type == SourceType.UPLOADED_DOCUMENT.value
            or row.source_uri.startswith(UPLOADED_DOCUMENT_URI_PREFIX)
        ):
            skipped_upload += 1
        else:
            public_rows.append(row)

    for row in public_rows:
        if deadline is not None and monotonic() >= deadline:
            return RunIngestionResult(
                run_id=run_id,
                passages_stored=passages_stored,
                passages_skipped_existing=passages_skipped_existing,
                skipped_upload=skipped_upload,
                embedder_unavailable=embedder_unavailable,
                incomplete=True,
                embedding_space=space,
            )

        async with tenant_session(session_factory, org_id) as session:
            artifact_repo = ArtifactRepository(session)
            artifact = await artifact_repo.get_artifact(
                row.snapshot_artifact_id, organization_id=org_id
            )
            if artifact is not None and artifact.storage_uri.startswith(
                UPLOADED_DOCUMENT_URI_PREFIX
            ):
                skipped_upload += 1
                continue

            acquisition = SourceAcquisitionService(
                boundary=None,
                store=store,
                artifacts=artifact_repo,
                evidence=EvidenceRepository(session),
                secret_provider=secrets,
                clock=lambda: datetime.now(UTC),
            )
            try:
                passages = await acquisition.read_passages(
                    evidence_from_row(row),
                    organization_id=str(org_id),
                    max_chars=max_chars,
                    overlap_chars=overlap_chars,
                )
            except (
                LookupError,
                SnapshotNotFoundError,
                SnapshotIntegrityError,
                SourcePurgedError,
                OSError,
            ) as exc:
                logger.warning(
                    "library_run_evidence_unreadable",
                    run_id=run_id,
                    evidence_id=row.evidence_id,
                    error_type=type(exc).__name__,
                )
                continue

            existing_locators = await LibraryPassageRepository(
                session
            ).existing_public_locators(
                organization_id=org_id,
                content_sha256=row.content_sha256,
                embedding_space=space,
            )

        pending = []
        for passage in passages:
            if passage.locator in existing_locators:
                passages_skipped_existing += 1
            else:
                pending.append(passage)
        if not pending:
            continue

        # When running under a handler deadline, embed and commit one passage
        # at a time so work stops promptly before the timeout and resumes later.
        batch_size = 1 if deadline is not None else len(pending)
        for offset in range(0, len(pending), batch_size):
            if deadline is not None and monotonic() >= deadline:
                return RunIngestionResult(
                    run_id=run_id,
                    passages_stored=passages_stored,
                    passages_skipped_existing=passages_skipped_existing,
                    skipped_upload=skipped_upload,
                    embedder_unavailable=embedder_unavailable,
                    incomplete=True,
                    embedding_space=space,
                )
            chunk = pending[offset : offset + batch_size]
            try:
                vectors = await asyncio.to_thread(
                    active_embedder.embed, [p.text for p in chunk]
                )
            except EmbedderUnavailableError:
                embedder_unavailable += len(pending) - offset
                logger.warning(
                    "library_embedder_unavailable",
                    run_id=run_id,
                    embedding_space=space,
                )
                return RunIngestionResult(
                    run_id=run_id,
                    passages_stored=passages_stored,
                    passages_skipped_existing=passages_skipped_existing,
                    skipped_upload=skipped_upload,
                    embedder_unavailable=embedder_unavailable,
                    incomplete=False,
                    embedding_space=space,
                )

            records = [
                PublicPassageRecord(
                    content_sha256=row.content_sha256,
                    locator=passage.locator,
                    passage_sha256=passage.passage_sha256,
                    source_type=row.source_type,
                    embedding=vector,
                    embedding_space=space,
                    first_seen_run_id=run_id,
                )
                for passage, vector in zip(chunk, vectors, strict=True)
            ]
            async with tenant_session(session_factory, org_id) as session:
                inserted = await LibraryPassageRepository(
                    session
                ).upsert_public_passages(records, organization_id=org_id)
                await session.commit()
            passages_stored += inserted

    return RunIngestionResult(
        run_id=run_id,
        passages_stored=passages_stored,
        passages_skipped_existing=passages_skipped_existing,
        skipped_upload=skipped_upload,
        embedder_unavailable=embedder_unavailable,
        incomplete=False,
        embedding_space=space,
    )


async def ingest_pending_runs(
    *,
    organization_id: uuid.UUID | str,
    session_factory: SessionFactory,
    embedder: PassageEmbedder | None = None,
    snapshot_store: SnapshotStore | None = None,
    secret_provider: SecretProvider | None = None,
    max_chars: int = DEFAULT_WINDOW_CHARS,
    overlap_chars: int = DEFAULT_OVERLAP_CHARS,
) -> list[RunIngestionResult]:
    """Backfill every succeeded run in ``organization_id`` that has unindexed public evidence."""
    org_id = normalize_organization_id(organization_id)
    active_embedder = embedder if embedder is not None else default_embedder()
    async with tenant_session(session_factory, org_id) as session:
        run_ids = await LibraryPassageRepository(session).list_pending_run_ids(
            organization_id=org_id,
            embedding_space=active_embedder.embedding_space,
        )

    results: list[RunIngestionResult] = []
    for run_id in run_ids:
        result = await ingest_run(
            run_id,
            organization_id=org_id,
            session_factory=session_factory,
            deadline=None,
            embedder=active_embedder,
            snapshot_store=snapshot_store,
            secret_provider=secret_provider,
            max_chars=max_chars,
            overlap_chars=overlap_chars,
        )
        results.append(result)
        if result.embedder_unavailable > 0:
            break
    return results


async def ingest_document(
    document_id: uuid.UUID,
    *,
    organization_id: uuid.UUID | str,
    session_factory: SessionFactory,
    embedder: PassageEmbedder | None = None,
    cipher: MemoryEncryption | None = None,
    secret_provider: SecretProvider | None = None,
    clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    max_chars: int = DEFAULT_WINDOW_CHARS,
    overlap_chars: int = DEFAULT_OVERLAP_CHARS,
    on_before_lock: AsyncHook | None = None,
    on_after_lock: AsyncHook | None = None,
) -> DocumentIngestionResult:
    """Ingest one live uploaded document under the deletion fence.

    Opens two short tenant-scoped transactions: transaction 1 verifies expiry
    before decrypting and checks ``text_sha256``; windowing, redaction and
    embedding run with no transaction open; transaction 2 locks the parent
    document ``FOR UPDATE``, re-checks existence and expiry, and upserts ``char``
    locators while holding the lock.
    """
    org_id = normalize_organization_id(organization_id)
    active_embedder = embedder if embedder is not None else default_embedder()
    secrets = (
        secret_provider if secret_provider is not None else _default_secret_provider()
    )
    space = active_embedder.embedding_space

    # Transaction 1: check expiry before decrypting, decrypt via get_text_for_evidence, verify digest.
    async with tenant_session(session_factory, org_id) as session:
        expires_at = await session.scalar(
            select(UploadedDocument.expires_at).where(
                UploadedDocument.id == document_id,
                UploadedDocument.organization_id == org_id,
            )
        )
        if expires_at is None or _aware(expires_at) <= clock():
            return DocumentIngestionResult(
                document_id=document_id,
                skipped_deleted=1,
                embedding_space=space,
            )

        active_cipher = cipher if cipher is not None else document_cipher()
        extracted = await UploadedDocumentRepository(
            session, active_cipher
        ).get_text_for_evidence(
            document_id,
            organization_id=org_id,
            include_pages=True,
        )
        if extracted is None:
            return DocumentIngestionResult(
                document_id=document_id,
                skipped_deleted=1,
                embedding_space=space,
            )

        actual_digest = snapshot_digest(extracted.text.encode("utf-8"))
        if actual_digest != extracted.text_sha256:
            logger.warning(
                "library_upload_digest_mismatch",
                document_id=str(document_id),
            )
            return DocumentIngestionResult(
                document_id=document_id,
                digest_mismatch=1,
                embedding_space=space,
            )

        existing_locators = await LibraryPassageRepository(
            session
        ).existing_upload_locators(
            organization_id=org_id,
            document_id=document_id,
            embedding_space=space,
        )

    # No transaction open while windowing, redacting, and embedding.
    windows = passage_windows(
        extracted.text,
        pages=extracted.pages,
        max_chars=max_chars,
        overlap_chars=overlap_chars,
    )
    known_secrets = secrets.secret_values()
    pending_locators: list[str] = []
    pending_digests: list[str] = []
    redacted_texts: list[str] = []
    skipped_existing = 0

    for window in windows:
        loc = locate("char", window.start, window.end)
        if loc in existing_locators:
            skipped_existing += 1
            continue
        pending_locators.append(loc)
        pending_digests.append(snapshot_digest(window.text.encode("utf-8")))
        redacted_texts.append(
            redact_text_span(
                extracted.text,
                window.start,
                window.end,
                known_secret_values=known_secrets,
            )
        )

    if not pending_locators:
        return DocumentIngestionResult(
            document_id=document_id,
            passages_stored=0,
            passages_skipped_existing=skipped_existing,
            embedding_space=space,
        )

    try:
        vectors = await asyncio.to_thread(active_embedder.embed, redacted_texts)
    except EmbedderUnavailableError:
        logger.warning(
            "library_upload_embedder_unavailable",
            document_id=str(document_id),
            embedding_space=space,
        )
        return DocumentIngestionResult(
            document_id=document_id,
            passages_skipped_existing=skipped_existing,
            embedder_unavailable=len(pending_locators),
            embedding_space=space,
        )

    if on_before_lock is not None:
        await on_before_lock()

    records = [
        UploadPassageRecord(
            content_sha256=extracted.text_sha256,
            locator=loc,
            passage_sha256=p_digest,
            embedding=vec,
            embedding_space=space,
        )
        for loc, p_digest, vec in zip(
            pending_locators, pending_digests, vectors, strict=True
        )
    ]

    # Transaction 2: lock parent document FOR UPDATE, re-check existence and expiry, upsert, commit.
    async with tenant_session(session_factory, org_id) as session:
        locked = await lock_documents(session, [document_id])
        parent = locked.get(document_id)
        if (
            parent is None
            or parent.organization_id != org_id
            or _aware(parent.expires_at) <= clock()
        ):
            await session.rollback()
            return DocumentIngestionResult(
                document_id=document_id,
                passages_skipped_existing=skipped_existing,
                skipped_deleted=1,
                embedding_space=space,
            )
        if on_after_lock is not None:
            await on_after_lock()
        stored = await LibraryPassageRepository(session).upsert_upload_passages(
            records,
            organization_id=org_id,
            document_id=document_id,
        )
        await session.commit()

    return DocumentIngestionResult(
        document_id=document_id,
        passages_stored=stored,
        passages_skipped_existing=skipped_existing,
        embedding_space=space,
    )


async def ingest_pending_uploads(
    *,
    organization_id: uuid.UUID | str,
    session_factory: SessionFactory,
    embedder: PassageEmbedder | None = None,
    cipher: MemoryEncryption | None = None,
    secret_provider: SecretProvider | None = None,
    clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    max_chars: int = DEFAULT_WINDOW_CHARS,
    overlap_chars: int = DEFAULT_OVERLAP_CHARS,
) -> list[DocumentIngestionResult]:
    """Backfill every live, unexpired upload in ``organization_id`` missing passages in the space."""
    org_id = normalize_organization_id(organization_id)
    active_embedder = embedder if embedder is not None else default_embedder()
    async with tenant_session(session_factory, org_id) as session:
        doc_ids = await LibraryPassageRepository(session).list_pending_upload_ids(
            organization_id=org_id,
            embedding_space=active_embedder.embedding_space,
            now=clock(),
        )

    results: list[DocumentIngestionResult] = []
    for doc_id in doc_ids:
        result = await ingest_document(
            doc_id,
            organization_id=org_id,
            session_factory=session_factory,
            embedder=active_embedder,
            cipher=cipher,
            secret_provider=secret_provider,
            clock=clock,
            max_chars=max_chars,
            overlap_chars=overlap_chars,
        )
        results.append(result)
        if result.embedder_unavailable > 0:
            break
    return results


__all__ = [
    "DocumentIngestionResult",
    "RunIngestionResult",
    "ingest_document",
    "ingest_pending_runs",
    "ingest_pending_uploads",
    "ingest_run",
]
