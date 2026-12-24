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
from src.core.acquisition.pdf_text import ExtractedText
from src.core.acquisition.resolution import locate
from src.core.acquisition.service import ReadPassage, SourceAcquisitionService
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
from src.core.contracts.redaction import redact_text_spans, snapshot_digest
from src.core.library.embedder import (
    DEFAULT_EMBEDDING_SPACE,
    EmbedderUnavailableError,
    PassageEmbedder,
    default_embedder,
)
from src.core.memory_encryption import MemoryEncryption, document_cipher
from src.core.secret_settings import configured_secret_map
from src.core.tools.secrets import MappingSecretProvider, SecretProvider
from src.models.db.evidence import AgentEvidence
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


def _utc_now() -> datetime:
    return datetime.now(UTC)


@dataclass(frozen=True, slots=True)
class IngestionOptions:
    """Optional collaborators and windowing parameters for library ingestion."""

    embedder: PassageEmbedder | None = None
    snapshot_store: SnapshotStore | None = None
    secret_provider: SecretProvider | None = None
    cipher: MemoryEncryption | None = None
    clock: Callable[[], datetime] = _utc_now
    monotonic: Callable[[], float] = time.monotonic
    max_chars: int = DEFAULT_WINDOW_CHARS
    overlap_chars: int = DEFAULT_OVERLAP_CHARS
    on_before_lock: AsyncHook | None = None
    on_after_lock: AsyncHook | None = None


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


@dataclass(slots=True)
class _RunCounters:
    stored: int = 0
    skipped_existing: int = 0
    skipped_upload: int = 0
    embedder_unavailable: int = 0
    incomplete: bool = False

    def result(self, run_id: str, embedding_space: str) -> RunIngestionResult:
        return RunIngestionResult(
            run_id=run_id,
            passages_stored=self.stored,
            passages_skipped_existing=self.skipped_existing,
            skipped_upload=self.skipped_upload,
            embedder_unavailable=self.embedder_unavailable,
            incomplete=self.incomplete,
            embedding_space=embedding_space,
        )


@dataclass(frozen=True, slots=True)
class _ResolvedRunContext:
    org_id: uuid.UUID
    session_factory: SessionFactory
    embedder: PassageEmbedder
    store: SnapshotStore
    secrets: SecretProvider
    deadline: float | None
    options: IngestionOptions


def _aware(moment: datetime) -> datetime:
    return moment if moment.tzinfo else moment.replace(tzinfo=UTC)


def _default_snapshot_store() -> FilesystemSnapshotStore:
    return FilesystemSnapshotStore(root=Path(settings.SOURCE_SNAPSHOT_DIR))


def _default_secret_provider() -> SecretProvider:
    return MappingSecretProvider(configured_secret_map())


def _is_upload_evidence(row: AgentEvidence) -> bool:
    return (
        row.source_type == SourceType.UPLOADED_DOCUMENT.value
        or row.source_uri.startswith(UPLOADED_DOCUMENT_URI_PREFIX)
    )


async def _load_pending_passages_for_row(
    ctx: _ResolvedRunContext,
    row: AgentEvidence,
    counters: _RunCounters,
) -> list[ReadPassage]:
    async with tenant_session(ctx.session_factory, ctx.org_id) as session:
        artifact_repo = ArtifactRepository(session)
        artifact = await artifact_repo.get_artifact(
            row.snapshot_artifact_id, organization_id=ctx.org_id
        )
        if artifact is not None and artifact.storage_uri.startswith(
            UPLOADED_DOCUMENT_URI_PREFIX
        ):
            counters.skipped_upload += 1
            return []

        acquisition = SourceAcquisitionService(
            boundary=None,
            store=ctx.store,
            artifacts=artifact_repo,
            evidence=EvidenceRepository(session),
            secret_provider=ctx.secrets,
            clock=ctx.options.clock,
        )
        try:
            passages = await acquisition.read_passages(
                evidence_from_row(row),
                organization_id=str(ctx.org_id),
                max_chars=ctx.options.max_chars,
                overlap_chars=ctx.options.overlap_chars,
            )
        except (
            LookupError,
            SnapshotNotFoundError,
            SnapshotIntegrityError,
            SourcePurgedError,
        ) as exc:
            logger.warning(
                "library_run_evidence_unreadable",
                run_id=row.run_id,
                evidence_id=row.evidence_id,
                error_type=type(exc).__name__,
            )
            return []
        except OSError as exc:
            counters.incomplete = True
            logger.warning(
                "library_run_evidence_transient_read_error",
                run_id=row.run_id,
                evidence_id=row.evidence_id,
                error_type=type(exc).__name__,
            )
            return []

        existing = await LibraryPassageRepository(session).existing_public_locators(
            organization_id=ctx.org_id,
            content_sha256=row.content_sha256,
            embedding_space=ctx.embedder.embedding_space,
        )

    pending: list[ReadPassage] = []
    for passage in passages:
        if passage.locator in existing:
            counters.skipped_existing += 1
        else:
            pending.append(passage)
    return pending


async def _embed_and_store_public_passages(
    ctx: _ResolvedRunContext,
    row: AgentEvidence,
    pending: list[ReadPassage],
    counters: _RunCounters,
) -> bool:
    """Embed and upsert ``pending`` passages. Returns False if stopped early."""
    batch_size = 1 if ctx.deadline is not None else len(pending)
    space = ctx.embedder.embedding_space
    for offset in range(0, len(pending), batch_size):
        if ctx.deadline is not None and ctx.options.monotonic() >= ctx.deadline:
            counters.incomplete = True
            return False
        chunk = pending[offset : offset + batch_size]
        try:
            vectors = await asyncio.to_thread(
                ctx.embedder.embed, [p.text for p in chunk]
            )
        except EmbedderUnavailableError:
            counters.embedder_unavailable += len(pending) - offset
            logger.warning(
                "library_embedder_unavailable",
                run_id=row.run_id,
                embedding_space=space,
            )
            return False

        records = [
            PublicPassageRecord(
                content_sha256=row.content_sha256,
                locator=passage.locator,
                passage_sha256=passage.passage_sha256,
                source_type=row.source_type,
                embedding=vector,
                embedding_space=space,
                first_seen_run_id=row.run_id,
            )
            for passage, vector in zip(chunk, vectors, strict=True)
        ]
        async with tenant_session(ctx.session_factory, ctx.org_id) as session:
            inserted = await LibraryPassageRepository(session).upsert_public_passages(
                records, organization_id=ctx.org_id
            )
            await session.commit()
        counters.stored += inserted
    return True


async def ingest_run(
    run_id: str,
    *,
    organization_id: uuid.UUID | str,
    session_factory: SessionFactory,
    deadline: float | None = None,
    options: IngestionOptions | None = None,
) -> RunIngestionResult:
    """Ingest all public evidence of ``run_id`` into ``library_passages``."""
    opts = options or IngestionOptions()
    org_id = normalize_organization_id(organization_id)
    ctx = _ResolvedRunContext(
        org_id=org_id,
        session_factory=session_factory,
        embedder=opts.embedder if opts.embedder is not None else default_embedder(),
        store=opts.snapshot_store or _default_snapshot_store(),
        secrets=opts.secret_provider or _default_secret_provider(),
        deadline=deadline,
        options=opts,
    )
    space = ctx.embedder.embedding_space
    counters = _RunCounters()

    async with tenant_session(session_factory, org_id) as session:
        evidence_rows = await EvidenceRepository(session).list_evidence_for_run(
            run_id, organization_id=org_id
        )

    public_rows: list[AgentEvidence] = []
    for row in evidence_rows:
        if _is_upload_evidence(row):
            counters.skipped_upload += 1
        else:
            public_rows.append(row)

    for row in public_rows:
        if deadline is not None and opts.monotonic() >= deadline:
            counters.incomplete = True
            break
        pending = await _load_pending_passages_for_row(ctx, row, counters)
        if not pending:
            continue
        if not await _embed_and_store_public_passages(ctx, row, pending, counters):
            break

    return counters.result(run_id, space)


async def ingest_pending_runs(
    *,
    organization_id: uuid.UUID | str,
    session_factory: SessionFactory,
    options: IngestionOptions | None = None,
) -> list[RunIngestionResult]:
    """Backfill every succeeded run in ``organization_id`` with unindexed public evidence."""
    opts = options or IngestionOptions()
    org_id = normalize_organization_id(organization_id)
    embedder = opts.embedder if opts.embedder is not None else default_embedder()
    resolved_opts = IngestionOptions(
        embedder=embedder,
        snapshot_store=opts.snapshot_store,
        secret_provider=opts.secret_provider,
        cipher=opts.cipher,
        clock=opts.clock,
        monotonic=opts.monotonic,
        max_chars=opts.max_chars,
        overlap_chars=opts.overlap_chars,
    )
    async with tenant_session(session_factory, org_id) as session:
        run_ids = await LibraryPassageRepository(
            session
        ).list_succeeded_run_ids_with_public_evidence(
            organization_id=org_id,
        )

    results: list[RunIngestionResult] = []
    for run_id in run_ids:
        result = await ingest_run(
            run_id,
            organization_id=org_id,
            session_factory=session_factory,
            deadline=None,
            options=resolved_opts,
        )
        if (
            result.passages_stored > 0
            or result.embedder_unavailable > 0
            or result.incomplete
        ):
            results.append(result)
        if result.embedder_unavailable > 0:
            break
    return results


async def _load_document_for_ingest(
    document_id: uuid.UUID,
    *,
    org_id: uuid.UUID,
    session_factory: SessionFactory,
    space: str,
    opts: IngestionOptions,
) -> tuple[ExtractedText | None, set[str], str | None]:
    """Transaction 1: check expiry before decrypt, verify digest, read existing locators."""
    async with tenant_session(session_factory, org_id) as session:
        expires_at = await session.scalar(
            select(UploadedDocument.expires_at).where(
                UploadedDocument.id == document_id,
                UploadedDocument.organization_id == org_id,
            )
        )
        if expires_at is None or _aware(expires_at) <= opts.clock():
            return None, set(), "skipped_deleted"

        active_cipher = opts.cipher if opts.cipher is not None else document_cipher()
        extracted = await UploadedDocumentRepository(
            session, active_cipher
        ).get_text_for_evidence(
            document_id,
            organization_id=org_id,
            include_pages=True,
        )
        if extracted is None:
            return None, set(), "skipped_deleted"

        if snapshot_digest(extracted.text.encode("utf-8")) != extracted.text_sha256:
            logger.warning(
                "library_upload_digest_mismatch",
                document_id=str(document_id),
            )
            return None, set(), "digest_mismatch"

        existing = await LibraryPassageRepository(session).existing_upload_locators(
            organization_id=org_id,
            document_id=document_id,
            embedding_space=space,
        )
    return extracted, existing, None


def _prepare_upload_windows(
    extracted: ExtractedText,
    existing_locators: set[str],
    *,
    known_secrets: frozenset[str],
    opts: IngestionOptions,
) -> tuple[list[str], list[str], list[str], int]:
    windows = passage_windows(
        extracted.text,
        pages=extracted.pages,
        max_chars=opts.max_chars,
        overlap_chars=opts.overlap_chars,
    )
    locators: list[str] = []
    digests: list[str] = []
    ranges: list[tuple[int, int]] = []
    skipped_existing = 0
    for window in windows:
        loc = locate("char", window.start, window.end)
        if loc in existing_locators:
            skipped_existing += 1
            continue
        locators.append(loc)
        digests.append(snapshot_digest(window.text.encode("utf-8")))
        ranges.append((window.start, window.end))
    redacted_texts = redact_text_spans(
        extracted.text,
        ranges,
        known_secret_values=known_secrets,
    )
    return locators, digests, redacted_texts, skipped_existing


async def _commit_fenced_upload_passages(
    document_id: uuid.UUID,
    records: list[UploadPassageRecord],
    *,
    org_id: uuid.UUID,
    session_factory: SessionFactory,
    opts: IngestionOptions,
) -> int | None:
    """Transaction 2: lock parent FOR UPDATE, re-check existence & expiry, upsert."""
    async with tenant_session(session_factory, org_id) as session:
        locked = await lock_documents(session, [document_id])
        parent = locked.get(document_id)
        if (
            parent is None
            or parent.organization_id != org_id
            or _aware(parent.expires_at) <= opts.clock()
        ):
            await session.rollback()
            return None
        if opts.on_after_lock is not None:
            await opts.on_after_lock()
        stored = await LibraryPassageRepository(session).upsert_upload_passages(
            records,
            organization_id=org_id,
            document_id=document_id,
        )
        await session.commit()
    return stored


async def ingest_document(
    document_id: uuid.UUID,
    *,
    organization_id: uuid.UUID | str,
    session_factory: SessionFactory,
    options: IngestionOptions | None = None,
) -> DocumentIngestionResult:
    """Ingest one live uploaded document under the deletion fence."""
    opts = options or IngestionOptions()
    org_id = normalize_organization_id(organization_id)
    embedder = opts.embedder if opts.embedder is not None else default_embedder()
    secrets = opts.secret_provider or _default_secret_provider()
    space = embedder.embedding_space

    extracted, existing, abort_reason = await _load_document_for_ingest(
        document_id,
        org_id=org_id,
        session_factory=session_factory,
        space=space,
        opts=opts,
    )
    if abort_reason is not None or extracted is None:
        return DocumentIngestionResult(
            document_id=document_id,
            skipped_deleted=int(abort_reason == "skipped_deleted"),
            digest_mismatch=int(abort_reason == "digest_mismatch"),
            embedding_space=space,
        )

    locators, digests, redacted_texts, skipped_existing = await asyncio.to_thread(
        _prepare_upload_windows,
        extracted,
        existing,
        known_secrets=secrets.secret_values(),
        opts=opts,
    )
    if not locators:
        return DocumentIngestionResult(
            document_id=document_id,
            passages_skipped_existing=skipped_existing,
            embedding_space=space,
        )

    try:
        vectors = await asyncio.to_thread(embedder.embed, redacted_texts)
    except EmbedderUnavailableError:
        logger.warning(
            "library_upload_embedder_unavailable",
            document_id=str(document_id),
            embedding_space=space,
        )
        return DocumentIngestionResult(
            document_id=document_id,
            passages_skipped_existing=skipped_existing,
            embedder_unavailable=len(locators),
            embedding_space=space,
        )

    if opts.on_before_lock is not None:
        await opts.on_before_lock()

    records = [
        UploadPassageRecord(
            content_sha256=extracted.text_sha256,
            locator=loc,
            passage_sha256=p_digest,
            embedding=vec,
            embedding_space=space,
        )
        for loc, p_digest, vec in zip(locators, digests, vectors, strict=True)
    ]
    stored = await _commit_fenced_upload_passages(
        document_id,
        records,
        org_id=org_id,
        session_factory=session_factory,
        opts=opts,
    )
    if stored is None:
        return DocumentIngestionResult(
            document_id=document_id,
            passages_skipped_existing=skipped_existing,
            skipped_deleted=1,
            embedding_space=space,
        )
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
    options: IngestionOptions | None = None,
) -> list[DocumentIngestionResult]:
    """Backfill every live, unexpired upload in ``organization_id`` missing passages."""
    opts = options or IngestionOptions()
    org_id = normalize_organization_id(organization_id)
    embedder = opts.embedder if opts.embedder is not None else default_embedder()
    resolved_opts = IngestionOptions(
        embedder=embedder,
        snapshot_store=opts.snapshot_store,
        secret_provider=opts.secret_provider,
        cipher=opts.cipher,
        clock=opts.clock,
        monotonic=opts.monotonic,
        max_chars=opts.max_chars,
        overlap_chars=opts.overlap_chars,
    )
    async with tenant_session(session_factory, org_id) as session:
        doc_ids = await LibraryPassageRepository(session).list_pending_upload_ids(
            organization_id=org_id,
            embedding_space=embedder.embedding_space,
            now=opts.clock(),
        )

    results: list[DocumentIngestionResult] = []
    for doc_id in doc_ids:
        result = await ingest_document(
            doc_id,
            organization_id=org_id,
            session_factory=session_factory,
            options=resolved_opts,
        )
        results.append(result)
        if result.embedder_unavailable > 0:
            break
    return results


__all__ = [
    "DocumentIngestionResult",
    "IngestionOptions",
    "RunIngestionResult",
    "ingest_document",
    "ingest_pending_runs",
    "ingest_pending_uploads",
    "ingest_run",
]
