"""Re-registration of cross-run library hits and zero-copy upload attachments as run evidence."""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

from pydantic import ValidationError
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from structlog import get_logger

from src.core.acquisition.resolution import UnresolvableLocatorError, resolve
from src.core.acquisition.search_result import (
    RetrievedSource,
    SourceDisposition,
    SourceRecordingOutcome,
    source_text,
)
from src.core.acquisition.service import (
    SourceAcquisitionService,
    retrieved_source_evidence_id,
)
from src.core.acquisition.snapshots import (
    SnapshotIntegrityError,
    SnapshotNotFoundError,
    SnapshotStore,
    SourcePurgedError,
)
from src.core.acquisition.sources import SourceType
from src.core.claims.run_citations import evidence_from_row
from src.core.contracts.base import _thaw_json_value
from src.core.contracts.provenance import ToolInvocation
from src.core.contracts.redaction import redact, snapshot_digest
from src.core.library.search import LibrarySearchHit, LibrarySearchOutput
from src.core.memory_encryption import (
    DocumentEncryptionUnavailable,
    MemoryEncryption,
    document_cipher,
)
from src.core.secret_settings import configured_secret_map
from src.core.tools.secrets import (
    MappingSecretProvider,
    NullSecretProvider,
    SecretProvider,
)
from src.models.db.session import tenant_session
from src.repositories.artifact_repository import ArtifactRepository
from src.repositories.evidence_repository import EvidenceRepository
from src.repositories.run_lifecycle_repository import RunLifecycleRepository
from src.repositories.tenant_scope import normalize_organization_id
from src.repositories.uploaded_document_repository import UploadedDocumentRepository
from src.services.document_evidence_service import (
    DocumentEvidenceError,
    attach_document_as_evidence,
)

logger = get_logger()

_RECORD_ERRORS = (
    SQLAlchemyError,
    OSError,
    SnapshotNotFoundError,
    SnapshotIntegrityError,
    SourcePurgedError,
    UnresolvableLocatorError,
    DocumentEvidenceError,
    LookupError,
    ValueError,
    TypeError,
    UnicodeDecodeError,
)


def _utc_iso(moment: datetime) -> str:
    aware = moment if moment.tzinfo is not None else moment.replace(tzinfo=UTC)
    return aware.astimezone(UTC).isoformat()


def _parse_requester_uuid(raw: str | None) -> uuid.UUID | None:
    if not isinstance(raw, str):
        return None
    stripped = raw.strip()
    if not stripped:
        return None
    try:
        return uuid.UUID(stripped)
    except ValueError:
        return None


def _rebuild_public_record(
    *,
    data: bytes,
    bibliography: Mapping[str, Any],
    first_acquired_at: str,
    score: float,
    passage_locator: str,
) -> dict[str, Any] | None:
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return None
    title = str(bibliography.get("title") or "").strip()
    if title:
        prefix = f"{title}\n\n"
        if not text.startswith(prefix):
            return None
        abstract = text[len(prefix) :]
    else:
        abstract = text
    raw_authors = bibliography.get("authors")
    authors = (
        [str(a) for a in raw_authors if str(a).strip()]
        if isinstance(raw_authors, Sequence) and not isinstance(raw_authors, str)
        else []
    )
    record: dict[str, Any] = {
        "title": title,
        "abstract": abstract,
        "authors": authors,
        "retrieved_from": "library",
        "first_acquired_at": first_acquired_at,
        "library_score": score,
        "library_passage_locator": passage_locator,
    }
    optional_map = (
        ("source", bibliography.get("provider")),
        ("id", bibliography.get("provider_id")),
        ("year", bibliography.get("year")),
        ("journal", bibliography.get("venue")),
        ("url", bibliography.get("url")),
        ("doi", bibliography.get("doi")),
        ("arxiv_id", bibliography.get("arxiv_id")),
        ("pmid", bibliography.get("pmid")),
    )
    record.update({key: val for key, val in optional_map if val is not None})
    if source_text(record).encode("utf-8") != data:
        return None
    return record


class LibraryEvidenceRecorder:
    """Re-registers verified ``library.search`` handles as evidence of the current run."""

    def __init__(
        self,
        *,
        session_factory: async_sessionmaker[AsyncSession],
        store: SnapshotStore,
        secret_provider: SecretProvider | None = None,
        cipher_provider: Callable[[], MemoryEncryption | None] | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._session_factory = session_factory
        self._store = store
        self._secret_provider = secret_provider or NullSecretProvider()
        self._cipher_provider = cipher_provider
        self._clock = clock or (lambda: datetime.now(UTC))

    def _resolve_cipher(self) -> MemoryEncryption | None:
        if self._cipher_provider is not None:
            try:
                return self._cipher_provider()
            except DocumentEncryptionUnavailable:
                return None
        try:
            return document_cipher()
        except DocumentEncryptionUnavailable:
            return None

    def has_cipher(self) -> bool:
        """Return True when a document encryption cipher is configured."""
        return self._resolve_cipher() is not None

    def _reading_secret_provider(self) -> SecretProvider:
        merged = configured_secret_map()
        for idx, value in enumerate(sorted(self._secret_provider.secret_values())):
            merged[f"configured_provider:{idx}"] = value
        return MappingSecretProvider(merged)

    def _service(
        self,
        session: AsyncSession,
        *,
        secret_provider: SecretProvider | None = None,
        uploaded_documents: UploadedDocumentRepository | None = None,
    ) -> SourceAcquisitionService:
        return SourceAcquisitionService(
            boundary=None,
            store=self._store,
            artifacts=ArtifactRepository(session),
            evidence=EvidenceRepository(session),
            secret_provider=secret_provider or self._secret_provider,
            clock=self._clock,
            uploaded_documents=uploaded_documents,
        )

    async def __call__(
        self, invocation: ToolInvocation, organization_id: str | None
    ) -> dict[str, Any]:
        """Register every valid handle returned by ``invocation`` for the current run."""
        raw_output = _thaw_json_value(invocation.output or {})
        try:
            parsed = LibrarySearchOutput.model_validate(raw_output)
        except ValidationError:
            return {
                "sources": [],
                "source_evidence": {
                    "recorded": [],
                    "already_recorded": 0,
                    "skipped": 0,
                    "failed": [],
                    "sources": [],
                },
                "upload_texts": {},
                "dropped_unverifiable": 0,
                "uploads_skipped_reason": None,
            }

        sources: list[dict[str, Any]] = []
        recorded: list[str] = []
        failed: list[dict[str, str]] = []
        outcomes: list[SourceRecordingOutcome] = []
        upload_texts: dict[str, str] = {}
        already_recorded = 0
        dropped_unverifiable = 0
        uploads_skipped_reason: str | None = None

        for hit in parsed.hits:
            if hit.kind == "public":
                outcome_pair = await self._register_public_hit(
                    hit, invocation=invocation, organization_id=organization_id
                )
                if outcome_pair is None:
                    dropped_unverifiable += 1
                    continue
                record, ev_id, disposition = outcome_pair
                idx = len(sources)
                sources.append(record)
                if disposition is SourceDisposition.RECORDED:
                    recorded.append(ev_id)
                else:
                    already_recorded += 1
                retrieved = RetrievedSource.from_record(record)
                outcomes.append(
                    SourceRecordingOutcome(
                        index=idx,
                        disposition=disposition,
                        source_uri=retrieved.uri(),
                        provider=retrieved.provider,
                        provider_id=retrieved.provider_id,
                        doi=retrieved.doi,
                        year=retrieved.year,
                        evidence_id=ev_id,
                    )
                )
            else:
                cipher = self._resolve_cipher()
                if cipher is None:
                    uploads_skipped_reason = "no_cipher"
                    continue
                upload_pair = await self._register_upload_hit(
                    hit,
                    invocation=invocation,
                    organization_id=organization_id,
                    cipher=cipher,
                )
                if upload_pair is None:
                    dropped_unverifiable += 1
                    continue
                record, ev_id, snapshot_artifact_id, excerpt, created = upload_pair
                idx = len(sources)
                sources.append(record)
                upload_texts[ev_id] = excerpt
                disposition = (
                    SourceDisposition.RECORDED
                    if created
                    else SourceDisposition.ALREADY_RECORDED
                )
                if created:
                    recorded.append(ev_id)
                else:
                    already_recorded += 1
                outcomes.append(
                    SourceRecordingOutcome(
                        index=idx,
                        disposition=disposition,
                        source_uri=None,
                        evidence_id=ev_id,
                        snapshot_artifact_id=snapshot_artifact_id,
                    )
                )

        return {
            "sources": sources,
            "source_evidence": {
                "recorded": recorded,
                "already_recorded": already_recorded,
                "skipped": 0,
                "failed": failed,
                "sources": [o.model_dump(mode="json") for o in outcomes],
                "library_invocation_id": invocation.tool_invocation_id,
            },
            "upload_texts": upload_texts,
            "dropped_unverifiable": dropped_unverifiable,
            "uploads_skipped_reason": uploads_skipped_reason,
        }

    async def _prepare_public_hit(
        self,
        session: AsyncSession,
        hit: LibrarySearchHit,
        *,
        organization_id: str | None,
    ) -> tuple[str, bytes, dict[str, Any], dict[str, Any]] | None:
        artifact = await ArtifactRepository(session).find_public_snapshot_by_digest(
            hit.content_sha256, organization_id=organization_id
        )
        if artifact is None:
            return None
        meta = artifact.metadata_ or {}
        source_uri = meta.get("source_uri")
        if not isinstance(source_uri, str) or not source_uri.strip():
            return None
        raw_bib = meta.get("bibliography")
        bib: dict[str, Any] = dict(raw_bib) if isinstance(raw_bib, Mapping) else {}
        existing_first = bib.get("first_acquired_at")
        first_acquired_at = (
            existing_first.strip()
            if isinstance(existing_first, str) and existing_first.strip()
            else _utc_iso(artifact.created_at)
        )
        bib["first_acquired_at"] = first_acquired_at

        data = await asyncio.to_thread(self._store.get, artifact.storage_uri)
        if snapshot_digest(data) != hit.content_sha256:
            return None
        resolve(hit.passage_locator, data)
        record = _rebuild_public_record(
            data=data,
            bibliography=bib,
            first_acquired_at=first_acquired_at,
            score=hit.score,
            passage_locator=hit.passage_locator,
        )
        if record is None:
            return None
        return source_uri, data, bib, record

    async def _register_public_hit(
        self,
        hit: LibrarySearchHit,
        *,
        invocation: ToolInvocation,
        organization_id: str | None,
    ) -> tuple[dict[str, Any], str, SourceDisposition] | None:
        try:
            async with tenant_session(
                self._session_factory, organization_id
            ) as session:
                prepared = await self._prepare_public_hit(
                    session, hit, organization_id=organization_id
                )
                if prepared is None:
                    return None
                source_uri, data, bib, record = prepared

                known_secrets = self._secret_provider.secret_values()
                redacted_raw = redact(bib, known_secret_values=known_secrets)
                redacted_bib: Mapping[str, Any] = (
                    dict(redacted_raw) if isinstance(redacted_raw, Mapping) else {}
                )
                replay_id = retrieved_source_evidence_id(invocation, source_uri, data)
                try:
                    evidence = await self._service(session).record_retrieved_source(
                        invocation=invocation,
                        organization_id=organization_id,
                        source_uri=source_uri,
                        source_type=SourceType.SEARCH_RESULT,
                        content=data,
                        metadata=redacted_bib,
                    )
                    await session.commit()
                except IntegrityError:
                    await session.rollback()
                    async with tenant_session(
                        self._session_factory, organization_id
                    ) as check_session:
                        existing = await EvidenceRepository(check_session).get_evidence(
                            replay_id, organization_id=organization_id
                        )
                    if existing is None:
                        return None
                    return record, replay_id, SourceDisposition.ALREADY_RECORDED

                if evidence is None:
                    return record, replay_id, SourceDisposition.ALREADY_RECORDED
                return record, evidence.evidence_id, SourceDisposition.RECORDED
        except _RECORD_ERRORS as exc:
            logger.warning(
                "library_public_hit_dropped",
                error_type=type(exc).__name__,
            )
            return None

    async def _attach_and_read_upload(
        self,
        hit: LibrarySearchHit,
        *,
        invocation: ToolInvocation,
        org_id: uuid.UUID,
        cipher: MemoryEncryption,
    ) -> tuple[Any, str, str] | None:
        if hit.document_id is None:
            return None
        async with tenant_session(self._session_factory, org_id) as session:
            run = await RunLifecycleRepository(session).get_run(
                invocation.run_id, organization_id=org_id
            )
            requester_uuid = (
                _parse_requester_uuid(run.requested_by) if run is not None else None
            )
            if requester_uuid is None:
                return None
            attached = await attach_document_as_evidence(
                session,
                cipher=cipher,
                organization_id=org_id,
                user_id=requester_uuid,
                document_id=hit.document_id,
                run_id=invocation.run_id,
                task_id=invocation.task_id,
                locator=hit.passage_locator,
            )
            await session.commit()

            row = await EvidenceRepository(session).get_evidence(
                attached.evidence_id, organization_id=org_id
            )
            if row is None:
                return None
            service = self._service(
                session,
                secret_provider=self._reading_secret_provider(),
                uploaded_documents=UploadedDocumentRepository(session, cipher),
            )
            excerpt, passage_sha256 = await service.read_excerpt_with_digest(
                evidence_from_row(row), organization_id=str(org_id)
            )
            return attached, excerpt, passage_sha256

    async def _register_upload_hit(
        self,
        hit: LibrarySearchHit,
        *,
        invocation: ToolInvocation,
        organization_id: str | None,
        cipher: MemoryEncryption,
    ) -> tuple[dict[str, Any], str, str, str, bool] | None:
        org_id = normalize_organization_id(organization_id)
        try:
            loaded = await self._attach_and_read_upload(
                hit, invocation=invocation, org_id=org_id, cipher=cipher
            )
        except _RECORD_ERRORS as exc:
            logger.warning(
                "library_upload_hit_dropped",
                error_type=type(exc).__name__,
            )
            return None
        if loaded is None or not loaded[1]:
            return None
        attached, excerpt, passage_sha256 = loaded
        snapshot_artifact_id = (
            attached.snapshot_artifact_id.strip()
            if isinstance(attached.snapshot_artifact_id, str)
            else ""
        )
        locator = attached.locator.strip() if isinstance(attached.locator, str) else ""
        digest = passage_sha256.strip() if isinstance(passage_sha256, str) else ""
        if not snapshot_artifact_id or not locator or not digest:
            return None
        record: dict[str, Any] = {
            "title": "Uploaded document",
            "retrieved_from": "library_upload",
            "evidence_id": attached.evidence_id,
            "document_id": str(hit.document_id),
            "locator": locator,
            "passage_sha256": digest,
            "library_score": hit.score,
            "library_invocation_id": invocation.tool_invocation_id,
        }
        return (
            record,
            attached.evidence_id,
            snapshot_artifact_id,
            excerpt,
            attached.created,
        )


__all__ = ["LibraryEvidenceRecorder"]
