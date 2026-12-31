"""Tenant-scoped read service for run evidence metadata."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final, Literal

from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from src.api.services.run_read_service import resolve_run_citation_handle
from src.core.acquisition.resolution import resolve_redacted_excerpt
from src.core.acquisition.service import (
    PassageReadRequest,
    SourceAcquisitionService,
)
from src.core.acquisition.snapshots import (
    UPLOADED_DOCUMENT_URI_PREFIX,
    FilesystemSnapshotStore,
)
from src.core.acquisition.sources import SourceType
from src.core.claims.run_citations import evidence_from_row
from src.core.config import settings
from src.core.contracts import ArtifactStatus
from src.core.contracts.redaction import snapshot_digest
from src.core.secret_settings import configured_secret_map, configured_secret_values
from src.core.tools.secrets import MappingSecretProvider
from src.models.db.artifact import AgentArtifact
from src.models.db.evidence import AgentEvidence
from src.models.db.session import tenant_session
from src.repositories.artifact_repository import ArtifactRepository
from src.repositories.evidence_repository import EvidenceRepository
from src.repositories.tenant_scope import (
    get_run_organization_id,
    normalize_organization_id,
)
from src.repositories.uploaded_document_repository import UploadedDocumentRepository

DEFAULT_EVIDENCE_LIMIT: Final[int] = 100
MAX_EVIDENCE_LIMIT: Final[int] = 500
MAX_EXCERPT_CHARS: Final[int] = 4096
MAX_SNAPSHOT_BYTES: Final[int] = 10 * 1024 * 1024

logger = logging.getLogger(__name__)


class RunNotFoundError(LookupError):
    """Raised when a run does not exist or belongs to another organization."""


class EvidenceNotFoundError(LookupError):
    """Raised when an evidence item does not exist in the caller's run."""


class InvalidEvidenceCursorError(ValueError):
    """Raised when a pagination cursor cannot be decoded into (acquired_at, id)."""


class RunEvidenceItem(BaseModel):
    """Metadata-only view of one persisted evidence row (no snapshot body)."""

    evidence_id: str
    source_type: str
    source_uri: str
    locator: str
    content_sha256: str
    trust: str
    acquired_at: str
    source_status: Literal["available", "source_purged"] = "available"


class RunEvidenceExcerpt(BaseModel):
    """Digest-verified excerpt resolved from the evidence row's stored snapshot."""

    evidence_id: str
    run_id: str
    locator: str
    content_sha256: str
    availability: Literal["available", "unavailable"]
    excerpt: str | None = None
    citation_handle: str | None = None
    excerpt_sha256: str | None = None


class RunEvidencePage(BaseModel):
    """One keyset-paginated slice of a run's evidence metadata."""

    run_id: str
    items: list[RunEvidenceItem]
    next_cursor: str | None = None
    has_more: bool = False


def _encode_cursor(acquired_at: datetime, row_id: uuid.UUID) -> str:
    payload = json.dumps(
        {"acquired_at": acquired_at.isoformat(), "id": str(row_id)},
        separators=(",", ":"),
    ).encode("utf-8")
    return base64.urlsafe_b64encode(payload).decode("ascii")


def _decode_cursor(cursor: str) -> tuple[datetime, uuid.UUID]:
    try:
        raw = base64.urlsafe_b64decode(cursor.encode("ascii"))
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("cursor payload must be a JSON object")
        acquired_at = datetime.fromisoformat(str(data["acquired_at"]))
        row_id = uuid.UUID(str(data["id"]))
        return acquired_at, row_id
    except (ValueError, KeyError, TypeError) as exc:
        raise InvalidEvidenceCursorError("Invalid evidence pagination cursor") from exc


def _upload_document_id(
    row: AgentEvidence, artifact: AgentArtifact | None
) -> tuple[bool, uuid.UUID | None]:
    uri: str | None = None
    if artifact is not None and artifact.storage_uri.startswith(
        UPLOADED_DOCUMENT_URI_PREFIX
    ):
        uri = artifact.storage_uri
    elif row.source_uri.startswith(UPLOADED_DOCUMENT_URI_PREFIX):
        uri = row.source_uri
    elif row.source_type != SourceType.UPLOADED_DOCUMENT.value:
        return False, None

    if uri is None:
        return True, None
    try:
        return True, uuid.UUID(uri.removeprefix(UPLOADED_DOCUMENT_URI_PREFIX))
    except ValueError:
        return True, None


async def _source_statuses(
    session: AsyncSession,
    page_rows: list[AgentEvidence],
    *,
    organization_id: uuid.UUID,
) -> list[Literal["available", "source_purged"]]:
    if not page_rows:
        return []
    artifacts_by_id = await ArtifactRepository(session).get_artifacts_by_ids(
        [row.snapshot_artifact_id for row in page_rows],
        organization_id=organization_id,
    )
    upload_info: list[tuple[bool, AgentArtifact | None, uuid.UUID | None]] = []
    candidate_doc_ids: list[uuid.UUID] = []
    for row in page_rows:
        artifact = artifacts_by_id.get(row.snapshot_artifact_id)
        is_upload, doc_id = _upload_document_id(row, artifact)
        upload_info.append((is_upload, artifact, doc_id))
        if (
            is_upload
            and artifact is not None
            and artifact.status != ArtifactStatus.INVALIDATED.value
            and doc_id is not None
        ):
            candidate_doc_ids.append(doc_id)

    live_ids = (
        await UploadedDocumentRepository(session, None).live_document_ids(
            candidate_doc_ids, organization_id=organization_id
        )
        if candidate_doc_ids
        else set()
    )

    statuses: list[Literal["available", "source_purged"]] = []
    for is_upload, artifact, doc_id in upload_info:
        if artifact is None or artifact.status == ArtifactStatus.INVALIDATED.value:
            statuses.append("source_purged")
        elif not is_upload or (doc_id is not None and doc_id in live_ids):
            statuses.append("available")
        else:
            statuses.append("source_purged")
    return statuses


async def list_run_evidence(
    session: AsyncSession,
    run_id: str,
    *,
    organization_id: str,
    cursor: str | None = None,
    limit: int = DEFAULT_EVIDENCE_LIMIT,
) -> RunEvidencePage:
    """Return metadata-only evidence rows for ``run_id`` within ``organization_id``."""
    normalized_org = normalize_organization_id(organization_id)
    if limit < 1 or limit > MAX_EVIDENCE_LIMIT:
        raise ValueError(f"limit must be between 1 and {MAX_EVIDENCE_LIMIT}")

    after = _decode_cursor(cursor) if cursor is not None else None

    run_org = await get_run_organization_id(session, run_id)
    if run_org is None or run_org != normalized_org:
        raise RunNotFoundError("Run not found")

    rows = await EvidenceRepository(session).list_evidence_page_for_run(
        run_id,
        organization_id=normalized_org,
        after=after,
        limit=limit,
    )
    has_more = len(rows) > limit
    page_rows = rows[:limit]
    next_cursor = (
        _encode_cursor(page_rows[-1].acquired_at, page_rows[-1].id)
        if has_more and page_rows
        else None
    )
    statuses = await _source_statuses(
        session, page_rows, organization_id=normalized_org
    )
    items = [
        RunEvidenceItem(
            evidence_id=row.evidence_id,
            source_type=row.source_type,
            source_uri=row.source_uri,
            locator=row.locator,
            content_sha256=row.content_sha256,
            trust=row.trust,
            acquired_at=row.acquired_at.isoformat(),
            source_status=source_status,
        )
        for row, source_status in zip(page_rows, statuses, strict=True)
    ]
    return RunEvidencePage(
        run_id=run_id,
        items=items,
        next_cursor=next_cursor,
        has_more=has_more,
    )


async def list_run_evidence_with_factory(
    session_factory: Callable[[], Any],
    run_id: str,
    *,
    organization_id: str,
    cursor: str | None = None,
    limit: int = DEFAULT_EVIDENCE_LIMIT,
) -> RunEvidencePage:
    """Open a tenant-scoped session and list evidence metadata for ``run_id``."""
    normalized_org = normalize_organization_id(organization_id)
    async with tenant_session(session_factory, normalized_org) as session:
        return await list_run_evidence(
            session,
            run_id,
            organization_id=str(normalized_org),
            cursor=cursor,
            limit=limit,
        )


def _configured_secrets() -> dict[str, str]:
    return configured_secret_map()


def _read_redacted_excerpt(
    store: FilesystemSnapshotStore,
    storage_uri: str,
    expected_sha256: str,
    locator: str,
    known_secret_values: frozenset[str],
) -> str | None:
    raw = store.get(storage_uri, max_bytes=MAX_SNAPSHOT_BYTES)
    if snapshot_digest(raw) != expected_sha256:
        return None
    text = resolve_redacted_excerpt(
        locator, raw, known_secret_values=known_secret_values
    )
    return text[:MAX_EXCERPT_CHARS]


def _snapshot_is_readable(
    snapshot: AgentArtifact | None, evidence: AgentEvidence
) -> bool:
    return bool(
        snapshot is not None
        and snapshot.run_id == evidence.run_id
        and snapshot.content_sha256 == evidence.content_sha256
        and snapshot.status != ArtifactStatus.INVALIDATED.value
        and snapshot.storage_uri
    )


def _cited_passage_request(
    passage: Any, evidence: AgentEvidence, snapshot: AgentArtifact
) -> PassageReadRequest | None:
    if (
        passage.evidence_id != evidence.evidence_id
        or passage.snapshot_id != evidence.snapshot_artifact_id
        or passage.locator is None
        or passage.excerpt_sha256 is None
    ):
        return None
    is_upload, doc_id = _upload_document_id(evidence, snapshot)
    if passage.is_upload and not is_upload:
        return None
    if passage.document_id is not None and (
        doc_id is None or str(doc_id) != passage.document_id
    ):
        return None
    return PassageReadRequest(
        locator=passage.locator,
        expected_passage_sha256=passage.excerpt_sha256,
        max_snapshot_bytes=MAX_SNAPSHOT_BYTES,
        require_within_evidence_locator=is_upload,
    )


async def _read_cited_passage_excerpt(
    session: AsyncSession,
    *,
    evidence: AgentEvidence,
    snapshot: AgentArtifact | None,
    citation_handle: str,
    snapshot_root: Path | None,
) -> RunEvidenceExcerpt:
    unavailable = RunEvidenceExcerpt(
        evidence_id=evidence.evidence_id,
        run_id=evidence.run_id,
        locator=evidence.locator,
        content_sha256=evidence.content_sha256,
        availability="unavailable",
        excerpt=None,
        citation_handle=citation_handle,
        excerpt_sha256=None,
    )
    organization_id = evidence.organization_id
    if (
        organization_id is None
        or snapshot is None
        or not _snapshot_is_readable(snapshot, evidence)
    ):
        return unavailable

    resolved = await resolve_run_citation_handle(
        session,
        evidence.run_id,
        citation_handle,
        organization_id=organization_id,
    )
    request = (
        _cited_passage_request(resolved.passage, evidence, snapshot)
        if resolved is not None
        else None
    )
    if request is None:
        return unavailable

    store = FilesystemSnapshotStore(
        root=snapshot_root or Path(settings.SOURCE_SNAPSHOT_DIR)
    )
    acquisition = SourceAcquisitionService(
        boundary=None,
        store=store,
        artifacts=ArtifactRepository(session),
        evidence=EvidenceRepository(session),
        secret_provider=MappingSecretProvider(_configured_secrets()),
        clock=lambda: datetime.now(UTC),
    )
    try:
        redacted, verified_passage_sha256 = await acquisition.read_passage(
            evidence_from_row(evidence),
            request,
            organization_id=str(organization_id),
        )
    except (OSError, LookupError, ValueError) as exc:
        logger.warning(
            "Cited passage excerpt unavailable",
            extra={
                "evidence_id": evidence.evidence_id,
                "error_type": type(exc).__name__,
            },
        )
        return unavailable

    if len(redacted) > MAX_EXCERPT_CHARS:
        return unavailable

    return RunEvidenceExcerpt(
        evidence_id=evidence.evidence_id,
        run_id=evidence.run_id,
        locator=request.locator,
        content_sha256=evidence.content_sha256,
        availability="available",
        excerpt=redacted,
        citation_handle=citation_handle,
        excerpt_sha256=verified_passage_sha256,
    )


async def read_run_evidence_excerpt(
    session: AsyncSession,
    run_id: str,
    evidence_id: str,
    *,
    organization_id: str,
    citation_handle: str | None = None,
    snapshot_root: Path | None = None,
) -> RunEvidenceExcerpt:
    """Resolve one tenant-scoped evidence excerpt through the digest-checked snapshot store."""
    normalized_org = normalize_organization_id(organization_id)
    run_org = await get_run_organization_id(session, run_id)
    if run_org is None or run_org != normalized_org:
        raise RunNotFoundError("Run not found")

    evidence_repo = EvidenceRepository(session)
    evidence = await evidence_repo.get_evidence(
        evidence_id, organization_id=normalized_org
    )
    if evidence is None or evidence.run_id != run_id:
        raise EvidenceNotFoundError("Evidence not found")

    artifact_repo = ArtifactRepository(session)
    snapshot = await artifact_repo.get_artifact(
        evidence.snapshot_artifact_id, organization_id=normalized_org
    )
    if citation_handle is not None:
        return await _read_cited_passage_excerpt(
            session,
            evidence=evidence,
            snapshot=snapshot,
            citation_handle=citation_handle,
            snapshot_root=snapshot_root,
        )

    excerpt: str | None = None
    if (
        snapshot is not None
        and snapshot.run_id == run_id
        and snapshot.content_sha256 == evidence.content_sha256
        and snapshot.status != ArtifactStatus.INVALIDATED.value
        and snapshot.storage_uri
    ):
        store = FilesystemSnapshotStore(
            root=snapshot_root or Path(settings.SOURCE_SNAPSHOT_DIR)
        )
        secrets = _configured_secrets()
        try:
            if snapshot.storage_uri.startswith(UPLOADED_DOCUMENT_URI_PREFIX):
                acquisition = SourceAcquisitionService(
                    boundary=None,
                    store=store,
                    artifacts=artifact_repo,
                    evidence=evidence_repo,
                    secret_provider=MappingSecretProvider(secrets),
                    clock=lambda: datetime.now(UTC),
                )
                resolved = await acquisition.read_excerpt(
                    evidence_from_row(evidence),
                    organization_id=str(normalized_org),
                )
                excerpt = resolved[:MAX_EXCERPT_CHARS]
            else:
                excerpt = await asyncio.to_thread(
                    _read_redacted_excerpt,
                    store,
                    snapshot.storage_uri,
                    evidence.content_sha256,
                    evidence.locator,
                    configured_secret_values(),
                )
        except (OSError, LookupError, ValueError) as exc:
            logger.warning(
                "Evidence excerpt unavailable",
                extra={"evidence_id": evidence_id, "error_type": type(exc).__name__},
            )
            excerpt = None

    return RunEvidenceExcerpt(
        evidence_id=evidence.evidence_id,
        run_id=evidence.run_id,
        locator=evidence.locator,
        content_sha256=evidence.content_sha256,
        availability="available" if excerpt is not None else "unavailable",
        excerpt=excerpt,
    )


__all__ = [
    "DEFAULT_EVIDENCE_LIMIT",
    "MAX_EVIDENCE_LIMIT",
    "MAX_EXCERPT_CHARS",
    "MAX_SNAPSHOT_BYTES",
    "EvidenceNotFoundError",
    "InvalidEvidenceCursorError",
    "RunEvidenceExcerpt",
    "RunEvidenceItem",
    "RunEvidencePage",
    "RunNotFoundError",
    "list_run_evidence",
    "list_run_evidence_with_factory",
    "read_run_evidence_excerpt",
]
