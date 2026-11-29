"""Zero-copy attachment of an owner's uploaded document as durable run evidence."""

from __future__ import annotations

import hashlib
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Final, Literal

from pydantic import JsonValue
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.acquisition.resolution import UnresolvableLocatorError, locate, resolve
from src.core.acquisition.service import SNAPSHOT_ARTIFACT_KIND
from src.core.acquisition.snapshots import UPLOADED_DOCUMENT_URI_PREFIX
from src.core.acquisition.sources import SourceType, trust_for_source
from src.core.contracts import (
    Artifact,
    ArtifactStatus,
    Evidence,
    ProducerKind,
    RunStatus,
    Task,
    TaskStatus,
)
from src.core.contracts.locators import InvalidLocatorError, parse_locator
from src.core.memory_encryption import MemoryEncryption
from src.models.db.run_lifecycle import AgentRunTask
from src.repositories.artifact_repository import ArtifactRepository
from src.repositories.evidence_repository import EvidenceRepository
from src.repositories.run_lifecycle_repository import RunLifecycleRepository
from src.repositories.uploaded_document_repository import UploadedDocumentRepository

_ACCEPTING_RUN_STATUSES: Final[frozenset[str]] = frozenset(
    {
        RunStatus.CREATED.value,
        RunStatus.QUEUED.value,
        RunStatus.RUNNING.value,
    }
)
_ATTACHMENT_TASK_KEY: Final[str] = "uploaded-document-evidence"
_ATTACHMENT_TASK_TYPE: Final[str] = "document_evidence_attachment"


class DocumentEvidenceError(Exception):
    """Typed refusal when attaching an uploaded document as run evidence."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


@dataclass(frozen=True, slots=True)
class AttachedDocumentEvidence:
    """Metadata-only view of an upload-backed evidence attachment."""

    evidence_id: str
    run_id: str
    task_id: str
    snapshot_artifact_id: str
    document_id: uuid.UUID
    source_type: str
    source_uri: str
    content_sha256: str
    locator: str
    trust: str
    source_status: Literal["available", "source_purged"]
    acquired_at: datetime
    created: bool


def _artifact_id(run_id: str, document_id: uuid.UUID, text_sha256: str) -> str:
    digest = hashlib.sha256(
        f"{run_id}\x00{document_id}\x00{text_sha256}".encode()
    ).hexdigest()[:32]
    return f"upload-snapshot-{digest}"


def _evidence_id(
    run_id: str, document_id: uuid.UUID, text_sha256: str, locator: str
) -> str:
    digest = hashlib.sha256(
        f"{run_id}\x00{document_id}\x00{text_sha256}\x00{locator}".encode()
    ).hexdigest()[:32]
    return f"upload-evidence-{digest}"


def _attachment_task_id(run_id: str) -> str:
    digest = hashlib.sha256(run_id.encode()).hexdigest()[:32]
    return f"upload-evidence-task-{digest}"


async def _verify_explicit_task_id(
    session: AsyncSession,
    *,
    run_id: str,
    organization_id: uuid.UUID,
    task_id: str,
) -> str:
    existing = (
        await session.execute(
            select(AgentRunTask.task_id).where(
                AgentRunTask.task_id == task_id,
                AgentRunTask.run_id == run_id,
                AgentRunTask.organization_id == organization_id,
            )
        )
    ).scalar_one_or_none()
    if existing is None:
        raise DocumentEvidenceError("task_not_found")
    return existing


async def _get_or_create_attachment_task_id(
    session: AsyncSession,
    *,
    run_id: str,
    organization_id: uuid.UUID,
    now: datetime,
) -> str:
    existing_system = (
        await session.execute(
            select(AgentRunTask.task_id).where(
                AgentRunTask.run_id == run_id,
                AgentRunTask.organization_id == organization_id,
                AgentRunTask.task_key == _ATTACHMENT_TASK_KEY,
            )
        )
    ).scalar_one_or_none()
    if existing_system is not None:
        return existing_system

    task = Task(
        task_id=_attachment_task_id(run_id),
        run_id=run_id,
        task_key=_ATTACHMENT_TASK_KEY,
        task_type=_ATTACHMENT_TASK_TYPE,
        objective="Attach uploaded document as run evidence",
        idempotency_key=f"upload-evidence-task:{run_id}",
        status=TaskStatus.SUCCEEDED,
        created_at=now,
        updated_at=now,
        started_at=now,
        completed_at=now,
    )
    try:
        async with session.begin_nested():
            created = await RunLifecycleRepository(session).create_task(
                task, organization_id=organization_id
            )
            return created.task_id
    except IntegrityError:
        winner = (
            await session.execute(
                select(AgentRunTask.task_id).where(
                    AgentRunTask.run_id == run_id,
                    AgentRunTask.organization_id == organization_id,
                    AgentRunTask.task_key == _ATTACHMENT_TASK_KEY,
                )
            )
        ).scalar_one()
        return winner


async def attach_document_as_evidence(
    session: AsyncSession,
    *,
    cipher: MemoryEncryption,
    organization_id: uuid.UUID,
    user_id: uuid.UUID,
    document_id: uuid.UUID,
    run_id: str,
    task_id: str | None = None,
    locator: str | None = None,
) -> AttachedDocumentEvidence:
    """Attach an owner's live uploaded document to a non-terminal run without copying text."""
    locked = await UploadedDocumentRepository(session, cipher).get_owned_for_share(
        document_id, organization_id=organization_id, user_id=user_id
    )
    if locked is None:
        raise DocumentEvidenceError("document_not_found")
    doc_row, extracted = locked

    run = await RunLifecycleRepository(session).get_run(
        run_id, organization_id=organization_id
    )
    if run is None:
        raise DocumentEvidenceError("run_not_found")
    if run.status not in _ACCEPTING_RUN_STATUSES:
        raise DocumentEvidenceError("run_not_accepting_evidence")

    text_bytes = extracted.text.encode("utf-8")
    if locator is None:
        canonical_locator = locate("char", 0, doc_row.char_count)
    else:
        try:
            parse_locator(locator)
        except InvalidLocatorError:
            raise DocumentEvidenceError("invalid_locator") from None
        canonical_locator = locator

    try:
        resolve(canonical_locator, text_bytes)
    except UnresolvableLocatorError:
        raise DocumentEvidenceError("unresolvable_locator") from None

    validated_task_id = (
        await _verify_explicit_task_id(
            session,
            run_id=run_id,
            organization_id=organization_id,
            task_id=task_id,
        )
        if task_id is not None
        else None
    )

    storage_uri = f"{UPLOADED_DOCUMENT_URI_PREFIX}{document_id}"
    artifact_id = _artifact_id(run_id, document_id, extracted.text_sha256)
    evidence_id = _evidence_id(
        run_id, document_id, extracted.text_sha256, canonical_locator
    )

    evidence_repo = EvidenceRepository(session)
    existing = await evidence_repo.get_evidence(
        evidence_id, organization_id=organization_id
    )
    if existing is not None:
        return AttachedDocumentEvidence(
            evidence_id=existing.evidence_id,
            run_id=existing.run_id,
            task_id=existing.task_id,
            snapshot_artifact_id=existing.snapshot_artifact_id,
            document_id=document_id,
            source_type=existing.source_type,
            source_uri=existing.source_uri,
            content_sha256=existing.content_sha256,
            locator=existing.locator,
            trust=existing.trust,
            source_status="available",
            acquired_at=existing.acquired_at,
            created=False,
        )

    now = datetime.now(UTC)
    resolved_task_id = (
        validated_task_id
        if validated_task_id is not None
        else await _get_or_create_attachment_task_id(
            session,
            run_id=run_id,
            organization_id=organization_id,
            now=now,
        )
    )

    trust = trust_for_source(SourceType.UPLOADED_DOCUMENT)
    artifact_repo = ArtifactRepository(session)
    if (
        await artifact_repo.get_artifact(artifact_id, organization_id=organization_id)
        is None
    ):
        metadata: dict[str, JsonValue] = {
            "source_type": SourceType.UPLOADED_DOCUMENT.value,
            "document_id": str(document_id),
            "source_sha256": doc_row.source_sha256,
            "document_media_type": doc_row.media_type,
            "char_count": doc_row.char_count,
            "page_count": doc_row.page_count,
            "extractor_version": doc_row.extractor_version,
        }
        artifact = Artifact(
            artifact_id=artifact_id,
            run_id=run_id,
            task_id=resolved_task_id,
            kind=SNAPSHOT_ARTIFACT_KIND,
            media_type="text/plain; charset=utf-8",
            storage_uri=storage_uri,
            content_sha256=extracted.text_sha256,
            status=ArtifactStatus.FINAL,
            trust=trust,
            producer="document_upload",
            producer_kind=ProducerKind.SYSTEM,
            created_at=now,
            metadata=metadata,
        )
        try:
            async with session.begin_nested():
                await artifact_repo.create_artifact(
                    artifact, organization_id=organization_id
                )
        except IntegrityError:
            pass

    evidence = Evidence(
        evidence_id=evidence_id,
        run_id=run_id,
        task_id=resolved_task_id,
        source_type=SourceType.UPLOADED_DOCUMENT.value,
        source_uri=storage_uri,
        snapshot_artifact_id=artifact_id,
        content_sha256=extracted.text_sha256,
        locator=canonical_locator,
        trust=trust,
        producer_kind=ProducerKind.SYSTEM,
        producer_tool_invocation_id=None,
        acquired_at=now,
    )
    try:
        async with session.begin_nested():
            row = await evidence_repo.record_evidence(
                evidence, organization_id=organization_id
            )
            created = True
    except IntegrityError:
        row_existing = await evidence_repo.get_evidence(
            evidence_id, organization_id=organization_id
        )
        if row_existing is None:
            raise
        row = row_existing
        created = False

    return AttachedDocumentEvidence(
        evidence_id=row.evidence_id,
        run_id=row.run_id,
        task_id=row.task_id,
        snapshot_artifact_id=row.snapshot_artifact_id,
        document_id=document_id,
        source_type=row.source_type,
        source_uri=row.source_uri,
        content_sha256=row.content_sha256,
        locator=row.locator,
        trust=row.trust,
        source_status="available",
        acquired_at=row.acquired_at,
        created=created,
    )


__all__ = [
    "AttachedDocumentEvidence",
    "DocumentEvidenceError",
    "attach_document_as_evidence",
]
