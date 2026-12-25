"""Owner-scoped persistence for revision passes and their items.

Every read goes through ``scope_to_owner``. Replacement text and notes are the only
model-written text stored, encrypted with the document cipher; a stored value without
the encryption prefix is refused rather than served. ``get`` and ``list_for_critique``
fail a stale queued or running row on read, so a pass the process that owned it never
finished does not stay running.
"""

import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, TypeVar, cast

from sqlalchemy import Select, func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.memory_encryption import (
    ENCRYPTED_TEXT_PREFIX,
    DocumentEncryptionUnavailable,
    MemoryEncryption,
)
from src.models.db.document_critique import CritiqueFinding, DocumentCritique
from src.models.db.document_revision import (
    DOCUMENT_REVISIONS,
    DocumentRevision,
    RevisionItem,
)
from src.models.db.job_constants import ACTIVE_STATUSES
from src.models.db.similarity_check import SimilarityMatch
from src.repositories.critique_repository import REVISION_DEADLINE_S
from src.repositories.model_call_reservation_repository import reconcile_locked_owners
from src.repositories.tenant_scope import normalize_organization_id, scope_to_owner
from src.repositories.uploaded_document_repository import UndecryptableDocumentError
from src.services.document_fence import lock_documents
from src.services.document_jobs import flip_if_stale, is_stale

MAX_LIST = 20
_SelectT = TypeVar("_SelectT", bound=Select[Any])
_Model = type[DocumentRevision] | type[RevisionItem] | type[CritiqueFinding]
_SEVERITY_RANK = {"critical": 0, "major": 1, "minor": 2}


@dataclass(frozen=True)
class FindingRow:
    """A critique finding as the revision runner needs it, with its id."""

    id: uuid.UUID
    role: str
    severity: str
    raw_start: int
    raw_end: int
    problem: str
    fix: str


@dataclass(frozen=True)
class NewItem:
    position: int
    finding_id: uuid.UUID | None
    similarity_match_id: uuid.UUID | None
    outcome: str
    reason: str | None
    raw_start: int
    raw_end: int
    replacement: str | None = None
    note: str | None = None


@dataclass(frozen=True)
class ItemView:
    position: int
    finding_id: uuid.UUID | None
    similarity_match_id: uuid.UUID | None
    outcome: str
    reason: str | None
    raw_start: int
    raw_end: int
    replacement: str | None
    note: str | None


@dataclass(frozen=True)
class RevisionView:
    id: uuid.UUID
    critique_id: uuid.UUID
    document_id: uuid.UUID
    status: str
    status_reason: str | None
    model_id: str
    temperature: float
    counts: dict[str, Any]
    similarity_check_id: uuid.UUID | None
    created_at: datetime
    started_at: datetime | None
    completed_at: datetime | None
    items: tuple[ItemView, ...] = ()


class RevisionRepository:
    def __init__(self, session: AsyncSession, cipher: MemoryEncryption | None) -> None:
        self._session = session
        self._cipher = cipher

    def _encrypt(self, value: str) -> str:
        if self._cipher is None:
            raise DocumentEncryptionUnavailable("no cipher was supplied")
        return cast(str, self._cipher.encrypt_text(value))

    def _decrypt(self, value: str) -> str:
        if not value.startswith(ENCRYPTED_TEXT_PREFIX):
            raise UndecryptableDocumentError("stored revision value is not encrypted")
        if self._cipher is None:
            raise DocumentEncryptionUnavailable("no cipher was supplied")
        try:
            return cast(str, self._cipher.decrypt_text(value))
        except ValueError as error:
            raise UndecryptableDocumentError(str(error)) from None

    def _owned(
        self, query: _SelectT, model: _Model, org: uuid.UUID, user: uuid.UUID
    ) -> _SelectT:
        return scope_to_owner(
            query,
            org_column=model.organization_id,
            user_column=model.user_id,
            organization_id=org,
            user_id=user,
        )

    async def create(
        self,
        *,
        critique_id: uuid.UUID,
        organization_id: uuid.UUID,
        user_id: uuid.UUID,
        model_id: str,
        temperature: float,
        consent_text_version: str,
        consent_text_sha256: str,
        reserved_units: int,
        captured_deletion_generation: int = 0,
        ledger_id: uuid.UUID | None = None,
        similarity_check_id: uuid.UUID | None = None,
    ) -> DocumentRevision:
        now = datetime.now(UTC)
        row = DocumentRevision(
            critique_id=critique_id,
            organization_id=normalize_organization_id(organization_id),
            user_id=user_id,
            status="queued",
            model_id=model_id,
            temperature=temperature,
            consent_text_version=consent_text_version,
            consent_text_sha256=consent_text_sha256,
            consent_recorded_at=now,
            similarity_check_id=similarity_check_id,
            reserved_units=reserved_units,
            captured_deletion_generation=captured_deletion_generation,
            ledger_id=ledger_id,
            counts={},
            created_at=now,
        )
        self._session.add(row)
        await self._session.flush()
        return row

    async def eligible_findings(
        self, critique_id: uuid.UUID, *, organization_id: uuid.UUID, user_id: uuid.UUID
    ) -> list[FindingRow]:
        """The critique's findings, highest severity first then by position."""
        rows = (
            await self._session.execute(
                self._owned(
                    select(CritiqueFinding).where(
                        CritiqueFinding.critique_id == critique_id
                    ),
                    CritiqueFinding,
                    organization_id,
                    user_id,
                )
            )
        ).scalars()
        findings = [
            FindingRow(
                id=row.id,
                role=row.role,
                severity=row.severity,
                raw_start=row.raw_start,
                raw_end=row.raw_end,
                problem=self._decrypt(row.problem_enc),
                fix=self._decrypt(row.fix_enc),
            )
            for row in rows
        ]
        return sorted(
            findings, key=lambda f: (_SEVERITY_RANK[f.severity], f.raw_start, str(f.id))
        )

    async def count_findings(
        self, critique_id: uuid.UUID, *, organization_id: uuid.UUID, user_id: uuid.UUID
    ) -> int:
        return int(
            await self._session.scalar(
                self._owned(
                    select(func.count())
                    .select_from(CritiqueFinding)
                    .where(CritiqueFinding.critique_id == critique_id),
                    CritiqueFinding,
                    organization_id,
                    user_id,
                )
            )
            or 0
        )

    async def existing_match_ids(
        self,
        ids: Sequence[uuid.UUID],
        *,
        organization_id: uuid.UUID,
        user_id: uuid.UUID,
    ) -> set[uuid.UUID]:
        """Which of these similarity matches still exist: a check can be deleted mid-run."""
        if not ids:
            return set()
        rows = await self._session.scalars(
            scope_to_owner(
                select(SimilarityMatch.id).where(SimilarityMatch.id.in_(ids)),
                org_column=SimilarityMatch.organization_id,
                user_column=SimilarityMatch.user_id,
                organization_id=organization_id,
                user_id=user_id,
            )
        )
        return set(rows)

    async def add_items(
        self,
        *,
        revision_id: uuid.UUID,
        critique_id: uuid.UUID,
        organization_id: uuid.UUID,
        user_id: uuid.UUID,
        items: Sequence[NewItem],
    ) -> None:
        def row(item: NewItem) -> RevisionItem:
            return RevisionItem(
                revision_id=revision_id,
                critique_id=critique_id,
                organization_id=organization_id,
                user_id=user_id,
                position=item.position,
                finding_id=item.finding_id,
                similarity_match_id=item.similarity_match_id,
                outcome=item.outcome,
                reason=item.reason,
                raw_start=item.raw_start,
                raw_end=item.raw_end,
                replacement_enc=(
                    self._encrypt(item.replacement)
                    if item.replacement is not None
                    else None
                ),
                note_enc=self._encrypt(item.note) if item.note else None,
            )

        self._session.add_all(row(i) for i in items if i.similarity_match_id is None)
        await self._session.flush()
        for item in items:
            if item.similarity_match_id is None:
                continue
            # A flag whose match vanished (its check was deleted) is dropped: it must
            # never cost the run the edits it holds, so each goes in under a savepoint.
            try:
                async with self._session.begin_nested():
                    self._session.add(row(item))
                    await self._session.flush()
            except IntegrityError:
                continue

    async def _fresh(self, row: DocumentRevision) -> DocumentRevision:
        if is_stale(row.status, row.created_at, REVISION_DEADLINE_S, datetime.now(UTC)):
            await flip_if_stale(
                self._session, DOCUMENT_REVISIONS, row, REVISION_DEADLINE_S
            )
            # Refresh even when the flip lost the race: the job may have just finished.
            await self._session.refresh(row)
        return row

    def _view(
        self,
        row: DocumentRevision,
        document_id: uuid.UUID,
        items: Sequence[RevisionItem] = (),
    ) -> RevisionView:
        decoded = sorted(
            (
                ItemView(
                    position=i.position,
                    finding_id=i.finding_id,
                    similarity_match_id=i.similarity_match_id,
                    outcome=i.outcome,
                    reason=i.reason,
                    raw_start=i.raw_start,
                    raw_end=i.raw_end,
                    replacement=(
                        self._decrypt(i.replacement_enc) if i.replacement_enc else None
                    ),
                    note=self._decrypt(i.note_enc) if i.note_enc else None,
                )
                for i in items
            ),
            key=lambda i: i.position,
        )
        return RevisionView(
            id=row.id,
            critique_id=row.critique_id,
            document_id=document_id,
            status=row.status,
            status_reason=row.status_reason,
            model_id=row.model_id,
            temperature=row.temperature,
            counts=row.counts,
            similarity_check_id=row.similarity_check_id,
            created_at=row.created_at,
            started_at=row.started_at,
            completed_at=row.completed_at,
            items=tuple(decoded),
        )

    async def _document_ids(
        self, rows: Sequence[DocumentRevision], org: uuid.UUID, user: uuid.UUID
    ) -> dict[uuid.UUID, uuid.UUID]:
        ids = {row.critique_id for row in rows}
        if not ids:
            return {}
        critiques = (
            await self._session.execute(
                scope_to_owner(
                    select(DocumentCritique).where(DocumentCritique.id.in_(ids)),
                    org_column=DocumentCritique.organization_id,
                    user_column=DocumentCritique.user_id,
                    organization_id=org,
                    user_id=user,
                )
            )
        ).scalars()
        return {c.id: c.document_id for c in critiques}

    async def get(
        self, revision_id: uuid.UUID, *, organization_id: uuid.UUID, user_id: uuid.UUID
    ) -> RevisionView | None:
        row = (
            await self._session.execute(
                self._owned(
                    select(DocumentRevision).where(DocumentRevision.id == revision_id),
                    DocumentRevision,
                    organization_id,
                    user_id,
                )
            )
        ).scalar_one_or_none()
        if row is None:
            return None
        row = await self._fresh(row)
        document_id = (await self._document_ids([row], organization_id, user_id)).get(
            row.critique_id
        )
        if document_id is None:
            return None
        items: list[RevisionItem] = []
        if row.status not in ACTIVE_STATUSES:
            items = list(
                (
                    await self._session.execute(
                        self._owned(
                            select(RevisionItem).where(
                                RevisionItem.revision_id == revision_id
                            ),
                            RevisionItem,
                            organization_id,
                            user_id,
                        )
                    )
                ).scalars()
            )
        try:
            return self._view(row, document_id, items)
        except UndecryptableDocumentError:
            # A key rotated away reads as missing, like an undecryptable document.
            return None

    async def list_for_critique(
        self,
        critique_id: uuid.UUID,
        *,
        organization_id: uuid.UUID,
        user_id: uuid.UUID,
        limit: int = MAX_LIST,
    ) -> list[RevisionView]:
        rows = list(
            (
                await self._session.execute(
                    self._owned(
                        select(DocumentRevision)
                        .where(DocumentRevision.critique_id == critique_id)
                        .order_by(DocumentRevision.created_at.desc())
                        .limit(max(1, min(limit, MAX_LIST))),
                        DocumentRevision,
                        organization_id,
                        user_id,
                    )
                )
            ).scalars()
        )
        documents = await self._document_ids(rows, organization_id, user_id)
        return [
            self._view(await self._fresh(row), documents[row.critique_id])
            for row in rows
            if row.critique_id in documents
        ]

    async def delete(
        self, revision_id: uuid.UUID, *, organization_id: uuid.UUID, user_id: uuid.UUID
    ) -> bool:
        critique_id = await self._session.scalar(
            self._owned(
                select(DocumentRevision.critique_id).where(
                    DocumentRevision.id == revision_id
                ),
                DocumentRevision,
                organization_id,
                user_id,
            )
        )
        if critique_id is None:
            return False
        document_id = await self._session.scalar(
            scope_to_owner(
                select(DocumentCritique.document_id).where(
                    DocumentCritique.id == critique_id
                ),
                org_column=DocumentCritique.organization_id,
                user_column=DocumentCritique.user_id,
                organization_id=organization_id,
                user_id=user_id,
            )
        )
        if document_id is not None:
            await lock_documents(self._session, [document_id])
        row = (
            await self._session.execute(
                self._owned(
                    select(DocumentRevision)
                    .where(DocumentRevision.id == revision_id)
                    .with_for_update(),
                    DocumentRevision,
                    organization_id,
                    user_id,
                )
            )
        ).scalar_one_or_none()
        if row is None:
            return False
        await reconcile_locked_owners(
            self._session,
            organization_id=organization_id,
            owner_kind="document_job",
            owner_ids=(f"revision:{revision_id}",),
        )
        await self._session.delete(row)
        await self._session.flush()
        return True
