"""Document deletion-fence protocol shared by all document jobs and deletion paths.

Every result commit (critique, similarity, revision) and every deletion path
(user delete, retention expiry purge, GDPR erasure) serializes on the parent
``uploaded_documents`` row(s) using ``SELECT ... FOR UPDATE`` in deterministic
ascending ``(document_id, job_id)`` lock order:

* Deletions lock parent rows, increment ``deletion_generation`` to invalidate
  the fence, and remove owned derived records and parents in one transaction
  before releasing locks.
* Result commits lock parent rows (and any governed comparison-document
  dependencies) in ascending ``document_id`` order, verify existence,
  ownership, unexpired status, and ``deletion_generation``, lock the job row,
  verify expected status and ``captured_deletion_generation``, persist derived
  rows, and transition the job to its terminal status in one transaction.
* No database lock is ever held across a model or network call.
"""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Awaitable, Callable, Sequence
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import Table, delete, or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import defer

from src.agents.critique.model import ModelReply, ReviewModel
from src.models.db.document_critique import CritiqueFinding, DocumentCritique
from src.models.db.document_revision import DocumentRevision, RevisionItem
from src.models.db.job_constants import ACTIVE_STATUSES
from src.models.db.library_passage import LibraryPassage
from src.models.db.session import await_uninterruptible, tenant_session
from src.models.db.similarity_check import SimilarityCheck, SimilarityMatch
from src.models.db.uploaded_document import UploadedDocument
from src.repositories.artifact_repository import ArtifactRepository
from src.repositories.evidence_repository import EvidenceRepository
from src.repositories.model_call_reservation_repository import reconcile_locked_owners

AsyncHook = Callable[[], Awaitable[None]]
SessionFactory = Callable[[], Any]

_LIGHTWEIGHT_DOC_OPTIONS = (
    defer(UploadedDocument.text_enc),
    defer(UploadedDocument.pages),
)


def _aware(moment: datetime) -> datetime:
    return moment if moment.tzinfo else moment.replace(tzinfo=UTC)


async def lock_documents(
    session: AsyncSession, document_ids: Sequence[uuid.UUID]
) -> dict[uuid.UUID, UploadedDocument]:
    """Lock ``uploaded_documents`` rows in deterministic ascending ``id`` order."""
    ordered = sorted(set(document_ids))
    if not ordered:
        return {}
    rows = (
        await session.execute(
            select(UploadedDocument)
            .where(UploadedDocument.id.in_(ordered))
            .options(*_LIGHTWEIGHT_DOC_OPTIONS)
            .order_by(UploadedDocument.id)
            .with_for_update()
        )
    ).scalars()
    return {row.id: row for row in rows}


def _is_sqlite_session(session: Any) -> bool:
    if not isinstance(session, AsyncSession):
        return False
    bind = session.get_bind()
    return bind is not None and bind.dialect.name == "sqlite"


async def is_fence_intact(
    session_factory: SessionFactory,
    *,
    document_id: uuid.UUID,
    organization_id: uuid.UUID,
    user_id: uuid.UUID,
    table: Table,
    job_id: uuid.UUID,
) -> bool:
    """Short non-locking check before a provider/network call; never holds a DB lock."""
    now = datetime.now(UTC)
    stmt = (
        select(
            UploadedDocument.expires_at,
            table.c.status,
        )
        .select_from(UploadedDocument)
        .join(
            table,
            (table.c.id == job_id)
            & (table.c.organization_id == UploadedDocument.organization_id)
            & (table.c.user_id == UploadedDocument.user_id)
            & (
                table.c.captured_deletion_generation
                == UploadedDocument.deletion_generation
            ),
        )
        .where(
            UploadedDocument.id == document_id,
            UploadedDocument.organization_id == organization_id,
            UploadedDocument.user_id == user_id,
        )
    )
    async with tenant_session(session_factory, organization_id) as session:

        async def _fetch_row() -> Any:
            return (await session.execute(stmt)).first()

        if _is_sqlite_session(session):
            # Joining the short SQLite read across cancellation ensures the
            # aiosqlite cursor closes cleanly instead of terminating an
            # in-flight connection mid-read and leaking a SHARED lock.
            row = await await_uninterruptible(_fetch_row())
        else:
            row = await _fetch_row()
        return (
            row is not None
            and _aware(row.expires_at) > now
            and row.status in ACTIVE_STATUSES
        )


class FencedReviewModel:
    """Wrap a ``ReviewModel`` to verify the deletion fence before each provider call."""

    def __init__(
        self,
        inner: ReviewModel,
        *,
        session_factory: SessionFactory,
        document_id: uuid.UUID,
        organization_id: uuid.UUID,
        user_id: uuid.UUID,
        table: Table,
        job_id: uuid.UUID,
    ) -> None:
        self._inner = inner
        self.model_id = inner.model_id
        self.temperature = inner.temperature
        self._session_factory = session_factory
        self._document_id = document_id
        self._organization_id = organization_id
        self._user_id = user_id
        self._table = table
        self._job_id = job_id

    async def complete(self, prompt: str) -> ModelReply:
        intact = await is_fence_intact(
            self._session_factory,
            document_id=self._document_id,
            organization_id=self._organization_id,
            user_id=self._user_id,
            table=self._table,
            job_id=self._job_id,
        )
        if not intact:
            raise asyncio.CancelledError("document deletion fence invalidated")
        return await self._inner.complete(prompt)


async def lock_and_verify_for_commit(
    session: AsyncSession,
    *,
    table: Table,
    job_id: uuid.UUID,
    document_id: uuid.UUID,
    organization_id: uuid.UUID,
    user_id: uuid.UUID,
    dependent_document_ids: Sequence[uuid.UUID] = (),
    expected_status: str = "running",
    on_parent_locked: AsyncHook | None = None,
) -> tuple[bool, int | None, set[uuid.UUID]]:
    """Atomically lock parent document(s) then job row in ``(document_id, job_id)`` order.

    Returns ``(ok, generation, live_dependent_ids)``. When ``ok`` is False, the
    caller must abort/rollback without inserting any derived rows.
    """
    locked_docs = await lock_documents(session, [document_id, *dependent_document_ids])
    now = datetime.now(UTC)
    if on_parent_locked is not None:
        await on_parent_locked()

    parent = locked_docs.get(document_id)
    if (
        parent is None
        or parent.organization_id != organization_id
        or parent.user_id != user_id
        or _aware(parent.expires_at) <= now
    ):
        return False, None, set()

    job_row = (
        await session.execute(
            select(
                table.c.id,
                table.c.status,
                table.c.captured_deletion_generation,
            )
            .where(table.c.id == job_id)
            .with_for_update()
        )
    ).first()
    if (
        job_row is None
        or job_row.status != expected_status
        or job_row.captured_deletion_generation != parent.deletion_generation
    ):
        return False, None, set()

    live_dependents = {
        dep_id
        for dep_id in dependent_document_ids
        if (dep := locked_docs.get(dep_id)) is not None
        and dep.organization_id == organization_id
        and dep.user_id == user_id
        and _aware(dep.expires_at) > now
    }
    return True, parent.deletion_generation, live_dependents


async def _delete_derived_records(
    session: AsyncSession, document_ids: Sequence[uuid.UUID]
) -> tuple[str, ...]:
    """Explicitly lock and remove all owned derived records in deterministic job-ID order."""
    critique_rows = [
        (row[0], row[1])
        for row in (
            await session.execute(
                select(DocumentCritique.id, DocumentCritique.organization_id)
                .where(DocumentCritique.document_id.in_(document_ids))
                .order_by(DocumentCritique.id)
                .with_for_update()
            )
        ).all()
    ]
    critique_ids = [row[0] for row in critique_rows]
    check_ids = list(
        (
            await session.scalars(
                select(SimilarityCheck.id)
                .where(SimilarityCheck.document_id.in_(document_ids))
                .order_by(SimilarityCheck.id)
                .with_for_update()
            )
        ).all()
    )
    revision_rows = (
        [
            (row[0], row[1])
            for row in (
                await session.execute(
                    select(DocumentRevision.id, DocumentRevision.organization_id)
                    .where(DocumentRevision.critique_id.in_(critique_ids))
                    .order_by(DocumentRevision.id)
                    .with_for_update()
                )
            ).all()
        ]
        if critique_ids
        else []
    )
    revision_ids = [row[0] for row in revision_rows]

    owners_by_org: dict[uuid.UUID, list[str]] = {}
    for cid, org_id in critique_rows:
        owners_by_org.setdefault(org_id, []).append(f"critique:{cid}")
    for rid, org_id in revision_rows:
        owners_by_org.setdefault(org_id, []).append(f"revision:{rid}")
    for org_id, owner_ids in owners_by_org.items():
        await reconcile_locked_owners(
            session,
            organization_id=org_id,
            owner_kind="document_job",
            owner_ids=owner_ids,
        )

    match_conditions = [SimilarityMatch.source_document_id.in_(document_ids)]
    if check_ids:
        match_conditions.append(SimilarityMatch.check_id.in_(check_ids))
    match_ids = list(
        (
            await session.scalars(
                select(SimilarityMatch.id)
                .where(or_(*match_conditions))
                .order_by(SimilarityMatch.id)
            )
        ).all()
    )

    item_conditions = []
    if revision_ids:
        item_conditions.append(RevisionItem.revision_id.in_(revision_ids))
    if match_ids:
        item_conditions.append(RevisionItem.similarity_match_id.in_(match_ids))
    if item_conditions:
        await session.execute(delete(RevisionItem).where(or_(*item_conditions)))

    if revision_ids:
        await session.execute(
            delete(DocumentRevision).where(DocumentRevision.id.in_(revision_ids))
        )
    if critique_ids:
        await session.execute(
            delete(CritiqueFinding).where(CritiqueFinding.critique_id.in_(critique_ids))
        )
        await session.execute(
            delete(DocumentCritique).where(DocumentCritique.id.in_(critique_ids))
        )
    if match_ids:
        await session.execute(
            delete(SimilarityMatch).where(SimilarityMatch.id.in_(match_ids))
        )
    if check_ids:
        await session.execute(
            delete(SimilarityCheck).where(SimilarityCheck.id.in_(check_ids))
        )
    await session.execute(
        delete(LibraryPassage).where(LibraryPassage.document_id.in_(document_ids))
    )
    return (
        *(f"critique:{i}" for i in critique_ids),
        *(f"revision:{i}:" for i in critique_ids),
        *(f"similarity:{i}" for i in check_ids),
        *(f"library-ingest:{doc_id}" for doc_id in document_ids),
    )


async def fence_and_delete_documents_with_prefixes(
    session: AsyncSession,
    document_ids: Sequence[uuid.UUID],
    *,
    cascade_only: bool = False,
    on_fenced: AsyncHook | None = None,
) -> tuple[int, tuple[str, ...]]:
    """Lock parents in ascending ID order, invalidate fences, and delete parents + derived rows.

    Returns ``(deleted_count, job_task_prefixes)``. Prefixes are collected under
    the parent ``FOR UPDATE`` lock when ``cascade_only`` is False, so no job
    committed before lock acquisition can miss in-process cancellation.
    """
    ordered = sorted(set(document_ids))
    if not ordered:
        return 0, ()

    locked_ids = list(
        (
            await session.scalars(
                select(UploadedDocument.id)
                .where(UploadedDocument.id.in_(ordered))
                .order_by(UploadedDocument.id)
                .with_for_update()
            )
        ).all()
    )
    if not locked_ids:
        return 0, ()

    await session.execute(
        update(UploadedDocument)
        .where(UploadedDocument.id.in_(locked_ids))
        .values(deletion_generation=UploadedDocument.deletion_generation + 1)
    )
    if on_fenced is not None:
        await on_fenced()

    prefixes: tuple[str, ...] = ()
    if not cascade_only:
        prefixes = await _delete_derived_records(session, locked_ids)

    await session.execute(
        delete(UploadedDocument).where(UploadedDocument.id.in_(locked_ids))
    )
    await session.flush()
    return len(locked_ids), prefixes


async def fence_and_delete_documents(
    session: AsyncSession,
    document_ids: Sequence[uuid.UUID],
    *,
    cascade_only: bool = False,
    on_fenced: AsyncHook | None = None,
) -> int:
    """Lock parents in ascending ID order, invalidate fences, and delete parents + derived rows.

    When ``cascade_only`` is False (user delete, GDPR erasure, SQLite), owned
    derived records are explicitly locked and deleted in deterministic job-ID
    order before deleting ``uploaded_documents``. When ``cascade_only`` is True
    (PostgreSQL ``cerebro_maint`` retention purge, which has no child-table
    grants by design), PostgreSQL executes ``ON DELETE CASCADE`` atomically as
    the schema owner in the same transaction before releasing the parent lock.
    """
    deleted, _ = await fence_and_delete_documents_with_prefixes(
        session, document_ids, cascade_only=cascade_only, on_fenced=on_fenced
    )
    return deleted


async def clear_upload_locator_annotations(
    session: AsyncSession,
    organization_id: uuid.UUID,
    document_ids: Sequence[uuid.UUID],
) -> int:
    """Clear caller-supplied locator annotations on upload evidence rows."""
    return await EvidenceRepository(session).clear_upload_locator_annotations(
        organization_id, document_ids
    )


async def invalidate_upload_evidence(
    session: AsyncSession,
    organization_id: uuid.UUID,
    document_ids: Sequence[uuid.UUID],
    *,
    trigger: str,
    purged_at: datetime | None = None,
) -> int:
    """Invalidate upload snapshot artifacts and clear evidence locator annotations."""
    invalidated = await ArtifactRepository(session).invalidate_upload_artifacts(
        organization_id,
        document_ids,
        trigger=trigger,
        purged_at=purged_at,
    )
    await clear_upload_locator_annotations(session, organization_id, document_ids)
    return invalidated
