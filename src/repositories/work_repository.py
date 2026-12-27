"""Repository for cross-run paper identity (``works``, ``work_identifiers``, ``work_snapshots``)."""

from __future__ import annotations

import re
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Final

from sqlalchemy import and_, delete, or_, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from structlog import get_logger

from src.core.acquisition.work_identity import (
    WorkIdentifierKey,
    WorkIdentifierScheme,
    WorkResolutionDecision,
    WorkResolutionStatus,
    decide_work_resolution,
    extract_work_identifiers,
    normalize_source_record,
)
from src.core.contracts import ArtifactStatus
from src.core.observability import work_identity_conflicts_total
from src.models.db.artifact import AgentArtifact
from src.models.db.work import Work, WorkIdentifier, WorkSnapshot, WorkSnapshotUnlink
from src.repositories.tenant_scope import normalize_organization_id

OrganizationId = uuid.UUID | str | None

_SHA256_RE: Final[re.Pattern[str]] = re.compile(r"^[0-9a-f]{64}$")
_MAX_CONCURRENCY_RETRIES: Final[int] = 3
_SNAPSHOT_ARTIFACT_KIND: Final[str] = "source_snapshot"

logger = get_logger(__name__)


def _validate_digest(content_sha256: str) -> str:
    cleaned = content_sha256.strip().lower()
    if not _SHA256_RE.match(cleaned):
        raise ValueError(
            f"content_sha256 must be a 64-character lowercase hex digest, got {content_sha256!r}"
        )
    return cleaned


@dataclass(frozen=True, slots=True)
class _SnapshotLinkInfo:
    provider: str | None
    source_uri: str | None
    run_id: str | None
    timestamp: datetime


@dataclass(frozen=True, slots=True)
class WorkResolutionResult:
    """Result of resolving one source record into a work and snapshot link."""

    status: WorkResolutionStatus
    work_id: uuid.UUID | None
    attached_identifiers: tuple[WorkIdentifierKey, ...]
    snapshot_linked: bool
    matched_work_ids: tuple[uuid.UUID, ...] = ()


@dataclass(frozen=True, slots=True)
class UnlinkSnapshotResult:
    """Row counts removed by ``unlink_snapshot``."""

    snapshots_removed: int
    identifiers_removed: int


@dataclass(frozen=True, slots=True)
class BackfillWorksSummary:
    """Aggregate counts reported by ``backfill_works``."""

    artifacts_scanned: int
    works_created: int
    works_matched: int
    snapshots_linked: int
    identifiers_attached: int
    no_identifiers: int
    identity_conflict: int
    errors: int


class WorkRepository:
    """Durable persistence for cross-run paper identity."""

    def __init__(
        self,
        session: AsyncSession,
        *,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.session = session
        self._clock = clock or (lambda: datetime.now(UTC))

    async def _lookup_identifiers(
        self,
        org_id: uuid.UUID,
        identifiers: tuple[WorkIdentifierKey, ...],
    ) -> dict[WorkIdentifierKey, uuid.UUID]:
        if not identifiers:
            return {}
        predicates = [
            and_(
                WorkIdentifier.scheme == ident.scheme.value,
                WorkIdentifier.value == ident.value,
            )
            for ident in identifiers
        ]
        query = select(
            WorkIdentifier.scheme, WorkIdentifier.value, WorkIdentifier.work_id
        ).where(WorkIdentifier.organization_id == org_id, or_(*predicates))
        rows = (await self.session.execute(query)).all()
        return {
            WorkIdentifierKey(WorkIdentifierScheme(row.scheme), row.value): row.work_id
            for row in rows
        }

    async def _snapshot_exists(
        self, org_id: uuid.UUID, work_id: uuid.UUID, digest: str
    ) -> bool:
        query = select(WorkSnapshot.id).where(
            WorkSnapshot.organization_id == org_id,
            WorkSnapshot.work_id == work_id,
            WorkSnapshot.content_sha256 == digest,
        )
        return (await self.session.execute(query)).scalar_one_or_none() is not None

    async def _persist_work_and_identifiers(
        self,
        *,
        org_id: uuid.UUID,
        decision: WorkResolutionDecision,
        digest: str,
        timestamp: datetime,
    ) -> uuid.UUID:
        async with self.session.begin_nested():
            if decision.status is WorkResolutionStatus.CREATED:
                work = Work(
                    id=uuid.uuid4(),
                    organization_id=org_id,
                    created_at=timestamp,
                )
                self.session.add(work)
                await self.session.flush()
                work_id = work.id
            else:
                if decision.work_id is None:
                    raise RuntimeError("matched decision missing work_id")
                work_id = decision.work_id

            for ident in decision.identifiers_to_attach:
                self.session.add(
                    WorkIdentifier(
                        id=uuid.uuid4(),
                        organization_id=org_id,
                        work_id=work_id,
                        scheme=ident.scheme.value,
                        value=ident.value,
                        asserted_by_content_sha256=digest,
                        first_seen_at=timestamp,
                    )
                )
            await self.session.flush()
        return work_id

    async def _ensure_snapshot_link(
        self,
        *,
        org_id: uuid.UUID,
        work_id: uuid.UUID,
        digest: str,
        snapshot: _SnapshotLinkInfo,
    ) -> bool:
        if await self._snapshot_exists(org_id, work_id, digest):
            return False
        try:
            async with self.session.begin_nested():
                self.session.add(
                    WorkSnapshot(
                        id=uuid.uuid4(),
                        organization_id=org_id,
                        work_id=work_id,
                        content_sha256=digest,
                        provider=snapshot.provider,
                        source_uri=snapshot.source_uri,
                        first_seen_run_id=snapshot.run_id,
                        first_seen_at=snapshot.timestamp,
                    )
                )
                await self.session.flush()
        except IntegrityError:
            if not await self._snapshot_exists(org_id, work_id, digest):
                raise
            return False
        return True

    async def resolve_work(
        self,
        *,
        record: Mapping[str, Any],
        organization_id: OrganizationId,
        content_sha256: str,
        source_uri: str | None = None,
        run_id: str | None = None,
        link_snapshot: bool = True,
    ) -> WorkResolutionResult:
        """Resolve ``record`` to a work, attach new identifiers, and link its snapshot.

        Concurrent writers racing on a new identifier are serialized by the
        unique constraint on ``work_identifiers (organization_id, scheme, value)``:
        the loser rolls back its nested savepoint and retries the lookup.
        """
        org_id = normalize_organization_id(organization_id)
        digest = _validate_digest(content_sha256)
        identifiers = extract_work_identifiers(record)
        if not identifiers:
            return WorkResolutionResult(
                status=WorkResolutionStatus.NO_IDENTIFIERS,
                work_id=None,
                attached_identifiers=(),
                snapshot_linked=False,
            )

        normalized = normalize_source_record(record)
        snapshot = _SnapshotLinkInfo(
            provider=normalized.provider,
            source_uri=source_uri if source_uri is not None else normalized.url,
            run_id=run_id,
            timestamp=self._clock(),
        )

        last_error: IntegrityError | None = None
        for _attempt in range(_MAX_CONCURRENCY_RETRIES):
            existing = await self._lookup_identifiers(org_id, identifiers)
            decision = decide_work_resolution(identifiers, existing)

            if decision.status is WorkResolutionStatus.CONFLICT:
                work_identity_conflicts_total.inc()
                logger.warning(
                    "work_identity_conflict",
                    organization_id=str(org_id),
                    content_sha256=digest,
                    matched_work_count=len(decision.matched_work_ids),
                )
                return WorkResolutionResult(
                    status=WorkResolutionStatus.CONFLICT,
                    work_id=None,
                    attached_identifiers=(),
                    snapshot_linked=False,
                    matched_work_ids=decision.matched_work_ids,
                )

            try:
                work_id = await self._persist_work_and_identifiers(
                    org_id=org_id,
                    decision=decision,
                    digest=digest,
                    timestamp=snapshot.timestamp,
                )
            except IntegrityError as error:
                last_error = error
                continue

            snapshot_linked = (
                await self._ensure_snapshot_link(
                    org_id=org_id,
                    work_id=work_id,
                    digest=digest,
                    snapshot=snapshot,
                )
                if link_snapshot
                else False
            )
            return WorkResolutionResult(
                status=decision.status,
                work_id=work_id,
                attached_identifiers=decision.identifiers_to_attach,
                snapshot_linked=snapshot_linked,
                matched_work_ids=(work_id,),
            )

        if last_error is None:
            raise RuntimeError("work resolution retry loop exited without an error")
        raise last_error

    async def _unlink_exists(self, org_id: uuid.UUID, digest: str) -> bool:
        query = select(WorkSnapshotUnlink.id).where(
            WorkSnapshotUnlink.organization_id == org_id,
            WorkSnapshotUnlink.content_sha256 == digest,
        )
        return (await self.session.execute(query)).scalar_one_or_none() is not None

    async def _record_unlink_decision(self, org_id: uuid.UUID, digest: str) -> None:
        if await self._unlink_exists(org_id, digest):
            return
        try:
            async with self.session.begin_nested():
                self.session.add(
                    WorkSnapshotUnlink(
                        id=uuid.uuid4(),
                        organization_id=org_id,
                        content_sha256=digest,
                        unlinked_at=self._clock(),
                    )
                )
                await self.session.flush()
        except IntegrityError:
            if not await self._unlink_exists(org_id, digest):
                raise

    async def unlink_snapshot(
        self,
        content_sha256: str,
        *,
        organization_id: OrganizationId,
    ) -> UnlinkSnapshotResult:
        """Remove a snapshot's ``work_snapshots`` rows and every identifier it asserted."""
        org_id = normalize_organization_id(organization_id)
        digest = _validate_digest(content_sha256)

        snap_result = await self.session.execute(
            delete(WorkSnapshot).where(
                WorkSnapshot.organization_id == org_id,
                WorkSnapshot.content_sha256 == digest,
            )
        )
        ident_result = await self.session.execute(
            delete(WorkIdentifier).where(
                WorkIdentifier.organization_id == org_id,
                WorkIdentifier.asserted_by_content_sha256 == digest,
            )
        )
        await self._record_unlink_decision(org_id, digest)
        await self.session.flush()
        return UnlinkSnapshotResult(
            snapshots_removed=int(snap_result.rowcount or 0),  # type: ignore[attr-defined]
            identifiers_removed=int(ident_result.rowcount or 0),  # type: ignore[attr-defined]
        )


def _fixed_clock(timestamp: datetime) -> Callable[[], datetime]:
    def _now() -> datetime:
        return timestamp

    return _now


def _extract_backfill_record(
    artifact: AgentArtifact, unlinked_digests: set[str]
) -> tuple[Mapping[str, Any], str | None] | None:
    meta = artifact.metadata_
    if not isinstance(meta, Mapping):
        return None
    bibliography = meta.get("bibliography")
    if not isinstance(bibliography, Mapping) or not bibliography:
        return None
    if artifact.content_sha256.strip().lower() in unlinked_digests:
        return None
    raw_source_uri = meta.get("source_uri")
    source_uri = raw_source_uri if isinstance(raw_source_uri, str) else None
    return bibliography, source_uri


async def backfill_works(
    session: AsyncSession,
    *,
    organization_id: OrganizationId,
) -> BackfillWorksSummary:
    """Walk existing snapshot artifacts with a ``bibliography`` and resolve works."""
    org_id = normalize_organization_id(organization_id)
    query = (
        select(AgentArtifact)
        .where(
            AgentArtifact.organization_id == org_id,
            AgentArtifact.kind == _SNAPSHOT_ARTIFACT_KIND,
            AgentArtifact.deleted_at.is_(None),
            AgentArtifact.status != ArtifactStatus.INVALIDATED.value,
        )
        .order_by(AgentArtifact.created_at.asc(), AgentArtifact.id.asc())
    )
    artifacts = list((await session.execute(query)).scalars().all())
    unlinked_digests = {
        digest.strip().lower()
        for digest in (
            await session.execute(
                select(WorkSnapshotUnlink.content_sha256).where(
                    WorkSnapshotUnlink.organization_id == org_id
                )
            )
        )
        .scalars()
        .all()
    }

    scanned = 0
    status_counts: dict[WorkResolutionStatus, int] = {
        WorkResolutionStatus.CREATED: 0,
        WorkResolutionStatus.MATCHED: 0,
        WorkResolutionStatus.NO_IDENTIFIERS: 0,
        WorkResolutionStatus.CONFLICT: 0,
    }
    snapshots_linked = 0
    identifiers_attached = 0
    errors = 0

    for artifact in artifacts:
        extracted = _extract_backfill_record(artifact, unlinked_digests)
        if extracted is None:
            continue
        bibliography, source_uri = extracted

        scanned += 1
        try:
            async with session.begin_nested():
                artifact_repo = WorkRepository(
                    session, clock=_fixed_clock(artifact.created_at)
                )
                outcome = await artifact_repo.resolve_work(
                    record=bibliography,
                    organization_id=org_id,
                    content_sha256=artifact.content_sha256,
                    source_uri=source_uri,
                    run_id=artifact.run_id,
                )
        except Exception as error:  # slop-ok: swallowed-exception one bad artifact must not abort the batch; counted in errors, which fails the CLI
            errors += 1
            logger.warning(
                "backfill_works_artifact_failed",
                artifact_id=artifact.artifact_id,
                content_sha256=artifact.content_sha256,
                error=type(error).__name__,
                exc_info=True,
            )
            continue

        status_counts[outcome.status] += 1
        if outcome.snapshot_linked:
            snapshots_linked += 1
        identifiers_attached += len(outcome.attached_identifiers)

    return BackfillWorksSummary(
        artifacts_scanned=scanned,
        works_created=status_counts[WorkResolutionStatus.CREATED],
        works_matched=status_counts[WorkResolutionStatus.MATCHED],
        snapshots_linked=snapshots_linked,
        identifiers_attached=identifiers_attached,
        no_identifiers=status_counts[WorkResolutionStatus.NO_IDENTIFIERS],
        identity_conflict=status_counts[WorkResolutionStatus.CONFLICT],
        errors=errors,
    )


__all__ = [
    "BackfillWorksSummary",
    "UnlinkSnapshotResult",
    "WorkRepository",
    "WorkResolutionResult",
    "backfill_works",
]
