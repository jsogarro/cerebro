"""Tenant-scoped persistence for ``work_citations`` and ``work_relations``."""

from __future__ import annotations

import uuid
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal, cast

from sqlalchemy import and_, or_, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.engine import CursorResult
from sqlalchemy.ext.asyncio import AsyncSession

from src.models.db.work import Work, WorkCitation, WorkIdentifier, WorkRelation
from src.repositories.tenant_scope import normalize_organization_id

OrganizationId = uuid.UUID | str | None
CitationDirection = Literal["cites", "cited_by"]


@dataclass(frozen=True, slots=True)
class CitationNeighborRow:
    """One paged citation edge neighbor with its cursor key."""

    edge_id: uuid.UUID
    work_id: uuid.UUID
    recorded_at: datetime


def _dialect_insert(session: AsyncSession, model: Any) -> Any:
    dialect = session.get_bind().dialect.name
    if dialect == "postgresql":
        return pg_insert(model)
    if dialect == "sqlite":
        return sqlite_insert(model)
    raise ValueError(f"unsupported dialect for citation upsert: {dialect!r}")


class WorkCitationRepository:
    """Idempotent persistence and tenant-scoped reads for citation graph tables."""

    def __init__(
        self,
        session: AsyncSession,
        *,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.session = session
        self._clock = clock or (lambda: datetime.now(UTC))

    async def upsert_citation(
        self,
        *,
        organization_id: OrganizationId,
        citing_work_id: uuid.UUID,
        cited_work_id: uuid.UUID,
        source_evidence_id: str,
        source: str = "crossref",
    ) -> bool:
        """Insert one ``work_citations`` edge if absent; return True when newly inserted."""
        org_id = normalize_organization_id(organization_id)
        if citing_work_id == cited_work_id:
            return False
        stmt = (
            _dialect_insert(self.session, WorkCitation)
            .values(
                id=uuid.uuid4(),
                organization_id=org_id,
                citing_work_id=citing_work_id,
                cited_work_id=cited_work_id,
                source=source,
                source_evidence_id=source_evidence_id,
                recorded_at=self._clock(),
            )
            .on_conflict_do_nothing(
                index_elements=["organization_id", "citing_work_id", "cited_work_id"]
            )
        )
        result = await self.session.execute(stmt)
        await self.session.flush()
        return int(cast(CursorResult[Any], result).rowcount or 0) > 0

    async def upsert_relation(
        self,
        *,
        organization_id: OrganizationId,
        work_id: uuid.UUID,
        related_work_id: uuid.UUID,
        source_evidence_id: str,
        relation: str = "is_preprint_of",
    ) -> bool:
        """Insert one ``work_relations`` row if absent; return True when newly inserted."""
        org_id = normalize_organization_id(organization_id)
        if work_id == related_work_id:
            return False
        stmt = (
            _dialect_insert(self.session, WorkRelation)
            .values(
                id=uuid.uuid4(),
                organization_id=org_id,
                work_id=work_id,
                related_work_id=related_work_id,
                relation=relation,
                source_evidence_id=source_evidence_id,
                recorded_at=self._clock(),
            )
            .on_conflict_do_nothing(
                index_elements=[
                    "organization_id",
                    "work_id",
                    "related_work_id",
                    "relation",
                ]
            )
        )
        result = await self.session.execute(stmt)
        await self.session.flush()
        return int(cast(CursorResult[Any], result).rowcount or 0) > 0

    async def work_exists(
        self, work_id: uuid.UUID, *, organization_id: OrganizationId
    ) -> bool:
        """Return True when ``work_id`` belongs to ``organization_id``."""
        org_id = normalize_organization_id(organization_id)
        stmt = select(Work.id).where(
            Work.organization_id == org_id,
            Work.id == work_id,
        )
        return (await self.session.execute(stmt)).scalar_one_or_none() is not None

    async def list_citations_page(
        self,
        work_id: uuid.UUID,
        *,
        organization_id: OrganizationId,
        direction: CitationDirection,
        after: tuple[datetime, uuid.UUID] | None = None,
        limit: int = 100,
    ) -> list[CitationNeighborRow]:
        """Return up to ``limit + 1`` citation neighbors ordered by ``(recorded_at, id)``."""
        org_id = normalize_organization_id(organization_id)
        if direction == "cites":
            filter_col = WorkCitation.citing_work_id
            target_col = WorkCitation.cited_work_id
        else:
            filter_col = WorkCitation.cited_work_id
            target_col = WorkCitation.citing_work_id

        stmt = (
            select(
                WorkCitation.id,
                target_col.label("neighbor_work_id"),
                WorkCitation.recorded_at,
            )
            .where(
                WorkCitation.organization_id == org_id,
                filter_col == work_id,
            )
            .order_by(WorkCitation.recorded_at.asc(), WorkCitation.id.asc())
            .limit(limit + 1)
        )
        if after is not None:
            after_ts, after_id = after
            stmt = stmt.where(
                or_(
                    WorkCitation.recorded_at > after_ts,
                    and_(
                        WorkCitation.recorded_at == after_ts,
                        WorkCitation.id > after_id,
                    ),
                )
            )
        rows = (await self.session.execute(stmt)).all()
        return [
            CitationNeighborRow(
                edge_id=row.id,
                work_id=row.neighbor_work_id,
                recorded_at=row.recorded_at,
            )
            for row in rows
        ]

    async def identifiers_by_work_ids(
        self,
        work_ids: Sequence[uuid.UUID],
        *,
        organization_id: OrganizationId,
    ) -> dict[uuid.UUID, list[tuple[str, str]]]:
        """Return sorted ``(scheme, value)`` identifier pairs grouped by ``work_id``."""
        org_id = normalize_organization_id(organization_id)
        unique_ids = list(dict.fromkeys(work_ids))
        if not unique_ids:
            return {}
        stmt = (
            select(
                WorkIdentifier.work_id,
                WorkIdentifier.scheme,
                WorkIdentifier.value,
            )
            .where(
                WorkIdentifier.organization_id == org_id,
                WorkIdentifier.work_id.in_(unique_ids),
            )
            .order_by(WorkIdentifier.scheme.asc(), WorkIdentifier.value.asc())
        )
        grouped: dict[uuid.UUID, list[tuple[str, str]]] = defaultdict(list)
        for work_id, scheme, value in (await self.session.execute(stmt)).all():
            grouped[work_id].append((str(scheme), str(value)))
        return dict(grouped)


__all__ = [
    "CitationDirection",
    "CitationNeighborRow",
    "WorkCitationRepository",
]
