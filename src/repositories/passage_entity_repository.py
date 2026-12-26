"""Tenant-scoped persistence and work-level aggregation for ``passage_entities``."""

from __future__ import annotations

import uuid
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import Any, Final, cast

from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.engine import CursorResult
from sqlalchemy.ext.asyncio import AsyncSession

from src.models.db.library_passage import LibraryPassage
from src.models.db.passage_entity import (
    ENTITY_TYPES,
    MAX_ENTITY_SPAN_CHARS,
    MIN_ENTITY_SPAN_CHARS,
    EntityType,
    PassageEntity,
    PassageEntityExtraction,
)
from src.models.db.work import Work, WorkSnapshot
from src.repositories.tenant_scope import normalize_organization_id

OrganizationId = uuid.UUID | str | None
_MAX_UPSERT_BIND_PARAMS: Final[int] = 10_000
_MAX_IN_CLAUSE_VALUES: Final[int] = 500


@dataclass(frozen=True, slots=True)
class PassageEntityRecord:
    """One verified entity mention ready for idempotent upsert."""

    passage_id: uuid.UUID
    type: str
    start: int
    end: int
    surface_sha256: str
    normalized: str
    extractor: str
    extractor_version: str


@dataclass(frozen=True, slots=True)
class WorkEntityCount:
    """Count of mentions for one normalized entity string within a work."""

    normalized: str
    count: int


@dataclass(frozen=True, slots=True)
class WorkEntityGroup:
    """All counted entity mentions of one closed type for a work."""

    count: int
    entities: tuple[WorkEntityCount, ...]


@dataclass(frozen=True, slots=True)
class WorkEntitiesSummary:
    """Grouped entity mentions for one work."""

    work_id: uuid.UUID
    total_mentions: int
    groups: dict[str, WorkEntityGroup]


def _dialect_insert(session: AsyncSession, model: type[Any] = PassageEntity) -> Any:
    dialect = session.get_bind().dialect.name
    if dialect == "postgresql":
        return pg_insert(model)
    if dialect == "sqlite":
        return sqlite_insert(model)
    raise ValueError(
        f"unsupported dialect for {model.__tablename__} upsert: {dialect!r}"
    )


class PassageEntityRepository:
    """Idempotent persistence and grouped work queries for ``passage_entities``."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def upsert_entities(
        self,
        records: Sequence[PassageEntityRecord],
        *,
        organization_id: OrganizationId,
    ) -> int:
        """Upsert verified entity rows with ``ON CONFLICT DO NOTHING``."""
        org_id = normalize_organization_id(organization_id)
        if not records:
            return 0
        payloads: list[dict[str, Any]] = []
        for rec in records:
            if rec.type not in ENTITY_TYPES:
                raise ValueError(f"unsupported entity type: {rec.type!r}")
            span_len = rec.end - rec.start
            if rec.start < 0 or not (
                MIN_ENTITY_SPAN_CHARS <= span_len <= MAX_ENTITY_SPAN_CHARS
            ):
                raise ValueError(f"invalid entity span: {rec.start}:{rec.end}")
            payloads.append(
                {
                    "id": uuid.uuid4(),
                    "organization_id": org_id,
                    "passage_id": rec.passage_id,
                    "type": rec.type,
                    "start": rec.start,
                    "end": rec.end,
                    "surface_sha256": rec.surface_sha256,
                    "normalized": rec.normalized,
                    "extractor": rec.extractor,
                    "extractor_version": rec.extractor_version,
                }
            )

        params_per_row = len(payloads[0])
        batch_rows = max(1, _MAX_UPSERT_BIND_PARAMS // params_per_row)
        total = 0
        for offset in range(0, len(payloads), batch_rows):
            chunk = payloads[offset : offset + batch_rows]
            stmt = (
                _dialect_insert(self.session)
                .values(chunk)
                .on_conflict_do_nothing(
                    index_elements=[
                        "organization_id",
                        "passage_id",
                        "type",
                        "start",
                        "end",
                        "extractor_version",
                    ]
                )
            )
            result = await self.session.execute(stmt)
            total += int(cast(CursorResult[Any], result).rowcount or 0)
        await self.session.flush()
        return total

    async def mark_passage_extracted(
        self,
        *,
        passage_id: uuid.UUID,
        extractor: str,
        extractor_version: str,
        organization_id: OrganizationId,
    ) -> None:
        """Record completion for ``(organization_id, passage_id, extractor_version)``."""
        org_id = normalize_organization_id(organization_id)
        stmt = (
            _dialect_insert(self.session, PassageEntityExtraction)
            .values(
                {
                    "id": uuid.uuid4(),
                    "organization_id": org_id,
                    "passage_id": passage_id,
                    "extractor": extractor,
                    "extractor_version": extractor_version,
                }
            )
            .on_conflict_do_nothing(
                index_elements=["organization_id", "passage_id", "extractor_version"]
            )
        )
        await self.session.execute(stmt)
        await self.session.flush()

    async def list_extracted_passage_ids(
        self,
        *,
        organization_id: OrganizationId,
        extractor_version: str,
    ) -> set[uuid.UUID]:
        """Return passage ids already completed or carrying rows for ``extractor_version``."""
        org_id = normalize_organization_id(organization_id)
        completed_stmt = (
            select(PassageEntityExtraction.passage_id)
            .where(
                PassageEntityExtraction.organization_id == org_id,
                PassageEntityExtraction.extractor_version == extractor_version,
            )
            .distinct()
        )
        entity_stmt = (
            select(PassageEntity.passage_id)
            .where(
                PassageEntity.organization_id == org_id,
                PassageEntity.extractor_version == extractor_version,
            )
            .distinct()
        )
        completed = set((await self.session.execute(completed_stmt)).scalars().all())
        with_entities = set((await self.session.execute(entity_stmt)).scalars().all())
        return completed | with_entities

    async def find_passage_ids_matching_entities(
        self,
        normalized_candidates: Collection[str],
        *,
        organization_id: OrganizationId,
    ) -> frozenset[uuid.UUID]:
        """Return distinct passage ids carrying any normalized entity in ``normalized_candidates``."""
        org_id = normalize_organization_id(organization_id)
        cleaned = sorted(
            {
                item
                for item in normalized_candidates
                if MIN_ENTITY_SPAN_CHARS <= len(item) <= MAX_ENTITY_SPAN_CHARS
            }
        )
        if not cleaned:
            return frozenset()

        matched: set[uuid.UUID] = set()
        for offset in range(0, len(cleaned), _MAX_IN_CLAUSE_VALUES):
            batch = cleaned[offset : offset + _MAX_IN_CLAUSE_VALUES]
            stmt = (
                select(PassageEntity.passage_id)
                .where(
                    PassageEntity.organization_id == org_id,
                    PassageEntity.normalized.in_(batch),
                )
                .distinct()
            )
            matched.update((await self.session.execute(stmt)).scalars().all())
        return frozenset(matched)

    async def get_work_entities(
        self,
        work_id: uuid.UUID,
        *,
        organization_id: OrganizationId,
        extractor_version: str | None = None,
    ) -> WorkEntitiesSummary | None:
        """Return grouped entity counts for ``work_id``, or ``None`` if work is absent."""
        org_id = normalize_organization_id(organization_id)
        existing_work = await self.session.scalar(
            select(Work.id).where(
                Work.id == work_id,
                Work.organization_id == org_id,
            )
        )
        if existing_work is None:
            return None

        stmt = (
            select(
                PassageEntity.type,
                PassageEntity.normalized,
                func.count(PassageEntity.id).label("mention_count"),
            )
            .join(
                LibraryPassage,
                (LibraryPassage.id == PassageEntity.passage_id)
                & (LibraryPassage.organization_id == org_id)
                & LibraryPassage.document_id.is_(None),
            )
            .join(
                WorkSnapshot,
                (WorkSnapshot.content_sha256 == LibraryPassage.content_sha256)
                & (WorkSnapshot.organization_id == org_id)
                & (WorkSnapshot.work_id == work_id),
            )
            .where(PassageEntity.organization_id == org_id)
            .group_by(PassageEntity.type, PassageEntity.normalized)
            .order_by(
                PassageEntity.type,
                func.count(PassageEntity.id).desc(),
                PassageEntity.normalized,
            )
        )
        if extractor_version is not None:
            stmt = stmt.where(PassageEntity.extractor_version == extractor_version)

        rows = (await self.session.execute(stmt)).all()
        by_type: dict[str, list[WorkEntityCount]] = {t.value: [] for t in EntityType}
        for entity_type, normalized, count in rows:
            if entity_type in by_type:
                by_type[entity_type].append(
                    WorkEntityCount(normalized=str(normalized), count=int(count))
                )

        groups: dict[str, WorkEntityGroup] = {}
        total_mentions = 0
        for t in EntityType:
            items = tuple(by_type[t.value])
            group_total = sum(item.count for item in items)
            total_mentions += group_total
            groups[t.value] = WorkEntityGroup(count=group_total, entities=items)

        return WorkEntitiesSummary(
            work_id=work_id,
            total_mentions=total_mentions,
            groups=groups,
        )


__all__ = [
    "PassageEntityRecord",
    "PassageEntityRepository",
    "WorkEntitiesSummary",
    "WorkEntityCount",
    "WorkEntityGroup",
]
