"""Verified scientific entity mentions extracted from public library passages.

Each row ties one closed-set mention (``method``, ``dataset``, ``metric``, or
``task``) to exact half-open character offsets ``[start, end)`` within a
``library_passages`` row and stores the surface SHA-256 plus its lower-cased,
whitespace-collapsed normalized form. Only public passages are extracted.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from enum import StrEnum
from typing import Final

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKeyConstraint,
    Index,
    Integer,
    String,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column

from src.models.db.base import UUID, Base

MIN_ENTITY_SPAN_CHARS: Final[int] = 2
MAX_ENTITY_SPAN_CHARS: Final[int] = 80


class EntityType(StrEnum):
    """Closed set of scientific entity mention types."""

    METHOD = "method"
    DATASET = "dataset"
    METRIC = "metric"
    TASK = "task"


ENTITY_TYPES: Final[frozenset[str]] = frozenset(t.value for t in EntityType)
_ALLOWED_ENTITY_TYPES_SQL: Final[str] = ", ".join(repr(t) for t in sorted(ENTITY_TYPES))


class PassageEntity(Base):
    """One verified entity mention on a public ``library_passages`` row."""

    __tablename__ = "passage_entities"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(), primary_key=True, default=uuid.uuid4, nullable=False
    )
    organization_id: Mapped[uuid.UUID] = mapped_column(UUID(), nullable=False)
    passage_id: Mapped[uuid.UUID] = mapped_column(UUID(), nullable=False)
    type: Mapped[str] = mapped_column(String(32), nullable=False)
    start: Mapped[int] = mapped_column(Integer, nullable=False)
    end: Mapped[int] = mapped_column(Integer, nullable=False)
    surface_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    normalized: Mapped[str] = mapped_column(String(160), nullable=False)
    extractor: Mapped[str] = mapped_column(String(128), nullable=False)
    extractor_version: Mapped[str] = mapped_column(String(128), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    __table_args__ = (
        ForeignKeyConstraint(
            ["passage_id", "organization_id"],
            ["library_passages.id", "library_passages.organization_id"],
            name="fk_passage_entities_passage_org",
            ondelete="CASCADE",
        ),
        UniqueConstraint(
            "organization_id",
            "passage_id",
            "type",
            "start",
            "end",
            "extractor_version",
            name="uq_passage_entities_span",
        ),
        CheckConstraint(
            f"type IN ({_ALLOWED_ENTITY_TYPES_SQL})",
            name="ck_passage_entities_type",
        ),
        CheckConstraint(
            f'start >= 0 AND "end" > start '
            f'AND ("end" - start) >= {MIN_ENTITY_SPAN_CHARS} '
            f'AND ("end" - start) <= {MAX_ENTITY_SPAN_CHARS}',
            name="ck_passage_entities_span",
        ),
        CheckConstraint(
            "length(surface_sha256) = 64 "
            "AND length(normalized) > 0 "
            "AND length(extractor) > 0 "
            "AND length(extractor_version) > 0",
            name="ck_passage_entities_fields",
        ),
        Index("ix_passage_entities_org_passage", "organization_id", "passage_id"),
        Index("ix_passage_entities_org_normalized", "organization_id", "normalized"),
        Index("ix_passage_entities_org_type", "organization_id", "type"),
    )

    def __repr__(self) -> str:
        return (
            f"<PassageEntity(id={self.id}, passage_id={self.passage_id}, "
            f"type={self.type}, span={self.start}:{self.end})>"
        )


class PassageEntityExtraction(Base):
    """Completion record for one ``(organization_id, passage_id, extractor_version)``."""

    __tablename__ = "passage_entity_extractions"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(), primary_key=True, default=uuid.uuid4, nullable=False
    )
    organization_id: Mapped[uuid.UUID] = mapped_column(UUID(), nullable=False)
    passage_id: Mapped[uuid.UUID] = mapped_column(UUID(), nullable=False)
    extractor: Mapped[str] = mapped_column(String(128), nullable=False)
    extractor_version: Mapped[str] = mapped_column(String(128), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    __table_args__ = (
        ForeignKeyConstraint(
            ["passage_id", "organization_id"],
            ["library_passages.id", "library_passages.organization_id"],
            name="fk_passage_entity_extractions_passage_org",
            ondelete="CASCADE",
        ),
        UniqueConstraint(
            "organization_id",
            "passage_id",
            "extractor_version",
            name="uq_passage_entity_extractions_org_passage_version",
        ),
        CheckConstraint(
            "length(extractor) > 0 AND length(extractor_version) > 0",
            name="ck_passage_entity_extractions_fields",
        ),
        Index(
            "ix_passage_entity_extractions_org_version",
            "organization_id",
            "extractor_version",
        ),
    )

    def __repr__(self) -> str:
        return (
            f"<PassageEntityExtraction(passage_id={self.passage_id}, "
            f"extractor_version={self.extractor_version})>"
        )


__all__ = [
    "ENTITY_TYPES",
    "MAX_ENTITY_SPAN_CHARS",
    "MIN_ENTITY_SPAN_CHARS",
    "EntityType",
    "PassageEntity",
    "PassageEntityExtraction",
]
