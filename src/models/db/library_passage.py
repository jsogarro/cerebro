"""Persistent passage library table backed by pgvector on PostgreSQL.

Each row stores digests, a canonical numeric locator, an embedding space tag,
and a 384-dimensional vector. No passage text, no filename, and no ``tsvector``
column live on this table; text is always re-read from its source snapshot or
encrypted upload at query time.
"""

from __future__ import annotations

import json
import math
import uuid
from collections.abc import Sequence
from datetime import datetime
from typing import Any, Final

from sqlalchemy import (
    DDL,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    String,
    Text,
    TypeDecorator,
    UniqueConstraint,
    event,
    func,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column
from sqlalchemy.types import UserDefinedType

from src.core.acquisition.sources import SourceType
from src.core.contracts.locators import MAX_LOCATOR_LENGTH
from src.models.db.base import UUID, Base

EMBEDDING_DIMENSIONS: Final[int] = 384

_ALLOWED_SOURCE_TYPES: Final[tuple[str, ...]] = tuple(
    sorted(source.value for source in SourceType)
)

# Portable canonical-span CHECK (PostgreSQL + SQLite): accepts exactly one
# canonical numeric span (`bytes:S-E`, `char:S-E`, or `line:S-E`) with exact
# lowercase scheme, canonical decimal offsets (no leading zeros), 1-based line
# start, strictly increasing endpoints (E > S), and no `|annotation` segment.
_SPAN_ARG_SQL: Final[str] = (
    "CASE "
    "WHEN substr(locator, 1, 6) = 'bytes:' THEN substr(locator, 7) "
    "WHEN substr(locator, 1, 5) = 'char:' THEN substr(locator, 6) "
    "WHEN substr(locator, 1, 5) = 'line:' THEN substr(locator, 6) "
    "ELSE '' END"
)
_STRIPPED_DIGITS_SQL: Final[str] = (
    f"replace(replace(replace(replace(replace(replace(replace(replace(replace("
    f"replace({_SPAN_ARG_SQL}, '0', ''), '1', ''), '2', ''), '3', ''), '4', ''), "
    f"'5', ''), '6', ''), '7', ''), '8', ''), '9', '')"
)
_SPAN_START_SQL: Final[str] = f"rtrim(rtrim({_SPAN_ARG_SQL}, '0123456789'), '-')"
_SPAN_END_SQL: Final[str] = f"ltrim(ltrim({_SPAN_ARG_SQL}, '0123456789'), '-')"
CANONICAL_LOCATOR_CHECK_SQL: Final[str] = (
    "locator NOT LIKE '%|%' "
    "AND (substr(locator, 1, 6) = 'bytes:' "
    "OR substr(locator, 1, 5) = 'char:' "
    "OR substr(locator, 1, 5) = 'line:') "
    f"AND {_STRIPPED_DIGITS_SQL} = '-' "
    f"AND length({_SPAN_START_SQL}) > 0 "
    f"AND length({_SPAN_END_SQL}) > 0 "
    f"AND ({_SPAN_START_SQL} = '0' OR substr({_SPAN_START_SQL}, 1, 1) <> '0') "
    f"AND substr({_SPAN_END_SQL}, 1, 1) <> '0' "
    f"AND (substr(locator, 1, 5) <> 'line:' OR {_SPAN_START_SQL} <> '0') "
    f"AND (length({_SPAN_END_SQL}) > length({_SPAN_START_SQL}) "
    f"OR (length({_SPAN_END_SQL}) = length({_SPAN_START_SQL}) "
    f"AND {_SPAN_END_SQL} > {_SPAN_START_SQL}))"
)


def format_vector_literal(
    values: Sequence[float], *, dim: int = EMBEDDING_DIMENSIONS
) -> str:
    """Validate and serialize a dense vector into pgvector/JSON text format."""
    if len(values) != dim:
        raise ValueError(f"expected {dim}-dimensional vector, got {len(values)}")
    parts: list[str] = []
    for raw in values:
        val = float(raw)
        if not math.isfinite(val):
            raise ValueError("vector components must be finite numbers")
        parts.append(repr(val))
    return "[" + ",".join(parts) + "]"


def parse_vector_literal(raw: Any, *, dim: int = EMBEDDING_DIMENSIONS) -> list[float]:
    """Parse a pgvector text literal, JSON string, or numeric sequence into floats."""
    if isinstance(raw, str):
        parsed = json.loads(raw)
        if not isinstance(parsed, list):
            raise TypeError("vector literal must decode to a list")
        result = [float(x) for x in parsed]
    else:
        result = [float(x) for x in raw]
    if len(result) != dim:
        raise ValueError(f"expected {dim}-dimensional vector, got {len(result)}")
    return result


class _PgVectorType(UserDefinedType[list[float]]):
    """PostgreSQL ``vector(dim)`` column type requiring no optional import."""

    cache_ok = True

    def __init__(self, dim: int = EMBEDDING_DIMENSIONS) -> None:
        self.dim = dim

    def get_col_spec(self, **_kw: Any) -> str:
        return f"vector({self.dim})"


class PortableVector(TypeDecorator[list[float]]):
    """Uses pgvector ``vector(dim)`` on PostgreSQL and JSON ``TEXT`` elsewhere."""

    impl = Text
    cache_ok = True

    def __init__(self, dim: int = EMBEDDING_DIMENSIONS) -> None:
        super().__init__()
        self.dim = dim

    def load_dialect_impl(self, dialect: Any) -> Any:
        if dialect.name == "postgresql":
            return dialect.type_descriptor(_PgVectorType(self.dim))
        return dialect.type_descriptor(Text())

    def process_bind_param(self, value: Any, _dialect: Any) -> str | None:
        if value is None:
            return None
        if isinstance(value, str):
            parsed = parse_vector_literal(value, dim=self.dim)
            return format_vector_literal(parsed, dim=self.dim)
        return format_vector_literal(value, dim=self.dim)

    def process_result_value(self, value: Any, _dialect: Any) -> list[float] | None:
        if value is None:
            return None
        return parse_vector_literal(value, dim=self.dim)


class LibraryPassage(Base):
    """One embedded passage pointing into an immutable snapshot or live upload."""

    __tablename__ = "library_passages"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(), primary_key=True, default=uuid.uuid4, nullable=False
    )
    organization_id: Mapped[uuid.UUID] = mapped_column(UUID(), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )
    first_seen_run_id: Mapped[str | None] = mapped_column(
        String(255),
        ForeignKey("agent_runs.run_id", ondelete="SET NULL"),
        nullable=True,
    )
    content_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    locator: Mapped[str] = mapped_column(String(MAX_LOCATOR_LENGTH), nullable=False)
    passage_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    source_type: Mapped[str] = mapped_column(String(64), nullable=False)
    embedding: Mapped[list[float]] = mapped_column(
        PortableVector(EMBEDDING_DIMENSIONS), nullable=False
    )
    embedding_space: Mapped[str] = mapped_column(String(255), nullable=False)
    document_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(),
        ForeignKey("uploaded_documents.id", ondelete="CASCADE"),
        nullable=True,
    )

    # ponytail: exact scan; add an HNSW index when a library passes about 50,000 passages
    __table_args__ = (
        UniqueConstraint("id", "organization_id", name="uq_library_passages_id_org"),
        CheckConstraint(
            "source_type IN ("
            + ", ".join(repr(s) for s in _ALLOWED_SOURCE_TYPES)
            + ")",
            name="ck_library_passages_source_type",
        ),
        CheckConstraint(
            "(source_type = 'uploaded_document' AND document_id IS NOT NULL) "
            "OR (source_type <> 'uploaded_document' AND document_id IS NULL)",
            name="ck_library_passages_document_source_type",
        ),
        CheckConstraint(
            "document_id IS NULL OR first_seen_run_id IS NULL",
            name="ck_library_passages_upload_no_run",
        ),
        CheckConstraint(
            CANONICAL_LOCATOR_CHECK_SQL,
            name="ck_library_passages_locator_canonical",
        ),
        CheckConstraint(
            "length(content_sha256) = 64 "
            "AND length(passage_sha256) = 64 "
            "AND length(embedding_space) > 0",
            name="ck_library_passages_digests",
        ),
        Index(
            "uq_library_passages_public",
            "organization_id",
            "content_sha256",
            "locator",
            "embedding_space",
            unique=True,
            postgresql_where=text("document_id IS NULL"),
            sqlite_where=text("document_id IS NULL"),
        ),
        Index(
            "uq_library_passages_upload",
            "document_id",
            "locator",
            "embedding_space",
            unique=True,
            postgresql_where=text("document_id IS NOT NULL"),
            sqlite_where=text("document_id IS NOT NULL"),
        ),
        Index(
            "ix_library_passages_org_space",
            "organization_id",
            "embedding_space",
        ),
        Index("ix_library_passages_document", "document_id"),
        Index(
            "ix_library_passages_org_content",
            "organization_id",
            "content_sha256",
        ),
    )

    def __repr__(self) -> str:
        return (
            f"<LibraryPassage(id={self.id}, source_type={self.source_type}, "
            f"locator={self.locator})>"
        )


_ENSURE_VECTOR_EXTENSION = DDL(  # type: ignore[no-untyped-call]
    "DO $$ BEGIN "
    "IF NOT EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'vector') THEN "
    "CREATE EXTENSION vector; "
    "END IF; "
    "END $$;"
).execute_if(dialect="postgresql")

event.listen(LibraryPassage.__table__, "before_create", _ENSURE_VECTOR_EXTENSION)

__all__ = [
    "CANONICAL_LOCATOR_CHECK_SQL",
    "EMBEDDING_DIMENSIONS",
    "LibraryPassage",
    "PortableVector",
    "format_vector_literal",
    "parse_vector_literal",
]
