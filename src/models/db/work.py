"""Cross-run paper identity persistence: ``works``, ``work_identifiers``, ``work_snapshots``.

One ``works`` row represents a single scholarly paper within an organization.
``work_identifiers`` maps normalized ``(scheme, value)`` identifiers (``doi``,
``arxiv``, ``pmid``) to a work and records the snapshot digest that first
asserted each link so bad provider assertions can be undone cleanly.
``work_snapshots`` links a work to each acquired snapshot digest; uniqueness is
scoped to ``(organization_id, work_id, content_sha256)`` so two distinct papers
with identical title-plus-abstract bytes can each link to the same digest.
"""

import uuid
from datetime import datetime

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKeyConstraint,
    Index,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column

from src.models.db.base import UUID, Base

WORK_IDENTIFIER_SCHEMES = ("doi", "arxiv", "pmid")
WORK_CITATION_SOURCES = ("crossref",)
WORK_RELATION_TYPES = ("is_preprint_of",)


class Work(Base):
    """One canonical paper identity within an organization."""

    __tablename__ = "works"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(), primary_key=True, default=uuid.uuid4, nullable=False
    )
    organization_id: Mapped[uuid.UUID] = mapped_column(
        UUID(),
        nullable=False,
        comment="Tenant organization boundary identifier",
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=func.now(),
        server_default=func.now(),
    )

    __table_args__ = (
        UniqueConstraint("id", "organization_id", name="uq_works_id_org"),
        Index("idx_works_org_created", "organization_id", "created_at"),
    )

    def __repr__(self) -> str:
        return f"<Work(id={self.id}, organization_id={self.organization_id})>"


class WorkIdentifier(Base):
    """A normalized scholarly identifier (DOI, arXiv ID, or PMID) bound to a work."""

    __tablename__ = "work_identifiers"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(), primary_key=True, default=uuid.uuid4, nullable=False
    )
    organization_id: Mapped[uuid.UUID] = mapped_column(
        UUID(),
        nullable=False,
        comment="Tenant organization boundary identifier",
    )
    work_id: Mapped[uuid.UUID] = mapped_column(UUID(), nullable=False)
    scheme: Mapped[str] = mapped_column(String(16), nullable=False)
    value: Mapped[str] = mapped_column(String(256), nullable=False)
    asserted_by_content_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    first_seen_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=func.now(),
        server_default=func.now(),
    )

    __table_args__ = (
        ForeignKeyConstraint(
            ["work_id", "organization_id"],
            ["works.id", "works.organization_id"],
            name="fk_work_identifiers_work_org",
            ondelete="CASCADE",
        ),
        UniqueConstraint(
            "organization_id",
            "scheme",
            "value",
            name="uq_work_identifiers_org_scheme_value",
        ),
        CheckConstraint(
            "scheme IN ('doi', 'arxiv', 'pmid')",
            name="ck_work_identifiers_scheme",
        ),
        CheckConstraint(
            "length(value) > 0",
            name="ck_work_identifiers_value_present",
        ),
        CheckConstraint(
            "length(asserted_by_content_sha256) = 64",
            name="ck_work_identifiers_digest",
        ),
        Index("idx_work_identifiers_work_id", "work_id"),
        Index(
            "idx_work_identifiers_org_digest",
            "organization_id",
            "asserted_by_content_sha256",
        ),
    )

    def __repr__(self) -> str:
        return (
            f"<WorkIdentifier(work_id={self.work_id}, "
            f"scheme={self.scheme}, value={self.value})>"
        )


class WorkSnapshot(Base):
    """Link between a canonical work and an acquired content-addressed snapshot."""

    __tablename__ = "work_snapshots"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(), primary_key=True, default=uuid.uuid4, nullable=False
    )
    organization_id: Mapped[uuid.UUID] = mapped_column(
        UUID(),
        nullable=False,
        comment="Tenant organization boundary identifier",
    )
    work_id: Mapped[uuid.UUID] = mapped_column(UUID(), nullable=False)
    content_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    provider: Mapped[str | None] = mapped_column(String(64), nullable=True)
    source_uri: Mapped[str | None] = mapped_column(Text, nullable=True)
    first_seen_run_id: Mapped[str | None] = mapped_column(String(255), nullable=True)
    first_seen_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=func.now(),
        server_default=func.now(),
    )

    __table_args__ = (
        ForeignKeyConstraint(
            ["work_id", "organization_id"],
            ["works.id", "works.organization_id"],
            name="fk_work_snapshots_work_org",
            ondelete="CASCADE",
        ),
        UniqueConstraint(
            "organization_id",
            "work_id",
            "content_sha256",
            name="uq_work_snapshots_org_work_digest",
        ),
        CheckConstraint(
            "length(content_sha256) = 64",
            name="ck_work_snapshots_digest",
        ),
        Index("idx_work_snapshots_work_id", "work_id"),
        Index(
            "idx_work_snapshots_org_digest",
            "organization_id",
            "content_sha256",
        ),
    )

    def __repr__(self) -> str:
        return (
            f"<WorkSnapshot(work_id={self.work_id}, "
            f"content_sha256={self.content_sha256})>"
        )


class WorkSnapshotUnlink(Base):
    """Persisted operator unlink decision suppressing a digest during backfill."""

    __tablename__ = "work_snapshot_unlinks"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(), primary_key=True, default=uuid.uuid4, nullable=False
    )
    organization_id: Mapped[uuid.UUID] = mapped_column(
        UUID(),
        nullable=False,
        comment="Tenant organization boundary identifier",
    )
    content_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    unlinked_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=func.now(),
        server_default=func.now(),
    )

    __table_args__ = (
        UniqueConstraint(
            "organization_id",
            "content_sha256",
            name="uq_work_snapshot_unlinks_org_digest",
        ),
        CheckConstraint(
            "length(content_sha256) = 64",
            name="ck_work_snapshot_unlinks_digest",
        ),
    )

    def __repr__(self) -> str:
        return (
            f"<WorkSnapshotUnlink(organization_id={self.organization_id}, "
            f"content_sha256={self.content_sha256})>"
        )


class WorkCitation(Base):
    """Directed citation edge from ``citing_work_id`` to ``cited_work_id``."""

    __tablename__ = "work_citations"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(), primary_key=True, default=uuid.uuid4, nullable=False
    )
    organization_id: Mapped[uuid.UUID] = mapped_column(
        UUID(),
        nullable=False,
        comment="Tenant organization boundary identifier",
    )
    citing_work_id: Mapped[uuid.UUID] = mapped_column(UUID(), nullable=False)
    cited_work_id: Mapped[uuid.UUID] = mapped_column(UUID(), nullable=False)
    source: Mapped[str] = mapped_column(String(32), nullable=False)
    source_evidence_id: Mapped[str] = mapped_column(String(255), nullable=False)
    recorded_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=func.now(),
        server_default=func.now(),
    )

    __table_args__ = (
        ForeignKeyConstraint(
            ["citing_work_id", "organization_id"],
            ["works.id", "works.organization_id"],
            name="fk_work_citations_citing_work_org",
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["cited_work_id", "organization_id"],
            ["works.id", "works.organization_id"],
            name="fk_work_citations_cited_work_org",
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["source_evidence_id", "organization_id"],
            ["agent_evidence.evidence_id", "agent_evidence.organization_id"],
            name="fk_work_citations_source_evidence_org",
        ),
        UniqueConstraint(
            "organization_id",
            "citing_work_id",
            "cited_work_id",
            name="uq_work_citations_org_citing_cited",
        ),
        CheckConstraint(
            "citing_work_id <> cited_work_id",
            name="ck_work_citations_no_self_edge",
        ),
        CheckConstraint(
            "source IN ('crossref')",
            name="ck_work_citations_source",
        ),
        Index(
            "idx_work_citations_org_citing",
            "organization_id",
            "citing_work_id",
            "recorded_at",
            "id",
        ),
        Index(
            "idx_work_citations_org_cited",
            "organization_id",
            "cited_work_id",
            "recorded_at",
            "id",
        ),
        Index("idx_work_citations_source_evidence", "source_evidence_id"),
    )

    def __repr__(self) -> str:
        return (
            f"<WorkCitation(citing_work_id={self.citing_work_id}, "
            f"cited_work_id={self.cited_work_id}, source={self.source})>"
        )


class WorkRelation(Base):
    """Typed non-merging relation between two distinct works (``is_preprint_of`` only)."""

    __tablename__ = "work_relations"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(), primary_key=True, default=uuid.uuid4, nullable=False
    )
    organization_id: Mapped[uuid.UUID] = mapped_column(
        UUID(),
        nullable=False,
        comment="Tenant organization boundary identifier",
    )
    work_id: Mapped[uuid.UUID] = mapped_column(UUID(), nullable=False)
    related_work_id: Mapped[uuid.UUID] = mapped_column(UUID(), nullable=False)
    relation: Mapped[str] = mapped_column(String(32), nullable=False)
    source_evidence_id: Mapped[str] = mapped_column(String(255), nullable=False)
    recorded_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=func.now(),
        server_default=func.now(),
    )

    __table_args__ = (
        ForeignKeyConstraint(
            ["work_id", "organization_id"],
            ["works.id", "works.organization_id"],
            name="fk_work_relations_work_org",
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["related_work_id", "organization_id"],
            ["works.id", "works.organization_id"],
            name="fk_work_relations_related_work_org",
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["source_evidence_id", "organization_id"],
            ["agent_evidence.evidence_id", "agent_evidence.organization_id"],
            name="fk_work_relations_source_evidence_org",
        ),
        UniqueConstraint(
            "organization_id",
            "work_id",
            "related_work_id",
            "relation",
            name="uq_work_relations_org_work_related_relation",
        ),
        CheckConstraint(
            "work_id <> related_work_id",
            name="ck_work_relations_no_self_edge",
        ),
        CheckConstraint(
            "relation IN ('is_preprint_of')",
            name="ck_work_relations_relation",
        ),
        Index("idx_work_relations_org_work", "organization_id", "work_id"),
        Index("idx_work_relations_org_related", "organization_id", "related_work_id"),
        Index("idx_work_relations_source_evidence", "source_evidence_id"),
    )

    def __repr__(self) -> str:
        return (
            f"<WorkRelation(work_id={self.work_id}, "
            f"related_work_id={self.related_work_id}, relation={self.relation})>"
        )


__all__ = [
    "WORK_CITATION_SOURCES",
    "WORK_IDENTIFIER_SCHEMES",
    "WORK_RELATION_TYPES",
    "Work",
    "WorkCitation",
    "WorkIdentifier",
    "WorkRelation",
    "WorkSnapshot",
    "WorkSnapshotUnlink",
]
