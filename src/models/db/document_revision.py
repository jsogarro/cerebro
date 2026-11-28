"""Revision passes over a critique, and the per-finding items they keep.

Both tables cascade from the critique in the database, because erasure uses core
deletes that never fire ORM cascades. Replacement text and notes are stored encrypted
(``*_enc``). The revised text is never stored: it is rebuilt on each read from the
document and the accepted items, so it cannot change silently. The original window is
not stored either; it is the slice ``[raw_start, raw_end)`` of the document text.
"""

import uuid
from datetime import datetime
from typing import cast

from sqlalchemy import (
    JSON,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    Integer,
    String,
    Table,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column

from src.models.db.base import UUID, Base
from src.models.db.job_constants import JOB_STATUSES, RUN_JOB_REASONS

REVISION_STATUS_REASONS = (
    *RUN_JOB_REASONS,
    "generation_failed_all",
    "critique_gone",
    "tracing_enabled",
)
OUTCOMES = ("accepted", "rejected_guard", "rejected_verifier", "flagged")
GUARD_REASON_CODES = (
    "mixed_script",
    "overlaps_edit",
    "new_or_moved_citation",
    "new_or_moved_number",
    "new_named_source",
    "polarity_change",
    "rewrites_beyond_finding",
    "markup",
    "delimiter_echo",
    "no_change",
    "too_long",
)
VERIFIER_REASON_CODES = ("verifier_revise", "repeated_replacement")
FLAG_REASON_CODES = (
    "model_flag",
    "window_too_long",
    "overlaps_other_finding",
    "similarity_flag",
    "generation_failed",
    "not_attempted_time_limit",
    "call_too_large",
    "finding_cap",
)
REASONS_BY_OUTCOME = {
    "rejected_guard": GUARD_REASON_CODES,
    "rejected_verifier": VERIFIER_REASON_CODES,
    "flagged": FLAG_REASON_CODES,
}
ALL_REASON_CODES = tuple(c for codes in REASONS_BY_OUTCOME.values() for c in codes)


def _in(column: str, values: tuple[str, ...]) -> str:
    return f"{column} IN ({', '.join(repr(v) for v in values)})"


def _reason_pairing() -> str:
    paired = " OR ".join(
        f"(outcome = '{outcome}' AND reason IS NOT NULL AND {_in('reason', codes)})"
        for outcome, codes in REASONS_BY_OUTCOME.items()
    )
    return f"(outcome = 'accepted' AND reason IS NULL) OR {paired}"


class DocumentRevision(Base):
    __tablename__ = "document_revisions"

    id: Mapped[uuid.UUID] = mapped_column(UUID(), primary_key=True, default=uuid.uuid4)
    critique_id: Mapped[uuid.UUID] = mapped_column(
        UUID(),
        ForeignKey("document_critiques.id", ondelete="CASCADE"),
        nullable=False,
    )
    organization_id: Mapped[uuid.UUID] = mapped_column(UUID(), nullable=False)
    user_id: Mapped[uuid.UUID] = mapped_column(UUID(), nullable=False)
    status: Mapped[str] = mapped_column(String(20), nullable=False)
    status_reason: Mapped[str | None] = mapped_column(String(40), nullable=True)
    model_id: Mapped[str] = mapped_column(String(100), nullable=False)
    temperature: Mapped[float] = mapped_column(Float, nullable=False)
    consent_text_version: Mapped[str] = mapped_column(String(50), nullable=False)
    consent_text_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    consent_recorded_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    similarity_check_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(),
        ForeignKey("similarity_checks.id", ondelete="SET NULL"),
        nullable=True,
    )
    reserved_units: Mapped[int] = mapped_column(Integer, nullable=False)
    captured_deletion_generation: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default="0"
    )
    # The usage_ledger row this run was admitted under, released if it never starts.
    ledger_id: Mapped[uuid.UUID | None] = mapped_column(UUID(), nullable=True)
    counts: Mapped[dict[str, object]] = mapped_column(
        JSON, nullable=False, default=dict
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    started_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    completed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    __table_args__ = (
        CheckConstraint(
            _in("status", JOB_STATUSES), name="ck_document_revisions_status"
        ),
        CheckConstraint(
            f"status_reason IS NULL OR {_in('status_reason', REVISION_STATUS_REASONS)}",
            name="ck_document_revisions_status_reason",
        ),
        # Lets an item's composite foreign key pin its critique to its revision's.
        UniqueConstraint("id", "critique_id", name="uq_document_revisions_id_critique"),
        Index("ix_document_revisions_critique", "critique_id"),
        Index("ix_document_revisions_org_status", "organization_id", "status"),
        Index("ix_document_revisions_similarity_check", "similarity_check_id"),
    )


class RevisionItem(Base):
    __tablename__ = "revision_items"

    id: Mapped[uuid.UUID] = mapped_column(UUID(), primary_key=True, default=uuid.uuid4)
    revision_id: Mapped[uuid.UUID] = mapped_column(UUID(), nullable=False)
    critique_id: Mapped[uuid.UUID] = mapped_column(UUID(), nullable=False)
    organization_id: Mapped[uuid.UUID] = mapped_column(UUID(), nullable=False)
    user_id: Mapped[uuid.UUID] = mapped_column(UUID(), nullable=False)
    # The item's place in the run's result; it numbers the change in the tracked view.
    position: Mapped[int] = mapped_column(Integer, nullable=False)
    finding_id: Mapped[uuid.UUID | None] = mapped_column(UUID(), nullable=True)
    similarity_match_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(),
        ForeignKey("similarity_matches.id", ondelete="CASCADE"),
        nullable=True,
    )
    outcome: Mapped[str] = mapped_column(String(20), nullable=False)
    reason: Mapped[str | None] = mapped_column(String(40), nullable=True)
    raw_start: Mapped[int] = mapped_column(Integer, nullable=False)
    raw_end: Mapped[int] = mapped_column(Integer, nullable=False)
    replacement_enc: Mapped[str | None] = mapped_column(Text, nullable=True)
    note_enc: Mapped[str | None] = mapped_column(Text, nullable=True)

    __table_args__ = (
        ForeignKeyConstraint(
            ["revision_id", "critique_id"],
            ["document_revisions.id", "document_revisions.critique_id"],
            name="fk_revision_items_revision_critique",
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["critique_id", "finding_id"],
            ["critique_findings.critique_id", "critique_findings.id"],
            name="fk_revision_items_critique_finding",
            ondelete="CASCADE",
        ),
        CheckConstraint(
            "(finding_id IS NULL) <> (similarity_match_id IS NULL)",
            name="ck_revision_items_one_subject",
        ),
        CheckConstraint(
            "similarity_match_id IS NULL OR outcome = 'flagged'",
            name="ck_revision_items_similarity_is_flag",
        ),
        CheckConstraint(_in("outcome", OUTCOMES), name="ck_revision_items_outcome"),
        CheckConstraint(_reason_pairing(), name="ck_revision_items_reason"),
        CheckConstraint(
            "(outcome = 'accepted') = (replacement_enc IS NOT NULL)",
            name="ck_revision_items_replacement",
        ),
        Index("ix_revision_items_revision", "revision_id"),
        Index("ix_revision_items_finding", "critique_id", "finding_id"),
        Index("ix_revision_items_match", "similarity_match_id"),
    )


DOCUMENT_REVISIONS = cast(Table, DocumentRevision.__table__)
