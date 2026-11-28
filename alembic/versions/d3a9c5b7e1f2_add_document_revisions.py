"""Add document revisions and their per-finding items.

Revision ID: d3a9c5b7e1f2
Revises: d8e4f2a6c9b1
Create Date: 2026-11-26

Both tables cascade from the critique in the database, since erasure uses core
deletes. An item's composite keys pin its critique to its revision's and its
finding to that critique. Both tables carry forced tenant RLS policies.
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "d3a9c5b7e1f2"
down_revision: str | Sequence[str] | None = "d8e4f2a6c9b1"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

TENANT_TABLES = ("document_revisions", "revision_items")
GUARD_REASONS = (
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
REASONS_BY_OUTCOME = {
    "rejected_guard": GUARD_REASONS,
    "rejected_verifier": ("verifier_revise", "repeated_replacement"),
    "flagged": (
        "model_flag",
        "window_too_long",
        "overlaps_other_finding",
        "similarity_flag",
        "generation_failed",
        "not_attempted_time_limit",
        "call_too_large",
        "finding_cap",
    ),
}


def _in(column: str, values: tuple[str, ...]) -> str:
    return f"{column} IN ({', '.join(repr(v) for v in values)})"


def _reason_pairing() -> str:
    paired = " OR ".join(
        f"(outcome = '{outcome}' AND reason IS NOT NULL AND {_in('reason', codes)})"
        for outcome, codes in REASONS_BY_OUTCOME.items()
    )
    return f"(outcome = 'accepted' AND reason IS NULL) OR {paired}"


def _enable_tenant_rls() -> None:
    # NULLIF: after a transaction that set the tenant ends, the setting reads back
    # as '' and a bare ::uuid cast would fail every later query.
    for table in TENANT_TABLES:
        op.execute(f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY")
        op.execute(
            f"""
            CREATE POLICY tenant_isolation_{table}
            ON {table}
            USING (
                organization_id
                = NULLIF(current_setting('app.current_org_id', true), '')::uuid
            )
            """
        )
        op.execute(f"ALTER TABLE {table} FORCE ROW LEVEL SECURITY")


def upgrade() -> None:
    op.create_unique_constraint(
        "uq_critique_findings_critique_id", "critique_findings", ["critique_id", "id"]
    )
    op.create_table(
        "document_revisions",
        sa.Column("id", sa.UUID(), primary_key=True),
        sa.Column("critique_id", sa.UUID(), nullable=False),
        sa.Column("organization_id", sa.UUID(), nullable=False),
        sa.Column("user_id", sa.UUID(), nullable=False),
        sa.Column("status", sa.String(20), nullable=False),
        sa.Column("status_reason", sa.String(40), nullable=True),
        sa.Column("model_id", sa.String(100), nullable=False),
        sa.Column("temperature", sa.Float(), nullable=False),
        sa.Column("consent_text_version", sa.String(50), nullable=False),
        sa.Column("consent_text_sha256", sa.String(64), nullable=False),
        sa.Column("consent_recorded_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("similarity_check_id", sa.UUID(), nullable=True),
        sa.Column("reserved_units", sa.Integer(), nullable=False),
        sa.Column("ledger_id", sa.UUID(), nullable=True),
        sa.Column("counts", sa.JSON(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.ForeignKeyConstraint(
            ["critique_id"],
            ["document_critiques.id"],
            name="fk_document_revisions_critique_id_document_critiques",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["similarity_check_id"],
            ["similarity_checks.id"],
            name="fk_document_revisions_similarity_check_id_similarity_checks",
            ondelete="SET NULL",
        ),
        sa.CheckConstraint(
            "status IN ('queued', 'running', 'succeeded', 'partial', 'failed')",
            name="ck_document_revisions_status",
        ),
        sa.CheckConstraint(
            "status_reason IS NULL OR status_reason IN ('deadline_exceeded', "
            "'interrupted', 'internal_error', 'generation_failed_all', "
            "'critique_gone', 'tracing_enabled')",
            name="ck_document_revisions_status_reason",
        ),
        sa.UniqueConstraint(
            "id", "critique_id", name="uq_document_revisions_id_critique"
        ),
    )
    op.create_index(
        "ix_document_revisions_critique", "document_revisions", ["critique_id"]
    )
    op.create_index(
        "ix_document_revisions_org_status",
        "document_revisions",
        ["organization_id", "status"],
    )
    op.create_index(
        "ix_document_revisions_similarity_check",
        "document_revisions",
        ["similarity_check_id"],
    )

    op.create_table(
        "revision_items",
        sa.Column("id", sa.UUID(), primary_key=True),
        sa.Column("revision_id", sa.UUID(), nullable=False),
        sa.Column("critique_id", sa.UUID(), nullable=False),
        sa.Column("organization_id", sa.UUID(), nullable=False),
        sa.Column("user_id", sa.UUID(), nullable=False),
        sa.Column("position", sa.Integer(), nullable=False),
        sa.Column("finding_id", sa.UUID(), nullable=True),
        sa.Column("similarity_match_id", sa.UUID(), nullable=True),
        sa.Column("outcome", sa.String(20), nullable=False),
        sa.Column("reason", sa.String(40), nullable=True),
        sa.Column("raw_start", sa.Integer(), nullable=False),
        sa.Column("raw_end", sa.Integer(), nullable=False),
        sa.Column("replacement_enc", sa.Text(), nullable=True),
        sa.Column("note_enc", sa.Text(), nullable=True),
        sa.ForeignKeyConstraint(
            ["revision_id", "critique_id"],
            ["document_revisions.id", "document_revisions.critique_id"],
            name="fk_revision_items_revision_critique",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["critique_id", "finding_id"],
            ["critique_findings.critique_id", "critique_findings.id"],
            name="fk_revision_items_critique_finding",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["similarity_match_id"],
            ["similarity_matches.id"],
            name="fk_revision_items_similarity_match_id_similarity_matches",
            ondelete="CASCADE",
        ),
        sa.CheckConstraint(
            "(finding_id IS NULL) <> (similarity_match_id IS NULL)",
            name="ck_revision_items_one_subject",
        ),
        sa.CheckConstraint(
            "similarity_match_id IS NULL OR outcome = 'flagged'",
            name="ck_revision_items_similarity_is_flag",
        ),
        sa.CheckConstraint(
            "outcome IN ('accepted', 'rejected_guard', 'rejected_verifier', 'flagged')",
            name="ck_revision_items_outcome",
        ),
        sa.CheckConstraint(_reason_pairing(), name="ck_revision_items_reason"),
        sa.CheckConstraint(
            "(outcome = 'accepted') = (replacement_enc IS NOT NULL)",
            name="ck_revision_items_replacement",
        ),
    )
    op.create_index("ix_revision_items_revision", "revision_items", ["revision_id"])
    op.create_index(
        "ix_revision_items_finding", "revision_items", ["critique_id", "finding_id"]
    )
    op.create_index(
        "ix_revision_items_match", "revision_items", ["similarity_match_id"]
    )

    if op.get_bind().dialect.name == "postgresql":
        _enable_tenant_rls()


def downgrade() -> None:
    if op.get_bind().dialect.name == "postgresql":
        for table in TENANT_TABLES:
            op.execute(f"DROP POLICY IF EXISTS tenant_isolation_{table} ON {table}")
    op.drop_table("revision_items")
    op.drop_table("document_revisions")
    op.drop_constraint(
        "uq_critique_findings_critique_id", "critique_findings", type_="unique"
    )
