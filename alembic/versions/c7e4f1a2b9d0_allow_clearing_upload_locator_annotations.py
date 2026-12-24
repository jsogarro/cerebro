"""Allow clearing upload locator annotations in the agent_evidence trigger.

Revision ID: c7e4f1a2b9d0
Revises: b2c3d4e5f6a7
Create Date: 2026-12-24

Replaces the ``agent_evidence_append_only`` trigger function on PostgreSQL so
an UPDATE is permitted only when reducing an ``uploaded_document`` row's
``locator`` to its stored canonical span with no other column changed, and
replaces the unconditional ``uq_agent_evidence_span`` unique constraint with a
partial unique index excluding canonicalized ``uploaded_document`` rows (plus a
plain lookup index) so collapsing multiple annotated rows of the same numeric
span never blocks deletion. Every other UPDATE, every DELETE, and every other
append-only table remain unchanged.
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "c7e4f1a2b9d0"
down_revision: str | Sequence[str] | None = "b2c3d4e5f6a7"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_TABLE = "agent_evidence"
_UNIQUE_SPAN_NAME = "uq_agent_evidence_span"
_LOOKUP_SPAN_NAME = "ix_agent_evidence_span_lookup"
_SPAN_COLUMNS = ["run_id", "snapshot_artifact_id", "locator"]
_SPAN_PREDICATE = "source_type <> 'uploaded_document' OR locator LIKE '%|%'"


def _is_postgresql() -> bool:
    return op.get_bind().dialect.name == "postgresql"


def upgrade() -> None:
    """Install ``reject_agent_evidence_mutation()`` and partial span uniqueness."""
    if _is_postgresql():
        op.drop_constraint(_UNIQUE_SPAN_NAME, _TABLE, type_="unique")
    else:
        with op.batch_alter_table(_TABLE) as batch_op:
            batch_op.drop_constraint(_UNIQUE_SPAN_NAME, type_="unique")
    op.create_index(
        _UNIQUE_SPAN_NAME,
        _TABLE,
        _SPAN_COLUMNS,
        unique=True,
        postgresql_where=sa.text(_SPAN_PREDICATE),
        sqlite_where=sa.text(_SPAN_PREDICATE),
    )
    op.create_index(_LOOKUP_SPAN_NAME, _TABLE, _SPAN_COLUMNS)

    if not _is_postgresql():
        return
    op.execute(
        """
        CREATE OR REPLACE FUNCTION reject_agent_evidence_mutation()
        RETURNS trigger AS $$
        BEGIN
            IF TG_OP = 'UPDATE' THEN
                IF OLD.source_type = 'uploaded_document'
                    AND NEW.locator = OLD.locator_scheme || ':' || OLD.locator_start || '-' || OLD.locator_end
                    AND (to_jsonb(NEW) - 'locator') = (to_jsonb(OLD) - 'locator')
                THEN
                    RETURN NEW;
                END IF;
            END IF;
            RAISE EXCEPTION 'Table % is append-only', TG_TABLE_NAME
                USING ERRCODE = 'restrict_violation';
        END;
        $$ LANGUAGE plpgsql
        """
    )
    op.execute("DROP TRIGGER IF EXISTS agent_evidence_append_only ON agent_evidence")
    op.execute(
        """
        CREATE TRIGGER agent_evidence_append_only
        BEFORE UPDATE OR DELETE ON agent_evidence
        FOR EACH ROW EXECUTE FUNCTION reject_agent_evidence_mutation()
        """
    )


def downgrade() -> None:
    """Restore ``reject_append_only_mutation()`` and unconditional span uniqueness."""
    if _is_postgresql():
        op.execute(
            "DROP TRIGGER IF EXISTS agent_evidence_append_only ON agent_evidence"
        )
        op.execute(
            """
            CREATE TRIGGER agent_evidence_append_only
            BEFORE UPDATE OR DELETE ON agent_evidence
            FOR EACH ROW EXECUTE FUNCTION reject_append_only_mutation()
            """
        )
        op.execute("DROP FUNCTION IF EXISTS reject_agent_evidence_mutation()")

    op.drop_index(_LOOKUP_SPAN_NAME, table_name=_TABLE)
    op.drop_index(_UNIQUE_SPAN_NAME, table_name=_TABLE)
    if _is_postgresql():
        op.create_unique_constraint(_UNIQUE_SPAN_NAME, _TABLE, _SPAN_COLUMNS)
    else:
        with op.batch_alter_table(_TABLE) as batch_op:
            batch_op.create_unique_constraint(_UNIQUE_SPAN_NAME, _SPAN_COLUMNS)
