"""Add document deletion-fence generation columns and maintenance UPDATE policy.

Revision ID: e8f2a4c6d9b1
Revises: d3a9c5b7e1f2
Create Date: 2026-11-28

Adds ``deletion_generation`` on ``uploaded_documents`` and
``captured_deletion_generation`` on the document job tables
(``document_critiques``, ``similarity_checks``, ``document_revisions``) so
every result commit and every deletion path serialize on the parent document
row and compare fence generations atomically.

On PostgreSQL, grants ``cerebro_maint`` column-scoped ``UPDATE
(deletion_generation)`` plus a matching ``FOR UPDATE`` policy on expired rows
of ``uploaded_documents`` so retention purges can lock and fence-invalidate
expired parents before deleting them.
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "e8f2a4c6d9b1"
down_revision: str | Sequence[str] | None = "d3a9c5b7e1f2"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

JOB_TABLES = (
    "document_critiques",
    "similarity_checks",
    "document_revisions",
)


def _is_postgresql() -> bool:
    return op.get_bind().dialect.name == "postgresql"


def upgrade() -> None:
    op.add_column(
        "uploaded_documents",
        sa.Column(
            "deletion_generation",
            sa.Integer(),
            nullable=False,
            server_default="0",
        ),
    )
    op.create_check_constraint(
        "ck_uploaded_documents_deletion_generation",
        "uploaded_documents",
        "deletion_generation >= 0",
    )
    for table in JOB_TABLES:
        op.add_column(
            table,
            sa.Column(
                "captured_deletion_generation",
                sa.Integer(),
                nullable=False,
                server_default="0",
            ),
        )
    if _is_postgresql():
        op.execute(
            "CREATE POLICY maintenance_update_uploaded_documents "
            "ON uploaded_documents "
            "FOR UPDATE TO cerebro_maint "
            "USING (expires_at <= now()) "
            "WITH CHECK (expires_at <= now())"
        )
        op.execute(
            "GRANT UPDATE (deletion_generation) ON uploaded_documents TO cerebro_maint"
        )


def downgrade() -> None:
    if _is_postgresql():
        op.execute(
            "DROP POLICY IF EXISTS maintenance_update_uploaded_documents "
            "ON uploaded_documents"
        )
        op.execute("REVOKE UPDATE ON uploaded_documents FROM cerebro_maint")
    for table in reversed(JOB_TABLES):
        op.drop_column(table, "captured_deletion_generation")
    op.drop_constraint(
        "ck_uploaded_documents_deletion_generation",
        "uploaded_documents",
        type_="check",
    )
    op.drop_column("uploaded_documents", "deletion_generation")
