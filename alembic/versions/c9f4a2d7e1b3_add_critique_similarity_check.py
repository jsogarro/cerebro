"""Let a critique name the similarity check it consumed.

Revision ID: c9f4a2d7e1b3
Revises: b8e3f1a5c7d9
Create Date: 2026-11-26

``ON DELETE SET NULL``: deleting a check later leaves the critique intact; the
report then says a check was attached and has since been deleted.
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "c9f4a2d7e1b3"
down_revision: str | Sequence[str] | None = "b8e3f1a5c7d9"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "document_critiques",
        sa.Column("similarity_check_id", sa.UUID(), nullable=True),
    )
    op.create_foreign_key(
        "fk_document_critiques_similarity_check_id_similarity_checks",
        "document_critiques",
        "similarity_checks",
        ["similarity_check_id"],
        ["id"],
        ondelete="SET NULL",
    )
    op.create_index(
        "ix_document_critiques_similarity_check",
        "document_critiques",
        ["similarity_check_id"],
    )


def downgrade() -> None:
    op.drop_index(
        "ix_document_critiques_similarity_check", table_name="document_critiques"
    )
    op.drop_constraint(
        "fk_document_critiques_similarity_check_id_similarity_checks",
        "document_critiques",
        type_="foreignkey",
    )
    op.drop_column("document_critiques", "similarity_check_id")
