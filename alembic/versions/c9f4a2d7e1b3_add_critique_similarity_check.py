"""Let a critique name the similarity check it consumed and bind check digests.

Revision ID: c9f4a2d7e1b3
Revises: c4e8a1b3d5f7
Create Date: 2026-11-26

``ON DELETE SET NULL``: deleting a check later leaves the critique intact; the
report then says a check was attached and has since been deleted.
``similarity_checks.document_text_sha256`` records the checked document digest
so critiques attach only checks matching the current document digest.
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "c9f4a2d7e1b3"
down_revision: str | Sequence[str] | None = "c4e8a1b3d5f7"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "similarity_checks",
        sa.Column("document_text_sha256", sa.String(64), nullable=True),
    )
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
    op.drop_column("similarity_checks", "document_text_sha256")
