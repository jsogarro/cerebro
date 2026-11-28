"""Allow CSV media_type on uploaded_documents.

Revision ID: a1f4c8e2d9b7
Revises: c9d4a7e2b6f1
Create Date: 2026-11-28
"""

from collections.abc import Sequence

from alembic import op

revision: str = "a1f4c8e2d9b7"
down_revision: str | Sequence[str] | None = "c9d4a7e2b6f1"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_TABLE = "uploaded_documents"
_CONSTRAINT = "ck_uploaded_documents_media_type"


def upgrade() -> None:
    op.drop_constraint(_CONSTRAINT, _TABLE, type_="check")
    op.create_check_constraint(
        _CONSTRAINT,
        _TABLE,
        "media_type IN ('pdf', 'markdown', 'plain', 'csv')",
    )


def downgrade() -> None:
    op.drop_constraint(_CONSTRAINT, _TABLE, type_="check")
    op.create_check_constraint(
        _CONSTRAINT,
        _TABLE,
        "media_type IN ('pdf', 'markdown', 'plain')",
    )
