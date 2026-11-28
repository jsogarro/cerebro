"""Add tenant-scoped project creation idempotency columns and partial unique index.

Revision ID: c4e8a1b3d5f7
Revises: b2d6f9a1c4e8
Create Date: 2026-11-28
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "c4e8a1b3d5f7"
down_revision: str | Sequence[str] | None = "b2d6f9a1c4e8"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_INDEX_NAME = "uq_research_project_org_creation_idempotency"


def upgrade() -> None:
    op.add_column(
        "research_projects",
        sa.Column(
            "creation_idempotency_key",
            sa.String(length=512),
            nullable=True,
            comment="Tenant-scoped idempotency key for project creation",
        ),
    )
    op.add_column(
        "research_projects",
        sa.Column(
            "creation_request_digest",
            sa.String(length=64),
            nullable=True,
            comment="SHA-256 digest of normalized project creation request",
        ),
    )
    op.create_index(
        _INDEX_NAME,
        "research_projects",
        ["organization_id", "creation_idempotency_key"],
        unique=True,
        postgresql_where=sa.text("creation_idempotency_key IS NOT NULL"),
        sqlite_where=sa.text("creation_idempotency_key IS NOT NULL"),
    )


def downgrade() -> None:
    op.drop_index(_INDEX_NAME, table_name="research_projects")
    op.drop_column("research_projects", "creation_request_digest")
    op.drop_column("research_projects", "creation_idempotency_key")
