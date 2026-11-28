"""Add partial index on agent_artifacts for uploaded-document evidence URIs.

Revision ID: f7b2c8d9e3a4
Revises: e8f2a4c6d9b1
Create Date: 2026-11-28

Supports tenant-scoped invalidation of upload-backed snapshot artifacts when
their source document is deleted, expires, or is erased under GDPR without
altering columns, constraints, triggers, or RLS policies.
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "f7b2c8d9e3a4"
down_revision: str | Sequence[str] | None = "e8f2a4c6d9b1"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_index(
        "idx_agent_artifact_org_upload_uri",
        "agent_artifacts",
        ["organization_id", "storage_uri"],
        postgresql_where=sa.text("storage_uri LIKE 'uploaded-document://%'"),
    )


def downgrade() -> None:
    op.drop_index("idx_agent_artifact_org_upload_uri", table_name="agent_artifacts")
