"""Add nullable replay_scope_tag column to agent_tool_invocations.

Revision ID: b2c3d4e5f6a7
Revises: a1f4c8e2d9b7
Create Date: 2026-12-03

Stores versioned opaque replay-scope binding metadata separately from caller
``input`` so ``input_sha256`` matches canonical caller input across rows,
events, and capability fingerprints while historical rows remain ``NULL``.
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "b2c3d4e5f6a7"
down_revision: str | Sequence[str] | None = "a1f4c8e2d9b7"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

TABLE = "agent_tool_invocations"
COLUMN = "replay_scope_tag"


def upgrade() -> None:
    """Add nullable replay_scope_tag column."""
    op.add_column(
        TABLE,
        sa.Column(COLUMN, sa.String(length=128), nullable=True),
    )


def downgrade() -> None:
    """Remove replay_scope_tag column."""
    op.drop_column(TABLE, COLUMN)
