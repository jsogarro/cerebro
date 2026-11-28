"""Add episodic memory tables with tenant organization_id and FORCE RLS policies.

Revision ID: d8e4f2a6c9b1
Revises: c9f4a2d7e1b3
Create Date: 2026-11-28

Creates ``episodic_events`` and ``episodic_sessions`` so the runtime role
``cerebro_app`` never attempts ``CREATE TABLE`` at startup. Both tables carry
an indexed ``organization_id`` column and PostgreSQL ``FORCE ROW LEVEL
SECURITY`` policies bound to ``app.current_org_id``, plus retention-only
maintenance policies ``TO cerebro_maint``.
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "d8e4f2a6c9b1"
down_revision: str | Sequence[str] | None = "c9f4a2d7e1b3"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_TENANT_POLICY_PREDICATE = (
    "organization_id = NULLIF(current_setting('app.current_org_id', true), '')"
)
_EPISODIC_TABLES = ("episodic_events", "episodic_sessions")
_MAINTENANCE_POLICIES = (
    ("episodic_events", "SELECT", "timestamp < now() - interval '1 day'"),
    ("episodic_events", "DELETE", "timestamp < now() - interval '1 day'"),
    ("episodic_sessions", "SELECT", "start_time < now() - interval '1 day'"),
    ("episodic_sessions", "DELETE", "start_time < now() - interval '1 day'"),
)


def _is_postgresql() -> bool:
    return op.get_bind().dialect.name == "postgresql"


def _policy_name(table: str, command: str) -> str:
    return f"maintenance_{command.lower()}_{table}"


def upgrade() -> None:
    """Create episodic memory tables, indexes, and PostgreSQL FORCE RLS."""
    op.create_table(
        "episodic_events",
        sa.Column("id", sa.String(), primary_key=True),
        sa.Column("session_id", sa.String(), nullable=False),
        sa.Column("organization_id", sa.String(), nullable=True),
        sa.Column("user_id", sa.String(), nullable=True),
        sa.Column("agent_id", sa.String(), nullable=True),
        sa.Column("domain", sa.String(), nullable=True),
        sa.Column("event_type", sa.String(), nullable=False),
        sa.Column("event_data", sa.JSON(), nullable=False),
        sa.Column("context", sa.JSON(), nullable=True),
        sa.Column("timestamp", sa.DateTime(), nullable=False),
        sa.Column("duration_ms", sa.Integer(), nullable=True),
        sa.Column("sequence_number", sa.Integer(), nullable=True),
        sa.Column("success", sa.Boolean(), nullable=True),
        sa.Column("quality_score", sa.Float(), nullable=True),
        sa.Column("user_feedback", sa.Text(), nullable=True),
        sa.Column("tags", sa.JSON(), nullable=True),
        sa.Column("event_metadata", sa.JSON(), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=True),
    )
    op.create_index("ix_episodic_events_session_id", "episodic_events", ["session_id"])
    op.create_index(
        "ix_episodic_events_organization_id", "episodic_events", ["organization_id"]
    )
    op.create_index("ix_episodic_events_user_id", "episodic_events", ["user_id"])
    op.create_index("ix_episodic_events_agent_id", "episodic_events", ["agent_id"])
    op.create_index("ix_episodic_events_domain", "episodic_events", ["domain"])
    op.create_index("ix_episodic_events_event_type", "episodic_events", ["event_type"])
    op.create_index("ix_episodic_events_timestamp", "episodic_events", ["timestamp"])
    op.create_index(
        "ix_episodic_events_org_user_ts",
        "episodic_events",
        ["organization_id", "user_id", "timestamp"],
    )
    op.create_index(
        "ix_episodic_events_org_domain_type_ts",
        "episodic_events",
        ["organization_id", "domain", "event_type", "timestamp"],
    )

    op.create_table(
        "episodic_sessions",
        sa.Column("session_id", sa.String(), primary_key=True),
        sa.Column("organization_id", sa.String(), nullable=True),
        sa.Column("user_id", sa.String(), nullable=True),
        sa.Column("session_type", sa.String(), nullable=True),
        sa.Column("start_time", sa.DateTime(), nullable=False),
        sa.Column("end_time", sa.DateTime(), nullable=True),
        sa.Column("duration_ms", sa.Integer(), nullable=True),
        sa.Column("event_count", sa.Integer(), nullable=True),
        sa.Column("success_rate", sa.Float(), nullable=True),
        sa.Column("avg_quality_score", sa.Float(), nullable=True),
        sa.Column("session_outcome", sa.String(), nullable=True),
        sa.Column("user_satisfaction", sa.Float(), nullable=True),
        sa.Column("notes", sa.Text(), nullable=True),
        sa.Column("session_metadata", sa.JSON(), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=True),
    )
    op.create_index(
        "ix_episodic_sessions_organization_id",
        "episodic_sessions",
        ["organization_id"],
    )
    op.create_index("ix_episodic_sessions_user_id", "episodic_sessions", ["user_id"])
    op.create_index(
        "ix_episodic_sessions_start_time", "episodic_sessions", ["start_time"]
    )
    op.create_index(
        "ix_episodic_sessions_org_user",
        "episodic_sessions",
        ["organization_id", "user_id"],
    )

    if not _is_postgresql():
        return

    op.execute(
        """
        DO $$
        BEGIN
            IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'cerebro_app') THEN
                CREATE ROLE cerebro_app NOLOGIN NOBYPASSRLS;
            END IF;
            IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'cerebro_maint') THEN
                CREATE ROLE cerebro_maint NOLOGIN NOBYPASSRLS;
            END IF;
        END
        $$
        """
    )
    for table in _EPISODIC_TABLES:
        op.execute(f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY")
        op.execute(f"ALTER TABLE {table} FORCE ROW LEVEL SECURITY")
        op.execute(
            f"CREATE POLICY tenant_isolation_{table} ON {table} FOR ALL "
            f"USING ({_TENANT_POLICY_PREDICATE}) "
            f"WITH CHECK ({_TENANT_POLICY_PREDICATE})"
        )
        op.execute(f"GRANT SELECT, INSERT, UPDATE, DELETE ON {table} TO cerebro_app")
    for table, command, predicate in _MAINTENANCE_POLICIES:
        op.execute(
            f"CREATE POLICY {_policy_name(table, command)} ON {table} "
            f"FOR {command} TO cerebro_maint USING ({predicate})"
        )
    for table in _EPISODIC_TABLES:
        op.execute(f"GRANT SELECT, DELETE ON {table} TO cerebro_maint")


def downgrade() -> None:
    """Drop RLS policies and episodic memory tables."""
    if _is_postgresql():
        for table, command, _predicate in reversed(_MAINTENANCE_POLICIES):
            op.execute(
                f"DROP POLICY IF EXISTS {_policy_name(table, command)} ON {table}"
            )
        for table in _EPISODIC_TABLES:
            op.execute(f"REVOKE ALL ON {table} FROM cerebro_maint")
            op.execute(f"REVOKE ALL ON {table} FROM cerebro_app")
            op.execute(f"DROP POLICY IF EXISTS tenant_isolation_{table} ON {table}")
            op.execute(f"ALTER TABLE {table} NO FORCE ROW LEVEL SECURITY")
            op.execute(f"ALTER TABLE {table} DISABLE ROW LEVEL SECURITY")
    op.drop_table("episodic_sessions")
    op.drop_table("episodic_events")
