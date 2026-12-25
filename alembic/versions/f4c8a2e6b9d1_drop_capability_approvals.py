"""Drop unused agent_capability_approvals table and invocation approval FK column.

Revision ID: f4c8a2e6b9d1
Revises: e2b4d6f8a1c3
Create Date: 2026-12-24

No production code path ever wrote ``agent_capability_approvals``; tool
boundaries decide through ``decide_without_approver`` and fail closed with
``approval_unavailable``. This migration drops
``agent_tool_invocations.capability_approval_id`` (with its check constraint
and foreign key) and drops ``agent_capability_approvals`` (with its RLS policy
and indexes). Downgrade restores the parent schema exactly, including the
``now()`` timestamp defaults from ``a9c3e5f7b1d2`` and forced ``NULLIF`` RLS
policy from ``f1c8a4d7e2b6``.
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "f4c8a2e6b9d1"
down_revision: str | Sequence[str] | None = "e2b4d6f8a1c3"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_NULLIF_POLICY = (
    "organization_id = NULLIF(current_setting('app.current_org_id', true), '')::uuid"
)


def _is_postgresql() -> bool:
    return op.get_context().dialect.name == "postgresql"


def upgrade() -> None:
    op.drop_constraint(
        "ck_agent_tool_invocation_deny_forbids_approval",
        "agent_tool_invocations",
        type_="check",
    )
    op.drop_constraint(
        "agent_tool_invocations_capability_approval_id_fkey",
        "agent_tool_invocations",
        type_="foreignkey",
    )
    op.drop_column("agent_tool_invocations", "capability_approval_id")

    if _is_postgresql():
        op.execute(
            "DROP POLICY IF EXISTS tenant_isolation_agent_capability_approvals "
            "ON agent_capability_approvals"
        )
    op.drop_index(
        "ix_agent_capability_approvals_deleted_at",
        table_name="agent_capability_approvals",
    )
    op.drop_index(
        "idx_agent_capability_approval_org",
        table_name="agent_capability_approvals",
    )
    op.drop_table("agent_capability_approvals")


def downgrade() -> None:
    op.create_table(
        "agent_capability_approvals",
        sa.Column("id", sa.UUID(), nullable=False),
        sa.Column("approval_id", sa.String(255), nullable=False),
        sa.Column("grant_id", sa.String(255), nullable=False),
        sa.Column(
            "organization_id",
            sa.UUID(),
            nullable=True,
            comment="Tenant organization boundary identifier",
        ),
        sa.Column("request_fingerprint", sa.String(64), nullable=False),
        sa.Column("approved_by", sa.String(255), nullable=False),
        sa.Column("approved_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column(
            "contract_schema_version",
            sa.String(20),
            nullable=False,
            server_default="1.0",
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.Column("deleted_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_by", sa.String(255), nullable=True),
        sa.Column("updated_by", sa.String(255), nullable=True),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("approval_id"),
        sa.ForeignKeyConstraint(["grant_id"], ["agent_capability_grants.grant_id"]),
        sa.UniqueConstraint(
            "grant_id",
            "request_fingerprint",
            name="uq_agent_capability_approval_grant_fingerprint",
        ),
        sa.CheckConstraint(
            "length(request_fingerprint) = 64",
            name="ck_agent_capability_approval_fingerprint_digest",
        ),
        sa.CheckConstraint(
            "expires_at > approved_at",
            name="ck_agent_capability_approval_window",
        ),
    )
    op.create_index(
        "idx_agent_capability_approval_org",
        "agent_capability_approvals",
        ["organization_id", "grant_id"],
    )
    op.create_index(
        "ix_agent_capability_approvals_deleted_at",
        "agent_capability_approvals",
        ["deleted_at"],
    )
    if _is_postgresql():
        op.execute("ALTER TABLE agent_capability_approvals ENABLE ROW LEVEL SECURITY")
        op.execute(
            "CREATE POLICY tenant_isolation_agent_capability_approvals "
            f"ON agent_capability_approvals USING ({_NULLIF_POLICY})"
        )
        op.execute("ALTER TABLE agent_capability_approvals FORCE ROW LEVEL SECURITY")

    op.add_column(
        "agent_tool_invocations",
        sa.Column("capability_approval_id", sa.String(255), nullable=True),
    )
    op.create_foreign_key(
        "agent_tool_invocations_capability_approval_id_fkey",
        "agent_tool_invocations",
        "agent_capability_approvals",
        ["capability_approval_id"],
        ["approval_id"],
    )
    op.create_check_constraint(
        "ck_agent_tool_invocation_deny_forbids_approval",
        "agent_tool_invocations",
        "capability_decision_effect = 'allow' OR capability_approval_id IS NULL",
    )
