"""Add cross-run paper identity tables: works, work_identifiers, work_snapshots.

Revision ID: c7e1a3b9d4f2
Revises: b2c3d4e5f6a7
Create Date: 2026-12-24

Creates ``works``, ``work_identifiers``, and ``work_snapshots`` with
organization-scoped uniqueness, composite foreign keys tying child rows to the
parent work's organization, and forced NULLIF tenant row-level security
policies on PostgreSQL.
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "c7e1a3b9d4f2"
down_revision: str | Sequence[str] | None = "b2c3d4e5f6a7"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

TENANT_TABLES = (
    "works",
    "work_identifiers",
    "work_snapshots",
    "work_snapshot_unlinks",
)


def _enable_tenant_rls() -> None:
    for table in TENANT_TABLES:
        op.execute(f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY")
        op.execute(
            f"""
            CREATE POLICY tenant_isolation_{table}
            ON {table}
            USING (
                organization_id
                = NULLIF(current_setting('app.current_org_id', true), '')::uuid
            )
            """
        )
        op.execute(f"ALTER TABLE {table} FORCE ROW LEVEL SECURITY")


def upgrade() -> None:
    op.create_table(
        "works",
        sa.Column("id", sa.UUID(), primary_key=True),
        sa.Column("organization_id", sa.UUID(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.UniqueConstraint("id", "organization_id", name="uq_works_id_org"),
    )
    op.create_index("idx_works_org_created", "works", ["organization_id", "created_at"])

    op.create_table(
        "work_identifiers",
        sa.Column("id", sa.UUID(), primary_key=True),
        sa.Column("organization_id", sa.UUID(), nullable=False),
        sa.Column("work_id", sa.UUID(), nullable=False),
        sa.Column("scheme", sa.String(16), nullable=False),
        sa.Column("value", sa.String(256), nullable=False),
        sa.Column("asserted_by_content_sha256", sa.String(64), nullable=False),
        sa.Column(
            "first_seen_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.ForeignKeyConstraint(
            ["work_id", "organization_id"],
            ["works.id", "works.organization_id"],
            name="fk_work_identifiers_work_org",
            ondelete="CASCADE",
        ),
        sa.UniqueConstraint(
            "organization_id",
            "scheme",
            "value",
            name="uq_work_identifiers_org_scheme_value",
        ),
        sa.CheckConstraint(
            "scheme IN ('doi', 'arxiv', 'pmid')",
            name="ck_work_identifiers_scheme",
        ),
        sa.CheckConstraint(
            "length(value) > 0",
            name="ck_work_identifiers_value_present",
        ),
        sa.CheckConstraint(
            "length(asserted_by_content_sha256) = 64",
            name="ck_work_identifiers_digest",
        ),
    )
    op.create_index("idx_work_identifiers_work_id", "work_identifiers", ["work_id"])
    op.create_index(
        "idx_work_identifiers_org_digest",
        "work_identifiers",
        ["organization_id", "asserted_by_content_sha256"],
    )

    op.create_table(
        "work_snapshots",
        sa.Column("id", sa.UUID(), primary_key=True),
        sa.Column("organization_id", sa.UUID(), nullable=False),
        sa.Column("work_id", sa.UUID(), nullable=False),
        sa.Column("content_sha256", sa.String(64), nullable=False),
        sa.Column("provider", sa.String(64), nullable=True),
        sa.Column("source_uri", sa.Text(), nullable=True),
        sa.Column("first_seen_run_id", sa.String(255), nullable=True),
        sa.Column(
            "first_seen_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.ForeignKeyConstraint(
            ["work_id", "organization_id"],
            ["works.id", "works.organization_id"],
            name="fk_work_snapshots_work_org",
            ondelete="CASCADE",
        ),
        sa.UniqueConstraint(
            "organization_id",
            "work_id",
            "content_sha256",
            name="uq_work_snapshots_org_work_digest",
        ),
        sa.CheckConstraint(
            "length(content_sha256) = 64",
            name="ck_work_snapshots_digest",
        ),
    )
    op.create_index("idx_work_snapshots_work_id", "work_snapshots", ["work_id"])
    op.create_index(
        "idx_work_snapshots_org_digest",
        "work_snapshots",
        ["organization_id", "content_sha256"],
    )

    op.create_table(
        "work_snapshot_unlinks",
        sa.Column("id", sa.UUID(), primary_key=True),
        sa.Column("organization_id", sa.UUID(), nullable=False),
        sa.Column("content_sha256", sa.String(64), nullable=False),
        sa.Column(
            "unlinked_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.UniqueConstraint(
            "organization_id",
            "content_sha256",
            name="uq_work_snapshot_unlinks_org_digest",
        ),
        sa.CheckConstraint(
            "length(content_sha256) = 64",
            name="ck_work_snapshot_unlinks_digest",
        ),
    )

    if op.get_bind().dialect.name == "postgresql":
        _enable_tenant_rls()


def downgrade() -> None:
    if op.get_bind().dialect.name == "postgresql":
        for table in TENANT_TABLES:
            op.execute(f"DROP POLICY IF EXISTS tenant_isolation_{table} ON {table}")
    op.drop_table("work_snapshot_unlinks")
    op.drop_table("work_snapshots")
    op.drop_table("work_identifiers")
    op.drop_table("works")
