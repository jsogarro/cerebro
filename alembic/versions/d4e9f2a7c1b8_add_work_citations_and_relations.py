"""Add citation graph tables: work_citations and work_relations.

Revision ID: d4e9f2a7c1b8
Revises: f4c8a2e6b9d1
Create Date: 2026-12-25

Creates ``work_citations`` and ``work_relations`` with organization-scoped
uniqueness, composite foreign keys to ``works (id, organization_id)``, composite
tenant evidence provenance foreign keys to
``agent_evidence (evidence_id, organization_id)``, self-edge and domain CHECK
constraints, and forced NULLIF tenant row-level security policies on PostgreSQL.
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "d4e9f2a7c1b8"
down_revision: str | Sequence[str] | None = "f4c8a2e6b9d1"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

TENANT_TABLES = (
    "work_citations",
    "work_relations",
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


_EVIDENCE_ORG_UNIQUE = "uq_agent_evidence_evidence_id_org"


def upgrade() -> None:
    if op.get_bind().dialect.name == "postgresql":
        op.create_unique_constraint(
            _EVIDENCE_ORG_UNIQUE,
            "agent_evidence",
            ["evidence_id", "organization_id"],
        )
    else:
        op.create_index(
            _EVIDENCE_ORG_UNIQUE,
            "agent_evidence",
            ["evidence_id", "organization_id"],
            unique=True,
        )

    op.create_table(
        "work_citations",
        sa.Column("id", sa.UUID(), primary_key=True),
        sa.Column("organization_id", sa.UUID(), nullable=False),
        sa.Column("citing_work_id", sa.UUID(), nullable=False),
        sa.Column("cited_work_id", sa.UUID(), nullable=False),
        sa.Column("source", sa.String(32), nullable=False),
        sa.Column("source_evidence_id", sa.String(255), nullable=False),
        sa.Column(
            "recorded_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.ForeignKeyConstraint(
            ["citing_work_id", "organization_id"],
            ["works.id", "works.organization_id"],
            name="fk_work_citations_citing_work_org",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["cited_work_id", "organization_id"],
            ["works.id", "works.organization_id"],
            name="fk_work_citations_cited_work_org",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["source_evidence_id", "organization_id"],
            ["agent_evidence.evidence_id", "agent_evidence.organization_id"],
            name="fk_work_citations_source_evidence_org",
        ),
        sa.UniqueConstraint(
            "organization_id",
            "citing_work_id",
            "cited_work_id",
            name="uq_work_citations_org_citing_cited",
        ),
        sa.CheckConstraint(
            "citing_work_id <> cited_work_id",
            name="ck_work_citations_no_self_edge",
        ),
        sa.CheckConstraint(
            "source IN ('crossref')",
            name="ck_work_citations_source",
        ),
    )
    op.create_index(
        "idx_work_citations_org_citing",
        "work_citations",
        ["organization_id", "citing_work_id", "recorded_at", "id"],
    )
    op.create_index(
        "idx_work_citations_org_cited",
        "work_citations",
        ["organization_id", "cited_work_id", "recorded_at", "id"],
    )
    op.create_index(
        "idx_work_citations_source_evidence",
        "work_citations",
        ["source_evidence_id"],
    )

    op.create_table(
        "work_relations",
        sa.Column("id", sa.UUID(), primary_key=True),
        sa.Column("organization_id", sa.UUID(), nullable=False),
        sa.Column("work_id", sa.UUID(), nullable=False),
        sa.Column("related_work_id", sa.UUID(), nullable=False),
        sa.Column("relation", sa.String(32), nullable=False),
        sa.Column("source_evidence_id", sa.String(255), nullable=False),
        sa.Column(
            "recorded_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.ForeignKeyConstraint(
            ["work_id", "organization_id"],
            ["works.id", "works.organization_id"],
            name="fk_work_relations_work_org",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["related_work_id", "organization_id"],
            ["works.id", "works.organization_id"],
            name="fk_work_relations_related_work_org",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["source_evidence_id", "organization_id"],
            ["agent_evidence.evidence_id", "agent_evidence.organization_id"],
            name="fk_work_relations_source_evidence_org",
        ),
        sa.UniqueConstraint(
            "organization_id",
            "work_id",
            "related_work_id",
            "relation",
            name="uq_work_relations_org_work_related_relation",
        ),
        sa.CheckConstraint(
            "work_id <> related_work_id",
            name="ck_work_relations_no_self_edge",
        ),
        sa.CheckConstraint(
            "relation IN ('is_preprint_of')",
            name="ck_work_relations_relation",
        ),
    )
    op.create_index(
        "idx_work_relations_org_work",
        "work_relations",
        ["organization_id", "work_id"],
    )
    op.create_index(
        "idx_work_relations_org_related",
        "work_relations",
        ["organization_id", "related_work_id"],
    )
    op.create_index(
        "idx_work_relations_source_evidence",
        "work_relations",
        ["source_evidence_id"],
    )

    if op.get_bind().dialect.name == "postgresql":
        _enable_tenant_rls()


def downgrade() -> None:
    is_pg = op.get_bind().dialect.name == "postgresql"
    if is_pg:
        for table in TENANT_TABLES:
            op.execute(f"DROP POLICY IF EXISTS tenant_isolation_{table} ON {table}")
    op.drop_table("work_relations")
    op.drop_table("work_citations")
    if is_pg:
        op.drop_constraint(
            _EVIDENCE_ORG_UNIQUE,
            "agent_evidence",
            type_="unique",
        )
    else:
        op.drop_index(_EVIDENCE_ORG_UNIQUE, table_name="agent_evidence")
