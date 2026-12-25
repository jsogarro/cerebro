"""Add ``passage_entities`` table with forced tenant RLS.

Revision ID: a8c4e2f1b6d9
Revises: f4c8a2e6b9d1
Create Date: 2026-12-25

Stores verified scientific entity mentions (``method``, ``dataset``, ``metric``,
``task``) tied to exact character spans on ``library_passages`` rows, with
``ON DELETE CASCADE`` from ``library_passages(id)`` and no privileges for
``cerebro_maint``.
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "a8c4e2f1b6d9"
down_revision: str | Sequence[str] | None = "f4c8a2e6b9d1"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

TABLE_NAME = "passage_entities"
EXTRACTIONS_TABLE_NAME = "passage_entity_extractions"


def _enable_tenant_rls(table_name: str) -> None:
    op.execute(f"ALTER TABLE {table_name} ENABLE ROW LEVEL SECURITY")
    op.execute(
        f"""
        CREATE POLICY tenant_isolation_{table_name}
        ON {table_name}
        USING (
            organization_id
            = NULLIF(current_setting('app.current_org_id', true), '')::uuid
        )
        """
    )
    op.execute(f"ALTER TABLE {table_name} FORCE ROW LEVEL SECURITY")


def upgrade() -> None:
    dialect = op.get_bind().dialect.name
    if dialect == "postgresql":
        op.create_unique_constraint(
            "uq_library_passages_id_org",
            "library_passages",
            ["id", "organization_id"],
        )
    else:
        with op.batch_alter_table("library_passages") as batch_op:
            batch_op.create_unique_constraint(
                "uq_library_passages_id_org",
                ["id", "organization_id"],
            )

    op.create_table(
        TABLE_NAME,
        sa.Column("id", sa.UUID(), primary_key=True, nullable=False),
        sa.Column("organization_id", sa.UUID(), nullable=False),
        sa.Column("passage_id", sa.UUID(), nullable=False),
        sa.Column("type", sa.String(32), nullable=False),
        sa.Column("start", sa.Integer(), nullable=False),
        sa.Column("end", sa.Integer(), nullable=False),
        sa.Column("surface_sha256", sa.String(64), nullable=False),
        sa.Column("normalized", sa.String(160), nullable=False),
        sa.Column("extractor", sa.String(128), nullable=False),
        sa.Column("extractor_version", sa.String(128), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.ForeignKeyConstraint(
            ["passage_id", "organization_id"],
            ["library_passages.id", "library_passages.organization_id"],
            name="fk_passage_entities_passage_org",
            ondelete="CASCADE",
        ),
        sa.UniqueConstraint(
            "organization_id",
            "passage_id",
            "type",
            "start",
            "end",
            "extractor_version",
            name="uq_passage_entities_span",
        ),
        sa.CheckConstraint(
            "type IN ('dataset', 'method', 'metric', 'task')",
            name="ck_passage_entities_type",
        ),
        sa.CheckConstraint(
            'start >= 0 AND "end" > start AND ("end" - start) >= 2 '
            'AND ("end" - start) <= 80',
            name="ck_passage_entities_span",
        ),
        sa.CheckConstraint(
            "length(surface_sha256) = 64 "
            "AND length(normalized) > 0 "
            "AND length(extractor) > 0 "
            "AND length(extractor_version) > 0",
            name="ck_passage_entities_fields",
        ),
    )

    op.create_index(
        "ix_passage_entities_org_passage",
        TABLE_NAME,
        ["organization_id", "passage_id"],
    )
    op.create_index(
        "ix_passage_entities_org_normalized",
        TABLE_NAME,
        ["organization_id", "normalized"],
    )
    op.create_index(
        "ix_passage_entities_org_type",
        TABLE_NAME,
        ["organization_id", "type"],
    )

    op.create_table(
        EXTRACTIONS_TABLE_NAME,
        sa.Column("id", sa.UUID(), primary_key=True, nullable=False),
        sa.Column("organization_id", sa.UUID(), nullable=False),
        sa.Column("passage_id", sa.UUID(), nullable=False),
        sa.Column("extractor", sa.String(128), nullable=False),
        sa.Column("extractor_version", sa.String(128), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.ForeignKeyConstraint(
            ["passage_id", "organization_id"],
            ["library_passages.id", "library_passages.organization_id"],
            name="fk_passage_entity_extractions_passage_org",
            ondelete="CASCADE",
        ),
        sa.UniqueConstraint(
            "organization_id",
            "passage_id",
            "extractor_version",
            name="uq_passage_entity_extractions_org_passage_version",
        ),
        sa.CheckConstraint(
            "length(extractor) > 0 AND length(extractor_version) > 0",
            name="ck_passage_entity_extractions_fields",
        ),
    )
    op.create_index(
        "ix_passage_entity_extractions_org_version",
        EXTRACTIONS_TABLE_NAME,
        ["organization_id", "extractor_version"],
    )

    if dialect == "postgresql":
        _enable_tenant_rls(TABLE_NAME)
        _enable_tenant_rls(EXTRACTIONS_TABLE_NAME)


def downgrade() -> None:
    dialect = op.get_bind().dialect.name
    if dialect == "postgresql":
        op.execute(
            f"DROP POLICY IF EXISTS tenant_isolation_{EXTRACTIONS_TABLE_NAME} "
            f"ON {EXTRACTIONS_TABLE_NAME}"
        )
        op.execute(
            f"DROP POLICY IF EXISTS tenant_isolation_{TABLE_NAME} ON {TABLE_NAME}"
        )
    op.drop_index(
        "ix_passage_entity_extractions_org_version",
        table_name=EXTRACTIONS_TABLE_NAME,
    )
    op.drop_table(EXTRACTIONS_TABLE_NAME)
    op.drop_index("ix_passage_entities_org_type", table_name=TABLE_NAME)
    op.drop_index("ix_passage_entities_org_normalized", table_name=TABLE_NAME)
    op.drop_index("ix_passage_entities_org_passage", table_name=TABLE_NAME)
    op.drop_table(TABLE_NAME)
    if dialect == "postgresql":
        op.drop_constraint(
            "uq_library_passages_id_org",
            "library_passages",
            type_="unique",
        )
    else:
        with op.batch_alter_table("library_passages") as batch_op:
            batch_op.drop_constraint("uq_library_passages_id_org", type_="unique")
