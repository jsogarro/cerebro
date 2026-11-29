"""Add organization tenancy, per-org experiment name uniqueness, run_id result uniqueness, and FORCE RLS to experiment tables.

Revision ID: d8f2a9c4b6e1
Revises: f7b2c8d9e3a4
Create Date: 2026-11-28
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "d8f2a9c4b6e1"
down_revision: str | Sequence[str] | None = "f7b2c8d9e3a4"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

EXPERIMENT_TABLES = (
    "experiments",
    "experiment_variants",
    "experiment_assignments",
    "experiment_results",
    "experiment_analyses",
)

_NULLIF = (
    "organization_id = NULLIF(current_setting('app.current_org_id', true), '')::uuid"
)
_RESULT_UNIQUE_INDEX = "uq_experiment_result_exp_metric_run"
_ORG_INDEXES = (
    ("experiments", "idx_experiment_org_status", ["organization_id", "status"]),
    (
        "experiment_variants",
        "idx_variant_org_experiment",
        ["organization_id", "experiment_id"],
    ),
    (
        "experiment_assignments",
        "idx_assignment_org_experiment",
        ["organization_id", "experiment_id"],
    ),
    (
        "experiment_results",
        "idx_result_org_experiment",
        ["organization_id", "experiment_id"],
    ),
    (
        "experiment_analyses",
        "idx_analysis_org_experiment",
        ["organization_id", "experiment_id"],
    ),
)


def _is_postgresql() -> bool:
    return op.get_bind().dialect.name == "postgresql"


def upgrade() -> None:
    """Scope experiment tables by organization_id and enforce per-run result uniqueness."""
    for table in EXPERIMENT_TABLES:
        op.add_column(
            table,
            sa.Column(
                "organization_id",
                sa.UUID(),
                nullable=True,
                comment="Tenant organization boundary identifier",
            ),
        )

    op.add_column(
        "experiment_results",
        sa.Column("run_id", sa.String(length=255), nullable=True),
    )

    if _is_postgresql():
        op.execute(
            """
            UPDATE experiments
            SET organization_id = (config->>'organization_id')::uuid
            WHERE organization_id IS NULL
              AND config IS NOT NULL
              AND json_typeof(config) = 'object'
              AND (config->>'organization_id') ~*
                  '^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$'
            """
        )
        for child in (
            "experiment_variants",
            "experiment_assignments",
            "experiment_results",
            "experiment_analyses",
        ):
            op.execute(
                f"""
                UPDATE {child} c
                SET organization_id = e.organization_id
                FROM experiments e
                WHERE c.experiment_id = e.id
                  AND c.organization_id IS NULL
                  AND e.organization_id IS NOT NULL
                """
            )
        op.execute(
            """
            UPDATE experiment_results
            SET run_id = metadata->>'run_id'
            WHERE run_id IS NULL
              AND metadata IS NOT NULL
              AND json_typeof(metadata) = 'object'
              AND length(coalesce(metadata->>'run_id', '')) > 0
            """
        )
        op.drop_constraint("experiments_name_key", "experiments", type_="unique")
        op.create_unique_constraint(
            "uq_experiments_org_name", "experiments", ["organization_id", "name"]
        )
    else:
        with op.batch_alter_table("experiments") as batch_op:
            batch_op.create_unique_constraint(
                "uq_experiments_org_name", ["organization_id", "name"]
            )

    for table, index_name, columns in _ORG_INDEXES:
        op.create_index(index_name, table, columns, unique=False)

    op.create_index(
        _RESULT_UNIQUE_INDEX,
        "experiment_results",
        ["experiment_id", "metric_name", "run_id"],
        unique=True,
        postgresql_where=sa.text("run_id IS NOT NULL AND deleted_at IS NULL"),
        sqlite_where=sa.text("run_id IS NOT NULL AND deleted_at IS NULL"),
    )

    if _is_postgresql():
        for table in EXPERIMENT_TABLES:
            op.execute(f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY")
            op.execute(
                f"CREATE POLICY tenant_isolation_{table} ON {table} USING ({_NULLIF})"
            )
            op.execute(f"ALTER TABLE {table} FORCE ROW LEVEL SECURITY")


def downgrade() -> None:
    """Remove experiment tenancy columns, run uniqueness index, and RLS policies."""
    if _is_postgresql():
        for table in reversed(EXPERIMENT_TABLES):
            op.execute(f"ALTER TABLE {table} NO FORCE ROW LEVEL SECURITY")
            op.execute(f"DROP POLICY IF EXISTS tenant_isolation_{table} ON {table}")
            op.execute(f"ALTER TABLE {table} DISABLE ROW LEVEL SECURITY")

    op.drop_index(_RESULT_UNIQUE_INDEX, table_name="experiment_results")
    for table, index_name, _columns in reversed(_ORG_INDEXES):
        op.drop_index(index_name, table_name=table)

    if _is_postgresql():
        op.drop_constraint("uq_experiments_org_name", "experiments", type_="unique")
        op.create_unique_constraint("experiments_name_key", "experiments", ["name"])
    else:
        with op.batch_alter_table("experiments") as batch_op:
            batch_op.drop_constraint("uq_experiments_org_name", type_="unique")

    op.drop_column("experiment_results", "run_id")
    for table in reversed(EXPERIMENT_TABLES):
        op.drop_column(table, "organization_id")
