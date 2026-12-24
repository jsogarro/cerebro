"""Add persistent passage library table with pgvector and forced tenant RLS.

Revision ID: c3d4e5f6a7b8
Revises: c7e4f1a2b9d0
Create Date: 2026-12-24

Stores embedded passage locators and digests (never passage text or filenames)
for both public run evidence and uploaded documents. Upload rows cascade from
``uploaded_documents(id)`` so retention purge removes them in the same
transaction without granting ``cerebro_maint`` any privilege on this table.
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op
from src.models.db.library_passage import (
    CANONICAL_LOCATOR_CHECK_SQL,
    EMBEDDING_DIMENSIONS,
    PortableVector,
)

# revision identifiers, used by Alembic.
revision: str = "c3d4e5f6a7b8"
down_revision: str | Sequence[str] | None = "c7e4f1a2b9d0"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

TABLE_NAME = "library_passages"


def _enable_tenant_rls() -> None:
    op.execute(f"ALTER TABLE {TABLE_NAME} ENABLE ROW LEVEL SECURITY")
    op.execute(
        f"""
        CREATE POLICY tenant_isolation_{TABLE_NAME}
        ON {TABLE_NAME}
        USING (
            organization_id
            = NULLIF(current_setting('app.current_org_id', true), '')::uuid
        )
        """
    )
    op.execute(f"ALTER TABLE {TABLE_NAME} FORCE ROW LEVEL SECURITY")


def upgrade() -> None:
    dialect = op.get_bind().dialect.name
    if dialect == "postgresql":
        # Guard with pg_extension lookup so non-superuser cerebro_migrator
        # succeeds when init.sql / roles.sql already installed the extension.
        op.execute(
            """
            DO $$
            BEGIN
                IF NOT EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'vector') THEN
                    CREATE EXTENSION vector;
                END IF;
            END
            $$;
            """
        )

    # ponytail: exact scan; add an HNSW index when a library passes about 50,000 passages
    op.create_table(
        TABLE_NAME,
        sa.Column("id", sa.UUID(), primary_key=True, nullable=False),
        sa.Column("organization_id", sa.UUID(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column("first_seen_run_id", sa.String(255), nullable=True),
        sa.Column("content_sha256", sa.String(64), nullable=False),
        sa.Column("locator", sa.String(1024), nullable=False),
        sa.Column("passage_sha256", sa.String(64), nullable=False),
        sa.Column("source_type", sa.String(64), nullable=False),
        sa.Column(
            "embedding",
            PortableVector(EMBEDDING_DIMENSIONS),
            nullable=False,
        ),
        sa.Column("embedding_space", sa.String(255), nullable=False),
        sa.Column("document_id", sa.UUID(), nullable=True),
        sa.ForeignKeyConstraint(
            ["first_seen_run_id"],
            ["agent_runs.run_id"],
            name="fk_library_passages_first_seen_run_id_agent_runs",
            ondelete="SET NULL",
        ),
        sa.ForeignKeyConstraint(
            ["document_id"],
            ["uploaded_documents.id"],
            name="fk_library_passages_document_id_uploaded_documents",
            ondelete="CASCADE",
        ),
        sa.CheckConstraint(
            "source_type IN ('academic_paper', 'api_response', 'search_result', "
            "'uploaded_document', 'web_page')",
            name="ck_library_passages_source_type",
        ),
        sa.CheckConstraint(
            "(source_type = 'uploaded_document' AND document_id IS NOT NULL) "
            "OR (source_type <> 'uploaded_document' AND document_id IS NULL)",
            name="ck_library_passages_document_source_type",
        ),
        sa.CheckConstraint(
            "document_id IS NULL OR first_seen_run_id IS NULL",
            name="ck_library_passages_upload_no_run",
        ),
        sa.CheckConstraint(
            CANONICAL_LOCATOR_CHECK_SQL,
            name="ck_library_passages_locator_canonical",
        ),
        sa.CheckConstraint(
            "length(content_sha256) = 64 "
            "AND length(passage_sha256) = 64 "
            "AND length(embedding_space) > 0",
            name="ck_library_passages_digests",
        ),
    )

    op.create_index(
        "uq_library_passages_public",
        TABLE_NAME,
        ["organization_id", "content_sha256", "locator", "embedding_space"],
        unique=True,
        postgresql_where=sa.text("document_id IS NULL"),
        sqlite_where=sa.text("document_id IS NULL"),
    )
    op.create_index(
        "uq_library_passages_upload",
        TABLE_NAME,
        ["document_id", "locator", "embedding_space"],
        unique=True,
        postgresql_where=sa.text("document_id IS NOT NULL"),
        sqlite_where=sa.text("document_id IS NOT NULL"),
    )
    op.create_index(
        "ix_library_passages_org_space",
        TABLE_NAME,
        ["organization_id", "embedding_space"],
    )
    op.create_index("ix_library_passages_document", TABLE_NAME, ["document_id"])
    op.create_index(
        "ix_library_passages_org_content",
        TABLE_NAME,
        ["organization_id", "content_sha256"],
    )

    if dialect == "postgresql":
        _enable_tenant_rls()


def downgrade() -> None:
    if op.get_bind().dialect.name == "postgresql":
        op.execute(
            f"DROP POLICY IF EXISTS tenant_isolation_{TABLE_NAME} ON {TABLE_NAME}"
        )
    op.drop_index("ix_library_passages_org_content", table_name=TABLE_NAME)
    op.drop_index("ix_library_passages_document", table_name=TABLE_NAME)
    op.drop_index("ix_library_passages_org_space", table_name=TABLE_NAME)
    op.drop_index("uq_library_passages_upload", table_name=TABLE_NAME)
    op.drop_index("uq_library_passages_public", table_name=TABLE_NAME)
    op.drop_table(TABLE_NAME)
