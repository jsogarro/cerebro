"""Drop unused oauth_accounts table and oauth_provider enum.

Revision ID: e2b4d6f8a1c3
Revises: c7e4f1a2b9d0
Create Date: 2026-12-03

No route or service reads or writes ``oauth_accounts``. On PostgreSQL,
``upgrade()`` acquires ``ACCESS EXCLUSIVE`` on ``oauth_accounts`` before
counting rows and holds the lock through the drop so concurrent uncommitted
inserts cannot bypass the zero-row gate. In online mode, ``upgrade()`` verifies
``SELECT count(*) FROM oauth_accounts`` is 0 before dropping anything and raises
``RuntimeError`` naming the table and row count if rows exist. In offline
(``--sql``) mode on PostgreSQL, ``upgrade()`` emits a
``DO $$ ... LOCK TABLE ... RAISE EXCEPTION ... $$`` guard before the first drop
so applying the script to a populated table aborts the transaction and preserves
both rows and the parent revision. The downgrade restores the exact parent
schema (including the ``first_connected_at`` ``now()`` default from
``a9c3e5f7b1d2``); rows dropped on upgrade are not recovered by downgrade.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

revision: str = "e2b4d6f8a1c3"
down_revision: str | Sequence[str] | None = "c7e4f1a2b9d0"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_OFFLINE_POSTGRES_EMPTY_GUARD_SQL = """
DO $$
DECLARE
    row_count BIGINT;
BEGIN
    LOCK TABLE oauth_accounts IN ACCESS EXCLUSIVE MODE;
    SELECT count(*) INTO row_count FROM oauth_accounts;
    IF row_count > 0 THEN
        RAISE EXCEPTION USING MESSAGE =
            'Refusing to drop oauth_accounts: table contains '
            || row_count::text
            || ' row(s). Export or delete remaining rows before applying migration e2b4d6f8a1c3.';
    END IF;
END
$$
""".strip()


def _is_postgresql() -> bool:
    return op.get_context().dialect.name == "postgresql"


def _assert_oauth_accounts_empty() -> None:
    if op.get_context().as_sql:
        if not _is_postgresql():
            raise RuntimeError(
                "Offline SQL generation for migration e2b4d6f8a1c3 requires the "
                "postgresql dialect so the non-empty oauth_accounts guard can be emitted."
            )
        op.execute(_OFFLINE_POSTGRES_EMPTY_GUARD_SQL)
        return
    if _is_postgresql():
        op.execute("LOCK TABLE oauth_accounts IN ACCESS EXCLUSIVE MODE")
    row_count = int(
        op.get_bind()
        .execute(sa.text("SELECT count(*) FROM oauth_accounts"))
        .scalar_one()
    )
    if row_count > 0:
        raise RuntimeError(
            f"Refusing to drop oauth_accounts: table contains {row_count} row(s). "
            "Export or delete remaining rows before applying migration e2b4d6f8a1c3."
        )


def upgrade() -> None:
    _assert_oauth_accounts_empty()
    op.drop_index(op.f("ix_oauth_accounts_user_id"), table_name="oauth_accounts")
    op.drop_index(op.f("ix_oauth_accounts_provider"), table_name="oauth_accounts")
    op.drop_index(op.f("ix_oauth_accounts_is_active"), table_name="oauth_accounts")
    op.drop_index(op.f("ix_oauth_accounts_deleted_at"), table_name="oauth_accounts")
    op.drop_index("idx_oauth_account_user_provider", table_name="oauth_accounts")
    op.drop_index("idx_oauth_account_token_expiry", table_name="oauth_accounts")
    op.drop_index("idx_oauth_account_provider_email", table_name="oauth_accounts")
    op.drop_table("oauth_accounts")
    op.execute("DROP TYPE oauth_provider")


def downgrade() -> None:
    op.execute(
        "CREATE TYPE oauth_provider AS ENUM "
        "('google', 'github', 'microsoft', 'facebook', 'linkedin', "
        "'twitter', 'apple', 'gitlab', 'bitbucket', 'okta', 'auth0')"
    )

    op.create_table(
        "oauth_accounts",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("deleted_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_by", sa.String(length=255), nullable=True),
        sa.Column("updated_by", sa.String(length=255), nullable=True),
        sa.Column("user_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column(
            "provider",
            postgresql.ENUM(
                "google",
                "github",
                "microsoft",
                "facebook",
                "linkedin",
                "twitter",
                "apple",
                "gitlab",
                "bitbucket",
                "okta",
                "auth0",
                name="oauth_provider",
                create_type=False,
            ),
            nullable=False,
            comment="OAuth provider name",
        ),
        sa.Column(
            "provider_user_id",
            sa.String(length=255),
            nullable=False,
            comment="User ID from OAuth provider",
        ),
        sa.Column(
            "provider_username",
            sa.String(length=255),
            nullable=True,
            comment="Username from OAuth provider",
        ),
        sa.Column(
            "provider_email",
            sa.String(length=255),
            nullable=True,
            comment="Email from OAuth provider",
        ),
        sa.Column(
            "access_token",
            sa.String(length=2048),
            nullable=False,
            comment="OAuth access token (encrypted)",
        ),
        sa.Column(
            "refresh_token",
            sa.String(length=2048),
            nullable=True,
            comment="OAuth refresh token (encrypted)",
        ),
        sa.Column(
            "id_token",
            sa.String(length=2048),
            nullable=True,
            comment="OAuth ID token for OIDC providers (encrypted)",
        ),
        sa.Column(
            "token_type",
            sa.String(length=50),
            nullable=True,
            comment="Token type (usually Bearer)",
        ),
        sa.Column(
            "access_token_expires_at",
            sa.DateTime(timezone=True),
            nullable=True,
            comment="Access token expiration time",
        ),
        sa.Column(
            "refresh_token_expires_at",
            sa.DateTime(timezone=True),
            nullable=True,
            comment="Refresh token expiration time",
        ),
        sa.Column(
            "provider_data",
            postgresql.JSON(astext_type=sa.Text()),
            nullable=True,
            comment="Full profile data from provider",
        ),
        sa.Column(
            "profile_picture_url",
            sa.String(length=500),
            nullable=True,
            comment="Profile picture URL from provider",
        ),
        sa.Column(
            "display_name",
            sa.String(length=255),
            nullable=True,
            comment="Display name from provider",
        ),
        sa.Column(
            "scopes",
            postgresql.JSON(astext_type=sa.Text()),
            nullable=True,
            comment="List of granted OAuth scopes",
        ),
        sa.Column(
            "is_primary",
            sa.Boolean(),
            nullable=False,
            comment="Primary OAuth account for user",
        ),
        sa.Column(
            "is_active",
            sa.Boolean(),
            nullable=False,
            comment="Whether connection is active",
        ),
        sa.Column(
            "is_verified",
            sa.Boolean(),
            nullable=False,
            comment="Whether provider account is verified",
        ),
        sa.Column(
            "first_connected_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
            comment="When first connected",
        ),
        sa.Column(
            "last_used_at",
            sa.DateTime(timezone=True),
            nullable=True,
            comment="Last time used for authentication",
        ),
        sa.Column(
            "last_refreshed_at",
            sa.DateTime(timezone=True),
            nullable=True,
            comment="Last token refresh time",
        ),
        sa.Column(
            "connection_count",
            sa.Integer(),
            nullable=False,
            comment="Number of times connected",
        ),
        sa.Column(
            "last_error",
            sa.String(length=500),
            nullable=True,
            comment="Last error message",
        ),
        sa.Column(
            "last_error_at",
            sa.DateTime(timezone=True),
            nullable=True,
            comment="Last error timestamp",
        ),
        sa.Column(
            "error_count",
            sa.Integer(),
            nullable=False,
            comment="Total error count",
        ),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "provider", "provider_user_id", name="uq_oauth_provider_user"
        ),
    )
    op.create_index(
        "idx_oauth_account_provider_email",
        "oauth_accounts",
        ["provider", "provider_email"],
        unique=False,
    )
    op.create_index(
        "idx_oauth_account_token_expiry",
        "oauth_accounts",
        ["access_token_expires_at"],
        unique=False,
    )
    op.create_index(
        "idx_oauth_account_user_provider",
        "oauth_accounts",
        ["user_id", "provider", "is_active"],
        unique=False,
    )
    op.create_index(
        op.f("ix_oauth_accounts_deleted_at"),
        "oauth_accounts",
        ["deleted_at"],
        unique=False,
    )
    op.create_index(
        op.f("ix_oauth_accounts_is_active"),
        "oauth_accounts",
        ["is_active"],
        unique=False,
    )
    op.create_index(
        op.f("ix_oauth_accounts_provider"),
        "oauth_accounts",
        ["provider"],
        unique=False,
    )
    op.create_index(
        op.f("ix_oauth_accounts_user_id"),
        "oauth_accounts",
        ["user_id"],
        unique=False,
    )
