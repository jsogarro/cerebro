"""Drop unused oauth_accounts table and oauth_provider enum.

Revision ID: e2b4d6f8a1c3
Revises: b2c3d4e5f6a7
Create Date: 2026-12-03

No route or service reads or writes ``oauth_accounts``. In online mode,
``upgrade()`` verifies ``SELECT count(*) FROM oauth_accounts`` is 0 before
dropping anything and raises ``RuntimeError`` naming the table and row count if
rows exist. Offline (``--sql``) mode emits no data check; operators generating
offline SQL must run ``SELECT count(*) FROM oauth_accounts`` before applying
the script. The downgrade restores the exact parent schema (including the
``first_connected_at`` ``now()`` default from ``a9c3e5f7b1d2``); rows dropped
on upgrade are not recovered by downgrade.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

revision: str = "e2b4d6f8a1c3"
down_revision: str | Sequence[str] | None = "b2c3d4e5f6a7"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def _assert_oauth_accounts_empty() -> None:
    if op.get_context().as_sql:
        return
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
