"""Operator commands for cross-run paper identity in the library.

These write to the database directly, so they run where the application's
database settings are available, not against the HTTP API.
"""

from __future__ import annotations

import asyncio
import uuid
from typing import TYPE_CHECKING

import click

from src.cli.formatters import print_error, print_success

if TYPE_CHECKING:
    from src.repositories.work_repository import (
        BackfillWorksSummary,
        UnlinkSnapshotResult,
    )


@click.group(name="library")
def library_group() -> None:
    """Manage cross-run paper identity in the library (operator, direct database access)."""


async def _run_backfill(organization_id: str) -> BackfillWorksSummary:
    from src.models.db.session import (
        close_db,
        get_session_factory,
        init_db,
        tenant_session,
    )
    from src.repositories.work_repository import backfill_works

    await init_db()
    try:
        async with tenant_session(get_session_factory(), organization_id) as session:
            summary = await backfill_works(session, organization_id=organization_id)
            await session.commit()
            return summary
    finally:
        await close_db()


async def _run_unlink(
    content_sha256: str, organization_id: str
) -> UnlinkSnapshotResult:
    from src.models.db.session import (
        close_db,
        get_session_factory,
        init_db,
        tenant_session,
    )
    from src.repositories.work_repository import WorkRepository

    await init_db()
    try:
        async with tenant_session(get_session_factory(), organization_id) as session:
            result = await WorkRepository(session).unlink_snapshot(
                content_sha256, organization_id=organization_id
            )
            await session.commit()
            return result
    finally:
        await close_db()


@library_group.command(name="backfill-works")
@click.option(
    "--organization-id",
    required=True,
    help="Tenant organization UUID whose snapshot artifacts to backfill",
)
def backfill_works_command(organization_id: str) -> None:
    """Resolve works from existing snapshot artifacts that carry a bibliography."""
    try:
        uuid.UUID(organization_id)
    except ValueError as exc:
        print_error(f"Invalid organization_id: {exc}")
        raise click.exceptions.Exit(1) from exc

    summary = asyncio.run(_run_backfill(organization_id))
    counts = (
        f"scanned={summary.artifacts_scanned} "
        f"works_created={summary.works_created} "
        f"works_matched={summary.works_matched} "
        f"snapshots_linked={summary.snapshots_linked} "
        f"identifiers_attached={summary.identifiers_attached} "
        f"no_identifiers={summary.no_identifiers} "
        f"identity_conflict={summary.identity_conflict} "
        f"errors={summary.errors}"
    )
    if summary.errors > 0:
        print_error(f"Backfill completed with errors: {counts}")
        raise click.exceptions.Exit(1)
    print_success(f"Backfill complete: {counts}")


def _parse_unlink_args(content_sha256: str, organization_id: str) -> tuple[str, str]:
    uuid.UUID(organization_id)
    digest = content_sha256.strip().lower()
    if len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
        raise ValueError("content_sha256 must be a 64-character hex SHA-256 digest")
    return digest, organization_id


@library_group.command(name="unlink-snapshot")
@click.argument("content_sha256")
@click.option(
    "--organization-id",
    required=True,
    help="Tenant organization UUID owning the snapshot links",
)
def unlink_snapshot_command(content_sha256: str, organization_id: str) -> None:
    """Remove a snapshot's work links and every identifier it asserted."""
    try:
        digest, org_id = _parse_unlink_args(content_sha256, organization_id)
    except ValueError as exc:
        print_error(f"Invalid argument: {exc}")
        raise click.exceptions.Exit(1) from exc

    result = asyncio.run(_run_unlink(digest, org_id))
    print_success(
        f"Unlinked snapshot {digest}: "
        f"snapshots_removed={result.snapshots_removed} "
        f"identifiers_removed={result.identifiers_removed}"
    )
