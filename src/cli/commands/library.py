"""Operator commands for the persistent passage library.

``pull-model`` downloads the pinned embedding model revision into the local
cache (the only step that reaches the network). ``ingest`` writes passages
directly to the database for backfill and dead-letter recovery.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from dataclasses import dataclass
from typing import Any

import click

from src.cli.formatters import print_error, print_success
from src.core.library.embedder import (
    DEFAULT_MODEL_NAME,
    DEFAULT_MODEL_REVISION,
    EmbedderUnavailableError,
    default_embedder,
    pull_embedding_model,
)


@dataclass(frozen=True, slots=True)
class _IngestRequest:
    run_id: str | None
    pending: bool
    uploads: bool
    organization_id: uuid.UUID | None


@click.group(name="library")
def library_group() -> None:
    """Manage the persistent passage library (operator, direct database access)."""


@library_group.command(name="pull-model")
@click.option(
    "--model",
    "model_name",
    default=DEFAULT_MODEL_NAME,
    show_default=True,
    help="Hugging Face sentence-transformers model identifier",
)
@click.option(
    "--revision",
    default=DEFAULT_MODEL_REVISION,
    show_default=True,
    help="Pinned model revision hash to download into the local cache",
)
def pull_model_command(model_name: str, revision: str) -> None:
    """Download the pinned embedding model into the local cache."""
    try:
        space = pull_embedding_model(model_name=model_name, revision=revision)
    except EmbedderUnavailableError as exc:
        print_error(str(exc))
        raise click.exceptions.Exit(1) from exc
    print_success(f"Cached embedding model: {space}")


async def _resolve_run_org(run_id: str) -> uuid.UUID | None:
    from sqlalchemy import select

    from src.models.db.run_lifecycle import AgentRun
    from src.models.db.session import get_maintenance_session_factory

    async with get_maintenance_session_factory()() as session:
        return await session.scalar(
            select(AgentRun.organization_id).where(AgentRun.run_id == run_id)
        )


async def _discover_run_orgs() -> list[uuid.UUID]:
    from sqlalchemy import select

    from src.models.db.run_lifecycle import AgentRun
    from src.models.db.session import get_maintenance_session_factory

    async with get_maintenance_session_factory()() as session:
        rows = (
            await session.execute(
                select(AgentRun.organization_id)
                .where(
                    AgentRun.status == "succeeded",
                    AgentRun.organization_id.is_not(None),
                )
                .distinct()
            )
        ).scalars()
        return [org for org in rows if org is not None]


async def _discover_user_orgs() -> list[uuid.UUID]:
    from sqlalchemy import select

    from src.models.db.session import get_session_factory
    from src.models.db.user import User

    async with get_session_factory()() as session:
        rows = (
            await session.execute(
                select(User.organization_id)
                .where(User.organization_id.is_not(None))
                .distinct()
            )
        ).scalars()
        return [org for org in rows if org is not None]


async def _run_ingest(req: _IngestRequest) -> dict[str, Any]:
    from src.core.library.ingestion import (
        DocumentIngestionResult,
        IngestionOptions,
        RunIngestionResult,
        ingest_pending_runs,
        ingest_pending_uploads,
        ingest_run,
    )
    from src.models.db.session import close_db, get_session_factory, init_db

    embedder = default_embedder()
    options = IngestionOptions(embedder=embedder)
    await init_db()
    try:
        session_factory = get_session_factory()
        run_results: list[RunIngestionResult] = []
        doc_results: list[DocumentIngestionResult] = []

        if req.run_id is not None:
            org = req.organization_id or await _resolve_run_org(req.run_id)
            if org is None:
                raise LookupError(
                    f"run {req.run_id!r} not found or has no organization"
                )
            run_results.append(
                await ingest_run(
                    req.run_id,
                    organization_id=org,
                    session_factory=session_factory,
                    deadline=None,
                    options=options,
                )
            )
        elif req.pending:
            orgs = (
                [req.organization_id]
                if req.organization_id
                else await _discover_run_orgs()
            )
            for org in orgs:
                run_results.extend(
                    await ingest_pending_runs(
                        organization_id=org,
                        session_factory=session_factory,
                        options=options,
                    )
                )
        elif req.uploads:
            orgs = (
                [req.organization_id]
                if req.organization_id
                else await _discover_user_orgs()
            )
            for org in orgs:
                doc_results.extend(
                    await ingest_pending_uploads(
                        organization_id=org,
                        session_factory=session_factory,
                        options=options,
                    )
                )

        return {
            "embedding_space": embedder.embedding_space,
            "runs_processed": len(run_results),
            "documents_processed": len(doc_results),
            "passages_stored": sum(r.passages_stored for r in run_results)
            + sum(d.passages_stored for d in doc_results),
            "passages_skipped_existing": sum(
                r.passages_skipped_existing for r in run_results
            )
            + sum(d.passages_skipped_existing for d in doc_results),
            "skipped_upload": sum(r.skipped_upload for r in run_results),
            "skipped_deleted": sum(d.skipped_deleted for d in doc_results),
            "digest_mismatch": sum(d.digest_mismatch for d in doc_results),
            "embedder_unavailable": sum(r.embedder_unavailable for r in run_results)
            + sum(d.embedder_unavailable for d in doc_results),
        }
    finally:
        await close_db()


@library_group.command(name="ingest")
@click.option(
    "--run", "run_id", default=None, help="Ingest public evidence for one run id"
)
@click.option(
    "--pending",
    is_flag=True,
    default=False,
    help="Backfill succeeded runs whose public evidence has no passages",
)
@click.option(
    "--uploads",
    is_flag=True,
    default=False,
    help="Backfill unexpired uploaded documents with no passages in the current space",
)
@click.option(
    "--organization-id",
    default=None,
    help="Optional organization UUID scope",
)
@click.pass_context
def ingest_command(
    ctx: click.Context,
    run_id: str | None,
    pending: bool,
    uploads: bool,
    organization_id: str | None,
) -> None:
    """Ingest public run evidence or uploaded documents into the passage library."""
    selected = sum([run_id is not None, pending, uploads])
    if selected != 1:
        print_error("Specify exactly one of --run ID, --pending, or --uploads.")
        raise click.exceptions.Exit(1)

    parsed_org: uuid.UUID | None = None
    if organization_id is not None:
        try:
            parsed_org = uuid.UUID(organization_id)
        except ValueError as exc:
            print_error(f"Invalid --organization-id: {exc}")
            raise click.exceptions.Exit(1) from exc

    try:
        summary = asyncio.run(
            _run_ingest(
                _IngestRequest(
                    run_id=run_id,
                    pending=pending,
                    uploads=uploads,
                    organization_id=parsed_org,
                )
            )
        )
    except LookupError as exc:
        print_error(str(exc))
        raise click.exceptions.Exit(1) from exc

    fmt = (
        getattr(ctx.obj.get("formatter"), "format_type", "table")
        if ctx.obj
        else "table"
    )
    if fmt == "json":
        click.echo(json.dumps(summary, indent=2))
    else:
        print_success(
            f"Library ingest ({summary['embedding_space']}): "
            f"runs={summary['runs_processed']} "
            f"documents={summary['documents_processed']} "
            f"stored={summary['passages_stored']} "
            f"skipped_existing={summary['passages_skipped_existing']} "
            f"embedder_unavailable={summary['embedder_unavailable']}"
        )


__all__ = ["library_group"]
