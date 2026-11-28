"""Durable run inspection, history, evaluation, and cancellation commands."""

from __future__ import annotations

import asyncio
import csv
import io
import json
from typing import Any

import click
import yaml  # type: ignore[import-untyped]
from click.core import Context
from click.exceptions import Exit
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from src.cli.client import APIError, ResearchAPIClient, SSEStreamExhaustedError
from src.cli.formatters import print_error, print_info, print_success


def _to_csv(
    rows: list[dict[str, Any]],
    headers: list[str],
    *,
    include_header: bool = True,
) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    if include_header:
        writer.writerow(headers)
    for row in rows:
        writer.writerow(
            [
                json.dumps(row.get(col), default=str, sort_keys=True)
                if isinstance(row.get(col), (dict, list))
                else ("" if row.get(col) is None else str(row.get(col)))
                for col in headers
            ]
        )
    return buffer.getvalue().rstrip("\r\n")


def _to_yaml(payload: Any) -> str:
    # PyYAML does not accept json.dumps's ``default=str``; round-trip through JSON
    # so datetime/UUID values serialize cleanly without TypeError.
    normalized = json.loads(json.dumps(payload, default=str))
    rendered: str = yaml.safe_dump(normalized, default_flow_style=False)
    return rendered.rstrip()


def _emit_structured(fmt: str, payload: Any) -> bool:
    if fmt == "json":
        click.echo(json.dumps(payload, indent=2, default=str))
        return True
    if fmt == "yaml":
        click.echo(_to_yaml(payload))
        return True
    return False


def _render_run_panel(console: Console, run: dict[str, Any]) -> None:
    table = Table(show_header=False, box=None)
    table.add_column("Field", style="cyan", width=22)
    table.add_column("Value")
    table.add_row("Run ID", str(run.get("run_id", "")))
    table.add_row(
        "Workflow",
        f"{run.get('workflow_id', '')}@{run.get('workflow_version', '')}",
    )
    table.add_row(
        "Routing Policy",
        f"{run.get('routing_policy_id', '')}@{run.get('routing_policy_version', '')}",
    )
    table.add_row("Status", str(run.get("status", "")))
    if run.get("status_reason"):
        table.add_row("Status Reason", str(run["status_reason"]))
    table.add_row("Dry Run", str(bool(run.get("dry_run", False))))
    if run.get("objective"):
        table.add_row("Objective", str(run["objective"]))
    if run.get("parent_run_id"):
        table.add_row("Parent Run ID", str(run["parent_run_id"]))
    table.add_row("Created", str(run.get("created_at", "")))
    if run.get("started_at"):
        table.add_row("Started", str(run["started_at"]))
    if run.get("completed_at"):
        table.add_row("Completed", str(run["completed_at"]))
    if run.get("cancellation_requested_at"):
        table.add_row("Cancel Requested", str(run["cancellation_requested_at"]))
    console.print(Panel(table, title="Run", border_style="blue"))


def _render_evaluations(console: Console, eval_data: dict[str, Any]) -> None:
    states = eval_data.get("evaluator_states") or []
    items = eval_data.get("items") or []

    state_table = Table(title="Evaluator States")
    state_table.add_column("Evaluator", style="cyan")
    state_table.add_column("Version")
    state_table.add_column("Dimension")
    state_table.add_column("Status")

    if states:
        for st in states:
            state_table.add_row(
                str(st.get("evaluator_id", "")),
                str(st.get("evaluator_version", "")),
                str(st.get("dimension", "")),
                str(st.get("status", "not_attempted")),
            )
    else:
        state_table.add_row("-", "-", "-", "not_attempted")
    console.print(state_table)

    if items:
        res_table = Table(title="Evaluation Results")
        res_table.add_column("Evaluator", style="cyan")
        res_table.add_column("Dimension")
        res_table.add_column("Status")
        res_table.add_column("Method")
        res_table.add_column("Score")
        res_table.add_column("Rationale")
        for item in items:
            score = item.get("score")
            res_table.add_row(
                str(item.get("evaluator_id", "")),
                str(item.get("dimension", "")),
                str(item.get("status", "")),
                str(item.get("method", "")),
                "" if score is None else f"{score:.3f}",
                str(item.get("rationale") or item.get("error_code") or ""),
            )
        console.print(res_table)
    else:
        print_info("No evaluation rows recorded (not_attempted).")


def _handle_api_error(action: str, run_id: str | None, exc: APIError) -> None:
    if exc.status_code == 404 and run_id is not None:
        print_error(f"Run not found: {run_id}")
    else:
        print_error(f"Failed to {action}: {exc.detail}")
    raise Exit(1) from exc


async def _follow_run_stream(
    *,
    run_id: str,
    cursor: str | None,
    max_reconnects: int | None,
    fmt: str,
    verbose: bool,
    console: Console,
) -> None:
    async with ResearchAPIClient(verbose=verbose) as client:
        csv_header_emitted = False
        yaml_emitted = False
        try:
            async for event in client.stream_run_events(
                run_id, cursor=cursor, max_reconnects=max_reconnects
            ):
                if fmt == "json":
                    click.echo(json.dumps(event, default=str))
                elif fmt == "yaml":
                    if yaml_emitted:
                        click.echo("---")
                    click.echo(_to_yaml(event))
                    yaml_emitted = True
                elif fmt == "csv":
                    click.echo(
                        _to_csv(
                            [event],
                            [
                                "sequence",
                                "event_type",
                                "occurred_at",
                                "cursor",
                                "payload",
                            ],
                            include_header=not csv_header_emitted,
                        )
                    )
                    csv_header_emitted = True
                else:
                    seq = event.get("sequence", "?")
                    ev_type = event.get("event_type", "unknown")
                    occurred = event.get("occurred_at", "")
                    ev_cursor = event.get("cursor", "")
                    console.print(
                        f"[cyan]#{seq}[/cyan] {ev_type} [dim]{occurred}[/dim] "
                        f"[dim](cursor={ev_cursor})[/dim]"
                    )
        except APIError as exc:
            _handle_api_error("follow run events", run_id, exc)
        except SSEStreamExhaustedError as exc:
            print_error(str(exc))
            raise Exit(1) from exc


@click.group(name="runs")
def runs_group() -> None:
    """Inspect, follow, and cancel durable workflow runs."""


@runs_group.command(name="list")
@click.option("--limit", "-l", type=int, default=None, help="Maximum runs to return")
@click.option("--cursor", default=None, help="Pagination cursor")
@click.option("--workflow-id", default=None, help="Filter by workflow ID")
@click.option("--status", "-s", default=None, help="Filter by run status")
@click.pass_context
def list_runs_command(
    ctx: Context,
    limit: int | None,
    cursor: str | None,
    workflow_id: str | None,
    status: str | None,
) -> None:
    """List durable runs for the caller's organization."""
    fmt = ctx.obj["formatter"].format_type
    verbose = ctx.obj["verbose"]
    console: Console = ctx.obj["console"]

    async def _run() -> None:
        async with ResearchAPIClient(verbose=verbose) as client:
            try:
                page = await client.list_runs(
                    limit=limit,
                    cursor=cursor,
                    workflow_id=workflow_id,
                    status=status,
                )
            except APIError as exc:
                _handle_api_error("list runs", None, exc)

        if _emit_structured(fmt, page):
            return

        items = page.get("items") or []
        if fmt == "csv":
            click.echo(
                _to_csv(
                    items,
                    [
                        "run_id",
                        "workflow_id",
                        "workflow_version",
                        "status",
                        "dry_run",
                        "created_at",
                        "completed_at",
                    ],
                )
            )
            return

        if not items:
            print_info("No runs found.")
            return

        table = Table(title="Runs")
        table.add_column("Run ID", style="cyan")
        table.add_column("Workflow")
        table.add_column("Status")
        table.add_column("Dry Run")
        table.add_column("Created")
        for item in items:
            table.add_row(
                str(item.get("run_id", "")),
                f"{item.get('workflow_id', '')}@{item.get('workflow_version', '')}",
                str(item.get("status", "")),
                str(bool(item.get("dry_run", False))),
                str(item.get("created_at", "")),
            )
        console.print(table)
        if page.get("next_cursor"):
            print_info(f"Next cursor: {page['next_cursor']}")

    asyncio.run(_run())


@runs_group.command(name="get")
@click.argument("run_id")
@click.pass_context
def get_run_command(ctx: Context, run_id: str) -> None:
    """Fetch summary metadata for one durable run."""
    fmt = ctx.obj["formatter"].format_type
    verbose = ctx.obj["verbose"]
    console: Console = ctx.obj["console"]

    async def _run() -> None:
        async with ResearchAPIClient(verbose=verbose) as client:
            try:
                run = await client.get_run(run_id)
            except APIError as exc:
                _handle_api_error("fetch run", run_id, exc)

        if _emit_structured(fmt, run):
            return
        if fmt == "csv":
            click.echo(
                _to_csv(
                    [run],
                    [
                        "run_id",
                        "workflow_id",
                        "workflow_version",
                        "status",
                        "status_reason",
                        "dry_run",
                        "parent_run_id",
                        "created_at",
                        "completed_at",
                    ],
                )
            )
            return
        _render_run_panel(console, run)

    asyncio.run(_run())


@runs_group.command(name="detail")
@click.argument("run_id")
@click.option("--limit", "-l", type=int, default=None, help="Per-section row limit")
@click.pass_context
def detail_run_command(ctx: Context, run_id: str, limit: int | None) -> None:
    """Inspect a run's summary, tasks, artifacts, and evaluation states."""
    fmt = ctx.obj["formatter"].format_type
    verbose = ctx.obj["verbose"]
    console: Console = ctx.obj["console"]

    async def _run() -> None:
        async with ResearchAPIClient(verbose=verbose) as client:
            try:
                run = await client.get_run(run_id)
                tasks = await client.get_run_tasks(run_id, limit=limit)
                artifacts = await client.get_run_artifacts(run_id, limit=limit)
                evaluations = await client.get_run_evaluations(run_id, limit=limit)
            except APIError as exc:
                _handle_api_error("fetch run detail", run_id, exc)

        combined = {
            "run": run,
            "tasks": tasks,
            "artifacts": artifacts,
            "evaluations": evaluations,
        }
        if _emit_structured(fmt, combined):
            return
        if fmt == "csv":
            rows = [
                {"section": "run", "id": run.get("run_id"), "status": run.get("status")}
            ]
            for task in tasks.get("items") or []:
                rows.append(
                    {
                        "section": "task",
                        "id": task.get("task_id"),
                        "status": task.get("status"),
                    }
                )
            for art in artifacts.get("items") or []:
                rows.append(
                    {
                        "section": "artifact",
                        "id": art.get("artifact_id"),
                        "status": art.get("status"),
                    }
                )
            eval_states = evaluations.get("evaluator_states") or []
            if eval_states:
                for state in eval_states:
                    rows.append(
                        {
                            "section": "evaluation",
                            "id": state.get("evaluator_id"),
                            "status": state.get("status"),
                        }
                    )
            else:
                rows.append(
                    {
                        "section": "evaluation",
                        "id": "",
                        "status": "not_attempted",
                    }
                )
            click.echo(_to_csv(rows, ["section", "id", "status"]))
            return

        _render_run_panel(console, run)

        task_items = tasks.get("items") or []
        if task_items:
            task_table = Table(title="Tasks")
            task_table.add_column("Task ID", style="cyan")
            task_table.add_column("Type")
            task_table.add_column("Status")
            task_table.add_column("Attempts")
            for task in task_items:
                task_table.add_row(
                    str(task.get("task_id", "")),
                    str(task.get("task_type", "")),
                    str(task.get("status", "")),
                    str(len(task.get("attempts") or [])),
                )
            console.print(task_table)

        art_items = artifacts.get("items") or []
        if art_items:
            art_table = Table(title="Artifacts")
            art_table.add_column("Artifact ID", style="cyan")
            art_table.add_column("Type")
            art_table.add_column("Status")
            art_table.add_column("Trust")
            art_table.add_column("SHA-256")
            for art in art_items:
                digest = str(art.get("content_sha256", ""))
                art_table.add_row(
                    str(art.get("artifact_id", "")),
                    str(art.get("type", "")),
                    str(art.get("status", "")),
                    str(art.get("trust", "")),
                    digest[:16] + ("..." if len(digest) > 16 else ""),
                )
            console.print(art_table)

        _render_evaluations(console, evaluations)

    asyncio.run(_run())


@runs_group.command(name="history")
@click.argument("run_id")
@click.option("--limit", "-l", type=int, default=None, help="Maximum events per page")
@click.option("--cursor", default=None, help="Resume cursor")
@click.option(
    "--follow",
    "-F",
    is_flag=True,
    help="Follow live SSE events with bounded cursor reconnect",
)
@click.option(
    "--max-reconnects",
    type=click.IntRange(min=0),
    default=None,
    help="Maximum SSE reconnect attempts when following",
)
@click.pass_context
def history_run_command(
    ctx: Context,
    run_id: str,
    limit: int | None,
    cursor: str | None,
    follow: bool,
    max_reconnects: int | None,
) -> None:
    """Read paginated durable event history or follow live SSE events."""
    fmt = ctx.obj["formatter"].format_type
    verbose = ctx.obj["verbose"]
    console: Console = ctx.obj["console"]

    if follow:
        asyncio.run(
            _follow_run_stream(
                run_id=run_id,
                cursor=cursor,
                max_reconnects=max_reconnects,
                fmt=fmt,
                verbose=verbose,
                console=console,
            )
        )
        return

    async def _run() -> None:
        async with ResearchAPIClient(verbose=verbose) as client:
            try:
                page = await client.get_run_event_history(
                    run_id, limit=limit, cursor=cursor
                )
            except APIError as exc:
                _handle_api_error("fetch run history", run_id, exc)

        if _emit_structured(fmt, page):
            return
        items = page.get("items") or []
        if fmt == "csv":
            click.echo(
                _to_csv(
                    items,
                    ["sequence", "event_id", "event_type", "occurred_at", "payload"],
                )
            )
            return

        if not items:
            print_info(f"No events found (next cursor: {page.get('next_cursor', '')}).")
            return

        table = Table(title=f"Event History ({run_id})")
        table.add_column("Seq", style="cyan")
        table.add_column("Event Type")
        table.add_column("Occurred At")
        table.add_column("Payload")
        for ev in items:
            table.add_row(
                str(ev.get("sequence", "")),
                str(ev.get("event_type", "")),
                str(ev.get("occurred_at", "")),
                json.dumps(ev.get("payload", {}), default=str),
            )
        console.print(table)
        print_info(
            f"Next cursor: {page.get('next_cursor', '')} "
            f"(has_more={bool(page.get('has_more', False))})"
        )

    asyncio.run(_run())


@runs_group.command(name="follow")
@click.argument("run_id")
@click.option("--cursor", default=None, help="Resume cursor")
@click.option(
    "--max-reconnects",
    type=click.IntRange(min=0),
    default=None,
    help="Maximum SSE reconnect attempts",
)
@click.pass_context
def follow_run_command(
    ctx: Context,
    run_id: str,
    cursor: str | None,
    max_reconnects: int | None,
) -> None:
    """Stream durable run events over SSE with bounded cursor reconnect."""
    asyncio.run(
        _follow_run_stream(
            run_id=run_id,
            cursor=cursor,
            max_reconnects=max_reconnects,
            fmt=ctx.obj["formatter"].format_type,
            verbose=ctx.obj["verbose"],
            console=ctx.obj["console"],
        )
    )


@runs_group.command(name="evaluations")
@click.argument("run_id")
@click.option("--limit", "-l", type=int, default=None, help="Maximum rows to return")
@click.pass_context
def evaluations_run_command(ctx: Context, run_id: str, limit: int | None) -> None:
    """Show persisted evaluation rows and per-evaluator states."""
    fmt = ctx.obj["formatter"].format_type
    verbose = ctx.obj["verbose"]
    console: Console = ctx.obj["console"]

    async def _run() -> None:
        async with ResearchAPIClient(verbose=verbose) as client:
            try:
                eval_data = await client.get_run_evaluations(run_id, limit=limit)
            except APIError as exc:
                _handle_api_error("fetch run evaluations", run_id, exc)

        if _emit_structured(fmt, eval_data):
            return
        if fmt == "csv":
            states = eval_data.get("evaluator_states") or [
                {
                    "evaluator_id": "",
                    "evaluator_version": "",
                    "dimension": "",
                    "status": "not_attempted",
                }
            ]
            click.echo(
                _to_csv(
                    states,
                    ["evaluator_id", "evaluator_version", "dimension", "status"],
                )
            )
            return

        _render_evaluations(console, eval_data)

    asyncio.run(_run())


@runs_group.command(name="cancel")
@click.argument("run_id")
@click.option("--force", "-f", is_flag=True, help="Skip confirmation")
@click.pass_context
def cancel_run_command(ctx: Context, run_id: str, force: bool) -> None:
    """Request idempotent cancellation of a durable run."""
    fmt = ctx.obj["formatter"].format_type
    verbose = ctx.obj["verbose"]
    console: Console = ctx.obj["console"]

    if not force and not click.confirm(
        f"Are you sure you want to cancel run {run_id}?"
    ):
        print_info("Cancelled")
        return

    async def _run() -> None:
        async with ResearchAPIClient(verbose=verbose) as client:
            try:
                run = await client.cancel_run(run_id)
            except APIError as exc:
                _handle_api_error("cancel run", run_id, exc)

        if _emit_structured(fmt, run):
            return
        if fmt == "csv":
            click.echo(
                _to_csv(
                    [run],
                    ["run_id", "status", "cancellation_requested_at", "completed_at"],
                )
            )
            return
        print_success(f"Run {run_id} status: {run.get('status', 'unknown')}")
        _render_run_panel(console, run)

    asyncio.run(_run())


__all__ = ["runs_group"]
