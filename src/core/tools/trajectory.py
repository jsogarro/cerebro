"""An attempt's mediated tool calls in observed audit order."""

from collections.abc import Iterable, Mapping, Set
from dataclasses import dataclass, replace

from pydantic import AwareDatetime

from src.core.contracts.base import ContractId, ContractModel, JsonObject, Version
from src.core.contracts.execution_plan import RoutingEdge
from src.core.contracts.provenance import ToolInvocation, ToolInvocationStatus

from .audit import (
    EVENT_COMPLETED,
    EVENT_REQUESTED,
    TOOL_INVOCATION_AGGREGATE,
    ToolAuditEvent,
)


@dataclass(frozen=True, slots=True)
class OrderedEvent:
    sequence: int
    worker_scope: str | None
    completed_sequence: int | None = None


# A scope component longer than a ContractId can't name a plan or worker.
_MAX_ID = 255


class TrajectoryOrderError(ValueError):
    """A recorded invocation has no corresponding audit event."""


class TrajectoryStep(ContractModel):
    sequence_ordinal: int
    tool_invocation_id: ContractId
    task_id: ContractId
    worker_scope: str | None
    worker_id: ContractId | None
    depends_on_worker_ids: tuple[ContractId, ...] | None
    tool_name: ContractId
    tool_version: Version
    status: ToolInvocationStatus
    error_code: ContractId | None
    denied: bool
    input: JsonObject
    output: JsonObject | None
    requested_at: AwareDatetime
    completed_at: AwareDatetime | None
    retry_group: int
    retry_index: int


class TrajectoryView(ContractModel):
    run_id: ContractId
    attempt_id: ContractId
    recorded: bool
    calls: tuple[TrajectoryStep, ...]


def dependencies_from_edges(
    worker_ids: Iterable[str], edges: Iterable[RoutingEdge]
) -> dict[str, set[str]]:
    dependencies: dict[str, set[str]] = {key: set() for key in worker_ids}
    for edge in edges:
        source, target = edge.source_node_id, edge.target_node_id
        if source in dependencies and target in dependencies:
            dependencies[target].add(source)
    return dependencies


def order_from_positioned_events(
    events: Iterable[tuple[int, str, str, object]],
) -> dict[str, OrderedEvent]:
    """Fold events in ascending source position, retaining the first scope even on recovery."""
    order: dict[str, OrderedEvent] = {}
    for sequence, key, kind, scope in events:
        if kind not in (EVENT_REQUESTED, EVENT_COMPLETED):
            continue
        if key not in order:
            order[key] = OrderedEvent(
                sequence, scope if isinstance(scope, str) else None
            )
        if kind == EVENT_COMPLETED and order[key].completed_sequence is None:
            order[key] = replace(order[key], completed_sequence=sequence)
    return order


def order_from_events(events: Iterable[ToolAuditEvent]) -> dict[str, OrderedEvent]:
    return order_from_positioned_events(
        (i, event.aggregate_id, event.event_type, event.payload.get("worker_scope"))
        for i, event in enumerate(events)
        if event.aggregate_type == TOOL_INVOCATION_AGGREGATE
    )


def build_trajectory(
    *,
    run_id: str,
    attempt_id: str,
    recorded: bool,
    invocations: Iterable[ToolInvocation],
    order: Mapping[str, OrderedEvent],
    worker_dependencies: Mapping[str, Set[str]] | None,
) -> TrajectoryView:
    latest = {
        row.tool_invocation_id: row
        for row in invocations
        if row.run_id == run_id and row.attempt_id == attempt_id
    }
    for key in latest:
        if key not in order:
            raise TrajectoryOrderError(f"Missing tool event for {key}")

    calls: list[TrajectoryStep] = []
    history: dict[tuple[str, str | None], TrajectoryStep] = {}
    for ordinal, key in enumerate(sorted(latest, key=lambda key: order[key].sequence)):
        row, event = latest[key], order[key]
        scope = event.worker_scope
        parts = scope.split(":") if scope else []
        worker = (
            parts[1]
            if len(parts) == 2 and all(0 < len(part) <= _MAX_ID for part in parts)
            else None
        )
        known = (
            worker_dependencies.get(worker)
            if worker is not None and worker_dependencies is not None
            else None
        )
        parents = None if known is None else tuple(sorted(known))
        pair = (row.task_id, scope)
        previous = history.get(pair)
        group, index = ordinal, 0
        if (
            previous is not None
            and previous.tool_name == row.tool_name
            and row.completed_at is not None
        ):
            terminal = order[previous.tool_invocation_id].completed_sequence
            if (
                previous.status != ToolInvocationStatus.SUCCEEDED
                and terminal is not None
                and terminal < event.sequence
                and previous.completed_at is not None
            ):
                group, index = previous.retry_group, previous.retry_index + 1
        step = TrajectoryStep(
            sequence_ordinal=ordinal,
            tool_invocation_id=key,
            task_id=row.task_id,
            worker_scope=scope,
            worker_id=worker,
            depends_on_worker_ids=parents,
            tool_name=row.tool_name,
            tool_version=row.tool_version,
            status=row.status,
            error_code=row.error_code,
            denied=row.status == ToolInvocationStatus.DENIED,
            input=row.input,
            output=row.output,
            requested_at=row.requested_at,
            completed_at=row.completed_at,
            retry_group=group,
            retry_index=index,
        )
        calls.append(step)
        if worker is not None:
            history[pair] = step
    return TrajectoryView(
        run_id=run_id, attempt_id=attempt_id, recorded=recorded, calls=tuple(calls)
    )
