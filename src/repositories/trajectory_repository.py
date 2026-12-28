"""Read the tool trajectory for tenant-owned run attempts."""

from collections.abc import Sequence
from uuid import UUID

from pydantic import TypeAdapter, ValidationError
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.sql.elements import ColumnElement

from src.agents.tools.durable_audit import invocation_from_row
from src.core.contracts.execution_plan import RoutingEdge, WorkerAssignment
from src.core.contracts.provenance import ToolInvocation
from src.core.tools.audit import (
    EVENT_COMPLETED,
    EVENT_REQUESTED,
    TOOL_INVOCATION_AGGREGATE,
)
from src.core.tools.trajectory import (
    OrderedEvent,
    TrajectoryView,
    build_trajectory,
    dependencies_from_edges,
    order_from_positioned_events,
)
from src.models.db.run_config_snapshot import AgentRunConfigSnapshot
from src.models.db.run_event import AgentRunEvent
from src.models.db.run_lifecycle import AgentTaskAttempt
from src.models.db.tool_invocation import AgentToolInvocation
from src.repositories.run_config_snapshot_repository import RunConfigSnapshotRepository
from src.repositories.tenant_scope import normalize_organization_id

_WORKERS = TypeAdapter(tuple[WorkerAssignment, ...])
_EDGES = TypeAdapter(tuple[RoutingEdge, ...])


def _dependencies(
    snapshot: AgentRunConfigSnapshot | None,
) -> dict[str, set[str]] | None:
    if snapshot is None:
        return None
    try:
        workers = _WORKERS.validate_python(snapshot.configuration["workers"])
        edges = _EDGES.validate_python(snapshot.configuration["edges"])
    except (KeyError, TypeError, ValidationError):
        return None
    return dependencies_from_edges((worker.worker_id for worker in workers), edges)


class TrajectoryRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def for_attempt(
        self,
        attempt_id: str,
        *,
        organization_id: UUID | str | None,
        audit_is_durable: bool = False,
    ) -> TrajectoryView | None:
        views = await self._views(
            AgentTaskAttempt.attempt_id == attempt_id,
            normalize_organization_id(organization_id),
            audit_is_durable,
        )
        return views[0] if views else None

    async def for_run(
        self,
        run_id: str,
        *,
        organization_id: UUID | str | None,
        audit_is_durable: bool = False,
    ) -> list[TrajectoryView]:
        return await self._views(
            AgentTaskAttempt.run_id == run_id,
            normalize_organization_id(organization_id),
            audit_is_durable,
        )

    async def _views(
        self, parent_filter: ColumnElement[bool], owner: UUID, recorded: bool
    ) -> list[TrajectoryView]:
        parents = (
            await self.session.execute(
                select(AgentTaskAttempt.run_id, AgentTaskAttempt.attempt_id)
                .where(parent_filter, AgentTaskAttempt.organization_id == owner)
                .order_by(
                    AgentTaskAttempt.task_id,
                    AgentTaskAttempt.ordinal,
                    AgentTaskAttempt.attempt_id,
                )
            )
        ).all()
        if not parents:
            return []
        run_id = parents[0].run_id
        groups: dict[str, list[ToolInvocation]] = {p.attempt_id: [] for p in parents}
        rows = (
            await self.session.scalars(
                select(AgentToolInvocation).where(
                    AgentToolInvocation.organization_id == owner,
                    AgentToolInvocation.run_id == run_id,
                    AgentToolInvocation.attempt_id.in_(groups.keys()),
                )
            )
        ).all()
        order: dict[str, OrderedEvent] = {}
        deps = None
        if rows:
            for row in rows:
                groups[row.attempt_id].append(invocation_from_row(row))
            order = await self._order(
                run_id, owner, [row.tool_invocation_id for row in rows]
            )
            snapshot = await RunConfigSnapshotRepository(self.session).get_by_run(
                run_id, organization_id=owner
            )
            deps = _dependencies(snapshot)
        return [
            build_trajectory(
                run_id=run_id,
                attempt_id=key,
                recorded=recorded,
                invocations=invocations,
                order=order,
                worker_dependencies=deps,
            )
            for key, invocations in groups.items()
        ]

    async def _order(
        self, run_id: str, owner: UUID, ids: Sequence[str]
    ) -> dict[str, OrderedEvent]:
        rows = await self.session.execute(
            select(
                AgentRunEvent.sequence,
                AgentRunEvent.aggregate_id,
                AgentRunEvent.event_type,
                AgentRunEvent.payload,
            )
            .where(
                AgentRunEvent.organization_id == owner,
                AgentRunEvent.run_id == run_id,
                AgentRunEvent.aggregate_type == TOOL_INVOCATION_AGGREGATE,
                AgentRunEvent.aggregate_id.in_(ids),
                AgentRunEvent.event_type.in_((EVENT_REQUESTED, EVENT_COMPLETED)),
            )
            .order_by(AgentRunEvent.sequence)
        )
        return order_from_positioned_events(
            (seq, key, kind, payload.get("worker_scope"))
            for seq, key, kind, payload in rows
        )
