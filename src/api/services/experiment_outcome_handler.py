"""Outbox handler recording online A/B experiment outcomes on terminal runs.

Each terminal run event that carried an experiment assignment at admission
enqueues an ``experiment_outcome`` outbox row. This handler waits for any
sibling ``evaluation`` outbox row to settle (falling back to ``not_attempted``
on its final delivery attempt rather than dead-lettering), reads the durable
run outcome, P10-A evaluation verdict, and P04 journal spend inside a
tenant-scoped session, persists the idempotent ``ExperimentResult`` row, and
records a measured ``ExperimentAnalysis`` summary.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src.api.services.adaptive_outcome_outbox_handler import summarize_journal_cost
from src.api.services.workflow_catalog import ExecutableWorkflowCatalog
from src.core.contracts import RunStatus
from src.core.evaluation.events import (
    EVALUATION_DESTINATION,
    EVALUATION_TRIGGER_EVENT,
    TERMINAL_RUN_EVENTS,
)
from src.models.db.model_call_reservation import ModelCallReservation
from src.models.db.run_event import AgentRunEventOutbox, EventDeliveryStatus
from src.models.db.run_lifecycle import AgentRun
from src.models.db.session import tenant_session
from src.repositories.experiment_repository import ExperimentRepository
from src.repositories.run_config_snapshot_repository import RunConfigSnapshotRepository

_TERMINAL_RUN_STATUSES = frozenset(
    {
        RunStatus.SUCCEEDED.value,
        RunStatus.FAILED.value,
        RunStatus.CANCELLED.value,
    }
)
_EVENT_TO_STATUS = {
    "run.succeeded": RunStatus.SUCCEEDED.value,
    "run.failed": RunStatus.FAILED.value,
    "run.budget_exceeded": RunStatus.FAILED.value,
    "run.cancelled": RunStatus.CANCELLED.value,
    "run.interrupted": RunStatus.FAILED.value,
}


def _latency_ms(run_row: AgentRun) -> int | None:
    if run_row.completed_at is None:
        return None
    anchor = run_row.started_at or run_row.created_at
    if anchor is None:
        return None
    return max(0, int((run_row.completed_at - anchor).total_seconds() * 1000))


class ExperimentOutcomeOutboxHandler:
    """Persist terminal run outcomes for experiment-assigned runs."""

    def __init__(
        self,
        *,
        session_factory: Callable[[], AsyncSession],
        catalog: ExecutableWorkflowCatalog | None = None,
        max_attempts: int = 10,
    ) -> None:
        self._session_factory = session_factory
        self._catalog = catalog
        self._max_attempts = max_attempts

    async def __call__(self, row: AgentRunEventOutbox) -> bool:
        envelope = row.payload or {}
        event_type = envelope.get("event_type")
        if event_type not in TERMINAL_RUN_EVENTS:
            return True
        if row.organization_id is None:
            return False

        organization = row.organization_id
        event_payload = envelope.get("payload") or {}
        fixture_mode = (
            isinstance(event_payload, dict)
            and event_payload.get("fixture_mode") is True
        )

        async with tenant_session(self._session_factory, organization) as session:
            if event_type == EVALUATION_TRIGGER_EVENT:
                eval_settled = await self._evaluation_settled(
                    session, event_id=row.event_id, organization_id=organization
                )
                if not eval_settled and (row.attempts or 0) < self._max_attempts:
                    return False

            snapshot = await RunConfigSnapshotRepository(session).get_by_run(
                row.run_id, organization_id=organization
            )
            config = snapshot.configuration if snapshot is not None else {}
            assignment = (
                config.get("experiment_assignment")
                if isinstance(config, dict)
                else None
            )
            if not isinstance(assignment, dict):
                return True

            experiment_id_raw = assignment.get("experiment_id")
            variant_id_raw = assignment.get("variant_id")
            assignment_id_raw = assignment.get("assignment_id")
            if not experiment_id_raw or not variant_id_raw:
                return True

            run_row = (
                await session.execute(
                    select(AgentRun).where(
                        AgentRun.run_id == row.run_id,
                        AgentRun.organization_id == organization,
                    )
                )
            ).scalar_one_or_none()
            if run_row is None:
                return False

            reservations = list(
                (
                    await session.execute(
                        select(ModelCallReservation).where(
                            ModelCallReservation.organization_id == organization,
                            ModelCallReservation.owner_kind == "research_run",
                            ModelCallReservation.owner_id == row.run_id,
                        )
                    )
                )
                .scalars()
                .all()
            )
            measured_cost, cost_availability = summarize_journal_cost(reservations)
            execution_status = (
                run_row.status
                if run_row.status in _TERMINAL_RUN_STATUSES
                else _EVENT_TO_STATUS[event_type]
            )

            experiment_id = uuid.UUID(str(experiment_id_raw))
            variant_id = uuid.UUID(str(variant_id_raw))
            assignment_id = (
                uuid.UUID(str(assignment_id_raw)) if assignment_id_raw else None
            )

            repo = ExperimentRepository(session, catalog=self._catalog)
            await repo.record_outcome(
                experiment_id=experiment_id,
                variant_id=variant_id,
                assignment_id=assignment_id,
                organization_id=organization,
                run_id=row.run_id,
                execution_status=execution_status,
                latency_ms=_latency_ms(run_row),
                cost_usd=measured_cost,
                cost_availability=cost_availability.value,
                fixture_mode=fixture_mode,
            )
            await repo.record_analysis(
                experiment_id=experiment_id,
                organization_id=organization,
                analysis_type="interim",
            )
            await session.commit()
        return True

    async def _evaluation_settled(
        self, session: AsyncSession, *, event_id: str, organization_id: Any
    ) -> bool:
        """True once any sibling evaluation outbox row finished or exhausted retries."""
        eval_row = (
            await session.execute(
                select(AgentRunEventOutbox).where(
                    AgentRunEventOutbox.event_id == event_id,
                    AgentRunEventOutbox.destination == EVALUATION_DESTINATION,
                    AgentRunEventOutbox.organization_id == organization_id,
                )
            )
        ).scalar_one_or_none()
        if eval_row is None:
            return True
        if eval_row.status == EventDeliveryStatus.DELIVERED.value:
            return True
        return eval_row.status == EventDeliveryStatus.FAILED.value and (
            "dead-lettered" in (eval_row.last_error or "")
            or (eval_row.attempts or 0) >= self._max_attempts
        )


__all__ = ["ExperimentOutcomeOutboxHandler"]
