"""Run registered evaluators for succeeded runs and explicit evaluation requests.

The relay connects as the maintenance role, which has no policy on
``agent_evaluation_results``. Everything the evaluators read or write therefore
goes through a tenant-scoped application session for the run's own
organization, so a delivery can never touch another tenant's rows.

A failure here surfaces as a failed delivery (backoff, then dead letter). It
cannot affect the run: the run, its events and its report were committed before
this row was ever claimed, and nothing here writes to them.
"""

import uuid
from collections.abc import Callable, Sequence
from contextlib import AbstractAsyncContextManager

from sqlalchemy.ext.asyncio import AsyncSession
from structlog import get_logger

from src.core.evaluation.dispatcher import EvaluationDispatcher, RecordedHook
from src.core.evaluation.events import (
    _NAMESPACE,
    EVALUATION_REQUESTED_EVENT,
    EVALUATION_TRIGGER_EVENT,
)
from src.core.evaluation.registry import EvaluatorRegistry
from src.models.db.run_event import AgentRunEventOutbox
from src.models.db.session import tenant_session
from src.repositories.artifact_repository import ArtifactRepository
from src.repositories.evaluation_result_repository import EvaluationResultRepository

logger = get_logger()

# Mirrors the kind ``DirectExecutionService`` stores its final report under.
_REPORT_KIND = "research_report"


class EvaluationOutboxHandler:
    def __init__(
        self,
        *,
        session_factory: Callable[[], AsyncSession],
        registry: EvaluatorRegistry,
        recorded_hooks: Sequence[RecordedHook] = (),
    ) -> None:
        self._session_factory = session_factory
        self._registry = registry
        self.recorded_hooks = recorded_hooks

    async def __call__(self, row: AgentRunEventOutbox) -> bool:
        envelope = row.payload or {}
        event_type = envelope.get("event_type")
        trigger = EVALUATION_TRIGGER_EVENT
        evaluator_ids = None
        request_id = None
        if event_type == EVALUATION_REQUESTED_EVENT:
            payload = envelope["payload"]
            trigger = payload["trigger"]
            # A legacy event can have lost its raw trigger to redaction.
            # Its immutable event ID still identifies that particular pass.
            request_id = payload.get("request_id") or str(
                uuid.uuid5(_NAMESPACE, row.event_id)
            )
            evaluator_ids = payload.get("evaluator_ids")
        elif event_type != EVALUATION_TRIGGER_EVENT:
            return True
        if row.organization_id is None:
            return False
        organization = row.organization_id

        def scoped() -> AbstractAsyncContextManager[AsyncSession]:
            return tenant_session(self._session_factory, organization)

        async with tenant_session(self._session_factory, organization) as session:
            artifacts = await ArtifactRepository(session).list_artifacts_for_run(
                row.run_id, organization_id=organization
            )
        reports = [a for a in artifacts if a.kind == _REPORT_KIND]
        dispatcher = EvaluationDispatcher(
            session_factory=scoped,
            registry=self._registry,
            recorded_hooks=self.recorded_hooks,
        )
        await dispatcher.evaluate_run(
            run_id=row.run_id,
            organization_id=organization,
            trigger=trigger,
            evaluator_ids=evaluator_ids,
            request_id=request_id,
            artifact_id=reports[-1].artifact_id if reports else None,
        )
        # The dispatcher records an evaluator failure as an ``error`` row rather
        # than raising, so delivery succeeds only once every evaluator has a
        # non-error row; otherwise the relay retries, then dead-letters.
        async with tenant_session(self._session_factory, organization) as session:
            done = await EvaluationResultRepository(session).completed_evaluators(
                row.run_id,
                organization_id=organization,
                trigger=trigger,
                request_id=request_id,
            )
        return all(
            (e.evaluator_id, e.evaluator_version) in done
            for e in self._registry.evaluators()
            if evaluator_ids is None or e.evaluator_id in evaluator_ids
        )
