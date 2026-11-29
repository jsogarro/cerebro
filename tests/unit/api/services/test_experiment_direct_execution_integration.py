"""Integration tests for online A/B assignment in DirectExecutionService and outbox outcomes."""

from __future__ import annotations

import asyncio
import dataclasses
import tempfile
import uuid
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from src.agents.models import AgentResult
from src.ai_brain.integration.execution_plan_topology import (
    PlanExecutionResult,
    WorkerOutcome,
    WorkerOutcomeStatus,
)
from src.api.services.direct_execution_service import DirectExecutionService
from src.api.services.execution_authority_resolver import (
    MappingExecutionAuthorityResolver,
)
from src.api.services.experiment_outcome_handler import ExperimentOutcomeOutboxHandler
from src.api.services.outbox_relay import OutboxRelay
from src.api.services.workflow_catalog import (
    DEFAULT_RESEARCH_WORKFLOW_ID,
    DEFAULT_RESEARCH_WORKFLOW_VERSION,
    TEST_VERIFIED_SYNTHESIS_WORKFLOW_ID,
    get_test_workflow_catalog,
)
from src.core.contracts import (
    EvaluationResult,
    EvaluationStatus,
    ExecutionBudget,
    FallbackMode,
    ProviderModelPolicy,
    ProviderModelRoute,
    WorkerAssignment,
)
from src.core.evaluation.events import (
    EVALUATION_DESTINATION,
    EVALUATION_TRIGGER_EVENT,
    EXPERIMENT_OUTCOME_DESTINATION,
)
from src.models.db.artifact import AgentArtifact
from src.models.db.base import Base
from src.models.db.capability import AgentCapabilityGrant
from src.models.db.claim_support import AgentClaimSupport
from src.models.db.evaluation_result import AgentEvaluationResult
from src.models.db.evidence import AgentEvidence
from src.models.db.experiment import (
    Experiment,
    ExperimentAnalysis,
    ExperimentAssignment,
    ExperimentResult,
    ExperimentStatus,
    ExperimentType,
    ExperimentVariant,
)
from src.models.db.model_call_reservation import ModelCallReservation
from src.models.db.run_config_snapshot import AgentRunConfigSnapshot
from src.models.db.run_event import (
    AgentRunEvent,
    AgentRunEventOutbox,
    EventDeliveryStatus,
)
from src.models.db.run_lifecycle import AgentRun, AgentRunTask, AgentTaskAttempt
from src.models.execution_authority import (
    ExecutionAuthorityBinding,
    ExecutionAuthorityReference,
)
from src.models.research_project import ResearchProject, ResearchQuery
from src.repositories.evaluation_result_repository import EvaluationResultRepository
from src.repositories.experiment_repository import (
    ExperimentRepository,
    ExperimentVariantSpec,
)
from src.repositories.run_config_snapshot_repository import RunConfigSnapshotRepository
from tests.integration.crash_fixtures import _RoutingDecisionStub

ORG_A = uuid.UUID("00000000-0000-0000-0000-0000000000aa")
ORG_B = uuid.UUID("00000000-0000-0000-0000-0000000000bb")
NOW = datetime(2026, 11, 28, 13, 0, tzinfo=UTC)


@asynccontextmanager
async def _sqlite_factory():
    with tempfile.TemporaryDirectory() as tmpdir:
        db_file = Path(tmpdir) / "experiment_ab.db"
        engine = create_async_engine(f"sqlite+aiosqlite:///{db_file}")
        tables = [
            Base.metadata.tables[t.__tablename__]
            for t in (
                AgentRun,
                AgentRunTask,
                AgentTaskAttempt,
                AgentRunConfigSnapshot,
                AgentRunEvent,
                AgentRunEventOutbox,
                AgentCapabilityGrant,
                AgentArtifact,
                AgentEvidence,
                AgentClaimSupport,
                AgentEvaluationResult,
                ModelCallReservation,
                Experiment,
                ExperimentVariant,
                ExperimentAssignment,
                ExperimentResult,
                ExperimentAnalysis,
            )
        ]
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all, tables=tables)
        try:
            yield async_sessionmaker(
                engine, class_=AsyncSession, expire_on_commit=False
            )
        finally:
            await engine.dispose()


def _make_binding(
    *,
    run_id: str,
    organization_id: uuid.UUID,
    requested_by: str,
    workflow_id: str = DEFAULT_RESEARCH_WORKFLOW_ID,
    workflow_version: str = DEFAULT_RESEARCH_WORKFLOW_VERSION,
) -> ExecutionAuthorityBinding:
    now = datetime.now(UTC)
    raw = ExecutionAuthorityBinding.create_for_test(
        authority_id=f"auth-{run_id}",
        authority_version="1",
        run_id=run_id,
        workflow_definition_id=workflow_id,
        routing_policy_id="research.single-worker.policy",
        strategy="balanced",
        collaboration_mode="hierarchical",
        domains=("research",),
        supervisor_id="supervisor-1",
        supervisor_type="research",
        workers=(
            WorkerAssignment(
                worker_id="worker-1",
                worker_type="literature",
                objective="Answer the research question",
                output_schema={"type": "object"},
                permission_scopes=(),
                tool_allowlist=(),
            ),
        ),
        edges=(),
        provider_model_policy=ProviderModelPolicy(
            primary=ProviderModelRoute(provider="gemini", model="gemini-2.5-pro"),
            fallback_mode=FallbackMode.FAIL_CLOSED,
            fallbacks=(),
            provider_allowlist=("gemini",),
            model_allowlist=("gemini-2.5-pro",),
        ),
        budget=ExecutionBudget(
            max_cost_usd=Decimal("1.00"),
            max_total_tokens=20_000,
            max_tool_invocations=5,
            max_parallel_tasks=1,
            max_attempts_per_task=1,
            task_timeout_seconds=60,
        ),
        stop_conditions=("complete",),
        evaluator_requirements=(),
        deadline=now + timedelta(minutes=5),
        compiled_at=now,
    )
    return dataclasses.replace(
        raw,
        run=raw.run.model_copy(
            update={
                "tenant_id": str(organization_id),
                "idempotency_key": f"idem-{run_id}",
                "requested_by": requested_by,
                "workflow_definition_version": workflow_version,
            }
        ),
    )


def _build_des(
    factory: async_sessionmaker[AsyncSession],
    bindings: dict[tuple[str, str], ExecutionAuthorityBinding],
    *,
    succeed: bool = True,
) -> DirectExecutionService:
    router = AsyncMock()
    router.route = AsyncMock(return_value=_RoutingDecisionStub())

    bridge = AsyncMock()
    bridge.admit_execution_plan = lambda _plan: None
    if succeed:
        bridge.execute_execution_plan = AsyncMock(
            return_value=PlanExecutionResult(
                worker_results={
                    "worker-1": AgentResult(
                        task_id="t-1",
                        status="success",
                        output={"summary": "grounded result"},
                        confidence=0.9,
                        execution_time=0.1,
                    )
                },
                outcomes={
                    "worker-1": WorkerOutcome(
                        worker_id="worker-1",
                        status=WorkerOutcomeStatus.SUCCESS,
                    )
                },
            )
        )
    else:
        bridge.execute_execution_plan = AsyncMock(
            return_value=PlanExecutionResult(
                worker_results={
                    "worker-1": AgentResult(
                        task_id="t-1",
                        status="failed",
                        output={},
                        confidence=0.0,
                        execution_time=0.1,
                        error="worker failed",
                    )
                },
                outcomes={
                    "worker-1": WorkerOutcome(
                        worker_id="worker-1",
                        status=WorkerOutcomeStatus.FAILED,
                        code="WORKER_FAILED",
                        reason="worker failed",
                    )
                },
            )
        )

    return DirectExecutionService(
        masr_router=router,
        supervisor_bridge=bridge,
        session_factory=factory,
        execution_authority_resolver=MappingExecutionAuthorityResolver(bindings),
        workflow_catalog=get_test_workflow_catalog(),
    )


async def _wait_for_terminal(
    service: DirectExecutionService,
    execution_id: str,
    organization_id: uuid.UUID,
) -> Any:
    for _ in range(100):
        st = await service.get_execution_status(
            execution_id, organization_id=str(organization_id)
        )
        if st is not None and st.status in {"completed", "failed", "cancelled"}:
            return st
        await asyncio.sleep(0.02)
    raise AssertionError("execution did not reach a terminal state")


class _StubPublisher:
    async def publish_run_event(self, **_: Any) -> bool:
        return True


@pytest.mark.asyncio
async def test_des_is_dark_when_no_active_experiment_exists() -> None:
    binding = _make_binding(
        run_id="run-dark-1",
        organization_id=ORG_A,
        requested_by="subject-dark",
    )
    project = ResearchProject(
        title="Dark mode check",
        query=ResearchQuery(text="How does dark A/B behave?", domains=["research"]),
        user_id="subject-dark",
    )

    async with _sqlite_factory() as factory:
        service = _build_des(
            factory, {(binding.authority_id, binding.authority_version): binding}
        )
        try:
            exec_id = await service.start_research_execution(
                project,
                authority_reference=ExecutionAuthorityReference(
                    authority_id=binding.authority_id,
                    authority_version=binding.authority_version,
                ),
                organization_id=str(ORG_A),
            )
            status = await _wait_for_terminal(service, exec_id, ORG_A)
        finally:
            await service.close()

        assert status.status == "completed"
        assert status.experiment_assignment is None

        async with factory() as session:
            snapshot = await RunConfigSnapshotRepository(session).get_by_run(
                "run-dark-1", organization_id=ORG_A
            )
            assert snapshot is not None
            assert "experiment_assignment" not in snapshot.configuration

            exp_outbox = (
                (
                    await session.execute(
                        select(AgentRunEventOutbox).where(
                            AgentRunEventOutbox.destination
                            == EXPERIMENT_OUTCOME_DESTINATION
                        )
                    )
                )
                .scalars()
                .all()
            )
            assert exp_outbox == []

            assignments = (
                (await session.execute(select(ExperimentAssignment))).scalars().all()
            )
            results = (await session.execute(select(ExperimentResult))).scalars().all()
            assert assignments == []
            assert results == []


@pytest.mark.asyncio
async def test_des_records_sticky_assignment_and_terminal_outcome_with_tenant_isolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.core.config import settings

    monkeypatch.setattr(settings, "EVALUATION_DISPATCH_ENABLED", False)
    catalog = get_test_workflow_catalog()

    binding_a1 = _make_binding(
        run_id="run-ab-a1",
        organization_id=ORG_A,
        requested_by="subject-sticky",
    )
    binding_a2 = _make_binding(
        run_id="run-ab-a2",
        organization_id=ORG_A,
        requested_by="subject-sticky",
    )
    binding_b1 = _make_binding(
        run_id="run-ab-b1",
        organization_id=ORG_B,
        requested_by="subject-sticky",
    )
    project_a = ResearchProject(
        title="Org A run",
        query=ResearchQuery(text="Compare workflow arms", domains=["research"]),
        user_id="subject-sticky",
    )
    project_b = ResearchProject(
        title="Org B run",
        query=ResearchQuery(text="Org B isolated run", domains=["research"]),
        user_id="subject-sticky",
    )

    async with _sqlite_factory() as factory:
        async with factory() as session:
            exp_repo = ExperimentRepository(session, catalog=catalog)
            exp_a = await exp_repo.create_experiment(
                organization_id=ORG_A,
                name="org-a-live-ab",
                experiment_type=ExperimentType.ROUTING,
                variants=[
                    ExperimentVariantSpec(
                        name="control",
                        workflow_id=DEFAULT_RESEARCH_WORKFLOW_ID,
                        workflow_version=DEFAULT_RESEARCH_WORKFLOW_VERSION,
                        allocation_percentage=50.0,
                        is_control=True,
                    ),
                    ExperimentVariantSpec(
                        name="treatment",
                        workflow_id=TEST_VERIFIED_SYNTHESIS_WORKFLOW_ID,
                        workflow_version="2",
                        allocation_percentage=50.0,
                        is_control=False,
                    ),
                ],
                target_workflow_id=DEFAULT_RESEARCH_WORKFLOW_ID,
                status=ExperimentStatus.RUNNING,
            )
            await session.commit()

        bindings = {
            (b.authority_id, b.authority_version): b
            for b in (binding_a1, binding_a2, binding_b1)
        }
        service = _build_des(factory, bindings)
        try:
            exec_a1 = await service.start_research_execution(
                project_a,
                authority_reference=ExecutionAuthorityReference(
                    authority_id=binding_a1.authority_id,
                    authority_version=binding_a1.authority_version,
                ),
                organization_id=str(ORG_A),
            )
            status_a1 = await _wait_for_terminal(service, exec_a1, ORG_A)

            exec_a2 = await service.start_research_execution(
                project_a,
                authority_reference=ExecutionAuthorityReference(
                    authority_id=binding_a2.authority_id,
                    authority_version=binding_a2.authority_version,
                ),
                organization_id=str(ORG_A),
            )
            status_a2 = await _wait_for_terminal(service, exec_a2, ORG_A)

            exec_b1 = await service.start_research_execution(
                project_b,
                authority_reference=ExecutionAuthorityReference(
                    authority_id=binding_b1.authority_id,
                    authority_version=binding_b1.authority_version,
                ),
                organization_id=str(ORG_B),
            )
            status_b1 = await _wait_for_terminal(service, exec_b1, ORG_B)
        finally:
            await service.close()

        # Sticky arm for same subject across two runs in Org A.
        assert status_a1.experiment_assignment is not None
        assert status_a2.experiment_assignment is not None
        assert status_a1.experiment_assignment["experiment_id"] == str(exp_a.id)
        assert (
            status_a1.experiment_assignment["variant_id"]
            == status_a2.experiment_assignment["variant_id"]
        )
        # Org B has no active experiment -> completely isolated and dark.
        assert status_b1.experiment_assignment is None

        # Attach a P10-A evaluation row ONLY to run-ab-a1 (and leave run-ab-a2
        # without any evaluation row so it must record explicit not_attempted).
        async with factory() as session:
            await EvaluationResultRepository(session).append_evaluation(
                EvaluationResult(
                    evaluation_result_id="eval-ab-a1",
                    run_id="run-ab-a1",
                    evaluator_id="claims.coverage",
                    evaluator_version="1.0.0",
                    dimension="claims.coverage",
                    status=EvaluationStatus.PASSED,
                    deterministic=True,
                    score=0.92,
                    trigger=EVALUATION_TRIGGER_EVENT,
                    completed_at=NOW,
                ),
                organization_id=ORG_A,
            )
            session.add(
                ModelCallReservation(
                    organization_id=ORG_A,
                    call_id="call-ab-a1",
                    owner_kind="research_run",
                    owner_id="run-ab-a1",
                    price_digest="a" * 64,
                    reserved_tokens=100,
                    reserved_cost_usd=Decimal("0.05"),
                    dispatch_state="may_have_sent",
                    settlement_state="settled_known",
                    actual_tokens=80,
                    actual_cost_usd=Decimal("0.031"),
                    settled_at=NOW,
                )
            )
            await session.commit()

        handler = ExperimentOutcomeOutboxHandler(
            session_factory=factory,
            catalog=catalog,
        )
        relay = OutboxRelay(
            session_factory=factory,
            event_publisher=_StubPublisher(),  # type: ignore[arg-type]
            handlers={EXPERIMENT_OUTCOME_DESTINATION: handler},
        )
        await relay.run_once()

        async with factory() as session:
            rows = (
                (
                    await session.execute(
                        select(ExperimentResult).where(
                            ExperimentResult.experiment_id == exp_a.id
                        )
                    )
                )
                .scalars()
                .all()
            )
            by_run = {row.metadata_["run_id"]: row for row in rows}
            assert set(by_run) == {"run-ab-a1", "run-ab-a2"}

            r1 = by_run["run-ab-a1"]
            assert r1.metadata_["evaluation_status"] == "passed"
            assert r1.metadata_["quality_score"] == pytest.approx(0.92)
            assert r1.metadata_["cost_usd"] == pytest.approx(0.031)
            assert r1.metadata_["cost_availability"] == "measured"

            r2 = by_run["run-ab-a2"]
            assert r2.metadata_["evaluation_status"] == "not_attempted"
            assert r2.metadata_["quality_score"] is None
            assert r2.metadata_["cost_usd"] is None
            assert r2.metadata_["cost_availability"] == "unavailable"

            analyses = (
                (
                    await session.execute(
                        select(ExperimentAnalysis).where(
                            ExperimentAnalysis.experiment_id == exp_a.id
                        )
                    )
                )
                .scalars()
                .all()
            )
            assert len(analyses) >= 1
            latest = analyses[-1]
            variant_name = status_a1.experiment_assignment["variant_name"]
            assert latest.results["sample_sizes"][variant_name] == 2
            assert latest.results["not_attempted_counts"][variant_name] == 1
            assert latest.confidence_score is None


@pytest.mark.asyncio
async def test_experiment_handler_defers_while_eval_pending_then_falls_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.core.config import settings

    monkeypatch.setattr(settings, "EVALUATION_DISPATCH_ENABLED", False)
    catalog = get_test_workflow_catalog()
    binding = _make_binding(
        run_id="run-defer-1",
        organization_id=ORG_A,
        requested_by="subject-defer",
    )
    project = ResearchProject(
        title="Eval deferral check",
        query=ResearchQuery(text="Wait for eval settlement", domains=["research"]),
        user_id="subject-defer",
    )

    async with _sqlite_factory() as factory:
        async with factory() as session:
            exp = await ExperimentRepository(
                session, catalog=catalog
            ).create_experiment(
                organization_id=ORG_A,
                name="defer-exp",
                experiment_type=ExperimentType.ROUTING,
                variants=[
                    ExperimentVariantSpec(
                        name="control",
                        workflow_id=DEFAULT_RESEARCH_WORKFLOW_ID,
                        workflow_version=DEFAULT_RESEARCH_WORKFLOW_VERSION,
                        allocation_percentage=100.0,
                        is_control=True,
                    )
                ],
                target_workflow_id=DEFAULT_RESEARCH_WORKFLOW_ID,
                status=ExperimentStatus.RUNNING,
            )
            await session.commit()

        service = _build_des(
            factory, {(binding.authority_id, binding.authority_version): binding}
        )
        try:
            exec_id = await service.start_research_execution(
                project,
                authority_reference=ExecutionAuthorityReference(
                    authority_id=binding.authority_id,
                    authority_version=binding.authority_version,
                ),
                organization_id=str(ORG_A),
            )
            await _wait_for_terminal(service, exec_id, ORG_A)
        finally:
            await service.close()

        # Insert an unsettled sibling evaluation outbox row for the succeeded event.
        async with factory() as session:
            exp_row = (
                await session.execute(
                    select(AgentRunEventOutbox).where(
                        AgentRunEventOutbox.run_id == "run-defer-1",
                        AgentRunEventOutbox.destination
                        == EXPERIMENT_OUTCOME_DESTINATION,
                    )
                )
            ).scalar_one()
            session.add(
                AgentRunEventOutbox(
                    event_id=exp_row.event_id,
                    run_id="run-defer-1",
                    organization_id=ORG_A,
                    destination=EVALUATION_DESTINATION,
                    idempotency_key=f"{EVALUATION_DESTINATION}:{exp_row.event_id}",
                    payload=exp_row.payload,
                    status=EventDeliveryStatus.PENDING.value,
                    available_at=datetime.now(UTC) + timedelta(minutes=5),
                )
            )
            await session.commit()

        handler = ExperimentOutcomeOutboxHandler(
            session_factory=factory,
            catalog=catalog,
            max_attempts=2,
        )
        relay = OutboxRelay(
            session_factory=factory,
            event_publisher=_StubPublisher(),  # type: ignore[arg-type]
            max_attempts=2,
            handlers={EXPERIMENT_OUTCOME_DESTINATION: handler},
        )

        # Attempt 1 defers because evaluation has not settled yet.
        await relay.run_once()
        async with factory() as session:
            assert (
                await session.execute(
                    select(ExperimentResult).where(
                        ExperimentResult.experiment_id == exp.id
                    )
                )
            ).scalars().all() == []
            await session.execute(
                update(AgentRunEventOutbox)
                .where(
                    AgentRunEventOutbox.destination == EXPERIMENT_OUTCOME_DESTINATION
                )
                .values(available_at=datetime.now(UTC) - timedelta(seconds=1))
            )
            await session.commit()

        # Final attempt falls back to explicit not_attempted instead of dead-lettering.
        await relay.run_once()
        async with factory() as session:
            result_row = (
                await session.execute(
                    select(ExperimentResult).where(
                        ExperimentResult.experiment_id == exp.id
                    )
                )
            ).scalar_one()
            assert result_row.metadata_["evaluation_status"] == "not_attempted"
            assert result_row.metadata_["quality_score"] is None


@pytest.mark.asyncio
async def test_handler_final_attempt_ignores_partial_passed_eval_when_unsettled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.core.config import settings

    monkeypatch.setattr(settings, "EVALUATION_DISPATCH_ENABLED", False)
    catalog = get_test_workflow_catalog()
    binding = _make_binding(
        run_id="run-partial-eval-1",
        organization_id=ORG_A,
        requested_by="subject-partial",
    )
    project = ResearchProject(
        title="Partial eval check",
        query=ResearchQuery(text="Partial evaluator committed", domains=["research"]),
        user_id="subject-partial",
    )

    async with _sqlite_factory() as factory:
        async with factory() as session:
            exp = await ExperimentRepository(
                session, catalog=catalog
            ).create_experiment(
                organization_id=ORG_A,
                name="partial-eval-exp",
                experiment_type=ExperimentType.ROUTING,
                variants=[
                    ExperimentVariantSpec(
                        name="control",
                        workflow_id=DEFAULT_RESEARCH_WORKFLOW_ID,
                        workflow_version=DEFAULT_RESEARCH_WORKFLOW_VERSION,
                        allocation_percentage=100.0,
                        is_control=True,
                    )
                ],
                target_workflow_id=DEFAULT_RESEARCH_WORKFLOW_ID,
                status=ExperimentStatus.RUNNING,
            )
            await session.commit()

        service = _build_des(
            factory, {(binding.authority_id, binding.authority_version): binding}
        )
        try:
            exec_id = await service.start_research_execution(
                project,
                authority_reference=ExecutionAuthorityReference(
                    authority_id=binding.authority_id,
                    authority_version=binding.authority_version,
                ),
                organization_id=str(ORG_A),
            )
            await _wait_for_terminal(service, exec_id, ORG_A)
        finally:
            await service.close()

        # Evaluator 1 committed a `passed` row, while sibling `evaluation` outbox
        # remains unsettled (e.g., evaluator 2 errored and is still retrying).
        async with factory() as session:
            await EvaluationResultRepository(session).append_evaluation(
                EvaluationResult(
                    evaluation_result_id="eval-partial-pass-1",
                    run_id="run-partial-eval-1",
                    evaluator_id="claims.coverage",
                    evaluator_version="1.0.0",
                    dimension="claims.coverage",
                    status=EvaluationStatus.PASSED,
                    deterministic=True,
                    score=1.0,
                    trigger=EVALUATION_TRIGGER_EVENT,
                    completed_at=NOW,
                ),
                organization_id=ORG_A,
            )
            exp_row = (
                await session.execute(
                    select(AgentRunEventOutbox).where(
                        AgentRunEventOutbox.run_id == "run-partial-eval-1",
                        AgentRunEventOutbox.destination
                        == EXPERIMENT_OUTCOME_DESTINATION,
                    )
                )
            ).scalar_one()
            session.add(
                AgentRunEventOutbox(
                    event_id=exp_row.event_id,
                    run_id="run-partial-eval-1",
                    organization_id=ORG_A,
                    destination=EVALUATION_DESTINATION,
                    idempotency_key=f"{EVALUATION_DESTINATION}:{exp_row.event_id}",
                    payload=exp_row.payload,
                    status=EventDeliveryStatus.PENDING.value,
                    available_at=datetime.now(UTC) + timedelta(minutes=5),
                )
            )
            await session.commit()

        handler = ExperimentOutcomeOutboxHandler(
            session_factory=factory,
            catalog=catalog,
            max_attempts=2,
        )
        relay = OutboxRelay(
            session_factory=factory,
            event_publisher=_StubPublisher(),  # type: ignore[arg-type]
            max_attempts=2,
            handlers={EXPERIMENT_OUTCOME_DESTINATION: handler},
        )

        # Attempt 1 defers; attempt 2 reaches max_attempts while still unsettled.
        await relay.run_once()
        async with factory() as session:
            await session.execute(
                update(AgentRunEventOutbox)
                .where(
                    AgentRunEventOutbox.destination == EXPERIMENT_OUTCOME_DESTINATION
                )
                .values(available_at=datetime.now(UTC) - timedelta(seconds=1))
            )
            await session.commit()

        await relay.run_once()
        async with factory() as session:
            result_row = (
                await session.execute(
                    select(ExperimentResult).where(
                        ExperimentResult.experiment_id == exp.id
                    )
                )
            ).scalar_one()
            # Must NEVER record partial `passed` when evaluation has not settled.
            assert result_row.metadata_["evaluation_status"] == "not_attempted"
            assert result_row.metadata_["quality_score"] is None


@pytest.mark.asyncio
async def test_handler_handles_orphaned_experiment_and_skips_duplicate_analysis(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.core.config import settings
    from src.core.evaluation.events import ADAPTIVE_OUTCOME_DESTINATION

    monkeypatch.setattr(settings, "EVALUATION_DISPATCH_ENABLED", False)

    catalog = get_test_workflow_catalog()
    binding_ok = _make_binding(
        run_id="run-redeliver-1",
        organization_id=ORG_A,
        requested_by="subject-redeliver",
    )
    binding_orphan = _make_binding(
        run_id="run-orphan-1",
        organization_id=ORG_A,
        requested_by="subject-orphan",
    )
    project = ResearchProject(
        title="Redelivery and orphan check",
        query=ResearchQuery(text="Outbox resilience", domains=["research"]),
        user_id="subject-redeliver",
    )

    async with _sqlite_factory() as factory:
        async with factory() as session:
            exp = await ExperimentRepository(
                session, catalog=catalog
            ).create_experiment(
                organization_id=ORG_A,
                name="resilience-exp",
                experiment_type=ExperimentType.ROUTING,
                variants=[
                    ExperimentVariantSpec(
                        name="control",
                        workflow_id=DEFAULT_RESEARCH_WORKFLOW_ID,
                        workflow_version=DEFAULT_RESEARCH_WORKFLOW_VERSION,
                        allocation_percentage=100.0,
                        is_control=True,
                    )
                ],
                target_workflow_id=DEFAULT_RESEARCH_WORKFLOW_ID,
                status=ExperimentStatus.RUNNING,
            )
            await session.commit()

        bindings = {
            (b.authority_id, b.authority_version): b
            for b in (binding_ok, binding_orphan)
        }
        service = _build_des(factory, bindings)
        try:
            exec_ok = await service.start_research_execution(
                project,
                authority_reference=ExecutionAuthorityReference(
                    authority_id=binding_ok.authority_id,
                    authority_version=binding_ok.authority_version,
                ),
                organization_id=str(ORG_A),
            )
            await _wait_for_terminal(service, exec_ok, ORG_A)

            exec_orphan = await service.start_research_execution(
                project,
                authority_reference=ExecutionAuthorityReference(
                    authority_id=binding_orphan.authority_id,
                    authority_version=binding_orphan.authority_version,
                ),
                organization_id=str(ORG_A),
            )
            await _wait_for_terminal(service, exec_orphan, ORG_A)
        finally:
            await service.close()

        handler = ExperimentOutcomeOutboxHandler(
            session_factory=factory,
            catalog=catalog,
        )

        # Deliver run-redeliver-1 twice directly: second call must not add a second analysis.
        async with factory() as session:
            ok_outbox = (
                await session.execute(
                    select(AgentRunEventOutbox).where(
                        AgentRunEventOutbox.run_id == "run-redeliver-1",
                        AgentRunEventOutbox.destination
                        == EXPERIMENT_OUTCOME_DESTINATION,
                    )
                )
            ).scalar_one()
        assert await handler(ok_outbox) is True
        assert await handler(ok_outbox) is True

        async with factory() as session:
            analyses = (
                (
                    await session.execute(
                        select(ExperimentAnalysis).where(
                            ExperimentAnalysis.experiment_id == exp.id
                        )
                    )
                )
                .scalars()
                .all()
            )
            assert len(analyses) == 1

            # Soft-delete the experiment before relaying run-orphan-1 alongside adaptive_outcome.
            exp_row = (
                await session.execute(select(Experiment).where(Experiment.id == exp.id))
            ).scalar_one()
            exp_row.soft_delete()
            await session.commit()

        adaptive_seen: list[str] = []

        async def _stub_adaptive(outbox_row: AgentRunEventOutbox) -> bool:
            adaptive_seen.append(outbox_row.run_id)
            return True

        relay = OutboxRelay(
            session_factory=factory,
            event_publisher=_StubPublisher(),  # type: ignore[arg-type]
            handlers={
                EXPERIMENT_OUTCOME_DESTINATION: handler,
                ADAPTIVE_OUTCOME_DESTINATION: _stub_adaptive,
            },
        )
        # Must NOT raise or abort sibling adaptive_outcome rows in asyncio.gather.
        await relay.run_once()
        assert "run-orphan-1" in adaptive_seen


@pytest.mark.asyncio
async def test_handler_marks_workflow_launch_dry_run_as_fixture_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.core.config import settings

    monkeypatch.setattr(settings, "EVALUATION_DISPATCH_ENABLED", False)
    catalog = get_test_workflow_catalog()
    binding = _make_binding(
        run_id="run-dry-launch-1",
        organization_id=ORG_A,
        requested_by="subject-dry",
    )
    project = ResearchProject(
        title="Dry run launch check",
        query=ResearchQuery(text="Dry run isolation", domains=["research"]),
        user_id="subject-dry",
    )

    async with _sqlite_factory() as factory:
        async with factory() as session:
            exp = await ExperimentRepository(
                session, catalog=catalog
            ).create_experiment(
                organization_id=ORG_A,
                name="dry-run-exp",
                experiment_type=ExperimentType.ROUTING,
                variants=[
                    ExperimentVariantSpec(
                        name="control",
                        workflow_id=DEFAULT_RESEARCH_WORKFLOW_ID,
                        workflow_version=DEFAULT_RESEARCH_WORKFLOW_VERSION,
                        allocation_percentage=100.0,
                        is_control=True,
                    )
                ],
                target_workflow_id=DEFAULT_RESEARCH_WORKFLOW_ID,
                status=ExperimentStatus.RUNNING,
            )
            await session.commit()

        service = _build_des(
            factory, {(binding.authority_id, binding.authority_version): binding}
        )
        try:
            admitted = await service.admit_trusted_execution(
                project,
                binding,
                _RoutingDecisionStub(),
                snapshot_metadata={
                    "launch": {
                        "dry_run": True,
                        "workflow_id": DEFAULT_RESEARCH_WORKFLOW_ID,
                        "workflow_version": DEFAULT_RESEARCH_WORKFLOW_VERSION,
                    }
                },
                dispatch=True,
            )
            await _wait_for_terminal(service, admitted.execution_id, ORG_A)
        finally:
            await service.close()

        async with factory() as session:
            await EvaluationResultRepository(session).append_evaluation(
                EvaluationResult(
                    evaluation_result_id="eval-dry-1",
                    run_id="run-dry-launch-1",
                    evaluator_id="claims.coverage",
                    evaluator_version="1.0.0",
                    dimension="claims.coverage",
                    status=EvaluationStatus.PASSED,
                    deterministic=True,
                    score=1.0,
                    trigger=EVALUATION_TRIGGER_EVENT,
                    completed_at=NOW,
                ),
                organization_id=ORG_A,
            )
            await session.commit()

        handler = ExperimentOutcomeOutboxHandler(
            session_factory=factory,
            catalog=catalog,
        )
        relay = OutboxRelay(
            session_factory=factory,
            event_publisher=_StubPublisher(),  # type: ignore[arg-type]
            handlers={EXPERIMENT_OUTCOME_DESTINATION: handler},
        )
        await relay.run_once()

        async with factory() as session:
            result_row = (
                await session.execute(
                    select(ExperimentResult).where(
                        ExperimentResult.experiment_id == exp.id
                    )
                )
            ).scalar_one()
            assert result_row.metadata_["fixture_mode"] is True
            assert result_row.metadata_["evaluation_status"] == "not_attempted"
            assert result_row.metadata_["quality_score"] is None
