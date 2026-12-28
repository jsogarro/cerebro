"""Unit and SQLite-backed tests for WorkflowLaunchService, prompt pinning (G26),
caller-owned transactional admission, and async authority resolution."""

from __future__ import annotations

import asyncio
import dataclasses
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest
import pytest_asyncio
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from src.ai_brain.integration.execution_plan_topology import (
    ExecutionPlanTopologyExecutor,
    PlanExecutionResult,
    WorkerOutcome,
    WorkerOutcomeStatus,
)
from src.ai_brain.router.execution_plan_compiler import ExecutionPlanCompiler
from src.ai_brain.router.factory import settings_to_router_config
from src.ai_brain.router.masr import MASRouter
from src.ai_brain.router.routing_types import RoutingExecutionPolicy
from src.api.services.direct_execution_service import (
    DirectExecutionService,
    RunIdempotencyConflictError,
)
from src.api.services.execution_authority_resolver import (
    ExecutionAuthorityUnavailableError,
    PersistedExecutionAuthorityResolver,
)
from src.api.services.workflow_catalog import (
    DEFAULT_RESEARCH_WORKFLOW_ID,
    TEST_VERIFIED_SYNTHESIS_WORKFLOW_ID,
    ExecutableWorkflowCatalog,
    WorkflowCatalogError,
    default_workflow_entries,
)
from src.api.services.workflow_catalog import (
    test_only_workflow_entries as _test_only_workflow_entries,
)
from src.api.services.workflow_launch_service import (
    _STOCK_QUESTION_WORKFLOWS,
    BudgetHint,
    WorkflowIdempotencyConflictError,
    WorkflowLaunchRejectedError,
    WorkflowLaunchRequest,
    WorkflowLaunchService,
    WorkflowParentActiveError,
    WorkflowParentNotFoundError,
)
from src.core.config import get_settings
from src.core.contracts import (
    PinnedComponentKind,
    PinnedVersions,
)
from src.core.kernel.component_keys import AGENT_KEYS
from src.middleware.tenant_context import TenantContext
from src.models.db.artifact import AgentArtifact
from src.models.db.base import Base
from src.models.db.capability import AgentCapabilityGrant
from src.models.db.claim_support import AgentClaimSupport
from src.models.db.evidence import AgentEvidence
from src.models.db.execution_authority import AgentExecutionAuthority
from src.models.db.model_call_reservation import ModelCallReservation
from src.models.db.research_project import ProjectStatus
from src.models.db.research_project import ResearchProject as DBResearchProject
from src.models.db.research_result import ResearchResult
from src.models.db.run_config_snapshot import AgentRunConfigSnapshot
from src.models.db.run_event import AgentRunEvent, AgentRunEventOutbox
from src.models.db.run_lifecycle import AgentRun, AgentRunTask, AgentTaskAttempt
from src.models.db.workflow_checkpoint import WorkflowCheckpoint
from src.models.execution_authority import ExecutionAuthorityReference
from src.repositories.execution_authority_repository import ExecutionAuthorityRepository
from src.repositories.research_repository import ResearchRepository
from src.repositories.run_config_snapshot_repository import (
    RunConfigSnapshotRepository,
    hash_configuration,
)
from src.repositories.run_lifecycle_repository import RunLifecycleRepository
from src.services.prompts.agent_prompts import (
    get_agent_prompt_pin,
    get_tool_call_instructions_pin,
)
from tests.integration.crash_fixtures import make_binding

ORG_A = "00000000-0000-0000-0000-0000000000aa"
ORG_B = "00000000-0000-0000-0000-0000000000bb"
USER_A = "00000000-0000-0000-0000-000000000101"
USER_B = "00000000-0000-0000-0000-000000000102"

_TABLES = [
    DBResearchProject.__table__,
    ResearchResult.__table__,
    WorkflowCheckpoint.__table__,
    AgentExecutionAuthority.__table__,
    AgentRun.__table__,
    AgentRunTask.__table__,
    AgentTaskAttempt.__table__,
    AgentRunConfigSnapshot.__table__,
    AgentRunEvent.__table__,
    AgentRunEventOutbox.__table__,
    AgentCapabilityGrant.__table__,
    AgentArtifact.__table__,
    AgentEvidence.__table__,
    AgentClaimSupport.__table__,
    ModelCallReservation.__table__,
]


class _RealTopologyCountingBridge:
    """Runs the real ExecutionPlanTopologyExecutor.admit and counts dispatches."""

    def __init__(self) -> None:
        self.admit_calls = 0
        self.execute_calls = 0
        self.admitted_plans: list[Any] = []
        self._topology = ExecutionPlanTopologyExecutor(
            worker_executor=self._never_called,
            capability_checker=lambda worker_type: (
                AGENT_KEYS.get(worker_type) is not None
            ),
        )

    @staticmethod
    async def _never_called(_worker: Any, _task: Any) -> Any:
        raise AssertionError("direct worker executor should not run in unit fixture")

    def admit_execution_plan(self, plan: Any) -> None:
        self.admit_calls += 1
        self.admitted_plans.append(plan)
        self._topology.admit(plan)

    async def execute_execution_plan(
        self, plan: Any, _task: Any
    ) -> PlanExecutionResult:
        self.execute_calls += 1
        await asyncio.sleep(0)
        outcomes = {
            w.worker_id: WorkerOutcome(w.worker_id, WorkerOutcomeStatus.SUCCESS)
            for w in plan.routing_decision.workers
        }
        return PlanExecutionResult(
            worker_results={
                w.worker_id: SimpleNamespace(output={"summary": "ok"})
                for w in plan.routing_decision.workers
            },  # type: ignore[dict-item]
            outcomes=outcomes,
        )


def _catalog() -> ExecutableWorkflowCatalog:
    return ExecutableWorkflowCatalog(
        default_workflow_entries(), registered_workers=tuple(AGENT_KEYS)
    )


def _catalog_with_test_variants() -> ExecutableWorkflowCatalog:
    return ExecutableWorkflowCatalog(
        (*default_workflow_entries(), *_test_only_workflow_entries()),
        registered_workers=tuple(AGENT_KEYS),
    )


def _router() -> MASRouter:
    return MASRouter(
        config=settings_to_router_config(get_settings(), fixture_mode=True)
    )


def _request(**overrides: Any) -> WorkflowLaunchRequest:
    data: dict[str, Any] = {
        "workflow_id": DEFAULT_RESEARCH_WORKFLOW_ID,
        "objective": "Summarize recent literature on sleep and memory",
    }
    data.update(overrides)
    return WorkflowLaunchRequest(**data)


@pytest_asyncio.fixture(name="sqlite_factory")
async def sqlite_factory_fixture(
    tmp_path: Path,
) -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    engine: AsyncEngine = create_async_engine(
        f"sqlite+aiosqlite:///{tmp_path / 'workflow_launch.db'}"
    )
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all, tables=_TABLES)
    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    try:
        yield factory
    finally:
        await engine.dispose()


def _stack(
    factory: async_sessionmaker[AsyncSession] | None,
    *,
    catalog: ExecutableWorkflowCatalog | None = None,
) -> tuple[WorkflowLaunchService, DirectExecutionService, _RealTopologyCountingBridge]:
    bridge = _RealTopologyCountingBridge()
    resolver = PersistedExecutionAuthorityResolver(session_factory=factory)
    exec_service = DirectExecutionService(
        masr_router=_router(),
        supervisor_bridge=bridge,
        supervisor_factory=Mock(),
        session_factory=factory,
        execution_authority_resolver=resolver,
        execution_plan_compiler=ExecutionPlanCompiler(),
    )
    launch_service = WorkflowLaunchService(
        catalog or _catalog(),
        execution_service=exec_service,
        session_factory=factory,
    )
    return launch_service, exec_service, bridge


async def _wait_settled(exec_service: DirectExecutionService, execution_id: str) -> Any:
    for _ in range(200):
        status = exec_service.active_executions.get(execution_id)
        if status is not None and status.status in ("completed", "failed", "cancelled"):
            return status
        await asyncio.sleep(0.01)
    raise AssertionError(f"execution {execution_id} did not settle")


@pytest.mark.asyncio
async def test_clean_launch_commits_snapshot_with_g26_prompt_pins_and_dispatches_once(
    sqlite_factory: async_sessionmaker[AsyncSession],
) -> None:
    launch_service, exec_service, bridge = _stack(sqlite_factory)
    ctx = TenantContext(user_id=USER_A, organization_id=ORG_A)
    try:
        result = await launch_service.launch(
            _request(dry_run=True),
            tenant_context=ctx,
            idempotency_key="launch-clean-1",
            execution_policy=RoutingExecutionPolicy.fixture(),
            fixture_result={"summary": "fixture-ok"},
        )
        assert result.replayed is False
        assert result.dry_run is True
        assert result.workflow_id == DEFAULT_RESEARCH_WORKFLOW_ID
        assert bridge.admit_calls == 1

        status = await _wait_settled(exec_service, result.execution_id)
        assert status.status == "completed"

        expected_pin = get_agent_prompt_pin("literature_review")
        assert expected_pin is not None
        assert expected_pin.content_sha256 is not None
        assert expected_pin.version == expected_pin.content_sha256[:12]

        async with sqlite_factory() as session:
            snapshot = await RunConfigSnapshotRepository(session).get_by_run(
                result.run_id, organization_id=ORG_A
            )
            assert snapshot is not None
            assert snapshot.content_sha256 == hash_configuration(snapshot.configuration)

            pinned = PinnedVersions.model_validate(snapshot.pinned_versions)
            assert (
                pinned.version_of(PinnedComponentKind.PROMPT, expected_pin.component_id)
                == expected_pin.version
            )
            assert (
                pinned.content_hash_of(
                    PinnedComponentKind.PROMPT, expected_pin.component_id
                )
                == expected_pin.content_sha256
            )
            verifier_pin = get_agent_prompt_pin("verification")
            assert verifier_pin is not None
            expected_pins = (
                expected_pin,
                verifier_pin,
                get_tool_call_instructions_pin(),
            )
            assert (
                tuple(
                    p for p in pinned.components if p.kind == PinnedComponentKind.PROMPT
                )
                == expected_pins
            )
            assert (
                pinned.content_hash_of(PinnedComponentKind.POLICY, "model-catalog")
                == exec_service.masr_router.get_catalog_snapshot().routing_sha256
            )
            assert (
                snapshot.configuration["model_catalog_hash"]
                == exec_service.masr_router.catalog_hash
            )
            assert snapshot.configuration["prompt_pins"] == [
                pin.model_dump(mode="json") for pin in expected_pins
            ]
            assert snapshot.configuration["launch"] == {
                "launch_digest": result.launch_digest,
                "catalog_hash": result.catalog_hash,
                "dry_run": True,
                "parent_run_id": None,
                "workflow_id": DEFAULT_RESEARCH_WORKFLOW_ID,
                "workflow_version": "1",
            }
    finally:
        await exec_service.close()


@pytest.mark.asyncio
async def test_rejections_make_zero_router_or_bridge_calls(
    sqlite_factory: async_sessionmaker[AsyncSession],
) -> None:
    launch_service, exec_service, bridge = _stack(sqlite_factory)
    route_spy = AsyncMock(wraps=exec_service.masr_router.route)
    exec_service.masr_router.route = route_spy  # type: ignore[method-assign]
    ctx = TenantContext(user_id=USER_A, organization_id=ORG_A)
    try:
        # Missing idempotency key -> 400
        with pytest.raises(WorkflowLaunchRejectedError) as exc_400:
            await launch_service.launch(
                _request(), tenant_context=ctx, idempotency_key=None
            )
        assert (exc_400.value.code, exc_400.value.http_status) == (
            "IDEMPOTENCY_KEY_REQUIRED",
            400,
        )

        # Missing org -> 403
        with pytest.raises(WorkflowLaunchRejectedError) as exc_403:
            await launch_service.launch(
                _request(),
                tenant_context=TenantContext(user_id=USER_A, organization_id=""),
                idempotency_key="k-403",
            )
        assert exc_403.value.http_status == 403

        # Unknown workflow -> 404
        with pytest.raises(WorkflowLaunchRejectedError) as exc_404:
            await launch_service.launch(
                _request(workflow_id="does.not.exist"),
                tenant_context=ctx,
                idempotency_key="k-404",
            )
        assert exc_404.value.http_status == 404

        # Disallowed mode (debate) -> 422
        with pytest.raises(WorkflowLaunchRejectedError) as exc_mode:
            await launch_service.launch(
                _request(mode="debate"), tenant_context=ctx, idempotency_key="k-mode"
            )
        assert (exc_mode.value.code, exc_mode.value.http_status) == (
            "MODE_UNSUPPORTED",
            422,
        )

        # Disallowed budget expansion -> 422
        with pytest.raises(WorkflowLaunchRejectedError) as exc_budget:
            await launch_service.launch(
                _request(budget=BudgetHint(max_cost_usd=Decimal("999.00"))),
                tenant_context=ctx,
                idempotency_key="k-budget",
            )
        assert (exc_budget.value.code, exc_budget.value.http_status) == (
            "BUDGET_EXPANSION",
            422,
        )

        # Disallowed provider policy -> 422
        with pytest.raises(WorkflowLaunchRejectedError) as exc_provider:
            await launch_service.launch(
                _request(provider_policy_id="unapproved-policy"),
                tenant_context=ctx,
                idempotency_key="k-provider",
            )
        assert (exc_provider.value.code, exc_provider.value.http_status) == (
            "PROVIDER_POLICY_NOT_ALLOWED",
            422,
        )

        # Reserved keys rejected at schema boundary
        with pytest.raises(ValidationError, match="reserved launch keys"):
            _request(inputs={"nested": {"Authority_Id": "forged"}})

        assert route_spy.await_count == 0
        assert bridge.admit_calls == 0
        assert bridge.execute_calls == 0

        # Unsupported domain rejected before topology/DB write -> 422
        with pytest.raises(WorkflowLaunchRejectedError) as exc_domain:
            await launch_service.launch(
                _request(
                    objective="Write a blog post and analyze our quarterly revenue data"
                ),
                tenant_context=ctx,
                idempotency_key="k-domain",
            )
        assert (exc_domain.value.code, exc_domain.value.http_status) == (
            "WORKFLOW_SHAPE_UNSUPPORTED",
            422,
        )
        assert bridge.admit_calls == 0
        assert bridge.execute_calls == 0

        async with sqlite_factory() as session:
            runs = (await session.execute(select(AgentRun))).scalars().all()
            assert runs == []
    finally:
        await exec_service.close()


@pytest.mark.asyncio
async def test_idempotent_replay_and_digest_conflict_never_disclose_payload(
    sqlite_factory: async_sessionmaker[AsyncSession],
) -> None:
    launch_service, exec_service, bridge = _stack(sqlite_factory)
    ctx_a = TenantContext(user_id=USER_A, organization_id=ORG_A)
    secret_objective = "Summarize secret project zephyr literature"
    try:
        first = await launch_service.launch(
            _request(objective=secret_objective),
            tenant_context=ctx_a,
            idempotency_key="idem-key-1",
            execution_policy=RoutingExecutionPolicy.fixture(),
            fixture_result={"summary": "ok"},
        )
        await _wait_settled(exec_service, first.execution_id)

        # Exact replay returns the same handle without scheduling a second task.
        replay = await launch_service.launch(
            _request(objective=secret_objective),
            tenant_context=ctx_a,
            idempotency_key="idem-key-1",
            execution_policy=RoutingExecutionPolicy.fixture(),
            fixture_result={"summary": "should-never-run"},
        )
        assert replay.replayed is True
        assert replay.run_id == first.run_id
        assert replay.execution_id == first.execution_id
        assert bridge.admit_calls == 1

        # Changed query on same key -> 409 without exposing original query.
        with pytest.raises(WorkflowIdempotencyConflictError) as conflict_q:
            await launch_service.launch(
                _request(objective="Different query"),
                tenant_context=ctx_a,
                idempotency_key="idem-key-1",
            )
        assert conflict_q.value.http_status == 409
        assert "zephyr" not in str(conflict_q.value).lower()

        # Changed requester in same org on same key -> 409.
        with pytest.raises(WorkflowIdempotencyConflictError) as conflict_u:
            await launch_service.launch(
                _request(objective=secret_objective),
                tenant_context=TenantContext(user_id=USER_B, organization_id=ORG_A),
                idempotency_key="idem-key-1",
            )
        assert conflict_u.value.http_status == 409
        assert "zephyr" not in str(conflict_u.value).lower()
        assert bridge.admit_calls == 1
    finally:
        await exec_service.close()


@pytest.mark.asyncio
async def test_parent_run_lineage_enforces_tenant_and_terminal_status(
    sqlite_factory: async_sessionmaker[AsyncSession],
) -> None:
    launch_service, exec_service, _bridge = _stack(sqlite_factory)
    ctx_a = TenantContext(user_id=USER_A, organization_id=ORG_A)
    ctx_b = TenantContext(user_id=USER_B, organization_id=ORG_B)
    try:
        # Missing parent -> 404
        with pytest.raises(WorkflowParentNotFoundError) as missing_exc:
            await launch_service.launch(
                _request(parent_run_id="nonexistent-parent"),
                tenant_context=ctx_a,
                idempotency_key="p-missing",
            )
        assert missing_exc.value.http_status == 404

        # Create a live (queued) parent run in ORG_A by using caller-owned session without dispatch.
        async with sqlite_factory() as session:
            active_parent = await launch_service.launch(
                _request(),
                tenant_context=ctx_a,
                idempotency_key="p-active-seed",
                session=session,
            )
            await session.commit()

        # Active parent -> 409
        with pytest.raises(WorkflowParentActiveError) as active_exc:
            await launch_service.launch(
                _request(parent_run_id=active_parent.run_id),
                tenant_context=ctx_a,
                idempotency_key="p-active-restart",
            )
        assert active_exc.value.http_status == 409

        # Foreign tenant referencing ORG_A's run -> nondisclosing 404 (same message as missing)
        with pytest.raises(WorkflowParentNotFoundError) as foreign_exc:
            await launch_service.launch(
                _request(parent_run_id=active_parent.run_id),
                tenant_context=ctx_b,
                idempotency_key="p-foreign-restart",
            )
        assert foreign_exc.value.http_status == 404
        assert str(foreign_exc.value) == str(missing_exc.value)

        # Complete a parent run in ORG_A -> terminal parent accepted with fresh run/budget!
        terminal_parent = await launch_service.launch(
            _request(budget=BudgetHint(max_total_tokens=4000)),
            tenant_context=ctx_a,
            idempotency_key="p-terminal-seed",
            execution_policy=RoutingExecutionPolicy.fixture(),
            fixture_result={"summary": "parent-done"},
        )
        await _wait_settled(exec_service, terminal_parent.execution_id)

        child = await launch_service.launch(
            _request(
                parent_run_id=terminal_parent.run_id,
                budget=BudgetHint(max_total_tokens=8000),
            ),
            tenant_context=ctx_a,
            idempotency_key="p-terminal-child",
            execution_policy=RoutingExecutionPolicy.fixture(),
            fixture_result={"summary": "child-done"},
        )
        await _wait_settled(exec_service, child.execution_id)

        assert child.run_id != terminal_parent.run_id
        assert child.parent_run_id == terminal_parent.run_id

        async with sqlite_factory() as session:
            snap = await RunConfigSnapshotRepository(session).get_by_run(
                child.run_id, organization_id=ORG_A
            )
            assert snap is not None
            assert snap.configuration["launch"]["parent_run_id"] == (
                terminal_parent.run_id
            )
            assert snap.configuration["budget"]["max_total_tokens"] == 8000

        # Same key with different parent -> 409
        with pytest.raises(WorkflowIdempotencyConflictError):
            await launch_service.launch(
                _request(
                    parent_run_id=None,
                    budget=BudgetHint(max_total_tokens=8000),
                ),
                tenant_context=ctx_a,
                idempotency_key="p-terminal-child",
            )
    finally:
        await exec_service.close()


@pytest.mark.asyncio
async def test_caller_owned_session_commits_project_and_run_atomically_and_rolls_back_cleanly(
    sqlite_factory: async_sessionmaker[AsyncSession],
) -> None:
    launch_service, exec_service, bridge = _stack(sqlite_factory)
    ctx_a = TenantContext(user_id=USER_A, organization_id=ORG_A)
    try:
        # Rollback path leaves zero projects, zero runs, zero dispatches.
        async with sqlite_factory() as session:
            project_row = DBResearchProject(
                title="Atomic rollback",
                query="What is photosynthesis?",
                domains=["research"],
                status=ProjectStatus.IN_PROGRESS,
                user_id=uuid.UUID(USER_A),
                organization_id=uuid.UUID(ORG_A),
                creation_idempotency_key="proj-rb-1",
                creation_request_digest="a" * 64,
            )
            session.add(project_row)
            await session.flush()
            prepared = await launch_service.launch(
                _request(objective="What is photosynthesis?"),
                tenant_context=ctx_a,
                idempotency_key="run-rb-1",
                session=session,
            )
            assert prepared.admitted is not None
            assert bridge.execute_calls == 0
            await session.rollback()

        async with sqlite_factory() as session:
            assert (
                await ResearchRepository(session).get_by_creation_idempotency_key(
                    "proj-rb-1", organization_id=ORG_A
                )
                is None
            )
            assert (
                await RunLifecycleRepository(session).get_run_by_idempotency_key(
                    "run-rb-1", organization_id=ORG_A
                )
                is None
            )

        # Commit path persists both together, then post-commit schedule dispatches once.
        async with sqlite_factory() as session:
            project_row = DBResearchProject(
                title="Atomic commit",
                query="What is photosynthesis?",
                domains=["research"],
                status=ProjectStatus.IN_PROGRESS,
                user_id=uuid.UUID(USER_A),
                organization_id=uuid.UUID(ORG_A),
                creation_idempotency_key="proj-ok-1",
                creation_request_digest="b" * 64,
            )
            session.add(project_row)
            await session.flush()
            prepared = await launch_service.launch(
                _request(objective="What is photosynthesis?"),
                tenant_context=ctx_a,
                idempotency_key="run-ok-1",
                execution_policy=RoutingExecutionPolicy.fixture(),
                fixture_result={"summary": "atomic-ok"},
                session=session,
            )
            assert prepared.admitted is not None
            assert bridge.execute_calls == 0
            await session.commit()

        exec_service.schedule_admitted_execution(prepared.admitted)
        status = await _wait_settled(exec_service, prepared.execution_id)
        assert status.status == "completed"

        async with sqlite_factory() as session:
            found_proj = await ResearchRepository(
                session
            ).get_by_creation_idempotency_key("proj-ok-1", organization_id=ORG_A)
            assert found_proj is not None
            assert found_proj.creation_request_digest == "b" * 64
            assert (
                await ResearchRepository(session).get_by_creation_idempotency_key(
                    "proj-ok-1", organization_id=ORG_B
                )
                is None
            )
    finally:
        await exec_service.close()


@pytest.mark.asyncio
async def test_async_resolver_never_revives_deleted_or_uncommitted_authorities(
    sqlite_factory: async_sessionmaker[AsyncSession],
) -> None:
    binding = make_binding("async-res-run", authority_id="auth-live", org_id=ORG_A)
    ref = ExecutionAuthorityReference(authority_id="auth-live", authority_version="1")

    # Uncommitted register followed by rollback never caches.
    resolver = PersistedExecutionAuthorityResolver(session_factory=sqlite_factory)
    async with sqlite_factory() as session:
        await RunLifecycleRepository(session).create_run(
            binding.run, organization_id=ORG_A
        )
        await resolver.register(
            session,
            binding=binding,
            organization_id=ORG_A,
            config_snapshot_id="snap-rb",
            pinned_versions=PinnedVersions(
                workflow_definition_id=binding.run.workflow_definition_id,
                workflow_definition_version=binding.run.workflow_definition_version,
                routing_policy_id=binding.run.routing_policy_id,
                routing_policy_version=binding.run.routing_policy_version,
                event_envelope_version="1.0",
            ),
        )
        await session.rollback()
    assert resolver._bindings == {}

    # Seed an operator authority, cache it via resolve_async, then delete row in DB.
    async with sqlite_factory() as session:
        await ExecutionAuthorityRepository(session).create(
            binding, organization_id=ORG_A, is_template=False
        )
        await session.commit()

    resolved = await resolver.resolve_async(ref, organization_id=ORG_A)
    assert resolved.run.run_id == "async-res-run"
    assert (ORG_A, "auth-live", "1") in resolver._bindings

    # Foreign tenant cannot resolve it.
    with pytest.raises(ExecutionAuthorityUnavailableError):
        await resolver.resolve_async(ref, organization_id=ORG_B)

    # Simulate revocation/deletion in DB; resolve_async must evict stale cache and fail closed.
    async with sqlite_factory() as session:
        row = await ExecutionAuthorityRepository(session).get(
            authority_id="auth-live",
            authority_version="1",
            organization_id=ORG_A,
            is_template=False,
        )
        assert row is not None
        # Raw delete bypasses ORM append-only listener to simulate administrative revocation.
        await session.execute(
            AgentExecutionAuthority.__table__.delete().where(
                AgentExecutionAuthority.id == row.id
            )
        )
        await session.commit()

    with pytest.raises(ExecutionAuthorityUnavailableError):
        await resolver.resolve_async(ref, organization_id=ORG_A)
    assert (ORG_A, "auth-live", "1") not in resolver._bindings

    # Template row is never resolved as a runnable authority.
    tpl_binding = dataclasses.replace(
        make_binding(
            "tpl-seed-run",
            authority_id="auth-tpl",
            org_id=ORG_A,
            deadline=datetime.now(UTC) + timedelta(hours=1),
        ),
        run=make_binding(
            "tpl-seed-run", authority_id="auth-tpl", org_id=ORG_A
        ).run.model_copy(
            update={
                "created_at": datetime.now(UTC),
                "updated_at": datetime.now(UTC),
            }
        ),
    )
    async with sqlite_factory() as session:
        await ExecutionAuthorityRepository(session).create(
            tpl_binding, organization_id=ORG_A, is_template=True
        )
        await session.commit()
    with pytest.raises(ExecutionAuthorityUnavailableError):
        await resolver.resolve_async(
            ExecutionAuthorityReference(authority_id="auth-tpl", authority_version="1"),
            organization_id=ORG_A,
        )


def test_lifespan_wires_workflow_catalog_and_launch_service_and_fails_on_invalid_catalog(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.api import main
    from src.api.services import (
        agent_execution_service,
        masr_routing_service,
        supervisor_coordination_service,
        talkhier_session_service,
    )
    from src.models.db import session as db_session

    class _Runtime:
        router = Mock()

        async def close(self) -> None:
            return None

    class _StubService:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        async def close(self) -> None:
            return None

    monkeypatch.setattr(main.MASRRuntime, "create", AsyncMock(return_value=_Runtime()))
    monkeypatch.setattr(main.settings, "GEMINI_API_KEY", "")
    monkeypatch.setattr(main.event_publisher, "initialize", AsyncMock())
    monkeypatch.setattr(main.event_publisher, "shutdown", AsyncMock())
    monkeypatch.setattr(db_session, "init_db", AsyncMock(side_effect=OSError("no db")))
    monkeypatch.setattr(
        agent_execution_service,
        "configure_agent_execution_service",
        lambda **_kwargs: AsyncMock(),
    )
    monkeypatch.setattr(masr_routing_service, "MASRRoutingService", _StubService)
    monkeypatch.setattr(
        talkhier_session_service, "TalkHierSessionService", _StubService
    )
    monkeypatch.setattr(
        supervisor_coordination_service,
        "SupervisorCoordinationService",
        _StubService,
    )

    test_app = FastAPI(lifespan=main.lifespan)
    with TestClient(test_app):
        assert isinstance(test_app.state.workflow_catalog, ExecutableWorkflowCatalog)
        assert isinstance(test_app.state.workflow_launch_service, WorkflowLaunchService)
        assert (
            test_app.state.workflow_launch_service.catalog
            is test_app.state.workflow_catalog
        )

    # Invalid catalog stops startup with sanitized error before any runtime/model call.
    masr_create = AsyncMock()
    monkeypatch.setattr(main.MASRRuntime, "create", masr_create)
    monkeypatch.setattr(
        main,
        "get_workflow_catalog",
        Mock(side_effect=WorkflowCatalogError("bad.wf/1: unregistered workers ['x']")),
    )
    broken_app = FastAPI(lifespan=main.lifespan)
    with (
        pytest.raises(WorkflowCatalogError, match="unregistered workers"),
        TestClient(broken_app),
    ):
        pass
    masr_create.assert_not_awaited()


@pytest.mark.asyncio
async def test_reference_path_distinct_run_ids_sharing_idempotency_key_fail_closed(
    sqlite_factory: async_sessionmaker[AsyncSession],
) -> None:
    """H1: distinct run_ids sharing (tenant_id, idempotency_key) must never coalesce."""
    from tests.integration.crash_fixtures import _RoutingDecisionStub, make_project

    binding_a = dataclasses.replace(
        make_binding("ref-run-a", authority_id="auth-ref-a", org_id=ORG_A),
        run=make_binding(
            "ref-run-a", authority_id="auth-ref-a", org_id=ORG_A
        ).run.model_copy(update={"idempotency_key": "shared-ref-key"}),
    )
    binding_b = dataclasses.replace(
        make_binding("ref-run-b", authority_id="auth-ref-b", org_id=ORG_A),
        run=make_binding(
            "ref-run-b", authority_id="auth-ref-b", org_id=ORG_A
        ).run.model_copy(update={"idempotency_key": "shared-ref-key"}),
    )
    async with sqlite_factory() as session:
        repo = ExecutionAuthorityRepository(session)
        await repo.create(binding_a, organization_id=ORG_A, is_template=False)
        await repo.create(binding_b, organization_id=ORG_A, is_template=False)
        await session.commit()

    class _StubBridge:
        def admit_execution_plan(self, _plan: Any) -> None:
            return None

        async def execute_execution_plan(
            self, plan: Any, _task: Any
        ) -> PlanExecutionResult:
            await asyncio.sleep(0)
            outcomes = {
                w.worker_id: WorkerOutcome(w.worker_id, WorkerOutcomeStatus.SUCCESS)
                for w in plan.routing_decision.workers
            }
            return PlanExecutionResult(
                worker_results={
                    w.worker_id: SimpleNamespace(output={"summary": "ok"})
                    for w in plan.routing_decision.workers
                },  # type: ignore[dict-item]
                outcomes=outcomes,
            )

    resolver = PersistedExecutionAuthorityResolver(session_factory=sqlite_factory)
    router = AsyncMock()
    router.route = AsyncMock(return_value=_RoutingDecisionStub())
    service = DirectExecutionService(
        masr_router=router,
        supervisor_bridge=_StubBridge(),
        supervisor_factory=Mock(),
        session_factory=sqlite_factory,
        execution_authority_resolver=resolver,
        execution_plan_compiler=ExecutionPlanCompiler(),
    )
    ref_a = ExecutionAuthorityReference(
        authority_id="auth-ref-a", authority_version="1"
    )
    ref_b = ExecutionAuthorityReference(
        authority_id="auth-ref-b", authority_version="1"
    )
    try:
        exec_a = await service.start_research_execution(
            make_project("Run A"),
            authority_reference=ref_a,
            organization_id=ORG_A,
        )
        await _wait_settled(service, exec_a)

        # Replaying the exact same run_id still coalesces cleanly.
        assert (
            await service.start_research_execution(
                make_project("Run A"),
                authority_reference=ref_a,
                organization_id=ORG_A,
            )
            == exec_a
        )

        # A distinct run_id reusing the same (tenant_id, idempotency_key) must fail closed.
        with pytest.raises(RunIdempotencyConflictError) as conflict:
            await service.start_research_execution(
                make_project("Run B"),
                authority_reference=ref_b,
                organization_id=ORG_A,
            )
        assert exec_a not in str(conflict.value)
        assert "ref-run-a" not in str(conflict.value)
        assert "ref-run-b" not in service._execution_ids_by_run_id
    finally:
        await service.close()


@pytest.mark.asyncio
async def test_revoked_authority_with_existing_run_snapshot_is_never_revived(
    sqlite_factory: async_sessionmaker[AsyncSession],
) -> None:
    """H3: admitting a run creates an immutable snapshot, but revoking the authority
    in agent_execution_authorities must never revive it from agent_run_config_snapshots."""
    from tests.integration.crash_fixtures import _RoutingDecisionStub, make_project

    binding = make_binding(
        "revoke-after-run", authority_id="auth-revoke-snap", org_id=ORG_A
    )
    ref = ExecutionAuthorityReference(
        authority_id="auth-revoke-snap", authority_version="1"
    )
    async with sqlite_factory() as session:
        await ExecutionAuthorityRepository(session).create(
            binding, organization_id=ORG_A, is_template=False
        )
        await session.commit()

    class _StubBridge:
        def admit_execution_plan(self, _plan: Any) -> None:
            return None

        async def execute_execution_plan(
            self, plan: Any, _task: Any
        ) -> PlanExecutionResult:
            await asyncio.sleep(0)
            outcomes = {
                w.worker_id: WorkerOutcome(w.worker_id, WorkerOutcomeStatus.SUCCESS)
                for w in plan.routing_decision.workers
            }
            return PlanExecutionResult(
                worker_results={
                    w.worker_id: SimpleNamespace(output={"summary": "ok"})
                    for w in plan.routing_decision.workers
                },  # type: ignore[dict-item]
                outcomes=outcomes,
            )

    resolver = PersistedExecutionAuthorityResolver(session_factory=sqlite_factory)
    router = AsyncMock()
    router.route = AsyncMock(return_value=_RoutingDecisionStub())
    service = DirectExecutionService(
        masr_router=router,
        supervisor_bridge=_StubBridge(),
        supervisor_factory=Mock(),
        session_factory=sqlite_factory,
        execution_authority_resolver=resolver,
        execution_plan_compiler=ExecutionPlanCompiler(),
    )
    try:
        exec_id = await service.start_research_execution(
            make_project("Admit once"),
            authority_reference=ref,
            organization_id=ORG_A,
        )
        await _wait_settled(service, exec_id)

        # Confirm the append-only snapshot row exists and cache is populated.
        async with sqlite_factory() as session:
            snap = await RunConfigSnapshotRepository(session).get_by_run(
                "revoke-after-run", organization_id=ORG_A
            )
            assert snap is not None
            assert snap.authority_id == "auth-revoke-snap"
        assert (ORG_A, "auth-revoke-snap", "1") in resolver._bindings

        # Delete/revoke the authority row from agent_execution_authorities while leaving
        # the immutable agent_run_config_snapshots row intact.
        async with sqlite_factory() as session:
            await session.execute(
                AgentExecutionAuthority.__table__.delete().where(
                    AgentExecutionAuthority.authority_id == "auth-revoke-snap"
                )
            )
            await session.commit()

        # resolve_async must reject and evict stale cache — never revive via snapshot.
        with pytest.raises(ExecutionAuthorityUnavailableError):
            await resolver.resolve_async(ref, organization_id=ORG_A)
        assert (ORG_A, "auth-revoke-snap", "1") not in resolver._bindings

        # A completely fresh resolver must also reject despite the snapshot row.
        cold_resolver = PersistedExecutionAuthorityResolver(
            session_factory=sqlite_factory
        )
        with pytest.raises(ExecutionAuthorityUnavailableError):
            await cold_resolver.resolve_async(ref, organization_id=ORG_A)
    finally:
        await service.close()


@pytest.mark.asyncio
async def test_caller_inputs_cannot_override_server_authoritative_keys(
    sqlite_factory: async_sessionmaker[AsyncSession],
) -> None:
    """M4: caller inputs cannot shadow objective/query/domains/project_id."""
    with pytest.raises(ValidationError, match="reserved launch keys"):
        _request(
            inputs={
                "objective": "evil",
                "project_id": "forged",
                "domains": ["forged"],
            }
        )

    launch_service, exec_service, _bridge = _stack(sqlite_factory)
    captured_contexts: list[dict[str, Any]] = []
    real_route = exec_service.masr_router.route

    async def _capturing_route(*args: Any, **kwargs: Any) -> Any:
        captured_contexts.append(dict(kwargs.get("context") or {}))
        return await real_route(*args, **kwargs)

    exec_service.masr_router.route = _capturing_route  # type: ignore[method-assign]
    ctx = TenantContext(user_id=USER_A, organization_id=ORG_A)
    try:
        # Defense-in-depth: even if someone bypasses pydantic validation via model_construct,
        # server-authoritative fields still win in select() and launch().
        forged_req = WorkflowLaunchRequest.model_construct(
            workflow_id=DEFAULT_RESEARCH_WORKFLOW_ID,
            workflow_version=None,
            objective="Summarize recent literature on sleep and memory",
            inputs={
                "objective": "evil",
                "query": "evil-query",
                "project_id": "forged-project",
                "domains": ["forged"],
                "user_id": "forged-user",
                "dry_run": False,
                "workflow_id": "forged-wf",
                "workflow_version": "999",
            },
            dry_run=True,
            mode=None,
            budget=None,
            provider_policy_id=None,
            parent_run_id=None,
        )
        result = await launch_service.launch(
            forged_req,
            tenant_context=ctx,
            idempotency_key="m4-defense-in-depth",
            execution_policy=RoutingExecutionPolicy.fixture(),
            fixture_result={"summary": "ok"},
        )
        await _wait_settled(exec_service, result.execution_id)

        assert len(captured_contexts) == 1
        routing_ctx = captured_contexts[0]
        assert (
            routing_ctx["objective"]
            == "Summarize recent literature on sleep and memory"
        )
        assert routing_ctx["query"] == "Summarize recent literature on sleep and memory"
        assert routing_ctx["domains"] == ["research"]
        assert str(routing_ctx["project_id"]) == result.project_id
        assert str(routing_ctx["project_id"]) != "forged-project"
        assert routing_ctx["user_id"] == USER_A
        assert routing_ctx["dry_run"] is True
        assert routing_ctx["workflow_id"] == DEFAULT_RESEARCH_WORKFLOW_ID
        assert routing_ctx["workflow_version"] == "1"
    finally:
        await exec_service.close()


@pytest.mark.asyncio
async def test_schedule_admitted_execution_dispatches_only_once_after_completion(
    sqlite_factory: async_sessionmaker[AsyncSession],
) -> None:
    """M6: calling schedule_admitted_execution twice (even after completion) dispatches once."""
    launch_service, exec_service, bridge = _stack(sqlite_factory)
    ctx = TenantContext(user_id=USER_A, organization_id=ORG_A)
    try:
        async with sqlite_factory() as session:
            prepared = await launch_service.launch(
                _request(objective="What is photosynthesis?"),
                tenant_context=ctx,
                idempotency_key="m6-single-dispatch",
                session=session,
            )
            await session.commit()

        assert prepared.admitted is not None
        first_id = exec_service.schedule_admitted_execution(prepared.admitted)
        workflow_task = exec_service._workflow_tasks[first_id]
        status = await _wait_settled(exec_service, first_id)
        await workflow_task
        await asyncio.sleep(0)
        assert status.status == "completed"
        assert first_id not in exec_service._workflow_tasks
        assert bridge.execute_calls == 1
        assert exec_service.execution_stats["total_executions"] == 1

        # Re-invoking schedule_admitted_execution after completion must be a no-op.
        second_id = exec_service.schedule_admitted_execution(prepared.admitted)
        await asyncio.sleep(0.05)
        assert second_id == first_id
        assert bridge.execute_calls == 1
        assert exec_service.execution_stats["total_executions"] == 1
    finally:
        await exec_service.close()


@pytest.mark.asyncio
async def test_cache_on_commit_discards_binding_from_rolled_back_nested_savepoint(
    sqlite_factory: async_sessionmaker[AsyncSession],
) -> None:
    """L7: a binding registered inside a rolled-back begin_nested() savepoint must not be cached."""
    outer_binding = dataclasses.replace(
        make_binding("sp-outer-run", authority_id="auth-outer", org_id=ORG_A),
        run=make_binding(
            "sp-outer-run", authority_id="auth-outer", org_id=ORG_A
        ).run.model_copy(update={"idempotency_key": "sp-outer-key"}),
    )
    inner_binding = dataclasses.replace(
        make_binding("sp-inner-run", authority_id="auth-inner", org_id=ORG_A),
        run=make_binding(
            "sp-inner-run", authority_id="auth-inner", org_id=ORG_A
        ).run.model_copy(update={"idempotency_key": "sp-inner-key"}),
    )
    pinned = PinnedVersions(
        workflow_definition_id=outer_binding.run.workflow_definition_id,
        workflow_definition_version=outer_binding.run.workflow_definition_version,
        routing_policy_id=outer_binding.run.routing_policy_id,
        routing_policy_version=outer_binding.run.routing_policy_version,
        event_envelope_version="1.0",
    )
    resolver = PersistedExecutionAuthorityResolver(session_factory=sqlite_factory)

    async with sqlite_factory() as session:
        await RunLifecycleRepository(session).create_run(
            outer_binding.run, organization_id=ORG_A
        )
        await resolver.register(
            session,
            binding=outer_binding,
            organization_id=ORG_A,
            config_snapshot_id="snap-sp-outer",
            pinned_versions=pinned,
        )

        with pytest.raises(RuntimeError, match="abort savepoint"):
            async with session.begin_nested():
                await RunLifecycleRepository(session).create_run(
                    inner_binding.run, organization_id=ORG_A
                )
                await resolver.register(
                    session,
                    binding=inner_binding,
                    organization_id=ORG_A,
                    config_snapshot_id="snap-sp-inner",
                    pinned_versions=pinned,
                )
                raise RuntimeError("abort savepoint")

        await session.commit()

    assert (ORG_A, "auth-outer", "1") in resolver._bindings
    assert (ORG_A, "auth-inner", "1") not in resolver._bindings


@pytest.mark.asyncio
async def test_compiler_value_error_maps_to_typed_422_plan_compile_failed(
    sqlite_factory: async_sessionmaker[AsyncSession],
) -> None:
    """L8: ExecutionPlanCompiler.compile ValueError maps to WorkflowLaunchRejectedError(422)."""
    launch_service, exec_service, _bridge = _stack(sqlite_factory)
    exec_service.execution_plan_compiler.compile = Mock(  # type: ignore[method-assign]
        side_effect=ValueError("internal compiler detail should not leak")
    )
    ctx = TenantContext(user_id=USER_A, organization_id=ORG_A)
    try:
        with pytest.raises(WorkflowLaunchRejectedError) as exc_info:
            await launch_service.launch(
                _request(),
                tenant_context=ctx,
                idempotency_key="l8-compile-fail",
            )
        assert exc_info.value.code == "plan_compile_failed"
        assert exc_info.value.http_status == 422
        assert "internal compiler detail" not in str(exc_info.value)
    finally:
        await exec_service.close()


# ---------------------------------------------------------------------------
# P02-C: Public launch adapters, single-transaction create-and-start,
# honest routing preview & G16 cost model, and typed HTTP error semantics
# ---------------------------------------------------------------------------


def _build_p02c_app(
    launch_service: WorkflowLaunchService,
    exec_service: DirectExecutionService,
    factory: async_sessionmaker[AsyncSession],
    *,
    tenant_holder: dict[str, TenantContext],
) -> FastAPI:
    from fastapi import HTTPException
    from fastapi.exceptions import RequestValidationError

    from src.api.middleware.error_envelope import (
        http_exception_handler,
        validation_exception_handler,
    )
    from src.api.routes import masr_api, query_api, research, workflows
    from src.api.services.direct_execution_service import (
        get_application_direct_execution_service,
    )
    from src.api.services.masr_routing_service import MASRRoutingService
    from src.api.services.research_kernel import (
        compose_application_research_kernel,
        get_application_research_kernel,
    )
    from src.api.services.workflow_launch_service import (
        get_optional_workflow_launch_service,
    )
    from src.middleware.tenant_context import get_tenant_context
    from tests.fixtures.authenticated_caller import allow_authenticated

    test_app = FastAPI()
    test_app.add_exception_handler(HTTPException, http_exception_handler)  # type: ignore[arg-type]
    test_app.add_exception_handler(RequestValidationError, validation_exception_handler)  # type: ignore[arg-type]
    test_app.include_router(query_api.router)
    test_app.include_router(research.router, prefix="/api/v1")
    test_app.include_router(workflows.router, prefix="/api/v1")
    test_app.include_router(masr_api.router)
    allow_authenticated(test_app)

    masr_service = MASRRoutingService(router=exec_service.masr_router)
    test_app.state.workflow_launch_service = launch_service
    test_app.state.direct_execution_service = exec_service
    test_app.state.masr_routing_service = masr_service

    async def _repo_dep() -> AsyncIterator[ResearchRepository]:
        async with factory() as session:
            try:
                yield ResearchRepository(session)
                await session.commit()
            except Exception:
                await session.rollback()
                raise

    test_app.dependency_overrides[get_tenant_context] = lambda: tenant_holder["ctx"]
    test_app.dependency_overrides[get_application_direct_execution_service] = lambda: (
        exec_service
    )
    test_app.dependency_overrides[get_application_research_kernel] = lambda: (
        compose_application_research_kernel(exec_service)
    )
    test_app.dependency_overrides[get_optional_workflow_launch_service] = lambda: (
        launch_service
    )
    test_app.dependency_overrides[research.get_research_repo] = _repo_dep
    test_app.dependency_overrides[masr_api.get_masr_routing_service] = lambda: (
        masr_service
    )
    return test_app


@pytest.mark.asyncio
async def test_query_api_reference_free_launch_idempotency_and_ownership(
    sqlite_factory: async_sessionmaker[AsyncSession],
) -> None:
    import httpx

    launch_service, exec_service, bridge = _stack(sqlite_factory)
    holder = {"ctx": TenantContext(user_id=USER_A, organization_id=ORG_A)}
    app = _build_p02c_app(
        launch_service, exec_service, sqlite_factory, tenant_holder=holder
    )
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            # Missing Idempotency-Key -> 400 IDEMPOTENCY_KEY_REQUIRED
            missing = await client.post(
                "/api/v1/query/research",
                json={"query": "Summarize recent literature on sleep and memory"},
            )
            assert missing.status_code == 400
            assert missing.json()["error"]["code"] == "IDEMPOTENCY_KEY_REQUIRED"
            assert bridge.admit_calls == 0

            # Valid reference-free launch with forged body user_id -> owner is token USER_A
            first = await client.post(
                "/api/v1/query/research",
                headers={"Idempotency-Key": "http-q-1"},
                json={
                    "query": "Summarize recent literature on sleep and memory",
                    "user_id": "forged-victim-user",
                    "dry_run": False,
                },
            )
            assert first.status_code == 200, first.text
            body1 = first.json()
            assert body1["run_id"]
            assert body1["execution_id"]
            assert body1["workflow_id"] == DEFAULT_RESEARCH_WORKFLOW_ID
            assert body1["replayed"] is False
            assert body1["dry_run"] is False
            assert bridge.admit_calls == 1

            await _wait_settled(exec_service, body1["execution_id"])

            async with sqlite_factory() as session:
                run_row = await RunLifecycleRepository(session).get_run(
                    body1["run_id"], organization_id=ORG_A
                )
                assert run_row is not None
                assert run_row.requested_by == USER_A

            # Exact replay -> same run/execution, zero second admission
            replay = await client.post(
                "/api/v1/query/research",
                headers={"Idempotency-Key": "http-q-1"},
                json={
                    "query": "Summarize recent literature on sleep and memory",
                    "user_id": "another-ignored-user",
                    "dry_run": False,
                },
            )
            assert replay.status_code == 200, replay.text
            body2 = replay.json()
            assert body2["replayed"] is True
            assert body2["run_id"] == body1["run_id"]
            assert body2["execution_id"] == body1["execution_id"]
            assert bridge.admit_calls == 1

            # Changed query on same key -> 409 nondisclosing
            conflict = await client.post(
                "/api/v1/query/research",
                headers={"Idempotency-Key": "http-q-1"},
                json={
                    "query": "Different research question altogether",
                    "dry_run": False,
                },
            )
            assert conflict.status_code == 409
            assert conflict.json()["error"]["code"] == "IDEMPOTENCY_CONFLICT"
            assert "sleep and memory" not in conflict.text.lower()

            # Reserved key in context -> 422
            forged = await client.post(
                "/api/v1/query/research",
                headers={"Idempotency-Key": "http-q-forged"},
                json={
                    "query": "Summarize sleep literature",
                    "context": {"authority_id": "forged"},
                },
            )
            assert forged.status_code == 422

            # Foreign parent -> nondisclosing 404
            holder["ctx"] = TenantContext(user_id=USER_B, organization_id=ORG_B)
            foreign_parent = await client.post(
                "/api/v1/query/research",
                headers={"Idempotency-Key": "http-q-foreign-parent"},
                json={
                    "query": "Summarize recent literature on sleep and memory",
                    "parent_run_id": body1["run_id"],
                },
            )
            assert foreign_parent.status_code == 404
            assert foreign_parent.json()["error"]["code"] == "PARENT_RUN_NOT_FOUND"

            # Owner restart from terminal parent -> 200 with parent_run_id persisted
            holder["ctx"] = TenantContext(user_id=USER_A, organization_id=ORG_A)
            child = await client.post(
                "/api/v1/query/research",
                headers={"Idempotency-Key": "http-q-child-1"},
                json={
                    "query": "Summarize recent literature on sleep and memory",
                    "parent_run_id": body1["run_id"],
                },
            )
            assert child.status_code == 200, child.text
            assert child.json()["parent_run_id"] == body1["run_id"]
            assert child.json()["run_id"] != body1["run_id"]
            await _wait_settled(exec_service, child.json()["execution_id"])
    finally:
        await exec_service.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("path", "payload"),
    [
        (
            "/api/v1/query/analyze",
            {"query": "Examine recent sleep literature", "user_id": "spoof"},
        ),
        (
            "/api/v1/query/synthesize",
            {"query": "Synthesize sleep literature", "user_id": "spoof"},
        ),
        ("/api/v1/query/literature?query=recent+sleep+literature+review", None),
        ("/api/v1/query/methodology?query=sleep+memory+methodology+study", None),
        ("/api/v1/query/comparison?query=compare+sleep+memory+findings", None),
    ],
)
async def test_query_convenience_adapters_use_shared_launch_contract(
    sqlite_factory: async_sessionmaker[AsyncSession],
    path: str,
    payload: dict[str, Any] | None,
) -> None:
    import httpx

    launch_service, exec_service, bridge = _stack(sqlite_factory)
    holder = {"ctx": TenantContext(user_id=USER_A, organization_id=ORG_A)}
    app = _build_p02c_app(
        launch_service, exec_service, sqlite_factory, tenant_holder=holder
    )
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            # Missing Idempotency-Key -> 400
            no_key = await client.post(path, json=payload)
            assert no_key.status_code == 400
            assert no_key.json()["error"]["code"] == "IDEMPOTENCY_KEY_REQUIRED"

            ok = await client.post(
                path,
                headers={"Idempotency-Key": f"conv-{uuid.uuid4().hex}"},
                json=payload,
            )
            assert ok.status_code == 200, ok.text
            run_id = ok.json()["run_id"]
            assert run_id
            await _wait_settled(exec_service, ok.json()["execution_id"])

            async with sqlite_factory() as session:
                run_row = await RunLifecycleRepository(session).get_run(
                    run_id, organization_id=ORG_A
                )
                assert run_row is not None
                assert run_row.requested_by == USER_A
            assert bridge.admit_calls == 1
    finally:
        await exec_service.close()


@pytest.mark.asyncio
async def test_research_draft_vs_create_and_start_and_existing_project_start(
    sqlite_factory: async_sessionmaker[AsyncSession],
) -> None:
    import httpx

    launch_service, exec_service, bridge = _stack(sqlite_factory)
    holder = {"ctx": TenantContext(user_id=USER_A, organization_id=ORG_A)}
    app = _build_p02c_app(
        launch_service, exec_service, sqlite_factory, tenant_holder=holder
    )
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            # 1. Explicit draft creation: 1 DRAFT project, 0 runs, idempotent on Idempotency-Key
            draft_payload = {
                "title": "Sleep Draft",
                "query": {
                    "text": "Summarize sleep and memory literature",
                    "domains": ["research"],
                },
            }
            draft1 = await client.post(
                "/api/v1/research/projects",
                headers={"Idempotency-Key": "draft-key-1"},
                json=draft_payload,
            )
            assert draft1.status_code == 201, draft1.text
            assert draft1.json()["status"] == "pending"
            assert draft1.json()["metadata"]["creation_mode"] == "draft"
            assert bridge.admit_calls == 0

            draft2 = await client.post(
                "/api/v1/research/projects",
                headers={"Idempotency-Key": "draft-key-1"},
                json=draft_payload,
            )
            assert draft2.status_code == 201
            assert draft2.json()["id"] == draft1.json()["id"]
            assert draft2.json()["metadata"]["replayed"] is True

            # Changed draft payload on same key -> 409
            draft_conflict = await client.post(
                "/api/v1/research/projects",
                headers={"Idempotency-Key": "draft-key-1"},
                json={**draft_payload, "title": "Different Title"},
            )
            assert draft_conflict.status_code == 409

            async with sqlite_factory() as session:
                assert (
                    len(
                        (await session.execute(select(DBResearchProject)))
                        .scalars()
                        .all()
                    )
                    == 1
                )
                assert (
                    len((await session.execute(select(AgentRun))).scalars().all()) == 0
                )

            # 2. Create-and-start missing Idempotency-Key -> 400, 0 new projects, 0 runs
            no_key = await client.post(
                "/api/v1/research/projects",
                json={**draft_payload, "title": "No Key Start", "auto_start": True},
            )
            assert no_key.status_code == 400
            assert no_key.json()["error"]["code"] == "IDEMPOTENCY_KEY_REQUIRED"

            # 3. Create-and-start admission failure (unknown workflow / debate mode / unsupported domain)
            #    leaves ZERO new projects and ZERO runs!
            for bad_key, bad_extra, expected_status in [
                ("bad-wf", {"workflow_id": "unknown.wf"}, 404),
                ("bad-mode", {"auto_start": True, "mode": "debate"}, 422),
                (
                    "bad-domain",
                    {
                        "auto_start": True,
                        "query": {
                            "text": "Write a blog post and analyze quarterly revenue data",
                            "domains": ["content"],
                        },
                    },
                    422,
                ),
            ]:
                bad_resp = await client.post(
                    "/api/v1/research/projects",
                    headers={"Idempotency-Key": bad_key},
                    json={**draft_payload, "title": f"Fail {bad_key}", **bad_extra},
                )
                assert bad_resp.status_code == expected_status, bad_resp.text

            async with sqlite_factory() as session:
                assert (
                    len(
                        (await session.execute(select(DBResearchProject)))
                        .scalars()
                        .all()
                    )
                    == 1
                )
                assert (
                    len((await session.execute(select(AgentRun))).scalars().all()) == 0
                )

            # 4. Valid create-and-start commits project + run in ONE transaction
            started = await client.post(
                "/api/v1/research/projects",
                headers={"Idempotency-Key": "cas-key-1"},
                json={
                    **draft_payload,
                    "title": "Atomic Launch Project",
                    "auto_start": True,
                    "dry_run": False,
                },
            )
            assert started.status_code == 201, started.text
            started_body = started.json()
            assert started_body["status"] == "in_progress"
            assert started_body["metadata"]["run_id"]
            assert started_body["metadata"]["execution_id"]
            assert bridge.admit_calls == 1
            await _wait_settled(exec_service, started_body["metadata"]["execution_id"])

            # Lost-response retry returns exact same project + run without second dispatch
            retry = await client.post(
                "/api/v1/research/projects",
                headers={"Idempotency-Key": "cas-key-1"},
                json={
                    **draft_payload,
                    "title": "Atomic Launch Project",
                    "auto_start": True,
                    "dry_run": False,
                },
            )
            assert retry.status_code == 201
            assert retry.json()["id"] == started_body["id"]
            assert (
                retry.json()["metadata"]["run_id"] == started_body["metadata"]["run_id"]
            )
            assert retry.json()["metadata"]["replayed"] is True
            assert bridge.admit_calls == 1

            # 5. Starting an existing authorized project preserves project if admission fails
            draft_id = draft1.json()["id"]
            # Foreign tenant cannot start ORG_A's project -> 404
            holder["ctx"] = TenantContext(user_id=USER_B, organization_id=ORG_B)
            foreign_start = await client.post(
                f"/api/v1/research/projects/{draft_id}/start",
                headers={"Idempotency-Key": "start-foreign"},
                json={},
            )
            assert foreign_start.status_code == 404

            # Owner fails admission (debate mode -> 422); draft project remains intact in DRAFT!
            holder["ctx"] = TenantContext(user_id=USER_A, organization_id=ORG_A)
            bad_start = await client.post(
                f"/api/v1/research/projects/{draft_id}/start",
                headers={"Idempotency-Key": "start-bad-mode"},
                json={"mode": "debate"},
            )
            assert bad_start.status_code == 422

            check_draft = await client.get(f"/api/v1/research/projects/{draft_id}")
            assert check_draft.status_code == 200
            assert check_draft.json()["status"] == "pending"

            # Valid start on existing project creates run and updates project status
            ok_start = await client.post(
                f"/api/v1/research/projects/{draft_id}/start",
                headers={"Idempotency-Key": "start-ok-1"},
                json={"dry_run": False},
            )
            assert ok_start.status_code == 200, ok_start.text
            assert ok_start.json()["id"] == draft_id
            assert ok_start.json()["status"] == "in_progress"
            assert ok_start.json()["metadata"]["run_id"]
            await _wait_settled(
                exec_service, ok_start.json()["metadata"]["execution_id"]
            )
    finally:
        await exec_service.close()


def test_typed_http_error_mappings_never_leak_raw_exception_text() -> None:
    from sqlalchemy.exc import OperationalError

    from src.agents.llm_worker_base import PlanProviderUnavailableError
    from src.api.services.direct_execution_service import (
        RunAdmissionError,
        RunParamsConflictError,
    )
    from src.api.services.execution_authority_resolver import (
        ExecutionAuthorityRequiredError,
    )
    from src.api.services.launch_errors import map_launch_error
    from src.repositories.run_lifecycle_repository import RunCapExceededError

    secret = "SECRET-DB-PASSWORD-LEAK-CHECK-991"
    cases: list[tuple[Exception, int]] = [
        (
            WorkflowLaunchRejectedError("IDEMPOTENCY_KEY_REQUIRED", 400, "missing key"),
            400,
        ),
        (
            WorkflowLaunchRejectedError(
                "AUTHENTICATION_REQUIRED", 401, "auth required"
            ),
            401,
        ),
        (
            WorkflowLaunchRejectedError("TENANT_CONTEXT_REQUIRED", 403, "org required"),
            403,
        ),
        (WorkflowParentNotFoundError(), 404),
        (ExecutionAuthorityUnavailableError(secret), 404),
        (WorkflowIdempotencyConflictError(), 409),
        (WorkflowParentActiveError(), 409),
        (RunParamsConflictError(secret), 409),
        (RunIdempotencyConflictError(secret), 409),
        (ExecutionAuthorityRequiredError(secret), 422),
        (RunCapExceededError("RUN_CAP_EXCEEDED", secret), 429),
        (RuntimeError(f"Maximum concurrent executions (50) reached: {secret}"), 429),
        (PlanProviderUnavailableError(secret), 503),
        (RunAdmissionError(secret), 503),
        (OperationalError("SELECT 1", {}, Exception(secret)), 503),
        (RuntimeError(secret), 500),
    ]
    for exc, expected_status in cases:
        mapped = map_launch_error(exc, operation="test_op")
        assert mapped.status_code == expected_status, (exc, mapped.status_code)
        assert secret not in str(mapped.detail)
        if expected_status == 500:
            assert isinstance(mapped.detail, dict)
            assert mapped.detail["details"]["correlation_id"]


@pytest.mark.asyncio
async def test_honest_routing_preview_and_g16_hierarchical_cost_model(
    sqlite_factory: async_sessionmaker[AsyncSession],
) -> None:
    import httpx

    from src.ai_brain.router.query_analyzer import ComplexityLevel
    from src.ai_brain.router.routing_types import AgentAllocation, RoutingStrategy
    from src.api.services.workflow_launch_service import (
        compute_hierarchical_catalog_cost,
    )
    from src.core.contracts import CollaborationMode

    launch_service, exec_service, bridge = _stack(sqlite_factory)
    holder = {"ctx": TenantContext(user_id=USER_A, organization_id=ORG_A)}
    app = _build_p02c_app(
        launch_service, exec_service, sqlite_factory, tenant_holder=holder
    )
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            # 1. Routing recommendation preview: zero admission, zero provider calls,
            #    null unmeasured time/quality, pinned catalog pricing provenance.
            rec = await client.get(
                "/api/v1/query/routing/recommend",
                params={"query": "Summarize recent literature on sleep and memory"},
            )
            assert rec.status_code == 200, rec.text
            body = rec.json()
            assert body["eligible"] is True
            assert body["workflow_id"] == DEFAULT_RESEARCH_WORKFLOW_ID
            assert len(body["catalog_hash"]) == 64
            primary = body["routing_recommendation"]
            assert primary["estimated_time_seconds"] is None
            assert primary["estimated_quality"] is None
            assert primary["cost_source"] == "pinned_model_catalog"
            assert primary["estimated_cost"] > 0
            assert primary["pricing_provenance"]["price_digest"]
            assert primary["pricing_provenance"]["worker_count"] == 1
            assert primary["pricing_provenance"]["supervisor_count"] == 0
            assert primary["score_kind"] == "heuristic"
            assert bridge.admit_calls == 0

            # Ineligible multi-domain query matches launch candidate eligibility
            ineligible = await client.get(
                "/api/v1/query/routing/recommend",
                params={
                    "query": "Write a blog post and analyze quarterly revenue data"
                },
            )
            assert ineligible.status_code == 200, ineligible.text
            assert ineligible.json()["eligible"] is False
            assert ineligible.json()["rejection_code"] == "WORKFLOW_SHAPE_UNSUPPORTED"

            # 2. /api/v1/masr/estimate-cost uses G16 hierarchical cost model & provenance
            est = await client.post(
                "/api/v1/masr/estimate-cost",
                json={
                    "query": "Conduct a comprehensive multi-stage research study on neural scaling laws"
                },
            )
            assert est.status_code == 200, est.text
            est_body = est.json()
            assert est_body["cost_source"] == "pinned_model_catalog"
            assert est_body["pricing_provenance"]["price_digest"]
            assert est_body["score_kind"] == "heuristic"
            assert est_body["breakdown"]["total_cost"] == pytest.approx(
                est_body["estimated_cost"]
            )

            # 3. /api/v1/masr/evaluate-strategies reports null unmeasured quality/latency
            ev = await client.post(
                "/api/v1/masr/evaluate-strategies",
                json={
                    "query": "Summarize recent literature on sleep",
                    "strategies": ["balanced", "cost_efficient"],
                },
            )
            assert ev.status_code == 200, ev.text
            for comp in ev.json()["comparisons"]:
                assert comp["estimated_quality"] is None
                assert comp["estimated_latency_ms"] is None
                assert comp["cost_source"] == "pinned_model_catalog"
                assert comp["score_kind"] == "heuristic"

            # 4. Direct G16 hierarchical vs single-worker cost composition check
            base_decision = await exec_service.masr_router.route(
                query="Summarize sleep research",
                strategy=RoutingStrategy.BALANCED,
                execution_policy=RoutingExecutionPolicy.fixture(),
            )
            single_cost = compute_hierarchical_catalog_cost(
                base_decision,
                worker_types=["literature_review"],
                collaboration_mode=CollaborationMode.FAST_PATH,
            )
            hier_decision = dataclasses.replace(
                base_decision,
                collaboration_mode=CollaborationMode.HIERARCHICAL,
                agent_allocation=AgentAllocation(
                    supervisor_type="research",
                    worker_count=3,
                    worker_types=["literature_review", "methodology", "synthesis"],
                ),
            )
            hier_decision.complexity_analysis.level = ComplexityLevel.COMPLEX
            hier_cost = compute_hierarchical_catalog_cost(
                hier_decision,
                worker_types=["literature_review", "methodology", "synthesis"],
                collaboration_mode=CollaborationMode.HIERARCHICAL,
                supervisor_type="research",
            )
            assert single_cost.supervisor_costs == 0.0
            assert single_cost.coordination_overhead == 0.0
            assert single_cost.communication_costs == 0.0
            assert hier_cost.supervisor_count == 1
            assert hier_cost.worker_count == 3
            assert (hier_cost.supervisor_costs or 0.0) > 0.0
            assert (hier_cost.coordination_overhead or 0.0) > 0.0
            assert (hier_cost.communication_costs or 0.0) > 0.0
            assert (hier_cost.estimated_cost or 0.0) > (
                single_cost.estimated_cost or 0.0
            )

            # 5. Unpriced model fails honestly with estimated_cost=None (never assumed 0)
            unpriced_decision = SimpleNamespace(
                optimization_result=SimpleNamespace(
                    primary_model=SimpleNamespace(provider="custom", name="unpriced-x")
                ),
                agent_allocation=AgentAllocation(
                    supervisor_type="research",
                    worker_count=1,
                    worker_types=["literature_review"],
                ),
                collaboration_mode=CollaborationMode.FAST_PATH,
                complexity_analysis=base_decision.complexity_analysis,
            )
            unpriced = compute_hierarchical_catalog_cost(unpriced_decision)
            assert unpriced.estimated_cost is None
            assert unpriced.cost_source == "unpriced"

            # 6. MASR 500 error never leaks raw exception text
            internal_err = "masr internal diagnostic detail"
            app.state.masr_routing_service.estimate_cost = AsyncMock(  # type: ignore[method-assign]
                side_effect=RuntimeError(internal_err)
            )
            err_resp = await client.post(
                "/api/v1/masr/estimate-cost",
                json={"query": "boom"},
            )
            assert err_resp.status_code == 500
            assert internal_err not in err_resp.text
            assert err_resp.json()["error"]["details"]["correlation_id"]
    finally:
        await exec_service.close()


@pytest.mark.asyncio
async def test_h1_start_rejects_cross_project_and_cross_endpoint_key_and_preserves_terminal_status(
    sqlite_factory: async_sessionmaker[AsyncSession],
) -> None:
    import httpx

    launch_service, exec_service, bridge = _stack(sqlite_factory)
    holder = {"ctx": TenantContext(user_id=USER_A, organization_id=ORG_A)}
    app = _build_p02c_app(
        launch_service, exec_service, sqlite_factory, tenant_holder=holder
    )
    objective = "Summarize recent literature on sleep and memory"
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            # Create two draft projects with identical objective
            p1 = (
                await client.post(
                    "/api/v1/research/projects",
                    json={
                        "title": "Project 1",
                        "query": {"text": objective, "domains": ["research"]},
                    },
                )
            ).json()
            p2 = (
                await client.post(
                    "/api/v1/research/projects",
                    json={
                        "title": "Project 2",
                        "query": {"text": objective, "domains": ["research"]},
                    },
                )
            ).json()

            # Start Project 1 with key k1
            start_p1 = await client.post(
                f"/api/v1/research/projects/{p1['id']}/start",
                headers={"Idempotency-Key": "k-proj-1"},
                json={"dry_run": False},
            )
            assert start_p1.status_code == 200, start_p1.text
            p1_run_id = start_p1.json()["metadata"]["run_id"]
            await _wait_settled(
                exec_service, start_p1.json()["metadata"]["execution_id"]
            )
            assert bridge.admit_calls == 1

            # Cross-project reuse: starting Project 2 with Project 1's key -> 409, Project 2 untouched
            hijack_p2 = await client.post(
                f"/api/v1/research/projects/{p2['id']}/start",
                headers={"Idempotency-Key": "k-proj-1"},
                json={"dry_run": False},
            )
            assert hijack_p2.status_code == 409, hijack_p2.text
            assert hijack_p2.json()["error"]["code"] == "IDEMPOTENCY_CONFLICT"

            # Cross-endpoint reuse: launch /query/research with k-query-1, then try /projects/{p2}/start
            q_resp = await client.post(
                "/api/v1/query/research",
                headers={"Idempotency-Key": "k-query-1"},
                json={"query": objective, "dry_run": False},
            )
            assert q_resp.status_code == 200, q_resp.text
            await _wait_settled(exec_service, q_resp.json()["execution_id"])
            assert bridge.admit_calls == 2

            hijack_from_query = await client.post(
                f"/api/v1/research/projects/{p2['id']}/start",
                headers={"Idempotency-Key": "k-query-1"},
                json={"dry_run": False},
            )
            assert hijack_from_query.status_code == 409, hijack_from_query.text
            assert hijack_from_query.json()["error"]["code"] == "IDEMPOTENCY_CONFLICT"

            # Verify Project 2 remained untouched in DRAFT (status="pending", no workflow_id/run_id)
            async with sqlite_factory() as session:
                p2_row = await session.get(DBResearchProject, uuid.UUID(p2["id"]))
                assert p2_row is not None
                assert p2_row.status == ProjectStatus.DRAFT
                assert p2_row.workflow_id is None
                assert "run_id" not in (p2_row.project_metadata or {})

            # Mark Project 1 COMPLETED in DB, then replay POST /projects/{p1}/start with k-proj-1
            async with sqlite_factory() as session:
                p1_row = await session.get(DBResearchProject, uuid.UUID(p1["id"]))
                assert p1_row is not None
                p1_row.status = ProjectStatus.COMPLETED
                await session.commit()

            replay_p1 = await client.post(
                f"/api/v1/research/projects/{p1['id']}/start",
                headers={"Idempotency-Key": "k-proj-1"},
                json={"dry_run": False},
            )
            assert replay_p1.status_code == 200, replay_p1.text
            assert replay_p1.json()["status"] == "completed"
            assert replay_p1.json()["metadata"]["replayed"] is True
            assert replay_p1.json()["metadata"]["run_id"] == p1_run_id
            assert bridge.admit_calls == 2

            # Confirm DB status was NOT regressed back to IN_PROGRESS
            async with sqlite_factory() as session:
                p1_row = await session.get(DBResearchProject, uuid.UUID(p1["id"]))
                assert p1_row is not None
                assert p1_row.status == ProjectStatus.COMPLETED
    finally:
        await exec_service.close()


@pytest.mark.asyncio
async def test_h2_start_coalesces_concurrent_integrity_error_race(
    sqlite_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import httpx
    from sqlalchemy.exc import IntegrityError

    launch_service, exec_service, bridge = _stack(sqlite_factory)
    holder = {"ctx": TenantContext(user_id=USER_A, organization_id=ORG_A)}
    app = _build_p02c_app(
        launch_service, exec_service, sqlite_factory, tenant_holder=holder
    )
    objective = "Summarize recent literature on sleep and memory"
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            p1 = (
                await client.post(
                    "/api/v1/research/projects",
                    json={
                        "title": "Race Project",
                        "query": {"text": objective, "domains": ["research"]},
                    },
                )
            ).json()

            # Winning start commits project update + agent_runs
            winner = await client.post(
                f"/api/v1/research/projects/{p1['id']}/start",
                headers={"Idempotency-Key": "k-race-1"},
                json={"dry_run": False, "budget": {"max_cost_usd": "0.50"}},
            )
            assert winner.status_code == 200, winner.text
            win_body = winner.json()
            await _wait_settled(exec_service, win_body["metadata"]["execution_id"])
            assert bridge.admit_calls == 1

            # Simulate a concurrent racing loser that passed precheck before winner committed
            # and hits IntegrityError on INSERT into agent_runs.
            async def _raise_integrity(*_args: Any, **_kwargs: Any) -> Any:
                raise IntegrityError(
                    "INSERT INTO agent_runs",
                    {},
                    Exception("UNIQUE constraint failed: agent_runs.idempotency_key"),
                )

            monkeypatch.setattr(launch_service, "launch", _raise_integrity)

            # Identical retry coalesces onto the winner with replayed=True and 0 new dispatches.
            coalesced = await client.post(
                f"/api/v1/research/projects/{p1['id']}/start",
                headers={"Idempotency-Key": "k-race-1"},
                json={"dry_run": False, "budget": {"max_cost_usd": "0.50"}},
            )
            assert coalesced.status_code == 200, coalesced.text
            assert coalesced.json()["id"] == p1["id"]
            assert coalesced.json()["metadata"]["replayed"] is True
            assert (
                coalesced.json()["metadata"]["run_id"] == win_body["metadata"]["run_id"]
            )
            assert (
                coalesced.json()["metadata"]["execution_id"]
                == win_body["metadata"]["execution_id"]
            )
            assert bridge.admit_calls == 1

            # Conflicting payload (different budget) hitting IntegrityError still fails closed with 409.
            mismatch = await client.post(
                f"/api/v1/research/projects/{p1['id']}/start",
                headers={"Idempotency-Key": "k-race-1"},
                json={"dry_run": False, "budget": {"max_cost_usd": "0.25"}},
            )
            assert mismatch.status_code == 409
            assert mismatch.json()["error"]["code"] == "IDEMPOTENCY_CONFLICT"
    finally:
        await exec_service.close()


@pytest.mark.asyncio
async def test_h3_create_and_start_cross_action_key_collision_leaves_zero_orphan_project(
    sqlite_factory: async_sessionmaker[AsyncSession],
) -> None:
    import httpx

    launch_service, exec_service, bridge = _stack(sqlite_factory)
    holder = {"ctx": TenantContext(user_id=USER_A, organization_id=ORG_A)}
    app = _build_p02c_app(
        launch_service, exec_service, sqlite_factory, tenant_holder=holder
    )
    objective = "Summarize recent literature on sleep and memory"
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            # Pre-seed agent_runs via /query/research under the exact create-project namespaced key
            seeded = await client.post(
                "/api/v1/query/research",
                headers={"Idempotency-Key": "create-project:k-cross"},
                json={"query": objective, "dry_run": False},
            )
            assert seeded.status_code == 200, seeded.text
            await _wait_settled(exec_service, seeded.json()["execution_id"])
            assert bridge.admit_calls == 1

            # Now call POST /projects create-and-start with Idempotency-Key: k-cross and same objective
            conflict = await client.post(
                "/api/v1/research/projects",
                headers={"Idempotency-Key": "k-cross"},
                json={
                    "title": "Orphan Candidate",
                    "query": {"text": objective, "domains": ["research"]},
                    "auto_start": True,
                    "dry_run": False,
                },
            )
            assert conflict.status_code == 409, conflict.text
            assert conflict.json()["error"]["code"] == "IDEMPOTENCY_CONFLICT"
            assert bridge.admit_calls == 1

            # Zero orphan research_projects rows exist!
            async with sqlite_factory() as session:
                projects = (
                    (await session.execute(select(DBResearchProject))).scalars().all()
                )
                assert projects == []
    finally:
        await exec_service.close()


@pytest.mark.asyncio
async def test_m1_authority_reference_create_and_start_commits_atomically_and_is_idempotent(
    sqlite_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import httpx
    from sqlalchemy.exc import OperationalError

    launch_service, exec_service, bridge = _stack(sqlite_factory)
    holder = {"ctx": TenantContext(user_id=USER_A, organization_id=ORG_A)}
    app = _build_p02c_app(
        launch_service, exec_service, sqlite_factory, tenant_holder=holder
    )
    objective = "Summarize recent literature on sleep and memory"

    # Seed valid fast_path authority rows in ORG_A that pass real topology admission
    from src.core.contracts import (
        ExecutionBudget,
        FallbackMode,
        ProviderModelPolicy,
        ProviderModelRoute,
        WorkerAssignment,
    )
    from src.models.execution_authority import ExecutionAuthorityBinding
    from tests.integration.crash_fixtures import _AllocStub, _RoutingDecisionStub

    def _fast_path_binding(run_id: str, authority_id: str) -> ExecutionAuthorityBinding:
        now = datetime.now(UTC)
        raw = ExecutionAuthorityBinding.create_for_test(
            authority_id=authority_id,
            authority_version="1",
            run_id=run_id,
            workflow_definition_id="workflow-1",
            routing_policy_id="policy-1",
            strategy="balanced",
            collaboration_mode="fast_path",
            domains=("research",),
            supervisor_id=None,
            supervisor_type=None,
            workers=(
                WorkerAssignment(
                    worker_id="worker-1",
                    worker_type="literature_review",
                    objective="Find sources",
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
                max_total_tokens=10000,
                max_tool_invocations=0,
                max_parallel_tasks=1,
                max_attempts_per_task=1,
                task_timeout_seconds=60,
            ),
            stop_conditions=("complete",),
            evaluator_requirements=(),
            deadline=now + timedelta(minutes=10),
            compiled_at=now,
        )
        return dataclasses.replace(
            raw,
            run=raw.run.model_copy(update={"tenant_id": ORG_A}),
        )

    binding_fail = _fast_path_binding("m1-run-fail", "m1-auth-fail")
    binding_ok = _fast_path_binding("m1-run-ok", "m1-auth-ok")
    async with sqlite_factory() as session:
        auth_repo = ExecutionAuthorityRepository(session)
        await auth_repo.create(binding_fail, organization_id=ORG_A, is_template=False)
        await auth_repo.create(binding_ok, organization_id=ORG_A, is_template=False)
        await session.commit()

    exec_service.masr_router.route = AsyncMock(  # type: ignore[method-assign]
        return_value=_RoutingDecisionStub(
            collaboration_mode="fast_path",
            agent_allocation=_AllocStub(
                supervisor_type="research",
                worker_count=1,
                worker_types=["literature_review"],
            ),
        )
    )

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            # 1. Commit failure rolls back BOTH project and run with zero background dispatch!
            from src.api.routes import research as research_route

            original_safe_commit = research_route._safe_commit

            async def _boom_commit(_repo: Any) -> None:
                raise OperationalError("COMMIT", {}, Exception("simulated commit fail"))

            monkeypatch.setattr(research_route, "_safe_commit", _boom_commit)
            failed = await client.post(
                "/api/v1/research/projects",
                headers={"Idempotency-Key": "m1-fail-key"},
                json={
                    "title": "Rollback Auth Project",
                    "query": {"text": objective, "domains": ["research"]},
                    "authority_reference": {
                        "authority_id": "m1-auth-fail",
                        "authority_version": "1",
                    },
                },
            )
            assert failed.status_code == 503
            assert bridge.execute_calls == 0

            async with sqlite_factory() as session:
                assert (
                    await session.execute(select(DBResearchProject))
                ).scalars().all() == []
                assert (await session.execute(select(AgentRun))).scalars().all() == []

            # 2. Restored commit persists project + run atomically, dispatches once, and replays idempotently
            monkeypatch.setattr(research_route, "_safe_commit", original_safe_commit)
            payload = {
                "title": "Atomic Auth Project",
                "query": {"text": objective, "domains": ["research"]},
                "authority_reference": {
                    "authority_id": "m1-auth-ok",
                    "authority_version": "1",
                },
            }
            created = await client.post(
                "/api/v1/research/projects",
                headers={"Idempotency-Key": "m1-ok-key"},
                json=payload,
            )
            assert created.status_code == 201, created.text
            created_body = created.json()
            assert created_body["status"] == "in_progress"
            assert created_body["metadata"]["run_id"] == "m1-run-ok"
            await _wait_settled(exec_service, created_body["metadata"]["execution_id"])
            assert bridge.execute_calls == 1

            replayed = await client.post(
                "/api/v1/research/projects",
                headers={"Idempotency-Key": "m1-ok-key"},
                json=payload,
            )
            assert replayed.status_code == 201, replayed.text
            assert replayed.json()["id"] == created_body["id"]
            assert replayed.json()["metadata"]["replayed"] is True
            assert bridge.execute_calls == 1

            conflict = await client.post(
                "/api/v1/research/projects",
                headers={"Idempotency-Key": "m1-ok-key"},
                json={**payload, "title": "Different Auth Title"},
            )
            assert conflict.status_code == 409
    finally:
        await exec_service.close()


@pytest.mark.asyncio
async def test_m2_budget_and_topology_errors_never_leak_internal_details_in_422(
    sqlite_factory: async_sessionmaker[AsyncSession],
) -> None:
    import httpx

    from src.ai_brain.integration.execution_plan_topology import (
        ExecutionTopologyUnsupportedError,
    )
    from src.core.budget import BudgetDimension, BudgetExceededError

    launch_service, exec_service, _bridge = _stack(sqlite_factory)
    holder = {"ctx": TenantContext(user_id=USER_A, organization_id=ORG_A)}
    app = _build_p02c_app(
        launch_service, exec_service, sqlite_factory, tenant_holder=holder
    )
    secret = "INTERNAL-PRICING-ENGINE-SECRET-7741"
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            for exc in (
                BudgetExceededError(
                    BudgetDimension.COST,
                    limit=1,
                    used=2,
                    detail=f"cannot price: {secret}",
                ),
                ExecutionTopologyUnsupportedError(
                    f"internal topology detail: {secret}"
                ),
            ):
                exec_service.admit_trusted_execution = AsyncMock(side_effect=exc)  # type: ignore[method-assign]
                resp = await client.post(
                    "/api/v1/query/research",
                    headers={"Idempotency-Key": f"m2-{uuid.uuid4().hex}"},
                    json={"query": "Summarize recent literature on sleep and memory"},
                )
                assert resp.status_code == 422, resp.text
                assert secret not in resp.text
    finally:
        await exec_service.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "launch_only_extra",
    [
        {"mode": "debate"},
        {"parent_run_id": "run-123"},
        {"workflow_version": "1"},
        {"budget": {"max_total_tokens": 1000}},
        {"provider_policy_id": "research.single-worker.policy"},
    ],
)
async def test_m3_draft_mode_rejects_launch_only_options_with_422(
    sqlite_factory: async_sessionmaker[AsyncSession],
    launch_only_extra: dict[str, Any],
) -> None:
    import httpx

    launch_service, exec_service, bridge = _stack(sqlite_factory)
    holder = {"ctx": TenantContext(user_id=USER_A, organization_id=ORG_A)}
    app = _build_p02c_app(
        launch_service, exec_service, sqlite_factory, tenant_holder=holder
    )
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            resp = await client.post(
                "/api/v1/research/projects",
                headers={"Idempotency-Key": f"m3-{uuid.uuid4().hex}"},
                json={
                    "title": "Invalid Draft Options",
                    "query": {
                        "text": "Summarize sleep and memory literature",
                        "domains": ["research"],
                    },
                    **launch_only_extra,
                },
            )
            assert resp.status_code == 422, resp.text
            assert resp.json()["error"]["code"] == "LAUNCH_OPTIONS_REQUIRE_START"
            assert bridge.admit_calls == 0

            # Explicit default values (dry_run=False, mode=None) remain valid draft requests.
            ok_draft = await client.post(
                "/api/v1/research/projects",
                json={
                    "title": "Explicit Default Draft",
                    "query": {
                        "text": "Summarize sleep and memory literature",
                        "domains": ["research"],
                    },
                    "dry_run": False,
                    "mode": None,
                },
            )
            assert ok_draft.status_code == 201, ok_draft.text
    finally:
        await exec_service.close()


@pytest.mark.asyncio
async def test_l1_masr_preserves_http_exception_and_l2_query_convenience_bounds_and_domains(
    sqlite_factory: async_sessionmaker[AsyncSession],
) -> None:
    import httpx
    from fastapi import HTTPException

    launch_service, exec_service, bridge = _stack(sqlite_factory)
    holder = {"ctx": TenantContext(user_id=USER_A, organization_id=ORG_A)}
    app = _build_p02c_app(
        launch_service, exec_service, sqlite_factory, tenant_holder=holder
    )
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            # L1: HTTPException raised inside MASRRoutingService must not become 500
            app.state.masr_routing_service.estimate_cost = AsyncMock(  # type: ignore[method-assign]
                side_effect=HTTPException(status_code=403, detail="forbidden")
            )
            masr_resp = await client.post(
                "/api/v1/masr/estimate-cost",
                json={"query": "test"},
            )
            assert masr_resp.status_code == 403

            # L2a: near-2000-char query on convenience endpoints returns 422, never 500
            long_query = "a" * 1990
            for path in (
                "/api/v1/query/literature",
                "/api/v1/query/methodology",
                "/api/v1/query/comparison",
            ):
                resp = await client.post(
                    path,
                    params={"query": long_query},
                    headers={"Idempotency-Key": f"l2-long-{uuid.uuid4().hex}"},
                )
                assert resp.status_code == 422, (path, resp.status_code, resp.text)

            # L2b: unsupported domain on reference-free launch returns 422; supported domain is hashed
            bad_dom = await client.post(
                "/api/v1/query/research",
                headers={"Idempotency-Key": "l2-bad-dom"},
                json={
                    "query": "Summarize recent literature on sleep and memory",
                    "domains": ["finance"],
                },
            )
            assert bad_dom.status_code == 422, bad_dom.text
            assert bad_dom.json()["error"]["code"] == "WORKFLOW_SHAPE_UNSUPPORTED"
            assert bridge.admit_calls == 0

            good_dom = await client.post(
                "/api/v1/query/research",
                headers={"Idempotency-Key": "l2-good-dom"},
                json={
                    "query": "Summarize recent literature on sleep and memory",
                    "domains": ["research"],
                    "dry_run": False,
                },
            )
            assert good_dom.status_code == 200, good_dom.text
            await _wait_settled(exec_service, good_dom.json()["execution_id"])

            # Replaying same key without domains conflicts because domains are bound in launch_digest
            dom_conflict = await client.post(
                "/api/v1/query/research",
                headers={"Idempotency-Key": "l2-good-dom"},
                json={
                    "query": "Summarize recent literature on sleep and memory",
                    "domains": [],
                    "dry_run": False,
                },
            )
            assert dom_conflict.status_code == 409
    finally:
        await exec_service.close()


_STOCK_OBJECTIVE = "Compare stock prices of Apple and Microsoft"


@pytest.mark.asyncio
async def test_stock_question_service_selection_explicit_vs_omitted_and_allowlist(
    sqlite_factory: async_sessionmaker[AsyncSession],
) -> None:
    catalog = _catalog_with_test_variants()
    launch_service, exec_service, bridge = _stack(sqlite_factory, catalog=catalog)
    route_spy = AsyncMock(wraps=exec_service.masr_router.route)
    exec_service.masr_router.route = route_spy  # type: ignore[method-assign]
    ctx = TenantContext(user_id=USER_A, organization_id=ORG_A)
    (default_entry,) = default_workflow_entries()
    try:
        # Explicit allowlisted research.single-worker/1 admits stock objective
        explicit = await launch_service.launch(
            _request(
                workflow_id=DEFAULT_RESEARCH_WORKFLOW_ID,
                objective=_STOCK_OBJECTIVE,
                dry_run=True,
            ),
            tenant_context=ctx,
            idempotency_key="stock-explicit-1",
            execution_policy=RoutingExecutionPolicy.fixture(),
            fixture_result={"summary": "ok"},
        )
        assert explicit.replayed is False
        assert explicit.workflow_id == DEFAULT_RESEARCH_WORKFLOW_ID
        assert bridge.admit_calls == 1
        admitted_plan = bridge.admitted_plans[-1]
        assert [w.worker_type for w in admitted_plan.routing_decision.workers] == list(
            default_entry.routing_policy.worker_types
        )
        assert (
            admitted_plan.routing_decision.workers[0].tool_allowlist
            == default_entry.tool_allowlist
        )
        assert (
            admitted_plan.routing_decision.provider_model_policy.provider_allowlist
            == default_entry.routing_policy.provider_allowlist
        )
        assert (
            admitted_plan.routing_decision.provider_model_policy.primary.provider
            in default_entry.routing_policy.provider_allowlist
        )
        assert admitted_plan.routing_decision.budget == default_entry.budget_ceiling
        await _wait_settled(exec_service, explicit.execution_id)

        # Same objective with omitted workflow_id fails fit check (422)
        before_omitted = route_spy.await_count
        with pytest.raises(WorkflowLaunchRejectedError) as exc_omitted:
            await launch_service.launch(
                WorkflowLaunchRequest(
                    workflow_id=None,
                    objective=_STOCK_OBJECTIVE,
                ),
                tenant_context=ctx,
                idempotency_key="stock-omitted-1",
                execution_policy=RoutingExecutionPolicy.fixture(),
            )
        assert (exc_omitted.value.code, exc_omitted.value.http_status) == (
            "WORKFLOW_SHAPE_UNSUPPORTED",
            422,
        )
        assert route_spy.await_count == before_omitted + 1
        assert bridge.admit_calls == 1

        # Enabled test-only research.verified-synthesis/2 explicit -> 422 at fit check
        before_variant = route_spy.await_count
        with pytest.raises(WorkflowLaunchRejectedError) as exc_variant:
            await launch_service.launch(
                WorkflowLaunchRequest(
                    workflow_id=TEST_VERIFIED_SYNTHESIS_WORKFLOW_ID,
                    workflow_version="2",
                    objective=_STOCK_OBJECTIVE,
                ),
                tenant_context=ctx,
                idempotency_key="stock-variant-1",
                execution_policy=RoutingExecutionPolicy.fixture(),
            )
        assert (exc_variant.value.code, exc_variant.value.http_status) == (
            "WORKFLOW_SHAPE_UNSUPPORTED",
            422,
        )
        assert route_spy.await_count == before_variant + 1
        assert bridge.admit_calls == 1

        # Display name, unknown version, and crafted ID -> 404 before routing
        before_404 = route_spy.await_count
        for bad_id, bad_ver, key in [
            ("Single-worker research", None, "stock-404-display"),
            (DEFAULT_RESEARCH_WORKFLOW_ID, "2", "stock-404-version"),
            (f"{DEFAULT_RESEARCH_WORKFLOW_ID} stock", None, "stock-404-crafted"),
        ]:
            with pytest.raises(WorkflowLaunchRejectedError) as exc_404:
                await launch_service.launch(
                    WorkflowLaunchRequest(
                        workflow_id=bad_id,
                        workflow_version=bad_ver,
                        objective=_STOCK_OBJECTIVE,
                    ),
                    tenant_context=ctx,
                    idempotency_key=key,
                    execution_policy=RoutingExecutionPolicy.fixture(),
                )
            assert (exc_404.value.code, exc_404.value.http_status) == (
                "WORKFLOW_NOT_FOUND",
                404,
            )
        assert route_spy.await_count == before_404
        assert bridge.admit_calls == 1
    finally:
        await exec_service.close()


def test_stock_question_allowlist_is_pinned_to_v1_literal() -> None:
    assert frozenset({("research.single-worker", "1")}) == _STOCK_QUESTION_WORKFLOWS


@pytest.mark.asyncio
async def test_stock_question_rejects_enabled_same_id_v2_at_fit_check(
    sqlite_factory: async_sessionmaker[AsyncSession],
) -> None:
    (default_entry,) = default_workflow_entries()
    v2_entry = default_entry.model_copy(
        update={
            "workflow": default_entry.workflow.model_copy(
                update={"workflow_version": "2"}
            )
        }
    )
    catalog = ExecutableWorkflowCatalog(
        (v2_entry,), registered_workers=tuple(AGENT_KEYS)
    )
    launch_service, exec_service, bridge = _stack(sqlite_factory, catalog=catalog)
    route_spy = AsyncMock(wraps=exec_service.masr_router.route)
    exec_service.masr_router.route = route_spy  # type: ignore[method-assign]
    ctx = TenantContext(user_id=USER_A, organization_id=ORG_A)
    try:
        with pytest.raises(WorkflowLaunchRejectedError) as exc_v2:
            await launch_service.launch(
                WorkflowLaunchRequest(
                    workflow_id=DEFAULT_RESEARCH_WORKFLOW_ID,
                    workflow_version="2",
                    objective=_STOCK_OBJECTIVE,
                ),
                tenant_context=ctx,
                idempotency_key="stock-v2-1",
                execution_policy=RoutingExecutionPolicy.fixture(),
            )
        assert (exc_v2.value.code, exc_v2.value.http_status) == (
            "WORKFLOW_SHAPE_UNSUPPORTED",
            422,
        )
        assert route_spy.await_count == 1
        assert bridge.admit_calls == 0
    finally:
        await exec_service.close()


@pytest.mark.asyncio
async def test_stock_question_service_preview_explicit_vs_omitted(
    sqlite_factory: async_sessionmaker[AsyncSession],
) -> None:
    launch_service, exec_service, _bridge = _stack(sqlite_factory)
    try:
        explicit_preview = await launch_service.preview(
            WorkflowLaunchRequest(
                workflow_id=DEFAULT_RESEARCH_WORKFLOW_ID,
                objective=_STOCK_OBJECTIVE,
            )
        )
        assert explicit_preview.eligible is True
        assert explicit_preview.workflow_id == DEFAULT_RESEARCH_WORKFLOW_ID

        omitted_preview = await launch_service.preview(
            WorkflowLaunchRequest(
                workflow_id=None,
                objective=_STOCK_OBJECTIVE,
            )
        )
        assert omitted_preview.eligible is False
        assert omitted_preview.rejection_code == "WORKFLOW_SHAPE_UNSUPPORTED"
    finally:
        await exec_service.close()


def test_stock_question_golden_digests_unchanged_for_explicit_and_omitted_id() -> None:
    svc = WorkflowLaunchService(_catalog())
    expected = {
        "Summarize recent literature on sleep and memory": (
            "f27f42daa0f1eafdc67f3378f59568884cc6735e3987d07d744c30846a547346"
        ),
        _STOCK_OBJECTIVE: (
            "f80c9eca0ce66954eff7c0f77b507ca2bd8d5912e64b9bdedb1807b510fadb28"
        ),
    }
    for objective, golden_digest in expected.items():
        explicit = svc.select(
            WorkflowLaunchRequest(
                workflow_id=DEFAULT_RESEARCH_WORKFLOW_ID,
                objective=objective,
            ),
            requester="user-golden",
            idempotency_key="golden-key",
        )
        omitted = svc.select(
            WorkflowLaunchRequest(
                workflow_id=None,
                objective=objective,
            ),
            requester="user-golden",
            idempotency_key="golden-key",
        )
        assert explicit.launch_digest == golden_digest
        assert omitted.launch_digest == golden_digest


@pytest.mark.asyncio
async def test_stock_question_http_launch_and_replay_pins(
    sqlite_factory: async_sessionmaker[AsyncSession],
) -> None:
    import httpx

    launch_service, exec_service, bridge = _stack(sqlite_factory)
    route_spy = AsyncMock(wraps=exec_service.masr_router.route)
    exec_service.masr_router.route = route_spy  # type: ignore[method-assign]
    holder = {"ctx": TenantContext(user_id=USER_A, organization_id=ORG_A)}
    app = _build_p02c_app(
        launch_service, exec_service, sqlite_factory, tenant_holder=holder
    )
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            # Explicit workflow_id with no domains -> 200
            explicit = await client.post(
                "/api/v1/query/research",
                headers={"Idempotency-Key": "http-stock-explicit-1"},
                json={
                    "query": _STOCK_OBJECTIVE,
                    "workflow_id": DEFAULT_RESEARCH_WORKFLOW_ID,
                    "dry_run": False,
                },
            )
            assert explicit.status_code == 200, explicit.text
            explicit_body = explicit.json()
            assert explicit_body["replayed"] is False
            assert bridge.admit_calls == 1
            await _wait_settled(exec_service, explicit_body["execution_id"])

            # Replay pin (b): explicit success, then omitted ID with same key -> 200 replayed
            replayed = await client.post(
                "/api/v1/query/research",
                headers={"Idempotency-Key": "http-stock-explicit-1"},
                json={
                    "query": _STOCK_OBJECTIVE,
                    "dry_run": False,
                },
            )
            assert replayed.status_code == 200, replayed.text
            replayed_body = replayed.json()
            assert replayed_body["replayed"] is True
            assert replayed_body["run_id"] == explicit_body["run_id"]
            assert bridge.admit_calls == 1

            # Omitted workflow_id with new key -> 422 from fit check (route spy awaited)
            before_omitted = route_spy.await_count
            omitted = await client.post(
                "/api/v1/query/research",
                headers={"Idempotency-Key": "http-stock-refusal-first"},
                json={
                    "query": _STOCK_OBJECTIVE,
                    "dry_run": False,
                },
            )
            assert omitted.status_code == 422, omitted.text
            assert omitted.json()["error"]["code"] == "WORKFLOW_SHAPE_UNSUPPORTED"
            assert route_spy.await_count == before_omitted + 1
            assert bridge.admit_calls == 1

            # Replay pin (c): refusal first, then explicit with same key -> 200 admitted
            after_refusal = await client.post(
                "/api/v1/query/research",
                headers={"Idempotency-Key": "http-stock-refusal-first"},
                json={
                    "query": _STOCK_OBJECTIVE,
                    "workflow_id": DEFAULT_RESEARCH_WORKFLOW_ID,
                    "dry_run": False,
                },
            )
            assert after_refusal.status_code == 200, after_refusal.text
            assert after_refusal.json()["replayed"] is False
            assert bridge.admit_calls == 2
            await _wait_settled(exec_service, after_refusal.json()["execution_id"])

            # Explicit workflow_id with domains=["finance"] -> 422 before MASR
            before_finance_domain = route_spy.await_count
            bad_dom = await client.post(
                "/api/v1/query/research",
                headers={"Idempotency-Key": "http-stock-finance-domain"},
                json={
                    "query": _STOCK_OBJECTIVE,
                    "workflow_id": DEFAULT_RESEARCH_WORKFLOW_ID,
                    "domains": ["finance"],
                    "dry_run": False,
                },
            )
            assert bad_dom.status_code == 422, bad_dom.text
            assert bad_dom.json()["error"]["code"] == "WORKFLOW_SHAPE_UNSUPPORTED"
            assert route_spy.await_count == before_finance_domain
            assert bridge.admit_calls == 2
    finally:
        await exec_service.close()


@pytest.mark.asyncio
async def test_stock_question_http_preview_explicit_vs_omitted(
    sqlite_factory: async_sessionmaker[AsyncSession],
) -> None:
    import httpx

    launch_service, exec_service, bridge = _stack(sqlite_factory)
    holder = {"ctx": TenantContext(user_id=USER_A, organization_id=ORG_A)}
    app = _build_p02c_app(
        launch_service, exec_service, sqlite_factory, tenant_holder=holder
    )
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            explicit = await client.get(
                "/api/v1/query/routing/recommend",
                params={
                    "query": _STOCK_OBJECTIVE,
                    "workflow_id": DEFAULT_RESEARCH_WORKFLOW_ID,
                },
            )
            assert explicit.status_code == 200, explicit.text
            assert explicit.json()["eligible"] is True
            assert explicit.json()["workflow_id"] == DEFAULT_RESEARCH_WORKFLOW_ID

            omitted = await client.get(
                "/api/v1/query/routing/recommend",
                params={"query": _STOCK_OBJECTIVE},
            )
            assert omitted.status_code == 200, omitted.text
            assert omitted.json()["eligible"] is False
            assert omitted.json()["rejection_code"] == "WORKFLOW_SHAPE_UNSUPPORTED"
            assert bridge.admit_calls == 0
    finally:
        await exec_service.close()


@pytest.mark.asyncio
async def test_stock_question_projects_create_start_and_replay_pins(
    sqlite_factory: async_sessionmaker[AsyncSession],
) -> None:
    import httpx

    launch_service, exec_service, bridge = _stack(sqlite_factory)
    holder = {"ctx": TenantContext(user_id=USER_A, organization_id=ORG_A)}
    app = _build_p02c_app(
        launch_service, exec_service, sqlite_factory, tenant_holder=holder
    )
    base_payload = {
        "title": "Stock Research Project",
        "query": {"text": _STOCK_OBJECTIVE, "domains": ["research"]},
    }
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            # Create-and-start with auto_start=True and omitted workflow_id -> 422, 0 rows
            omitted_cas = await client.post(
                "/api/v1/research/projects",
                headers={"Idempotency-Key": "proj-stock-omitted"},
                json={**base_payload, "auto_start": True, "dry_run": False},
            )
            assert omitted_cas.status_code == 422, omitted_cas.text
            assert omitted_cas.json()["error"]["code"] == "WORKFLOW_SHAPE_UNSUPPORTED"
            async with sqlite_factory() as session:
                assert (
                    len(
                        (await session.execute(select(DBResearchProject)))
                        .scalars()
                        .all()
                    )
                    == 0
                )
                assert (
                    len((await session.execute(select(AgentRun))).scalars().all()) == 0
                )

            # Create-and-start with auto_start=True and explicit workflow_id -> 201 started
            explicit_cas = await client.post(
                "/api/v1/research/projects",
                headers={"Idempotency-Key": "proj-stock-explicit"},
                json={
                    **base_payload,
                    "auto_start": True,
                    "workflow_id": DEFAULT_RESEARCH_WORKFLOW_ID,
                    "dry_run": False,
                },
            )
            assert explicit_cas.status_code == 201, explicit_cas.text
            explicit_body = explicit_cas.json()
            assert explicit_body["status"] == "in_progress"
            assert explicit_body["metadata"]["replayed"] is False
            assert bridge.admit_calls == 1
            await _wait_settled(exec_service, explicit_body["metadata"]["execution_id"])

            # Replay pin (d): omitted workflow_id with auto_start=True -> replayed project
            replay_cas = await client.post(
                "/api/v1/research/projects",
                headers={"Idempotency-Key": "proj-stock-explicit"},
                json={**base_payload, "auto_start": True, "dry_run": False},
            )
            assert replay_cas.status_code == 201, replay_cas.text
            assert replay_cas.json()["id"] == explicit_body["id"]
            assert (
                replay_cas.json()["metadata"]["run_id"]
                == explicit_body["metadata"]["run_id"]
            )
            assert replay_cas.json()["metadata"]["replayed"] is True
            assert bridge.admit_calls == 1

            # Replay pin (d): omitted workflow_id with auto_start=False -> 409
            draft_conflict = await client.post(
                "/api/v1/research/projects",
                headers={"Idempotency-Key": "proj-stock-explicit"},
                json={**base_payload, "auto_start": False, "dry_run": False},
            )
            assert draft_conflict.status_code == 409, draft_conflict.text

            # Draft project + project start: omitted -> 422, explicit -> 200 started
            draft = await client.post(
                "/api/v1/research/projects",
                headers={"Idempotency-Key": "proj-stock-draft"},
                json={**base_payload, "title": "Stock Draft"},
            )
            assert draft.status_code == 201, draft.text
            draft_id = draft.json()["id"]

            omitted_start = await client.post(
                f"/api/v1/research/projects/{draft_id}/start",
                headers={"Idempotency-Key": "proj-stock-start-omitted"},
                json={"dry_run": False},
            )
            assert omitted_start.status_code == 422, omitted_start.text
            assert omitted_start.json()["error"]["code"] == "WORKFLOW_SHAPE_UNSUPPORTED"
            assert bridge.admit_calls == 1

            explicit_start = await client.post(
                f"/api/v1/research/projects/{draft_id}/start",
                headers={"Idempotency-Key": "proj-stock-start-explicit"},
                json={
                    "workflow_id": DEFAULT_RESEARCH_WORKFLOW_ID,
                    "dry_run": False,
                },
            )
            assert explicit_start.status_code == 200, explicit_start.text
            assert explicit_start.json()["id"] == draft_id
            assert explicit_start.json()["status"] == "in_progress"
            assert bridge.admit_calls == 2
            await _wait_settled(
                exec_service, explicit_start.json()["metadata"]["execution_id"]
            )
    finally:
        await exec_service.close()
