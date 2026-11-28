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
    ExecutableWorkflowCatalog,
    WorkflowCatalogError,
    default_workflow_entries,
)
from src.api.services.workflow_launch_service import (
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
from src.services.prompts.agent_prompts import get_agent_prompt_pin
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
]


class _RealTopologyCountingBridge:
    """Runs the real ExecutionPlanTopologyExecutor.admit and counts dispatches."""

    def __init__(self) -> None:
        self.admit_calls = 0
        self.execute_calls = 0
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
        _catalog(),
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
        assert expected_pin.version == "1.1.0"
        assert expected_pin.content_sha256 is not None

        async with sqlite_factory() as session:
            snapshot = await RunConfigSnapshotRepository(session).get_by_run(
                result.run_id, organization_id=ORG_A
            )
            assert snapshot is not None
            assert snapshot.content_sha256 == hash_configuration(snapshot.configuration)

            pinned = PinnedVersions.model_validate(snapshot.pinned_versions)
            assert (
                pinned.version_of(PinnedComponentKind.PROMPT, expected_pin.component_id)
                == "1.1.0"
            )
            assert (
                pinned.content_hash_of(
                    PinnedComponentKind.PROMPT, expected_pin.component_id
                )
                == expected_pin.content_sha256
            )
            assert snapshot.configuration["prompt_pins"] == [
                expected_pin.model_dump(mode="json")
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
