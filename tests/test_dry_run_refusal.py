"""Red-first TDD tests for dry_run:true refusal and live workflow budget ceiling."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
import pytest_asyncio
from fastapi import BackgroundTasks, HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from structlog.testing import capture_logs

from src.agents import llm_worker_base
from src.agents.integrations import mcp_tool_specs
from src.ai_brain.integration.execution_plan_topology import (
    ExecutionPlanTopologyExecutor,
    PlanExecutionResult,
    WorkerOutcome,
    WorkerOutcomeStatus,
)
from src.ai_brain.integration.masr_supervisor_bridge import MASRSupervisorBridge
from src.ai_brain.providers.base_provider import ModelRequest, ModelResponse
from src.ai_brain.router.execution_plan_compiler import ExecutionPlanCompiler
from src.ai_brain.router.factory import settings_to_router_config
from src.ai_brain.router.masr import MASRouter
from src.api.middleware.idempotency import (
    IdempotencyMiddleware,
    InMemoryIdempotencyStore,
)
from src.api.routes import query_api, research, runs, workflows
from src.api.services import component_catalog
from src.api.services.direct_execution_service import DirectExecutionService
from src.api.services.execution_authority_resolver import (
    PersistedExecutionAuthorityResolver,
)
from src.api.services.workflow_catalog import (
    DEFAULT_RESEARCH_WORKFLOW_ID,
    ExecutableWorkflowCatalog,
    default_workflow_entries,
)
from src.api.services.workflow_launch_service import WorkflowLaunchService
from src.auth.models import TokenPayload
from src.core.config import get_settings, settings
from src.core.kernel.component_keys import AGENT_KEYS
from src.middleware.auth_middleware import get_jwt_service
from src.middleware.tenant_context import TenantContext
from src.models.db.artifact import AgentArtifact
from src.models.db.base import Base
from src.models.db.capability import AgentCapabilityGrant
from src.models.db.claim_support import AgentClaimSupport
from src.models.db.evaluation_result import AgentEvaluationResult
from src.models.db.evidence import AgentEvidence
from src.models.db.execution_authority import AgentExecutionAuthority
from src.models.db.model_call_reservation import ModelCallReservation
from src.models.db.research_project import ResearchProject as DBResearchProject
from src.models.db.research_result import ResearchResult
from src.models.db.run_config_snapshot import AgentRunConfigSnapshot
from src.models.db.run_event import AgentRunEvent, AgentRunEventOutbox
from src.models.db.run_lifecycle import AgentRun, AgentRunTask, AgentTaskAttempt
from src.models.db.session import get_session
from src.models.db.tool_invocation import AgentToolInvocation
from src.models.db.workflow_checkpoint import WorkflowCheckpoint
from src.models.execution_authority import ExecutionAuthorityReference
from src.models.research_project import ResearchQuery
from src.repositories.research_repository import ResearchRepository
from tests.e2e.fixture_workbench import (
    FixtureDeepSeekProvider,
    install_fixture_workbench_adapters,
)

ORG_A = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
USER_A = "11111111-1111-1111-1111-111111111111"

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
    AgentToolInvocation.__table__,
    AgentArtifact.__table__,
    AgentEvidence.__table__,
    AgentClaimSupport.__table__,
    AgentEvaluationResult.__table__,
    ModelCallReservation.__table__,
]


class _ScopedJWT:
    async def validate_token(self, token: str) -> TokenPayload:
        org_id, user_id = token.split("|", 1)
        now = datetime.now(UTC)
        return TokenPayload(
            sub=user_id,
            email=f"{user_id}@example.com",
            organization_id=org_id,
            jti="j",
            iat=now,
            exp=now + timedelta(minutes=5),
        )


def _auth(idem_key: str | None = None) -> dict[str, str]:
    headers = {"Authorization": f"Bearer {ORG_A}|{USER_A}"}
    if idem_key is not None:
        headers["Idempotency-Key"] = idem_key
    return headers


class _CountingBridge:
    """Runs real topology admission and counts admit/execute calls."""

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
        raise AssertionError("direct worker executor should not run")

    def admit_execution_plan(self, plan: Any) -> None:
        self.admit_calls += 1
        self._topology.admit(plan)

    async def execute_execution_plan(
        self,
        plan: Any,
        *args: Any,
        **kwargs: Any,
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


@pytest_asyncio.fixture
async def refusal_app_stack(
    tmp_path: Path,
) -> AsyncIterator[
    tuple[
        httpx.AsyncClient,
        async_sessionmaker[AsyncSession],
        _CountingBridge,
        DirectExecutionService,
        WorkflowLaunchService,
    ]
]:
    from src.api.main import app

    engine: AsyncEngine = create_async_engine(
        f"sqlite+aiosqlite:///{tmp_path / 'refusal.db'}"
    )
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all, tables=_TABLES)
    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    bridge = _CountingBridge()
    resolver = PersistedExecutionAuthorityResolver(session_factory=factory)
    router = MASRouter(
        config=settings_to_router_config(get_settings(), fixture_mode=True)
    )
    exec_service = DirectExecutionService(
        masr_router=router,
        supervisor_bridge=bridge,
        supervisor_factory=Mock(),
        session_factory=factory,
        execution_authority_resolver=resolver,
        execution_plan_compiler=ExecutionPlanCompiler(),
    )
    catalog = ExecutableWorkflowCatalog(
        default_workflow_entries(), registered_workers=tuple(AGENT_KEYS)
    )
    launch_service = WorkflowLaunchService(
        catalog,
        execution_service=exec_service,
        session_factory=factory,
    )

    async def session_override() -> AsyncIterator[AsyncSession]:
        async with factory() as db:
            yield db

    prev_exec = getattr(app.state, "direct_execution_service", None)
    prev_launch = getattr(app.state, "workflow_launch_service", None)
    prev_kernel = getattr(app.state, "research_kernel", None)
    app.state.direct_execution_service = exec_service
    app.state.workflow_launch_service = launch_service
    app.dependency_overrides[get_jwt_service] = _ScopedJWT
    app.dependency_overrides[get_session] = session_override

    idem_layers: list[tuple[Any, Any]] = []
    if app.middleware_stack is None:
        app.middleware_stack = app.build_middleware_stack()
    node: Any = app.middleware_stack
    while node is not None:
        if isinstance(node, IdempotencyMiddleware):
            idem_layers.append((node, node.store))
            node.store = InMemoryIdempotencyStore()
        node = getattr(node, "app", None)

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://refusal-test"
        ) as client:
            yield client, factory, bridge, exec_service, launch_service
    finally:
        for layer, orig_store in idem_layers:
            layer.store = orig_store
        app.dependency_overrides.pop(get_jwt_service, None)
        app.dependency_overrides.pop(get_session, None)
        for attr, prev in (
            ("direct_execution_service", prev_exec),
            ("workflow_launch_service", prev_launch),
            ("research_kernel", prev_kernel),
        ):
            if prev is None:
                if hasattr(app.state, attr):
                    delattr(app.state, attr)
            else:
                setattr(app.state, attr, prev)
        await exec_service.close()
        await engine.dispose()


async def _counts(factory: async_sessionmaker[AsyncSession]) -> tuple[int, int]:
    async with factory() as db:
        projects = len((await db.execute(select(DBResearchProject))).scalars().all())
        runs_count = len((await db.execute(select(AgentRun))).scalars().all())
    return projects, runs_count


async def _seed_draft_project(client: httpx.AsyncClient) -> str:
    resp = await client.post(
        "/api/v1/research/projects",
        headers=_auth(f"draft-{uuid.uuid4()}"),
        json={
            "title": "Existing draft project",
            "query": {
                "text": "Summarize literature on sleep.",
                "domains": ["research"],
            },
        },
    )
    assert resp.status_code == 201, resp.text
    return str(resp.json()["id"])


async def _wait_for_run_terminal_status(
    factory: async_sessionmaker[AsyncSession], run_id: str
) -> str:
    for _ in range(300):
        async with factory() as db:
            row = (
                await db.execute(select(AgentRun).where(AgentRun.run_id == run_id))
            ).scalar_one_or_none()
            if row is not None and row.status in ("succeeded", "failed", "cancelled"):
                return str(row.status)
        await asyncio.sleep(0.02)
    raise AssertionError(f"run {run_id} did not reach terminal status")


def _restore_app_attr(app: Any, attr: str, prev: Any) -> None:
    if prev is None:
        if hasattr(app.state, attr):
            delattr(app.state, attr)
    else:
        setattr(app.state, attr, prev)


# ---------------------------------------------------------------------------
# 3. Characterization tests (must pass BEFORE and AFTER the fix)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dry_run_payload", [{}, {"dry_run": False}])
@pytest.mark.parametrize(
    "case",
    [
        (
            "runs",
            "/api/v1/runs",
            201,
            True,
            lambda payload: {
                "workflow_id": DEFAULT_RESEARCH_WORKFLOW_ID,
                "objective": "Characterization live run",
                **payload,
            },
        ),
        (
            "query_research",
            "/api/v1/query/research",
            200,
            True,
            lambda payload: {"query": "Characterization live query", **payload},
        ),
        (
            "query_analyze",
            "/api/v1/query/analyze",
            200,
            True,
            lambda payload: {"query": "Characterization live analysis", **payload},
        ),
        (
            "query_synthesize",
            "/api/v1/query/synthesize",
            200,
            True,
            lambda payload: {"query": "Characterization live synthesis", **payload},
        ),
        (
            "create_project",
            "/api/v1/research/projects",
            201,
            False,
            lambda payload: {
                "title": "Characterization create-and-start",
                "query": {"text": "Live project start", "domains": ["research"]},
                "auto_start": True,
                **payload,
            },
        ),
        (
            "start_project",
            "/api/v1/research/projects/{project_id}/start",
            200,
            False,
            lambda payload: {**payload},
        ),
    ],
)
async def test_characterization_live_or_omitted_dry_run_launches_on_all_six_routes(
    refusal_app_stack: tuple[
        httpx.AsyncClient,
        async_sessionmaker[AsyncSession],
        _CountingBridge,
        DirectExecutionService,
        WorkflowLaunchService,
    ],
    dry_run_payload: dict[str, Any],
    case: tuple[str, str, int, bool, Any],
) -> None:
    route_kind, path, expected_status, expects_response_dry_run, body_builder = case
    client, factory, bridge, _exec_service, _launch_service = refusal_app_stack
    if "{project_id}" in path:
        project_id = await _seed_draft_project(client)
        path = path.format(project_id=project_id)

    resp = await client.post(
        path,
        headers=_auth(f"char-{route_kind}-{uuid.uuid4()}"),
        json=body_builder(dry_run_payload),
    )
    assert resp.status_code == expected_status, resp.text
    body = resp.json()
    if expects_response_dry_run:
        assert "dry_run" in body
        assert body["dry_run"] is False

    async with factory() as db:
        admitted_runs = list((await db.execute(select(AgentRun))).scalars().all())
    assert len(admitted_runs) == 1
    run_id = str(admitted_runs[0].run_id)

    terminal = await _wait_for_run_terminal_status(factory, run_id)
    assert terminal == "succeeded"
    assert bridge.admit_calls == 1
    assert bridge.execute_calls == 1

    detail_resp = await client.get(f"/api/v1/runs/{run_id}", headers=_auth())
    assert detail_resp.status_code == 200, detail_resp.text
    assert detail_resp.json()["dry_run"] is False


@pytest.mark.parametrize("dry_run", [False, True])
async def test_characterization_runs_returns_503_when_launch_service_absent(
    refusal_app_stack: tuple[
        httpx.AsyncClient,
        async_sessionmaker[AsyncSession],
        _CountingBridge,
        DirectExecutionService,
        WorkflowLaunchService,
    ],
    dry_run: bool,
) -> None:
    from src.api.main import app

    client, factory, bridge, _exec_service, launch_service = refusal_app_stack
    delattr(app.state, "workflow_launch_service")
    try:
        resp = await client.post(
            "/api/v1/runs",
            headers=_auth(f"no-svc-{uuid.uuid4()}"),
            json={
                "workflow_id": DEFAULT_RESEARCH_WORKFLOW_ID,
                "objective": "Service absent",
                "dry_run": dry_run,
            },
        )
    finally:
        app.state.workflow_launch_service = launch_service

    assert resp.status_code == 503
    assert resp.json()["error"]["code"] == "WORKFLOW_LAUNCH_UNAVAILABLE"
    assert await _counts(factory) == (0, 0)
    assert bridge.admit_calls == 0
    assert bridge.execute_calls == 0


# ---------------------------------------------------------------------------
# 1. HTTP refusal tests (red first)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("route_kind", "path", "body_builder"),
    [
        (
            "runs",
            "/api/v1/runs",
            lambda _pid: {
                "workflow_id": DEFAULT_RESEARCH_WORKFLOW_ID,
                "objective": "Refuse dry run",
                "dry_run": True,
            },
        ),
        (
            "query_research",
            "/api/v1/query/research",
            lambda _pid: {"query": "Refuse dry run query", "dry_run": True},
        ),
        (
            "query_analyze",
            "/api/v1/query/analyze",
            lambda _pid: {"query": "Refuse dry run analyze", "dry_run": True},
        ),
        (
            "query_synthesize",
            "/api/v1/query/synthesize",
            lambda _pid: {"query": "Refuse dry run synthesize", "dry_run": True},
        ),
        (
            "create_project_start",
            "/api/v1/research/projects",
            lambda _pid: {
                "title": "Refuse create-and-start",
                "query": {"text": "Refuse dry run project", "domains": ["research"]},
                "auto_start": True,
                "dry_run": True,
            },
        ),
        (
            "create_project_draft",
            "/api/v1/research/projects",
            lambda _pid: {
                "title": "Refuse draft with dry_run",
                "query": {"text": "Refuse dry run draft", "domains": ["research"]},
                "dry_run": True,
            },
        ),
        (
            "start_project",
            "/api/v1/research/projects/{project_id}/start",
            lambda _pid: {"dry_run": True},
        ),
    ],
)
async def test_http_dry_run_true_is_refused_with_422_and_zero_side_effects(
    refusal_app_stack: tuple[
        httpx.AsyncClient,
        async_sessionmaker[AsyncSession],
        _CountingBridge,
        DirectExecutionService,
        WorkflowLaunchService,
    ],
    route_kind: str,
    path: str,
    body_builder: Any,
) -> None:
    client, factory, bridge, _exec_service, _launch_service = refusal_app_stack
    project_id: str | None = None
    if "{project_id}" in path:
        project_id = await _seed_draft_project(client)
        path = path.format(project_id=project_id)

    projects_before, runs_before = await _counts(factory)
    resp = await client.post(
        path,
        headers=_auth(f"refuse-{route_kind}-{uuid.uuid4()}"),
        json=body_builder(project_id),
    )
    await asyncio.sleep(0.05)

    assert resp.status_code == 422, resp.text
    assert resp.json()["error"]["code"] == "DRY_RUN_UNAVAILABLE"
    assert await _counts(factory) == (projects_before, runs_before)
    assert bridge.admit_calls == 0
    assert bridge.execute_calls == 0


async def test_http_query_dry_run_refused_when_launch_service_unconfigured(
    refusal_app_stack: tuple[
        httpx.AsyncClient,
        async_sessionmaker[AsyncSession],
        _CountingBridge,
        DirectExecutionService,
        WorkflowLaunchService,
    ],
) -> None:
    from src.api.main import app

    client, factory, bridge, _exec_service, launch_service = refusal_app_stack
    delattr(app.state, "workflow_launch_service")
    try:
        resp = await client.post(
            "/api/v1/query/research",
            headers=_auth(f"refuse-no-launch-{uuid.uuid4()}"),
            json={"query": "Refuse dry run without launch service", "dry_run": True},
        )
    finally:
        app.state.workflow_launch_service = launch_service

    assert resp.status_code == 422, resp.text
    assert resp.json()["error"]["code"] == "DRY_RUN_UNAVAILABLE"
    assert await _counts(factory) == (0, 0)
    assert bridge.admit_calls == 0
    assert bridge.execute_calls == 0


@pytest.mark.parametrize(
    "path",
    [
        "/api/v1/query/research",
        "/api/v1/query/analyze",
        "/api/v1/query/synthesize",
    ],
)
async def test_refused_query_routes_do_not_log_query_preview(
    refusal_app_stack: tuple[
        httpx.AsyncClient,
        async_sessionmaker[AsyncSession],
        _CountingBridge,
        DirectExecutionService,
        WorkflowLaunchService,
    ],
    path: str,
) -> None:
    client, factory, bridge, _exec_service, _launch_service = refusal_app_stack
    canary = "confidential-query-CANARY-9417"

    with capture_logs() as logs:
        resp = await client.post(
            path,
            headers=_auth(f"refuse-nolog-{uuid.uuid4()}"),
            json={"query": canary, "dry_run": True},
        )

    assert resp.status_code == 422, resp.text
    assert resp.json()["error"]["code"] == "DRY_RUN_UNAVAILABLE"
    assert await _counts(factory) == (0, 0)
    assert bridge.admit_calls == 0
    assert bridge.execute_calls == 0
    assert all("query_preview" not in entry for entry in logs), logs
    assert all(canary not in str(entry) for entry in logs), logs


# ---------------------------------------------------------------------------
# 2. Direct Python handler calls (model_construct & model_copy, incl. authority)
# ---------------------------------------------------------------------------


def _tenant() -> TenantContext:
    return TenantContext(user_id=USER_A, organization_id=ORG_A)


def _authority_ref() -> ExecutionAuthorityReference:
    return ExecutionAuthorityReference(authority_id="auth-ref-1", authority_version="1")


@pytest.mark.parametrize("builder", ["model_construct", "model_copy"])
async def test_direct_create_run_refuses_bypassed_model_dry_run(builder: str) -> None:
    if builder == "model_construct":
        payload = runs.CreateRunRequest.model_construct(
            workflow_id=DEFAULT_RESEARCH_WORKFLOW_ID,
            objective="Bypassed model",
            inputs={},
            dry_run=True,
        )
    else:
        payload = runs.CreateRunRequest(
            workflow_id=DEFAULT_RESEARCH_WORKFLOW_ID,
            objective="Copied model",
        ).model_copy(update={"dry_run": True})

    launch_service = Mock()
    launch_service.launch = AsyncMock()
    http_request = SimpleNamespace(headers={})

    with pytest.raises(HTTPException) as exc_info:
        await runs.create_run(
            payload=payload,
            http_request=http_request,  # type: ignore[arg-type]
            tenant_context=_tenant(),
            session=Mock(),  # type: ignore[arg-type]
            launch_service=launch_service,
            idempotency_key="direct-runs-key",
        )

    assert exc_info.value.status_code == 422
    assert isinstance(exc_info.value.detail, dict)
    assert exc_info.value.detail["code"] == "DRY_RUN_UNAVAILABLE"
    launch_service.launch.assert_not_awaited()


@pytest.mark.parametrize("builder", ["model_construct", "model_copy"])
@pytest.mark.parametrize("with_authority", [False, True])
async def test_direct_intelligent_research_query_refuses_dry_run(
    builder: str,
    with_authority: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    auth_ref = _authority_ref() if with_authority else None
    if builder == "model_construct":
        req = query_api.IntelligentQueryRequest.model_construct(
            query="Direct query refusal",
            domains=[],
            context={},
            authority_reference=auth_ref,
            dry_run=True,
        )
    else:
        req = query_api.IntelligentQueryRequest(
            query="Direct query refusal",
            authority_reference=auth_ref,
        ).model_copy(update={"dry_run": True})

    launch_service = Mock()
    launch_service.launch = AsyncMock()
    start_spy = AsyncMock()
    monkeypatch.setattr(query_api, "start_intelligent_research", start_spy)

    with pytest.raises(HTTPException) as exc_info:
        await query_api.intelligent_research_query(
            request=req,
            background_tasks=BackgroundTasks(),
            execution_service=Mock(),
            tenant_context=_tenant(),
            workflow_launch_service=launch_service,
            idempotency_key="direct-query-key",
        )

    assert exc_info.value.status_code == 422
    assert isinstance(exc_info.value.detail, dict)
    assert exc_info.value.detail["code"] == "DRY_RUN_UNAVAILABLE"
    launch_service.launch.assert_not_awaited()
    start_spy.assert_not_awaited()


@pytest.mark.parametrize("builder", ["model_construct", "model_copy"])
@pytest.mark.parametrize("with_authority", [False, True])
async def test_direct_create_research_project_refuses_dry_run(
    builder: str,
    with_authority: bool,
) -> None:
    auth_ref = _authority_ref() if with_authority else None
    query = ResearchQuery(text="Direct project refusal", domains=["research"])
    if builder == "model_construct":
        req = research.CreateResearchProjectRequest.model_construct(
            title="Direct project",
            query=query,
            user_id=None,
            scope=None,
            authority_reference=auth_ref,
            auto_start=not with_authority,
            start=False,
            workflow_id=None,
            workflow_version=None,
            dry_run=True,
            mode=None,
            budget=None,
            provider_policy_id=None,
            parent_run_id=None,
        )
    else:
        req = research.CreateResearchProjectRequest(
            title="Direct project",
            query=query,
            authority_reference=auth_ref,
            auto_start=not with_authority,
        ).model_copy(update={"dry_run": True})

    repo = Mock(spec=ResearchRepository)
    repo.create = AsyncMock()
    exec_service = Mock()
    exec_service.prepare_research_execution = AsyncMock()
    exec_service.start_research_execution = AsyncMock()
    launch_service = Mock()
    launch_service.launch = AsyncMock()

    with pytest.raises(HTTPException) as exc_info:
        await research.create_research_project(
            request=req,
            repo=repo,
            tenant_context=_tenant(),
            execution_service=exec_service,
            workflow_launch_service=launch_service,
            idempotency_key="direct-create-key",
        )

    assert exc_info.value.status_code == 422
    assert isinstance(exc_info.value.detail, dict)
    assert exc_info.value.detail["code"] == "DRY_RUN_UNAVAILABLE"
    repo.create.assert_not_awaited()
    exec_service.prepare_research_execution.assert_not_awaited()
    exec_service.start_research_execution.assert_not_awaited()
    launch_service.launch.assert_not_awaited()


@pytest.mark.parametrize("builder", ["model_construct", "model_copy"])
@pytest.mark.parametrize("with_authority", [False, True])
async def test_direct_start_research_project_refuses_dry_run(
    builder: str,
    with_authority: bool,
) -> None:
    auth_ref = _authority_ref() if with_authority else None
    if builder == "model_construct":
        req = research.StartResearchProjectRequest.model_construct(
            workflow_id=None,
            workflow_version=None,
            dry_run=True,
            mode=None,
            budget=None,
            provider_policy_id=None,
            parent_run_id=None,
            authority_reference=auth_ref,
        )
    else:
        req = research.StartResearchProjectRequest(
            authority_reference=auth_ref,
        ).model_copy(update={"dry_run": True})

    fake_db_project = SimpleNamespace(
        id=uuid.uuid4(),
        title="Existing project",
        query='{"text": "Existing query", "domains": ["research"]}',
        user_id=USER_A,
        organization_id=ORG_A,
        domains=["research"],
        status="draft",
        project_metadata={},
        created_at=datetime.now(UTC),
        updated_at=datetime.now(UTC),
    )
    repo = Mock(spec=ResearchRepository)
    repo.get_for_user = AsyncMock(return_value=fake_db_project)
    exec_service = Mock()
    exec_service.start_research_execution = AsyncMock()
    launch_service = Mock()
    launch_service.launch = AsyncMock()

    with pytest.raises(HTTPException) as exc_info:
        await research.start_research_project(
            project_id=fake_db_project.id,
            request=req,
            repo=repo,
            tenant_context=_tenant(),
            execution_service=exec_service,
            workflow_launch_service=launch_service,
            idempotency_key="direct-start-key",
        )

    assert exc_info.value.status_code == 422
    assert isinstance(exc_info.value.detail, dict)
    assert exc_info.value.detail["code"] == "DRY_RUN_UNAVAILABLE"
    repo.get_for_user.assert_not_awaited()
    exec_service.start_research_execution.assert_not_awaited()
    launch_service.launch.assert_not_awaited()


# ---------------------------------------------------------------------------
# 4. Workflows API ceiling + positive-priced recording provider live launch
# ---------------------------------------------------------------------------


async def test_fractional_cent_ceiling_from_workflows_api_reaches_positive_priced_provider(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.api.main import app

    recorded_calls: list[dict[str, Any]] = []

    class _PositivePricedRecordingProvider(FixtureDeepSeekProvider):
        def _get_model_cost_legacy(self, model_name: str) -> float:
            return 0.005

        async def generate(
            self, request: ModelRequest, model_name: str | None = None
        ) -> ModelResponse:
            recorded_calls.append(
                {
                    "provider": self.provider_name,
                    "model": model_name or "deepseek-v3",
                }
            )
            resp = await super().generate(request, model_name=model_name)
            resp.cost_estimate = 0.005
            return resp

    snapshot_dir = tmp_path / "snapshots"
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(settings, "SOURCE_SNAPSHOT_DIR", str(snapshot_dir))
    monkeypatch.setattr(settings, "MCP_TOOL_PATH_ENABLED", True)

    orig_deepseek = component_catalog._PROVIDER_COMPONENTS["deepseek"]
    orig_search_prop = mcp_tool_specs.ResearchToolSet.academic_search
    orig_citation_prop = mcp_tool_specs.ResearchToolSet.citation
    install_fixture_workbench_adapters()
    component_catalog._PROVIDER_COMPONENTS["deepseek"] = (
        _PositivePricedRecordingProvider
    )
    component_catalog.get_default_component_registry.cache_clear()
    llm_worker_base._PLAN_ROUTERS.clear()

    (base_entry,) = default_workflow_entries()
    fractional_entry = base_entry.model_copy(
        update={
            "budget_ceiling": base_entry.budget_ceiling.model_copy(
                update={"max_cost_usd": Decimal("0.125")}
            )
        }
    )
    catalog = ExecutableWorkflowCatalog(
        [fractional_entry], registered_workers=tuple(AGENT_KEYS)
    )
    monkeypatch.setattr(workflows, "get_workflow_catalog", lambda: catalog)

    engine: AsyncEngine = create_async_engine(
        f"sqlite+aiosqlite:///{tmp_path / 'priced_live.db'}"
    )
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all, tables=_TABLES)
    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    registry = component_catalog.build_application_component_registry()
    bridge = MASRSupervisorBridge(
        component_registry=registry,
        session_factory=factory,
    )
    resolver = PersistedExecutionAuthorityResolver(session_factory=factory)
    router = MASRouter(
        config=settings_to_router_config(get_settings(), fixture_mode=True)
    )
    exec_service = DirectExecutionService(
        masr_router=router,
        supervisor_bridge=bridge,
        supervisor_factory=Mock(),
        session_factory=factory,
        component_registry=registry,
        execution_authority_resolver=resolver,
        execution_plan_compiler=ExecutionPlanCompiler(),
    )
    launch_service = WorkflowLaunchService(
        catalog,
        execution_service=exec_service,
        session_factory=factory,
    )

    async def session_override() -> AsyncIterator[AsyncSession]:
        async with factory() as db:
            yield db

    prev_exec = getattr(app.state, "direct_execution_service", None)
    prev_launch = getattr(app.state, "workflow_launch_service", None)
    app.state.direct_execution_service = exec_service
    app.state.workflow_launch_service = launch_service
    app.dependency_overrides[get_jwt_service] = _ScopedJWT
    app.dependency_overrides[get_session] = session_override

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://priced-test"
        ) as client:
            wf_resp = await client.get(
                f"/api/v1/workflows/{DEFAULT_RESEARCH_WORKFLOW_ID}",
                headers=_auth(),
            )
            assert wf_resp.status_code == 200
            wf_body = wf_resp.json()
            assert wf_body["supports_dry_run"] is False
            assert Decimal(str(wf_body["max_cost_usd"])) == Decimal("0.125")

            # Above ceiling ($1.00 > $0.125) is rejected with BUDGET_EXPANSION.
            over_resp = await client.post(
                "/api/v1/runs",
                headers=_auth("over-ceiling-1"),
                json={
                    "workflow_id": DEFAULT_RESEARCH_WORKFLOW_ID,
                    "objective": "Exceed fractional ceiling",
                    "dry_run": False,
                    "budget": {"max_cost_usd": "1.00"},
                },
            )
            assert over_resp.status_code == 422
            assert over_resp.json()["error"]["code"] == "BUDGET_EXPANSION"

            # Submitting with the catalog ceiling ($0.125) reaches the positive-priced provider.
            live_resp = await client.post(
                "/api/v1/runs",
                headers=_auth("fractional-live-1"),
                json={
                    "workflow_id": DEFAULT_RESEARCH_WORKFLOW_ID,
                    "objective": "Live run with fractional ceiling",
                    "dry_run": False,
                    "budget": {"max_cost_usd": wf_body["max_cost_usd"]},
                },
            )
            assert live_resp.status_code == 201, live_resp.text
            run_id = live_resp.json()["run_id"]
            assert live_resp.json()["dry_run"] is False

            for _ in range(300):
                if recorded_calls:
                    break
                await asyncio.sleep(0.02)

            assert len(recorded_calls) >= 1
            assert await _wait_for_run_terminal_status(factory, run_id) == "succeeded"
    finally:
        app.dependency_overrides.pop(get_jwt_service, None)
        app.dependency_overrides.pop(get_session, None)
        _restore_app_attr(app, "direct_execution_service", prev_exec)
        _restore_app_attr(app, "workflow_launch_service", prev_launch)
        await exec_service.close()
        await engine.dispose()
        component_catalog._PROVIDER_COMPONENTS["deepseek"] = orig_deepseek
        component_catalog.get_default_component_registry.cache_clear()
        llm_worker_base._PLAN_ROUTERS.clear()
        mcp_tool_specs.ResearchToolSet.academic_search = orig_search_prop  # type: ignore[method-assign]
        mcp_tool_specs.ResearchToolSet.citation = orig_citation_prop  # type: ignore[method-assign]


def test_fixture_status_marker_only_exists_on_e2e_stack_app() -> None:
    """Production app fails closed on /_e2e/fixture-status; stack_app reports fixture mode."""
    probe = (
        "import asyncio, json, os, httpx\n"
        "os.environ.setdefault('SECRET_KEY', 'test-secret-key-32-bytes-minimum-for-probe')\n"
        "os.environ.setdefault('JWT_SECRET_KEY', 'test-jwt-key-32-bytes-minimum-for-probe')\n"
        "os.environ['CEREBRO_DISABLE_DOTENV'] = 'true'\n"
        "import importlib, sys\n"
        "mod = importlib.import_module(sys.argv[1])\n"
        "async def run():\n"
        "  async with httpx.AsyncClient(transport=httpx.ASGITransport(app=mod.app), base_url='http://t') as c:\n"
        "    r = await c.get('/_e2e/fixture-status')\n"
        "    print(json.dumps({'status': r.status_code, 'body': r.json()}))\n"
        "asyncio.run(run())\n"
    )
    prod = subprocess.run(
        [sys.executable, "-c", probe, "src.api.main"],
        check=True,
        capture_output=True,
        text=True,
    )
    prod_data = json.loads(prod.stdout.strip().splitlines()[-1])
    assert prod_data["status"] != 200
    assert prod_data["body"].get("fixture_providers") is not True

    stack = subprocess.run(
        [sys.executable, "-c", probe, "tests.e2e.stack_app"],
        check=True,
        capture_output=True,
        text=True,
    )
    stack_data = json.loads(stack.stdout.strip().splitlines()[-1])
    assert stack_data["status"] == 200
    assert stack_data["body"] == {
        "fixture_providers": True,
        "provider_mode": "fixture",
    }
