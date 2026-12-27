"""The default catalogue entry runs on Gemini when the live stack selects it.

Offline: nothing here reaches a provider. The recording transport stands in for
the Gemini API, so the request count is the evidence that a launch's binding
sends exactly one request to the route it was admitted with.
"""

import asyncio
import uuid
from typing import Any
from unittest.mock import Mock

import pytest

from src.agents.content_agents import DraftingAgent
from src.agents.models import AgentTask
from src.ai_brain.integration.execution_plan_topology import (
    ExecutionPlanTopologyExecutor,
)
from src.ai_brain.router.execution_plan_compiler import ExecutionPlanCompiler
from src.ai_brain.router.factory import settings_to_router_config
from src.ai_brain.router.masr import MASRouter
from src.ai_brain.router.routing_types import RoutingExecutionPolicy
from src.api.services.direct_execution_service import DirectExecutionService
from src.api.services.execution_authority_resolver import (
    PersistedExecutionAuthorityResolver,
)
from src.api.services.workflow_catalog import (
    DEFAULT_RESEARCH_WORKFLOW_ID,
    ExecutableWorkflowCatalog,
    default_workflow_entries,
)
from src.api.services.workflow_launch_service import (
    WorkflowLaunchRequest,
    WorkflowLaunchService,
)
from src.core.config import Settings, get_settings, settings
from src.core.contracts import RunStatus
from src.core.kernel.component_keys import AGENT_KEYS
from src.middleware.tenant_context import TenantContext
from src.models.db.session import tenant_session
from src.repositories.run_config_snapshot_repository import RunConfigSnapshotRepository
from src.repositories.run_lifecycle_repository import RunLifecycleRepository
from tests.integration.rls_fixtures import (  # noqa: F401
    Factory,
    admin_fixture,
    app_fixture,
    engines_fixture,
    maint_fixture,
    server_fixture,
)
from tests.integration.test_live_spend_paths import (
    RecordingTransport,
    transport_fixture,
)

__all__ = ["transport_fixture"]

pytestmark = [
    pytest.mark.integration,
    pytest.mark.slow,
    pytest.mark.asyncio(loop_scope="module"),
]

ORG = str(uuid.uuid4())
USER = str(uuid.uuid4())


def test_the_settings_validator_accepts_gemini(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("DEEPSEEK_API_KEY", "OPENROUTER_API_KEY"):
        monkeypatch.setenv(name, "")
    monkeypatch.setenv("GEMINI_API_KEY", "live-key")
    monkeypatch.setenv("RESEARCH_WORKFLOW_PROVIDER", " Gemini ")

    built = Settings()

    assert built.RESEARCH_WORKFLOW_PROVIDER == "gemini"


class _TopologyBridge:
    """The real plan admission, with execution answered by a stand-in."""

    def __init__(self) -> None:
        self._topology = ExecutionPlanTopologyExecutor(
            worker_executor=self._never_called,
            capability_checker=lambda worker_type: (
                AGENT_KEYS.get(worker_type) is not None
            ),
        )

    @staticmethod
    async def _never_called(_worker: Any, _task: Any) -> Any:
        raise AssertionError("the launch must not execute a worker")

    def admit_execution_plan(self, plan: Any) -> None:
        self._topology.admit(plan)

    async def execute_execution_plan(self, *_args: Any, **_kwargs: Any) -> Any:
        await asyncio.sleep(0)
        return Mock(output={"summary": "ok"}, workers_used=1, succeeded=True)


async def _terminal_status(app: Factory, run_id: str) -> str:
    for _ in range(500):
        async with tenant_session(app, ORG) as session:
            row = await RunLifecycleRepository(session).get_run(
                run_id, organization_id=ORG
            )
        if row is not None and row.status in (
            RunStatus.SUCCEEDED.value,
            RunStatus.FAILED.value,
            RunStatus.CANCELLED.value,
        ):
            return row.status
        await asyncio.sleep(0.02)
    raise AssertionError(f"run {run_id} did not finish")


@pytest.mark.asyncio(loop_scope="module")
async def test_the_default_entry_admits_and_binds_gemini(
    app: Factory,
    maint: Factory,
    transport: RecordingTransport,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "RESEARCH_WORKFLOW_PROVIDER", "gemini")
    (entry,) = default_workflow_entries()
    assert entry.routing_policy.provider_allowlist == ("gemini",)

    execution_service = DirectExecutionService(
        masr_router=MASRouter(config=settings_to_router_config(get_settings())),
        supervisor_bridge=_TopologyBridge(),
        supervisor_factory=Mock(),
        session_factory=app,
        maintenance_session_factory=maint,
        execution_authority_resolver=PersistedExecutionAuthorityResolver(
            session_factory=maint, write_session_factory=app
        ),
        execution_plan_compiler=ExecutionPlanCompiler(),
    )
    launch_service = WorkflowLaunchService(
        ExecutableWorkflowCatalog(
            default_workflow_entries(), registered_workers=tuple(AGENT_KEYS)
        ),
        execution_service=execution_service,
        session_factory=app,
    )
    try:
        result = await launch_service.launch(
            WorkflowLaunchRequest(
                workflow_id=DEFAULT_RESEARCH_WORKFLOW_ID,
                objective="What is photosynthesis?",
            ),
            tenant_context=TenantContext(user_id=USER, organization_id=ORG),
            idempotency_key="live-gemini-admission",
            execution_policy=RoutingExecutionPolicy(),
        )
        assert await _terminal_status(app, result.run_id) == RunStatus.SUCCEEDED.value
        async with tenant_session(app, ORG) as session:
            snapshot = await RunConfigSnapshotRepository(session).get_by_run(
                result.run_id, organization_id=ORG
            )
    finally:
        await execution_service.close()

    assert snapshot is not None
    policy = snapshot.configuration["provider_model_policy"]
    assert policy["primary"]["provider"] == "gemini"
    budget = snapshot.configuration["budget"]
    assert (float(budget["max_cost_usd"]), budget["max_total_tokens"]) == (1.0, 50_000)

    task = AgentTask(
        id="bound-call",
        agent_type="drafting",
        input_data={"provider_model_policy": policy},
    )
    await DraftingAgent()._send_with_routing("Summarize the evidence.", task)

    (request,) = transport.requests
    assert request.path == (
        f"/v1beta/models/{policy['primary']['model']}:generateContent"
    )
