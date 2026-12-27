"""Tests for configuring the default research workflow's model provider."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest
from pydantic import ValidationError

from src.agents.llm_worker_base import _PLAN_ROUTERS, LLMWorkerAgentBase
from src.agents.models import AgentResult, AgentTask
from src.ai_brain.config.model_config_manager import ModelConfigManager
from src.ai_brain.integration.execution_plan_topology import (
    ExecutionPlanTopologyExecutor,
    PlanExecutionResult,
)
from src.ai_brain.providers.base_provider import ModelRequest
from src.ai_brain.router.cost_optimizer import ModelSpec, ModelTier
from src.ai_brain.router.execution_plan_compiler import ExecutionPlanCompiler
from src.ai_brain.router.factory import settings_to_router_config
from src.ai_brain.router.masr import MASRouter
from src.api.services.direct_execution_service import DirectExecutionService
from src.api.services.workflow_catalog import (
    DEFAULT_RESEARCH_WORKFLOW_ID,
    ExecutableWorkflowCatalog,
    default_workflow_entries,
)
from src.api.services.workflow_catalog import (
    test_only_workflow_entries as _test_only_workflow_entries,
)
from src.api.services.workflow_launch_service import (
    WorkflowLaunchRejectedError,
    WorkflowLaunchRequest,
    WorkflowLaunchService,
)
from src.core.config import Settings, get_settings, settings
from src.core.kernel.component_keys import AGENT_KEYS
from src.middleware.tenant_context import TenantContext
from src.services import gemini_service as gemini_service_module
from src.services.gemini_service import GeminiResult

_TEST_SECRET = "x" * 32


class _RecordingTopologyBridge:
    def __init__(self) -> None:
        self.admitted_plans: list[Any] = []
        self.received_tasks: list[tuple[Any, AgentTask]] = []
        self._topology = ExecutionPlanTopologyExecutor(
            worker_executor=self._record_worker,
            capability_checker=lambda wt: AGENT_KEYS.get(wt) is not None,
        )

    async def _record_worker(self, worker: Any, task: AgentTask) -> AgentResult:
        self.received_tasks.append((worker, task))
        return AgentResult(
            task_id=task.id,
            status="success",
            output={"summary": "ok"},
            confidence=0.9,
            execution_time=0.01,
        )

    def admit_execution_plan(self, plan: Any) -> None:
        self.admitted_plans.append(plan)
        self._topology.admit(plan)

    async def execute_execution_plan(
        self, plan: Any, task: AgentTask
    ) -> PlanExecutionResult:
        return await self._topology.execute(plan, task)


def test_research_workflow_provider_defaults_to_deepseek(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("RESEARCH_WORKFLOW_PROVIDER", raising=False)
    monkeypatch.delenv("GEMINI_DEFAULT_MODEL", raising=False)
    loaded = Settings(_env_file=None, SECRET_KEY=_TEST_SECRET)
    assert loaded.RESEARCH_WORKFLOW_PROVIDER == "deepseek"
    assert loaded.GEMINI_DEFAULT_MODEL == "gemini-2.5-flash"


@pytest.mark.parametrize("provider", ["deepseek", "llama", "gemini"])
def test_research_workflow_provider_accepts_known_providers(provider: str) -> None:
    loaded = Settings(
        _env_file=None,
        SECRET_KEY=_TEST_SECRET,
        RESEARCH_WORKFLOW_PROVIDER=provider,
    )
    assert provider == loaded.RESEARCH_WORKFLOW_PROVIDER


def test_research_workflow_provider_rejects_unroutable_openrouter() -> None:
    with pytest.raises(
        ValidationError,
        match=r"RESEARCH_WORKFLOW_PROVIDER.*no routable model",
    ):
        Settings(
            _env_file=None,
            SECRET_KEY=_TEST_SECRET,
            RESEARCH_WORKFLOW_PROVIDER="openrouter",
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("environment", ["development", "production"])
async def test_research_workflow_provider_matches_masr_catalogs(
    environment: str,
) -> None:
    from src.ai_brain.router.cost_optimizer import CostOptimizer

    manager = ModelConfigManager({"environment": environment})
    await manager.initialize()
    try:
        snapshot = await manager.get_snapshot()
        enabled_providers = snapshot.config.get_enabled_providers()
        yaml_routable = {
            spec.provider
            for spec in snapshot.config.get_enabled_models().values()
            if spec.provider in enabled_providers
        }
        legacy_routable = {
            spec.provider
            for spec in CostOptimizer({})._initialize_models_legacy().values()
        }
        assert yaml_routable == legacy_routable
        for provider in sorted(yaml_routable):
            loaded = Settings(
                _env_file=None,
                SECRET_KEY=_TEST_SECRET,
                ENVIRONMENT=environment,
                RESEARCH_WORKFLOW_PROVIDER=provider,
            )
            assert provider == loaded.RESEARCH_WORKFLOW_PROVIDER
    finally:
        await manager.close()


def test_research_workflow_provider_normalizes_case_and_whitespace() -> None:
    loaded = Settings(
        _env_file=None,
        SECRET_KEY=_TEST_SECRET,
        RESEARCH_WORKFLOW_PROVIDER=" Gemini ",
    )
    assert loaded.RESEARCH_WORKFLOW_PROVIDER == "gemini"


@pytest.mark.parametrize("invalid", ["", "   ", "enabled", "openai", "anthropic"])
def test_research_workflow_provider_rejects_unknown_providers(invalid: str) -> None:
    with pytest.raises(ValidationError, match="RESEARCH_WORKFLOW_PROVIDER"):
        Settings(
            _env_file=None,
            SECRET_KEY=_TEST_SECRET,
            RESEARCH_WORKFLOW_PROVIDER=invalid,
        )


def test_default_workflow_uses_configured_provider_and_test_variants_keep_deepseek(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "RESEARCH_WORKFLOW_PROVIDER", "gemini")

    (default_entry,) = default_workflow_entries()
    assert default_entry.routing_policy.provider_allowlist == ("gemini",)

    for variant in _test_only_workflow_entries():
        assert variant.routing_policy.provider_allowlist == ("deepseek",)


@pytest.mark.asyncio
@pytest.mark.parametrize("use_yaml_catalog", [False, True])
async def test_launch_with_gemini_produces_gemini_plan_and_worker_builds_gemini_route(
    monkeypatch: pytest.MonkeyPatch,
    use_yaml_catalog: bool,
) -> None:
    monkeypatch.setattr(settings, "RESEARCH_WORKFLOW_PROVIDER", "gemini")
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "test-gemini-key")

    manager: ModelConfigManager | None = None
    if use_yaml_catalog:
        manager = ModelConfigManager({"environment": "development"})
        await manager.initialize()

    router = MASRouter(
        config=settings_to_router_config(get_settings(), fixture_mode=True),
        model_config_manager=manager,
    )
    bridge = _RecordingTopologyBridge()
    exec_service = DirectExecutionService(
        masr_router=router,
        supervisor_bridge=bridge,
        supervisor_factory=Mock(),
        execution_plan_compiler=ExecutionPlanCompiler(),
    )
    catalog = ExecutableWorkflowCatalog(
        default_workflow_entries(), registered_workers=tuple(AGENT_KEYS)
    )
    launch_service = WorkflowLaunchService(catalog, execution_service=exec_service)
    ctx = TenantContext(
        user_id="00000000-0000-0000-0000-000000000101",
        organization_id="00000000-0000-0000-0000-0000000000aa",
    )
    request = WorkflowLaunchRequest(
        workflow_id=DEFAULT_RESEARCH_WORKFLOW_ID,
        objective="Summarize recent literature on sleep and memory",
    )

    try:
        launched = await launch_service.launch(
            request,
            tenant_context=ctx,
            idempotency_key=f"gemini-launch-{use_yaml_catalog}",
        )
        await asyncio.gather(*exec_service._background_tasks)

        assert exec_service.active_executions[launched.execution_id].status == (
            "completed"
        )
        assert len(bridge.admitted_plans) == 1
        policy = bridge.admitted_plans[0].routing_decision.provider_model_policy
        assert policy.primary.provider == "gemini"
        assert policy.primary.model == "gemini-2.5-flash"
        assert policy.provider_allowlist == ("gemini",)
        assert policy.fallbacks == ()

        assert len(bridge.received_tasks) == 1
        _received_worker, received_task = bridge.received_tasks[0]

        sent_options: list[Any] = []

        async def fake_generate(
            _self: Any,
            _prompt: str,
            *,
            record_metrics: bool = True,
            options: Any = None,
        ) -> GeminiResult:
            sent_options.append((record_metrics, options))
            return GeminiResult("gemini answer", "STOP", 10, 5, 15)

        monkeypatch.setattr(
            gemini_service_module, "ChatGoogleGenerativeAI", lambda **_k: None
        )
        monkeypatch.setattr(
            gemini_service_module.GeminiService,
            "generate_content_result",
            fake_generate,
        )

        worker = LLMWorkerAgentBase.__new__(LLMWorkerAgentBase)
        worker.config = {}
        _PLAN_ROUTERS.clear()
        route = worker._select_generation_route(received_task)
        assert route is not None
        assert route.fail_closed is True
        assert route.routing_decision == {
            "primary_model": {"provider": "gemini", "name": "gemini-2.5-flash"},
            "fallback_models": [],
        }
        assert "gemini" in route.router.registry.providers

        response = await route.router.route_and_generate(
            ModelRequest(prompt="Summarize sleep literature"),
            routing_decision=route.routing_decision,
        )
        assert response.success, response.error_message
        assert response.provider == "gemini"
        assert response.model_name == "gemini-2.5-flash"
        assert len(sent_options) == 1
        assert sent_options[0][0] is False
        assert sent_options[0][1].model_name == "gemini-2.5-flash"
    finally:
        _PLAN_ROUTERS.clear()
        await exec_service.close()
        if manager is not None:
            await manager.close()


@pytest.mark.asyncio
async def test_launch_rejects_routed_provider_outside_configured_allowlist(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "RESEARCH_WORKFLOW_PROVIDER", "gemini")

    fake_router = Mock()
    fake_router.route = AsyncMock(
        return_value=SimpleNamespace(
            optimization_result=SimpleNamespace(
                primary_model=ModelSpec(
                    name="deepseek-v3",
                    provider="deepseek",
                    tier=ModelTier.PREMIUM,
                    cost_per_1k_tokens=0.002,
                    avg_latency_ms=50,
                    context_window=200000,
                ),
                fallback_models=[],
            ),
            agent_allocation=SimpleNamespace(supervisor_type=None),
        )
    )
    exec_service = DirectExecutionService(
        masr_router=fake_router,
        supervisor_bridge=_RecordingTopologyBridge(),
        supervisor_factory=Mock(),
        execution_plan_compiler=ExecutionPlanCompiler(),
    )
    catalog = ExecutableWorkflowCatalog(
        default_workflow_entries(), registered_workers=tuple(AGENT_KEYS)
    )
    launch_service = WorkflowLaunchService(catalog, execution_service=exec_service)
    ctx = TenantContext(
        user_id="00000000-0000-0000-0000-000000000101",
        organization_id="00000000-0000-0000-0000-0000000000aa",
    )

    try:
        with pytest.raises(WorkflowLaunchRejectedError) as caught:
            await launch_service.launch(
                WorkflowLaunchRequest(
                    workflow_id=DEFAULT_RESEARCH_WORKFLOW_ID,
                    objective="Summarize recent literature on sleep and memory",
                ),
                tenant_context=ctx,
                idempotency_key="reject-outside-allowlist",
            )
        assert (caught.value.code, caught.value.http_status) == (
            "PROVIDER_POLICY_NOT_ALLOWED",
            422,
        )
    finally:
        await exec_service.close()
