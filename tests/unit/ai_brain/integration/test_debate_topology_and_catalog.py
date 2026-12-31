"""Tests for real debate topology, test-only catalog variants, and service domain cleanup."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest

from src.agents.analytics_agents import DataAnalysisAgent
from src.agents.content_agents import DraftingAgent, EditingAgent
from src.agents.llm_worker_base import LLMWorkerAgentBase, _GenerationRoute
from src.agents.models import AgentResult, AgentTask
from src.agents.synthesis_agent import SynthesisAgent
from src.agents.verification_agent import VerificationAgent
from src.ai_brain.integration.execution_plan_topology import (
    ExecutionPlanTopologyExecutor,
    ExecutionTopologyUnsupportedError,
    WorkerOutcomeStatus,
)
from src.ai_brain.integration.masr_supervisor_bridge import MASRSupervisorBridge
from src.ai_brain.router.masr import MASRouter
from src.api.services.component_catalog import build_application_component_registry
from src.api.services.direct_execution_service import DirectExecutionService
from src.api.services.workflow_catalog import (
    DEFAULT_RESEARCH_WORKFLOW_ID,
    TEST_DEBATE_WORKFLOW_ID,
    TEST_MULTI_DOMAIN_WORKFLOW_ID,
    TEST_VERIFIED_SYNTHESIS_WORKFLOW_ID,
    default_workflow_entries,
    get_test_workflow_catalog,
    get_workflow_catalog,
)
from src.api.services.workflow_launch_service import (
    WorkflowLaunchRequest,
    WorkflowLaunchService,
)
from src.core.config import settings
from src.core.contracts import (
    COLLABORATION_MODE_SUPPORT,
    CollaborationMode,
    CollaborationModeSupport,
    ExecutionBudget,
    ExecutionPlan,
    FallbackMode,
    ProviderModelPolicy,
    ProviderModelRoute,
    RoutingDecision,
    RoutingEdge,
    WorkerAssignment,
)
from src.core.kernel.component_keys import DOMAIN_KEYS, SUPERVISOR_KEYS
from src.middleware.tenant_context import TenantContext


def _debate_plan(
    *, valid_edges: bool = True, deadline: datetime | None = None
) -> ExecutionPlan:
    now = datetime(2026, 11, 28, tzinfo=UTC)
    edges = (
        (
            RoutingEdge(
                source_node_id="sup-debate",
                target_node_id="proponent",
                relation="delegates",
            ),
            RoutingEdge(
                source_node_id="proponent",
                target_node_id="critic",
                relation="critiques",
            ),
            RoutingEdge(
                source_node_id="proponent",
                target_node_id="adjudicator",
                relation="adjudicates",
            ),
            RoutingEdge(
                source_node_id="critic",
                target_node_id="adjudicator",
                relation="adjudicates",
            ),
        )
        if valid_edges
        else (
            RoutingEdge(
                source_node_id="sup-debate",
                target_node_id="proponent",
                relation="delegates",
            ),
            RoutingEdge(
                source_node_id="sup-debate",
                target_node_id="critic",
                relation="delegates",
            ),
            RoutingEdge(
                source_node_id="sup-debate",
                target_node_id="adjudicator",
                relation="delegates",
            ),
        )
    )
    return ExecutionPlan(
        execution_plan_id="plan-debate-1",
        plan_version=1,
        run_id="run-debate-1",
        workflow_definition_id=TEST_DEBATE_WORKFLOW_ID,
        workflow_definition_version="2",
        routing_policy_id="policy-debate-1",
        routing_policy_version="1",
        compiled_at=now,
        deadline=deadline or (datetime.now(UTC) + timedelta(minutes=2)),
        amendment=None,
        routing_decision=RoutingDecision(
            routing_decision_id="decision-debate-1",
            strategy="balanced",
            domains=("research",),
            collaboration_mode=CollaborationMode.DEBATE,
            supervisor_id="sup-debate",
            supervisor_type="research",
            workers=(
                WorkerAssignment(
                    worker_id="proponent",
                    worker_type="drafting",
                    objective="Present initial thesis and supporting arguments",
                    output_schema={},
                    permission_scopes=(),
                    tool_allowlist=(),
                ),
                WorkerAssignment(
                    worker_id="critic",
                    worker_type="editing",
                    objective="Critique the initial thesis and present counterarguments",
                    output_schema={},
                    permission_scopes=(),
                    tool_allowlist=(),
                ),
                WorkerAssignment(
                    worker_id="adjudicator",
                    worker_type="synthesis",
                    objective="Adjudicate thesis and critique into a final verdict",
                    output_schema={},
                    permission_scopes=(),
                    tool_allowlist=(),
                ),
            ),
            edges=edges,
            provider_model_policy=ProviderModelPolicy(
                primary=ProviderModelRoute(provider="gemini", model="gemini-2.5-pro"),
                fallback_mode=FallbackMode.FAIL_CLOSED,
                fallbacks=(),
                provider_allowlist=("gemini",),
                model_allowlist=("gemini-2.5-pro",),
            ),
            budget=ExecutionBudget(
                max_cost_usd=Decimal("1.00"),
                max_total_tokens=100_000,
                max_tool_invocations=0,
                max_parallel_tasks=3,
                max_attempts_per_task=1,
                task_timeout_seconds=60,
            ),
            stop_conditions=("complete",),
            evaluator_requirements=(),
        ),
    )


def _wired_bridge(
    monkeypatch: pytest.MonkeyPatch,
    replies: dict[str, str],
) -> tuple[MASRSupervisorBridge, dict[str, str]]:
    prompts: dict[str, str] = {}

    async def route_and_generate(request, routing_decision):  # type: ignore[no-untyped-def]
        marker = next(m for m in replies if request.prompt.lstrip().startswith(m))
        prompts[marker] = request.prompt
        return SimpleNamespace(
            success=True,
            content=replies[marker],
            confidence_score=0.9,
            finish_reason="stop",
            total_tokens=20,
            cost_estimate=0.0,
        )

    router = SimpleNamespace(
        route_and_generate=route_and_generate,
        registry=SimpleNamespace(
            providers={"fixture": SimpleNamespace(estimate_cost=lambda *_: 0.0)}
        ),
    )
    decision = {"primary_model": {"provider": "fixture", "name": "m"}}
    monkeypatch.setattr(
        LLMWorkerAgentBase,
        "_build_plan_route",
        lambda self, policy: _GenerationRoute(router, decision, True),
    )
    monkeypatch.setattr(
        "src.ai_brain.integration.masr_supervisor_bridge._mcp_tool_path_enabled",
        lambda: False,
    )
    classes = {
        "drafting": DraftingAgent,
        "editing": EditingAgent,
        "data-analysis": DataAnalysisAgent,
        "synthesis": SynthesisAgent,
        "verification": VerificationAgent,
    }
    bridge = object.__new__(MASRSupervisorBridge)
    bridge.component_registry = Mock()
    bridge.component_registry.keys = MagicMock()
    bridge.component_registry.keys.__contains__.return_value = True
    bridge.component_registry.resolve.side_effect = lambda key: classes[key.name]
    bridge.gemini_service = None
    bridge.plan_topology_executor = ExecutionPlanTopologyExecutor(
        worker_executor=bridge._execute_plan_worker,
        capability_checker=lambda _: True,
        upstream_checker=bridge._plan_worker_supports_upstream,
        verifier=bridge._verify_plan_worker_output,
    )
    return bridge, prompts


def test_debate_mode_is_implemented_while_ensemble_remains_rejected() -> None:
    assert (
        COLLABORATION_MODE_SUPPORT[CollaborationMode.DEBATE]
        is CollaborationModeSupport.IMPLEMENTED
    )
    assert (
        COLLABORATION_MODE_SUPPORT[CollaborationMode.ENSEMBLE]
        is CollaborationModeSupport.EXPLICITLY_REJECTED
    )


@pytest.mark.asyncio
async def test_debate_topology_executes_proponent_critic_and_adjudicator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bridge, prompts = _wired_bridge(
        monkeypatch,
        {
            "You are a writer": "PROPONENT-THESIS-SENTINEL",
            "You are an editor": "CRITIC-COUNTERARGUMENT-SENTINEL",
            "Synthesize": (
                '{"integrated_findings": ["Adjudicated verdict"],'
                ' "comprehensive_narrative": "Balanced adjudication."}'
            ),
        },
    )
    plan = _debate_plan()
    task = AgentTask(
        id="t-debate",
        agent_type="execution_plan",
        input_data={"query": "Should retrieval use dense or hybrid indexing?"},
    )

    result = await bridge.execute_execution_plan(plan, task)

    assert result.succeeded
    assert "PROPONENT-THESIS-SENTINEL" in prompts["You are an editor"]
    assert "PROPONENT-THESIS-SENTINEL" in prompts["Synthesize"]
    assert "CRITIC-COUNTERARGUMENT-SENTINEL" in prompts["Synthesize"]
    assert result.workers_used == 3


def test_debate_topology_rejects_flat_graph_without_critique_and_adjudication() -> None:
    executor = ExecutionPlanTopologyExecutor(
        worker_executor=MagicMock(),
        capability_checker=lambda _: True,
    )
    with pytest.raises(ExecutionTopologyUnsupportedError, match="debate"):
        executor.admit(_debate_plan(valid_edges=False))


def test_production_catalog_is_unchanged_and_test_only_catalog_exposes_variants() -> (
    None
):
    prod_entries = default_workflow_entries()
    assert [e.workflow.workflow_definition_id for e in prod_entries] == [
        DEFAULT_RESEARCH_WORKFLOW_ID
    ]
    assert [
        e.workflow.workflow_definition_id for e in get_workflow_catalog().enabled()
    ] == [DEFAULT_RESEARCH_WORKFLOW_ID]

    test_catalog = get_test_workflow_catalog()
    ids = {e.workflow.workflow_definition_id for e in test_catalog.enabled()}
    assert {
        DEFAULT_RESEARCH_WORKFLOW_ID,
        TEST_VERIFIED_SYNTHESIS_WORKFLOW_ID,
        TEST_MULTI_DOMAIN_WORKFLOW_ID,
        TEST_DEBATE_WORKFLOW_ID,
    } <= ids


@pytest.mark.asyncio
async def test_workflow_launch_service_executes_test_only_debate_and_multi_domain_variants(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "MULTI_DOMAIN_MERGE_STRATEGY", "concat")
    monkeypatch.setattr(
        "src.api.services.direct_execution_service.configured_providers",
        lambda: {"deepseek": True},
    )
    bridge, prompts = _wired_bridge(
        monkeypatch,
        {
            "You are a writer": "WRITER-SENTINEL-1",
            "You are an editor": "CRITIC-SENTINEL-2",
            "You are a data analyst": "ANALYTICS-SENTINEL-3",
            "Synthesize": (
                '{"integrated_findings": ["f1"],'
                ' "comprehensive_narrative": "Synthesized."}'
            ),
            "You are a rigorous fact-checker": "VERDICT: PASS\nISSUES: None",
        },
    )
    masr = MASRouter(config={"enable_caching": False})
    exec_service = DirectExecutionService(
        masr_router=masr,
        supervisor_bridge=bridge,
        supervisor_factory=Mock(),
    )
    launch_service = WorkflowLaunchService(
        get_test_workflow_catalog(),
        execution_service=exec_service,
    )
    tenant = TenantContext(user_id="user-1", organization_id="tenant-1")

    for wf_id, key in (
        (TEST_VERIFIED_SYNTHESIS_WORKFLOW_ID, "idem-verified"),
        (TEST_MULTI_DOMAIN_WORKFLOW_ID, "idem-multi"),
        (TEST_DEBATE_WORKFLOW_ID, "idem-debate"),
    ):
        launched = await launch_service.launch(
            WorkflowLaunchRequest(
                workflow_id=wf_id,
                objective="Evaluate hybrid retrieval tradeoffs",
            ),
            tenant_context=tenant,
            idempotency_key=key,
        )
        await asyncio.gather(*exec_service._background_tasks)
        status = await exec_service.get_execution_status(
            launched.execution_id, organization_id="tenant-1"
        )
        assert status is not None
        assert status.status == "completed", f"{wf_id} failed: {status.errors}"
        if wf_id == TEST_MULTI_DOMAIN_WORKFLOW_ID:
            assert status.final_output is not None
            merged = status.final_output["merge"]["content"]
            assert "WRITER-SENTINEL-1" in merged
            assert "ANALYTICS-SENTINEL-3" in merged
        if wf_id == TEST_VERIFIED_SYNTHESIS_WORKFLOW_ID:
            assert len(status.verification_rounds) >= 1

    assert "WRITER-SENTINEL-1" in prompts["You are an editor"]


def test_service_domain_key_is_removed_and_every_domain_maps_to_a_real_supervisor() -> (
    None
):
    assert "service" not in DOMAIN_KEYS
    registry = build_application_component_registry()
    for domain, key in DOMAIN_KEYS.items():
        supervisor_name = registry.resolve(key)
        assert supervisor_name in SUPERVISOR_KEYS, (
            f"Domain {domain!r} maps to unregistered supervisor {supervisor_name!r}"
        )

    router = MASRouter(config={"enable_caching": False})
    assert router._get_domain_supervisor_types(["service"]) == ["research"]
    assert "service_specialist" not in router._get_domain_worker_types(["service"])


@pytest.mark.asyncio
async def test_debate_topology_blocks_adjudicator_on_critic_failure_and_honors_deadline() -> (
    None
):
    dispatched: list[str] = []

    async def failing_critic(worker: WorkerAssignment, task: AgentTask) -> AgentResult:
        dispatched.append(worker.worker_id)
        if worker.worker_id == "critic":
            return AgentResult(
                task_id=task.id,
                status="failed",
                output={"error": "critic failed"},
                confidence=0.0,
                execution_time=0.0,
            )
        return AgentResult(
            task_id=task.id,
            status="success",
            output={"content": f"OUT-{worker.worker_id}"},
            confidence=0.9,
            execution_time=0.0,
        )

    executor = ExecutionPlanTopologyExecutor(
        worker_executor=failing_critic,
        capability_checker=lambda _: True,
        upstream_checker=lambda _worker_type, _parents: True,
    )
    failed = await executor.execute(
        _debate_plan(),
        AgentTask(
            id="t-debate-fail",
            agent_type="execution_plan",
            input_data={"query": "Debate topic"},
        ),
    )
    assert not failed.succeeded
    assert "adjudicator" in failed.blocked_worker_ids
    assert "adjudicator" not in dispatched

    # Expired deadline before first wave dispatches zero workers.
    dispatched.clear()
    expired = await executor.execute(
        _debate_plan(deadline=datetime.now(UTC) - timedelta(seconds=5)),
        AgentTask(
            id="t-debate-expired",
            agent_type="execution_plan",
            input_data={"query": "Debate topic"},
        ),
    )
    assert not expired.succeeded
    assert dispatched == []
    assert expired.outcomes["proponent"].status is WorkerOutcomeStatus.TIMED_OUT
    assert expired.outcomes["proponent"].code == "DEADLINE_EXCEEDED"
