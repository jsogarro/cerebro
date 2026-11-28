"""Tests for multi-domain plan execution, merge node, and MULTI_DOMAIN_MERGE_* settings."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest

from src.agents.analytics_agents import DataAnalysisAgent
from src.agents.content_agents import DraftingAgent
from src.agents.llm_worker_base import LLMWorkerAgentBase, _GenerationRoute
from src.agents.models import AgentTask
from src.agents.synthesis_agent import SynthesisAgent
from src.ai_brain.integration.execution_plan_topology import (
    ExecutionPlanTopologyExecutor,
    ExecutionTopologyUnsupportedError,
)
from src.ai_brain.integration.masr_supervisor_bridge import MASRSupervisorBridge
from src.core.config import settings
from src.core.contracts import (
    CollaborationMode,
    ExecutionBudget,
    ExecutionPlan,
    FallbackMode,
    ProviderModelPolicy,
    ProviderModelRoute,
    RoutingDecision,
    RoutingEdge,
    WorkerAssignment,
)


def _worker(worker_id: str, worker_type: str, objective: str) -> WorkerAssignment:
    return WorkerAssignment(
        worker_id=worker_id,
        worker_type=worker_type,
        objective=objective,
        output_schema={},
        permission_scopes=(),
        tool_allowlist=(),
    )


def _two_domain_plan(
    *,
    include_second_merge_edge: bool = True,
) -> ExecutionPlan:
    now = datetime(2026, 11, 28, tzinfo=UTC)
    edges = [
        RoutingEdge(
            source_node_id="sup-multi",
            target_node_id="domain-content",
            relation="delegates",
        ),
        RoutingEdge(
            source_node_id="sup-multi",
            target_node_id="domain-analytics",
            relation="delegates",
        ),
        RoutingEdge(
            source_node_id="domain-content",
            target_node_id="merge",
            relation="depends_on",
        ),
    ]
    if include_second_merge_edge:
        edges.append(
            RoutingEdge(
                source_node_id="domain-analytics",
                target_node_id="merge",
                relation="depends_on",
            )
        )
    return ExecutionPlan(
        execution_plan_id="plan-multi-1",
        plan_version=1,
        run_id="run-multi-1",
        workflow_definition_id="research.multi-domain",
        workflow_definition_version="2",
        routing_policy_id="policy-multi-1",
        routing_policy_version="1",
        compiled_at=now,
        deadline=datetime.now(UTC) + timedelta(minutes=2),
        amendment=None,
        routing_decision=RoutingDecision(
            routing_decision_id="decision-multi-1",
            strategy="balanced",
            domains=("content", "analytics"),
            collaboration_mode=CollaborationMode.HIERARCHICAL,
            supervisor_id="sup-multi",
            supervisor_type="research",
            workers=(
                _worker("domain-content", "drafting", "Draft content perspective"),
                _worker(
                    "domain-analytics", "data_analysis", "Analyze quantitative metrics"
                ),
                _worker("merge", "synthesis", "Merge domain findings"),
            ),
            edges=tuple(edges),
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


def _wired_multi_domain_bridge(
    monkeypatch: pytest.MonkeyPatch,
    replies: dict[str, str],
) -> tuple[ExecutionPlanTopologyExecutor, dict[str, str]]:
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
        "data-analysis": DataAnalysisAgent,
        "synthesis": SynthesisAgent,
    }
    bridge = object.__new__(MASRSupervisorBridge)
    bridge.component_registry = Mock()
    bridge.component_registry.keys = MagicMock()
    bridge.component_registry.keys.__contains__.return_value = True
    bridge.component_registry.resolve.side_effect = lambda key: classes[key.name]
    bridge.gemini_service = None
    executor = ExecutionPlanTopologyExecutor(
        worker_executor=bridge._execute_plan_worker,
        capability_checker=lambda _: True,
        upstream_checker=bridge._plan_worker_supports_upstream,
    )
    return executor, prompts


@pytest.mark.asyncio
async def test_two_domain_concat_merge_combines_both_sentinels_and_enforces_char_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "MULTI_DOMAIN_MERGE_STRATEGY", "concat")
    monkeypatch.setattr(settings, "MULTI_DOMAIN_MERGE_PER_DOMAIN_CHAR_LIMIT", 45)
    executor, prompts = _wired_multi_domain_bridge(
        monkeypatch,
        {
            "You are a writer": "CONTENT-SENTINEL-ALPHA " + ("X" * 100),
            "You are a data analyst": "ANALYTICS-SENTINEL-BETA",
            "Synthesize": '{"integrated_findings": ["should not run in concat mode"]}',
        },
    )
    plan = _two_domain_plan()
    task = AgentTask(
        id="t-multi-concat",
        agent_type="execution_plan",
        input_data={"query": "Assess launch impact across content and analytics"},
    )

    result = await executor.execute(plan, task)

    assert result.succeeded
    assert "Synthesize" not in prompts
    merged = result.output["merge"]
    assert merged["merge_strategy"] == "concat"
    assert merged["per_domain_char_limit"] == 45
    assert "CONTENT-SENTINEL-ALPHA" in merged["content"]
    assert "ANALYTICS-SENTINEL-BETA" in merged["content"]
    assert "domain-content" in merged["truncated_domains"]
    assert len(merged["per_domain_outputs"]["domain-content"]) <= 45


@pytest.mark.asyncio
async def test_two_domain_llm_merge_passes_bounded_domain_sentinels_to_synthesis_worker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "MULTI_DOMAIN_MERGE_STRATEGY", "llm")
    monkeypatch.setattr(settings, "MULTI_DOMAIN_MERGE_PER_DOMAIN_CHAR_LIMIT", 60)
    executor, prompts = _wired_multi_domain_bridge(
        monkeypatch,
        {
            "You are a writer": "CONTENT-SENTINEL-ALPHA " + ("Y" * 200),
            "You are a data analyst": "ANALYTICS-SENTINEL-BETA",
            "Synthesize": (
                '{"integrated_findings": ["CONTENT-SENTINEL-ALPHA + ANALYTICS-SENTINEL-BETA"],'
                ' "comprehensive_narrative": "Combined narrative."}'
            ),
        },
    )
    plan = _two_domain_plan()
    task = AgentTask(
        id="t-multi-llm",
        agent_type="execution_plan",
        input_data={"query": "Assess launch impact across content and analytics"},
    )

    result = await executor.execute(plan, task)

    assert result.succeeded
    assert "Synthesize" in prompts
    synth_prompt = prompts["Synthesize"]
    assert "CONTENT-SENTINEL-ALPHA" in synth_prompt
    assert "ANALYTICS-SENTINEL-BETA" in synth_prompt
    assert "Y" * 100 not in synth_prompt
    merged = result.output["merge"]
    assert merged["merge_strategy"] == "llm"
    assert merged["per_domain_char_limit"] == 60
    assert "domain-content" in merged["truncated_domains"]


def test_invalid_multi_domain_merge_strategy_fails_closed_at_admission(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "MULTI_DOMAIN_MERGE_STRATEGY", "bogus")
    executor = ExecutionPlanTopologyExecutor(
        worker_executor=MagicMock(),
        capability_checker=lambda _: True,
    )
    with pytest.raises(
        ExecutionTopologyUnsupportedError, match="MULTI_DOMAIN_MERGE_STRATEGY"
    ):
        executor.admit(_two_domain_plan())
