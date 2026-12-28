"""Tests for multi-domain plan execution, merge node, and MULTI_DOMAIN_MERGE_* settings."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest

from src.agents.analytics_agents import DataAnalysisAgent
from src.agents.content_agents import DraftingAgent
from src.agents.llm_worker_base import LLMWorkerAgentBase, _GenerationRoute
from src.agents.models import AgentResult, AgentTask
from src.agents.synthesis_agent import SynthesisAgent
from src.ai_brain.integration.execution_plan_topology import (
    ExecutionPlanTopologyExecutor,
    ExecutionTopologyUnsupportedError,
    WorkerOutcomeStatus,
)
from src.ai_brain.integration.masr_supervisor_bridge import MASRSupervisorBridge
from src.core.capabilities import PINNED_VERSIONS_CONTEXT_KEY
from src.core.config import settings
from src.core.contracts import (
    CollaborationMode,
    ExecutionBudget,
    ExecutionPlan,
    FallbackMode,
    PinnedVersions,
    ProviderModelPolicy,
    ProviderModelRoute,
    RoutingDecision,
    RoutingEdge,
    WorkerAssignment,
)
from src.core.run_pins import collect_run_pins
from tests.integration.crash_fixtures import make_binding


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
    deadline: datetime | None = None,
    evaluator_requirements: tuple[str, ...] = (),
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
        deadline=deadline or (datetime.now(UTC) + timedelta(minutes=2)),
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
            evaluator_requirements=evaluator_requirements,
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
    decision = plan.routing_decision
    binding = replace(
        make_binding("merge"),
        domains=decision.domains,
        workers=decision.workers,
        edges=decision.edges,
    )
    pins = PinnedVersions(
        workflow_definition_id=plan.workflow_definition_id,
        workflow_definition_version=plan.workflow_definition_version,
        routing_policy_id=plan.routing_policy_id,
        routing_policy_version=plan.routing_policy_version,
        event_envelope_version="1",
        components=collect_run_pins(binding),
    )
    monkeypatch.setattr(settings, "MULTI_DOMAIN_MERGE_STRATEGY", "llm")
    monkeypatch.setattr(settings, "MULTI_DOMAIN_MERGE_PER_DOMAIN_CHAR_LIMIT", 5)
    task = AgentTask(
        id="t-multi-concat",
        context={PINNED_VERSIONS_CONTEXT_KEY: pins},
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


@pytest.mark.asyncio
async def test_dropped_second_merge_edge_omits_second_domain_sentinel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "MULTI_DOMAIN_MERGE_STRATEGY", "concat")
    executor, _ = _wired_multi_domain_bridge(
        monkeypatch,
        {
            "You are a writer": "CONTENT-SENTINEL-ALPHA",
            "You are a data analyst": "ANALYTICS-SENTINEL-BETA",
        },
    )
    plan = _two_domain_plan(include_second_merge_edge=False)
    task = AgentTask(
        id="t-multi-missing-edge",
        agent_type="execution_plan",
        input_data={"query": "Assess launch impact"},
    )

    result = await executor.execute(plan, task)

    assert result.succeeded
    merged_text = result.output["merge"]["content"]
    assert "CONTENT-SENTINEL-ALPHA" in merged_text
    assert "ANALYTICS-SENTINEL-BETA" not in merged_text


@pytest.mark.asyncio
async def test_failing_domain_worker_blocks_merge_node(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "MULTI_DOMAIN_MERGE_STRATEGY", "concat")

    async def worker_executor(worker: WorkerAssignment, task: AgentTask) -> AgentResult:
        if worker.worker_id == "domain-analytics":
            return AgentResult(
                task_id=task.id,
                status="failed",
                output={"error": "analytics worker failed"},
                confidence=0.0,
                execution_time=0.0,
            )
        return AgentResult(
            task_id=task.id,
            status="success",
            output={"content": "CONTENT-SENTINEL-ALPHA"},
            confidence=0.9,
            execution_time=0.0,
        )

    executor = ExecutionPlanTopologyExecutor(
        worker_executor=worker_executor,
        capability_checker=lambda _: True,
        upstream_checker=lambda _worker_type, _parents: True,
    )
    result = await executor.execute(
        _two_domain_plan(),
        AgentTask(
            id="t-multi-fail",
            agent_type="execution_plan",
            input_data={"query": "Assess launch impact"},
        ),
    )

    assert not result.succeeded
    assert "merge" in result.blocked_worker_ids
    assert "merge" not in result.worker_results


@pytest.mark.asyncio
async def test_concat_merge_enforces_deadline_empty_guard_and_verification(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "MULTI_DOMAIN_MERGE_STRATEGY", "concat")

    # 1) Empty domain outputs fail honestly instead of returning confidence 0.9.
    async def empty_workers(worker: WorkerAssignment, task: AgentTask) -> AgentResult:
        return AgentResult(
            task_id=task.id,
            status="success",
            output={"content": "   "},
            confidence=0.9,
            execution_time=0.0,
        )

    empty_executor = ExecutionPlanTopologyExecutor(
        worker_executor=empty_workers,
        capability_checker=lambda _: True,
        upstream_checker=lambda _worker_type, _parents: True,
    )
    empty_res = await empty_executor.execute(
        _two_domain_plan(),
        AgentTask(
            id="t-empty-merge",
            agent_type="execution_plan",
            input_data={"query": "Assess launch impact"},
        ),
    )
    assert not empty_res.succeeded
    assert empty_res.outcomes["merge"].status is WorkerOutcomeStatus.FAILED
    assert empty_res.worker_results["merge"].confidence == 0.0

    # 2) Expired deadline before merge wave times out concat merge honestly.
    now = datetime(2026, 11, 28, 12, 0, tzinfo=UTC)
    current_time = now
    workers_done = 0

    async def ok_workers(worker: WorkerAssignment, task: AgentTask) -> AgentResult:
        nonlocal current_time, workers_done
        workers_done += 1
        if workers_done >= 2:
            current_time = now + timedelta(minutes=5)
        return AgentResult(
            task_id=task.id,
            status="success",
            output={"content": f"OUT-{worker.worker_id}"},
            confidence=0.9,
            execution_time=0.0,
        )

    deadline_executor = ExecutionPlanTopologyExecutor(
        worker_executor=ok_workers,
        capability_checker=lambda _: True,
        upstream_checker=lambda _worker_type, _parents: True,
        clock=lambda: current_time,
    )
    deadline_res = await deadline_executor.execute(
        _two_domain_plan(deadline=now + timedelta(minutes=1)),
        AgentTask(
            id="t-deadline-merge",
            agent_type="execution_plan",
            input_data={"query": "Assess launch impact"},
        ),
    )
    assert not deadline_res.succeeded
    assert deadline_res.outcomes["merge"].status is WorkerOutcomeStatus.TIMED_OUT
    assert deadline_res.outcomes["merge"].code == "DEADLINE_EXCEEDED"

    # 3) Concat merge invokes verifier when verification_loop is required.
    verified_nodes: list[str] = []

    async def recording_verifier(
        worker: WorkerAssignment,
        task: AgentTask,
        result: AgentResult,
        round_num: int,
    ) -> dict[str, object]:
        verified_nodes.append(worker.worker_id)
        return {
            "verdict": "pass",
            "report": "VERDICT: PASS",
            "issues": [],
            "mast_labels": [],
            "mast_confidence": 0.0,
        }

    verified_executor = ExecutionPlanTopologyExecutor(
        worker_executor=ok_workers,
        capability_checker=lambda _: True,
        upstream_checker=lambda _worker_type, _parents: True,
        verifier=recording_verifier,
    )
    verified_res = await verified_executor.execute(
        _two_domain_plan(evaluator_requirements=("verification_loop",)),
        AgentTask(
            id="t-verified-concat",
            agent_type="execution_plan",
            input_data={"query": "Assess launch impact"},
        ),
    )
    assert verified_res.succeeded
    assert "merge" in verified_nodes
    assert verified_res.verification_results["merge"]["verdict"] == "pass"
