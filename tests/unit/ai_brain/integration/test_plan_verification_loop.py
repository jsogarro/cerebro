"""Tests for the shared verification QA loop on the plan execution path and G51."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock

import pytest

from src.agents.content_agents import DraftingAgent
from src.agents.llm_worker_base import LLMWorkerAgentBase, _GenerationRoute
from src.agents.models import AgentResult, AgentTask
from src.agents.verification_agent import VerificationAgent
from src.ai_brain.integration.execution_plan_topology import (
    ExecutionPlanTopologyExecutor,
    ExecutionTopologyUnsupportedError,
    PlanExecutionResult,
)
from src.ai_brain.integration.masr_supervisor_bridge import MASRSupervisorBridge
from src.api.services.direct_execution_service import DirectExecutionService
from src.api.services.execution_authority_resolver import (
    MappingExecutionAuthorityResolver,
)
from src.core.contracts import (
    CollaborationMode,
    ExecutionBudget,
    ExecutionPlan,
    FallbackMode,
    ProviderModelPolicy,
    ProviderModelRoute,
    RoutingDecision,
    WorkerAssignment,
)
from src.models.execution_authority import (
    ExecutionAuthorityBinding,
    ExecutionAuthorityReference,
)
from src.models.research_project import ResearchProject, ResearchQuery


def _verified_plan(
    *,
    worker_type: str = "drafting",
    evaluator_requirements: tuple[str, ...] = ("verification_loop",),
) -> ExecutionPlan:
    now = datetime(2026, 11, 28, tzinfo=UTC)
    return ExecutionPlan(
        execution_plan_id="plan-verify-1",
        plan_version=1,
        run_id="run-verify-1",
        workflow_definition_id="research.verified-synthesis",
        workflow_definition_version="2",
        routing_policy_id="policy-verify-1",
        routing_policy_version="1",
        compiled_at=now,
        deadline=datetime.now(UTC) + timedelta(minutes=2),
        amendment=None,
        routing_decision=RoutingDecision(
            routing_decision_id="decision-verify-1",
            strategy="balanced",
            domains=("research",),
            collaboration_mode=CollaborationMode.DIRECT,
            supervisor_id=None,
            supervisor_type=None,
            workers=(
                WorkerAssignment(
                    worker_id="worker-1",
                    worker_type=worker_type,
                    objective="Draft an accurate summary",
                    output_schema={},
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
                max_total_tokens=100_000,
                max_tool_invocations=0,
                max_parallel_tasks=1,
                max_attempts_per_task=1,
                task_timeout_seconds=60,
            ),
            stop_conditions=("complete",),
            evaluator_requirements=evaluator_requirements,
        ),
    )


def _wired_verified_bridge(
    monkeypatch: pytest.MonkeyPatch,
    *,
    worker_replies: list[str],
    verifier_replies: list[str],
) -> tuple[MASRSupervisorBridge, list[str], list[str]]:
    worker_prompts: list[str] = []
    verifier_prompts: list[str] = []

    async def route_and_generate(request, routing_decision):  # type: ignore[no-untyped-def]
        prompt = request.prompt
        if prompt.lstrip().startswith("You are a rigorous fact-checker"):
            idx = min(len(verifier_prompts), len(verifier_replies) - 1)
            verifier_prompts.append(prompt)
            content = verifier_replies[idx]
        else:
            idx = min(len(worker_prompts), len(worker_replies) - 1)
            worker_prompts.append(prompt)
            content = worker_replies[idx]
        return SimpleNamespace(
            success=True,
            content=content,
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
    classes = {"drafting": DraftingAgent, "verification": VerificationAgent}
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
    return bridge, worker_prompts, verifier_prompts


@pytest.mark.asyncio
async def test_plan_verification_loop_sends_revision_feedback_on_revise_then_passes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.agents.supervisors.verification_loop import (
        MAX_VERIFICATION_REVISION_ROUNDS,
    )

    bridge, worker_prompts, verifier_prompts = _wired_verified_bridge(
        monkeypatch,
        worker_replies=[
            "Initial draft missing citation.",
            "Revised draft with supporting citation.",
        ],
        verifier_replies=[
            "VERDICT: REVISE\nISSUES:\n1. Missing citation for <claim>",
            "VERDICT: PASS\nISSUES: None",
        ],
    )
    plan = _verified_plan()
    task = AgentTask(
        id="t-verify",
        agent_type="execution_plan",
        input_data={"query": "Summarize tide measurements"},
    )

    result = await bridge.execute_execution_plan(plan, task)

    assert MAX_VERIFICATION_REVISION_ROUNDS == 2
    assert result.succeeded
    assert len(worker_prompts) == 2
    assert len(verifier_prompts) == 2
    assert "<REVISION_FEEDBACK" not in worker_prompts[0]
    assert '<REVISION_FEEDBACK round="1" source="verifier">' in worker_prompts[1]
    assert "&lt;claim&gt;" in worker_prompts[1]
    assert "</REVISION_FEEDBACK>" in worker_prompts[1]
    assert (
        result.output["worker-1"]["content"]
        == "Revised draft with supporting citation."
    )
    assert result.verification_results["worker-1"]["verdict"] == "pass"
    assert result.verification_results["worker-1"]["rounds"] == 2
    assert [r["verdict"] for r in result.verification_rounds] == ["revise", "pass"]


@pytest.mark.asyncio
async def test_plan_verification_loop_caps_at_max_rounds_when_always_revise(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bridge, worker_prompts, verifier_prompts = _wired_verified_bridge(
        monkeypatch,
        worker_replies=["Draft 1", "Draft 2", "Draft 3 should not run"],
        verifier_replies=[
            "VERDICT: REVISE\nISSUES:\n1. Still unsupported",
            "VERDICT: REVISE\nISSUES:\n1. Still unsupported",
        ],
    )
    plan = _verified_plan()
    task = AgentTask(
        id="t-cap",
        agent_type="execution_plan",
        input_data={"query": "Summarize tide measurements"},
    )

    result = await bridge.execute_execution_plan(plan, task)

    assert len(worker_prompts) == 2
    assert len(verifier_prompts) == 2
    assert result.verification_results["worker-1"]["verdict"] == "revise"
    assert result.verification_results["worker-1"]["rounds"] == 2
    assert len(result.verification_rounds) == 2


def test_verification_loop_requires_configured_verifier_at_admission() -> None:
    executor = ExecutionPlanTopologyExecutor(
        worker_executor=AsyncMock(),
        capability_checker=lambda _: True,
        verifier=None,
    )
    with pytest.raises(ExecutionTopologyUnsupportedError, match="verifier"):
        executor.admit(_verified_plan())


@pytest.mark.asyncio
async def test_direct_execution_records_verifier_rounds_and_retires_fast_path_provider() -> (
    None
):
    plan = _verified_plan()
    binding = ExecutionAuthorityBinding.create_for_test(
        authority_id="auth-v1",
        authority_version="1",
        run_id="run-verify-1",
        workflow_definition_id="research.verified-synthesis",
        routing_policy_id="policy-verify-1",
        strategy="balanced",
        collaboration_mode="direct",
        domains=("research",),
        supervisor_id=None,
        supervisor_type=None,
        workers=plan.routing_decision.workers,
        edges=(),
        provider_model_policy=plan.routing_decision.provider_model_policy,
        budget=plan.routing_decision.budget,
        stop_conditions=("complete",),
        evaluator_requirements=("verification_loop",),
        compiled_at=plan.compiled_at,
        deadline=plan.deadline,
    )

    verification_data = {
        "worker-1": {
            "verdict": "pass",
            "report": "VERDICT: PASS\nISSUES: None",
            "issues": [],
            "rounds": 2,
            "mast_labels": [],
            "mast_confidence": 0.0,
            "revision_history": [
                {
                    "round": 1,
                    "verdict": "revise",
                    "issues": ["1. Gap"],
                    "mast_labels": [],
                    "mast_confidence": 0.0,
                },
                {
                    "round": 2,
                    "verdict": "pass",
                    "issues": [],
                    "mast_labels": [],
                    "mast_confidence": 0.0,
                },
            ],
        }
    }

    class _BridgeStub:
        def admit_execution_plan(self, execution_plan: ExecutionPlan) -> None:
            pass

        async def execute_execution_plan(
            self, execution_plan: ExecutionPlan, task: AgentTask
        ) -> PlanExecutionResult:
            return PlanExecutionResult(
                worker_results={
                    "worker-1": AgentResult(
                        task_id="t1",
                        status="success",
                        output={"content": "Verified output"},
                        confidence=0.9,
                        execution_time=0.0,
                    )
                },
                verification_results=verification_data,
            )

        async def cleanup(self) -> None:
            pass

    @dataclass
    class _Alloc:
        supervisor_type: str = "research"

    @dataclass
    class _Proposal:
        agent_allocation: _Alloc

    router = AsyncMock()
    router.route.return_value = _Proposal(_Alloc())
    compiler = Mock()
    compiler.compile.return_value = plan

    service = DirectExecutionService(
        masr_router=router,
        supervisor_bridge=_BridgeStub(),
        supervisor_factory=Mock(),
        execution_authority_resolver=MappingExecutionAuthorityResolver(
            {("auth-v1", "1"): binding}
        ),
        execution_plan_compiler=compiler,
    )

    # G51: dead _fast_path_provider attribute must be retired.
    assert not hasattr(service, "_fast_path_provider")

    project = ResearchProject(
        title="Verified run",
        user_id="user-1",
        query=ResearchQuery(text="Verify findings", domains=["research"]),
    )
    execution_id = await service.start_research_execution(
        project,
        authority_reference=ExecutionAuthorityReference(
            authority_id="auth-v1", authority_version="1"
        ),
        organization_id="tenant-1",
    )
    await asyncio.gather(*service._background_tasks)

    status = await service.get_execution_status(
        execution_id, organization_id="tenant-1"
    )
    assert status is not None
    assert status.status == "completed"
    assert len(status.verification_rounds) == 2
    assert [r["verdict"] for r in status.verification_rounds] == ["revise", "pass"]
    assert status.verification_summary["worker-1"]["rounds"] == 2
    assert status.final_output is not None
    assert status.final_output["verification"]["worker-1"]["rounds"] == 2
