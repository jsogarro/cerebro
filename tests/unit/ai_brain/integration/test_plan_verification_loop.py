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
from src.agents.synthesis_agent import SynthesisAgent
from src.agents.verification_agent import VerificationAgent
from src.ai_brain.integration.execution_plan_topology import (
    ExecutionPlanTopologyExecutor,
    ExecutionTopologyUnsupportedError,
    PlanExecutionResult,
    WorkerOutcomeStatus,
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
    RoutingEdge,
    WorkerAssignment,
)
from src.models.execution_authority import (
    ExecutionAuthorityBinding,
    ExecutionAuthorityReference,
)
from src.models.research_project import ResearchProject, ResearchQuery
from src.services.model_invocation import DeadlineExceededError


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
    classes = {
        "drafting": DraftingAgent,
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


@pytest.mark.asyncio
async def test_synthesis_agent_receives_revision_feedback_and_bypasses_round1_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    synth_prompts: list[str] = []
    synth_replies = [
        '{"integrated_findings": ["Initial finding"], "comprehensive_narrative": "First synthesis."}',
        '{"integrated_findings": ["Corrected finding"], "comprehensive_narrative": "Revised synthesis with citation."}',
    ]
    verifier_calls = 0

    async def route_and_generate(request, routing_decision):  # type: ignore[no-untyped-def]
        nonlocal verifier_calls
        prompt = request.prompt
        if prompt.lstrip().startswith("You are a rigorous fact-checker"):
            verifier_calls += 1
            # Call 1 verifies draft (PASS), call 2 verifies synthesis round 1 (REVISE),
            # call 3 verifies synthesis round 2 (PASS).
            content = (
                "VERDICT: REVISE\nISSUES:\n1. Cite quantitative baseline"
                if verifier_calls == 2
                else "VERDICT: PASS\nISSUES: None"
            )
        elif prompt.lstrip().startswith("Synthesize"):
            idx = min(len(synth_prompts), len(synth_replies) - 1)
            synth_prompts.append(prompt)
            content = synth_replies[idx]
        else:
            content = "Draft report: coastal tide peak measured at 1.2m."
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
    classes = {
        "drafting": DraftingAgent,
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

    now = datetime(2026, 11, 28, tzinfo=UTC)
    plan = ExecutionPlan(
        execution_plan_id="plan-synth-verify",
        plan_version=1,
        run_id="run-synth-verify",
        workflow_definition_id="research.verified-synthesis",
        workflow_definition_version="2",
        routing_policy_id="policy-verify-1",
        routing_policy_version="1",
        compiled_at=now,
        deadline=datetime.now(UTC) + timedelta(minutes=2),
        amendment=None,
        routing_decision=RoutingDecision(
            routing_decision_id="decision-synth-verify",
            strategy="balanced",
            domains=("research",),
            collaboration_mode=CollaborationMode.HIERARCHICAL,
            supervisor_id="sup-1",
            supervisor_type="research",
            workers=(
                WorkerAssignment(
                    worker_id="draft",
                    worker_type="drafting",
                    objective="Draft coastal tide measurements",
                    output_schema={},
                    permission_scopes=(),
                    tool_allowlist=(),
                ),
                WorkerAssignment(
                    worker_id="synthesis",
                    worker_type="synthesis",
                    objective="Synthesize draft findings",
                    output_schema={},
                    permission_scopes=(),
                    tool_allowlist=(),
                ),
            ),
            edges=(
                RoutingEdge(
                    source_node_id="sup-1",
                    target_node_id="draft",
                    relation="delegates",
                ),
                RoutingEdge(
                    source_node_id="draft",
                    target_node_id="synthesis",
                    relation="depends_on",
                ),
            ),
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
                max_parallel_tasks=2,
                max_attempts_per_task=1,
                task_timeout_seconds=60,
            ),
            stop_conditions=("complete",),
            evaluator_requirements=("verification_loop",),
        ),
    )
    task = AgentTask(
        id="t-synth-verify",
        agent_type="execution_plan",
        input_data={"query": "Synthesize coastal tide reports"},
    )

    result = await bridge.execute_execution_plan(plan, task)

    assert result.succeeded
    assert len(synth_prompts) == 2
    assert verifier_calls == 3
    assert "<REVISION_FEEDBACK" not in synth_prompts[0]
    assert '<REVISION_FEEDBACK round="1" source="verifier">' in synth_prompts[1]
    assert "Cite quantitative baseline" in synth_prompts[1]
    assert result.verification_results["synthesis"]["verdict"] == "pass"
    assert result.verification_results["synthesis"]["rounds"] == 2
    assert (
        result.output["synthesis"]["comprehensive_narrative"]
        == "Revised synthesis with citation."
    )


@pytest.mark.asyncio
async def test_verifier_failure_and_exception_fail_worker_honestly_without_leaking_exc(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bridge, worker_prompts, _ = _wired_verified_bridge(
        monkeypatch,
        worker_replies=["Draft 1", "Draft 2 should never run"],
        verifier_replies=["VERDICT: PASS\nISSUES: None"],
    )

    class _FailingVerifierAgent:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        async def execute(self, task: AgentTask) -> AgentResult:
            return AgentResult(
                task_id=task.id,
                status="failed",
                output={"error": "upstream verifier error secret-detail-123"},
                confidence=0.0,
                execution_time=0.0,
            )

    classes = {"drafting": DraftingAgent, "verification": _FailingVerifierAgent}
    bridge.component_registry.resolve.side_effect = lambda key: classes[key.name]

    plan = _verified_plan()
    task = AgentTask(
        id="t-verify-fail",
        agent_type="execution_plan",
        input_data={"query": "Summarize tide measurements"},
    )
    failed_res = await bridge.execute_execution_plan(plan, task)

    assert not failed_res.succeeded
    assert len(worker_prompts) == 1
    assert failed_res.outcomes["worker-1"].status is WorkerOutcomeStatus.FAILED
    assert failed_res.outcomes["worker-1"].code == "VERIFIER_FAILED"
    assert failed_res.verification_results["worker-1"]["verdict"] == "failed"

    class _RaisingVerifierAgent:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        async def execute(self, task: AgentTask) -> AgentResult:
            raise RuntimeError("sensitive internal traceback text")

    classes["verification"] = _RaisingVerifierAgent
    worker_prompts.clear()
    exc_res = await bridge.execute_execution_plan(plan, task)

    assert not exc_res.succeeded
    assert len(worker_prompts) == 1
    assert exc_res.outcomes["worker-1"].status is WorkerOutcomeStatus.FAILED
    assert exc_res.outcomes["worker-1"].code == "VERIFIER_FAILED"
    assert (
        "sensitive internal traceback text"
        not in exc_res.verification_results["worker-1"]["report"]
    )


@pytest.mark.asyncio
async def test_verifier_deadline_timeout_and_cancellation_propagate_honestly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bridge, _, _ = _wired_verified_bridge(
        monkeypatch,
        worker_replies=["Draft 1"],
        verifier_replies=["VERDICT: PASS\nISSUES: None"],
    )

    class _DeadlineVerifier:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        async def execute(self, task: AgentTask) -> AgentResult:
            raise DeadlineExceededError("deadline reached")

    classes: dict[str, type] = {
        "drafting": DraftingAgent,
        "verification": _DeadlineVerifier,
    }
    bridge.component_registry.resolve.side_effect = lambda key: classes[key.name]
    plan = _verified_plan()
    task = AgentTask(
        id="t-verify-deadline",
        agent_type="execution_plan",
        input_data={"query": "Summarize tide measurements"},
    )

    deadline_res = await bridge.execute_execution_plan(plan, task)
    assert not deadline_res.succeeded
    assert deadline_res.outcomes["worker-1"].status is WorkerOutcomeStatus.TIMED_OUT
    assert deadline_res.outcomes["worker-1"].code == "DEADLINE_EXCEEDED"

    class _SlowVerifier:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        async def execute(self, task: AgentTask) -> AgentResult:
            await asyncio.sleep(5)
            return AgentResult(
                task_id=task.id,
                status="success",
                output={"content": "VERDICT: PASS"},
                confidence=0.9,
                execution_time=0.0,
            )

    classes["verification"] = _SlowVerifier
    short_budget = ExecutionBudget(
        max_cost_usd=Decimal("1.00"),
        max_total_tokens=100_000,
        max_tool_invocations=0,
        max_parallel_tasks=1,
        max_attempts_per_task=1,
        task_timeout_seconds=1,
    )
    short_plan = ExecutionPlan(
        execution_plan_id=plan.execution_plan_id,
        plan_version=plan.plan_version,
        run_id=plan.run_id,
        workflow_definition_id=plan.workflow_definition_id,
        workflow_definition_version=plan.workflow_definition_version,
        routing_policy_id=plan.routing_policy_id,
        routing_policy_version=plan.routing_policy_version,
        compiled_at=plan.compiled_at,
        deadline=datetime.now(UTC) + timedelta(seconds=60),
        amendment=None,
        routing_decision=RoutingDecision(
            routing_decision_id=plan.routing_decision.routing_decision_id,
            strategy=plan.routing_decision.strategy,
            domains=plan.routing_decision.domains,
            collaboration_mode=plan.routing_decision.collaboration_mode,
            supervisor_id=None,
            supervisor_type=None,
            workers=plan.routing_decision.workers,
            edges=(),
            provider_model_policy=plan.routing_decision.provider_model_policy,
            budget=short_budget,
            stop_conditions=plan.routing_decision.stop_conditions,
            evaluator_requirements=plan.routing_decision.evaluator_requirements,
        ),
    )
    timeout_res = await bridge.execute_execution_plan(short_plan, task)
    assert not timeout_res.succeeded
    assert timeout_res.outcomes["worker-1"].status is WorkerOutcomeStatus.TIMED_OUT
    assert timeout_res.outcomes["worker-1"].code == "TASK_TIMEOUT"

    class _CancellingVerifier:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        async def execute(self, task: AgentTask) -> AgentResult:
            raise asyncio.CancelledError()

    classes["verification"] = _CancellingVerifier
    with pytest.raises(asyncio.CancelledError):
        await bridge.execute_execution_plan(plan, task)


@pytest.mark.asyncio
async def test_verifier_strips_delegation_brief_uses_round_scoped_ids_and_fails_closed_on_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bridge, _, verifier_prompts = _wired_verified_bridge(
        monkeypatch,
        worker_replies=["Draft 1", "Draft 2"],
        verifier_replies=[
            "VERDICT: REVISE\nISSUES:\n1. Add detail",
            "VERDICT: PASS\nISSUES: None",
        ],
    )
    seen_task_ids: list[str] = []
    seen_contexts: list[dict[str, object]] = []
    original_execute = VerificationAgent.execute

    async def recording_execute(
        self: VerificationAgent, task: AgentTask
    ) -> AgentResult:
        seen_task_ids.append(task.id)
        seen_contexts.append(dict(task.context))
        return await original_execute(self, task)

    monkeypatch.setattr(VerificationAgent, "execute", recording_execute)

    plan = _verified_plan()
    task = AgentTask(
        id="t-meta",
        agent_type="execution_plan",
        input_data={"query": "Summarize tide measurements"},
    )
    result = await bridge.execute_execution_plan(plan, task)

    assert result.succeeded
    assert seen_task_ids == ["t-meta:worker-1:verify:1", "t-meta:worker-1:verify:2"]
    for ctx in seen_contexts:
        assert "delegation_brief" not in ctx
    for prompt in verifier_prompts:
        assert "<delegation_brief>" not in prompt

    # M1: empty worker text must fail closed (never "pass").
    empty_res = await bridge._verify_plan_worker_output(
        plan.routing_decision.workers[0],
        AgentTask(id="t-empty", agent_type="drafting", input_data={"query": "q"}),
        AgentResult(
            task_id="t-empty",
            status="success",
            output={"content": "   "},
            confidence=0.9,
            execution_time=0.0,
        ),
        1,
    )
    assert empty_res["verdict"] != "pass"


@pytest.mark.asyncio
async def test_verifier_records_redact_secret_sentinels_before_persistence() -> None:
    secret = "sk-proj-secret1234567890abcdef123456"
    plan = _verified_plan()
    binding = ExecutionAuthorityBinding.create_for_test(
        authority_id="auth-redact",
        authority_version="1",
        run_id="run-redact-1",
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
            "report": f"VERDICT: PASS\nISSUES: leaked {secret}",
            "issues": [f"1. Key {secret}"],
            "rounds": 1,
            "mast_labels": [],
            "mast_confidence": 0.0,
            "revision_history": [
                {
                    "round": 1,
                    "verdict": "pass",
                    "issues": [f"1. Key {secret}"],
                    "mast_labels": [],
                    "mast_confidence": 0.0,
                }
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
                        output={"content": "Clean output"},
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
            {("auth-redact", "1"): binding}
        ),
        execution_plan_compiler=compiler,
    )
    project = ResearchProject(
        title="Redact run",
        user_id="user-1",
        query=ResearchQuery(text="Verify redaction", domains=["research"]),
    )
    execution_id = await service.start_research_execution(
        project,
        authority_reference=ExecutionAuthorityReference(
            authority_id="auth-redact", authority_version="1"
        ),
        organization_id="tenant-1",
    )
    await asyncio.gather(*service._background_tasks)

    status = await service.get_execution_status(
        execution_id, organization_id="tenant-1"
    )
    assert status is not None
    assert secret not in str(status.verification_rounds)
    assert secret not in str(status.verification_summary)
    assert secret not in str(status.final_output)

    terminal_payload = service._terminal_payload(status, workers_used=1)
    assert secret not in str(terminal_payload)

    now = datetime.now(UTC)
    report = service._build_final_report(
        status,
        run=SimpleNamespace(run_id="run-redact-1", tenant_id="tenant-1"),  # type: ignore[arg-type]
        task=SimpleNamespace(task_id="task-redact-1"),  # type: ignore[arg-type]
        attempt=SimpleNamespace(attempt_id="att-redact-1"),  # type: ignore[arg-type]
        occurred_at=now,
    )
    assert secret not in report.text
    assert secret not in str(report.artifact.metadata)
    # Also verify defense-in-depth redaction if unredacted rounds reach _build_final_report/_terminal_payload directly.
    status.verification_rounds = [
        {"round": 1, "verdict": "revise", "issues": [f"raw {secret}"]}
    ]
    assert secret not in str(service._terminal_payload(status, workers_used=1))
    direct_report = service._build_final_report(
        status,
        run=SimpleNamespace(run_id="run-redact-1", tenant_id="tenant-1"),  # type: ignore[arg-type]
        task=SimpleNamespace(task_id="task-redact-1"),  # type: ignore[arg-type]
        attempt=SimpleNamespace(attempt_id="att-redact-1"),  # type: ignore[arg-type]
        occurred_at=now,
    )
    assert secret not in str(direct_report.artifact.metadata["verification_rounds"])
