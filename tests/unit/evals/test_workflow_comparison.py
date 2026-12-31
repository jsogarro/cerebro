"""Unit and deterministic runtime tests for multi-worker workflow comparison."""

from __future__ import annotations

import asyncio
import json
from decimal import Decimal
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, Mock

import pytest

from src.agents.analytics_agents import DataAnalysisAgent
from src.agents.content_agents import DraftingAgent, EditingAgent
from src.agents.literature_review_agent import LiteratureReviewAgent
from src.agents.llm_worker_base import LLMWorkerAgentBase, _GenerationRoute
from src.agents.models import AgentResult, AgentTask
from src.agents.synthesis_agent import SynthesisAgent
from src.agents.verification_agent import VerificationAgent
from src.ai_brain.integration.execution_plan_topology import (
    ExecutionPlanTopologyExecutor,
)
from src.ai_brain.integration.masr_supervisor_bridge import MASRSupervisorBridge
from src.ai_brain.router.masr import MASRouter
from src.api.services.direct_execution_service import DirectExecutionService
from src.api.services.workflow_catalog import (
    DEFAULT_RESEARCH_WORKFLOW_ID,
    TEST_DEBATE_WORKFLOW_ID,
    TEST_MULTI_DOMAIN_WORKFLOW_ID,
    TEST_VERIFIED_SYNTHESIS_WORKFLOW_ID,
    get_test_workflow_catalog,
)
from src.api.services.workflow_launch_service import WorkflowLaunchService
from src.core.config import settings
from src.evals.cost_pilot import (
    DURATION_RUNNER_WAIT,
    DURATION_UNKNOWN,
)
from src.evals.workflow_comparison import (
    ComparisonCase,
    ComparisonError,
    ComparisonPolicy,
    ComparisonTrial,
    WorkflowComparisonHarness,
    WorkflowComparisonReport,
    build_comparison_report,
)
from src.middleware.tenant_context import TenantContext


def _default_policy(*, fixture_mode: bool = True) -> ComparisonPolicy:
    return ComparisonPolicy(
        provider="deepseek",
        model="deepseek-chat",
        max_cost_usd=Decimal("0.50"),
        max_total_tokens=40_000,
        max_tool_invocations=5,
        task_timeout_seconds=60,
        tool_allowlist=(),
        source_digest="a" * 64,
        fixture_mode=fixture_mode,
        judge_enabled=False,
    )


def _trial(
    case_id: str,
    workflow_id: str,
    *,
    workflow_version: str = "1",
    outcome: str = "succeeded",
    wall_seconds: float | None = 1.5,
    cost_usd: Decimal | None = Decimal("0.02"),
    usage_complete: bool = True,
    evaluation_status: str = "passed",
    claim_support_rate: float | None = 0.8,
    verifier_rounds: int = 0,
    workers_used: int = 1,
    failure_code: str | None = None,
    timeout_threshold_seconds: float | None = None,
) -> ComparisonTrial:
    return ComparisonTrial(
        case_id=case_id,
        workflow_id=workflow_id,
        workflow_version=workflow_version,
        outcome=outcome,
        wall_seconds=wall_seconds,
        cost_usd=cost_usd,
        usage_complete=usage_complete,
        evaluation_status=evaluation_status,
        claim_support_rate=claim_support_rate,
        verifier_rounds=verifier_rounds,
        workers_used=workers_used,
        failure_code=failure_code,
        timeout_threshold_seconds=timeout_threshold_seconds,
    )


class _StubLiteratureWorker(LiteratureReviewAgent):
    """Deterministic single-worker stand-in that still uses LLMWorkerAgentBase routing."""

    async def execute(self, task: AgentTask) -> AgentResult:
        query = str(task.input_data.get("query") or "")
        if "FORCE_FAIL" in query:
            return AgentResult(
                task_id=task.id,
                status="failed",
                output={"error_code": "WORKER_FAILED", "error": "forced failure"},
                confidence=0.0,
                execution_time=0.01,
            )
        if "FORCE_TIMEOUT" in query:
            await asyncio.sleep(5.0)
        return AgentResult(
            task_id=task.id,
            status="success",
            output={
                "content": f"SINGLE-WORKER-FINDING:{query}",
                "key_findings": [f"Finding for {query}"],
            },
            confidence=0.85,
            execution_time=0.01,
        )


def _wired_comparison_bridge(
    monkeypatch: pytest.MonkeyPatch,
    replies: dict[str, str],
    *,
    fail_on_substring: str | None = None,
    sleep_on_substring: str | None = None,
) -> tuple[MASRSupervisorBridge, dict[str, str]]:
    prompts: dict[str, str] = {}

    async def route_and_generate(request: Any, routing_decision: Any) -> Any:
        _ = routing_decision
        if fail_on_substring and fail_on_substring in request.prompt:
            return SimpleNamespace(
                success=False,
                content="",
                error_message="forced provider error",
                confidence_score=0.0,
                finish_reason="error",
                total_tokens=0,
                cost_estimate=None,
            )
        if sleep_on_substring and sleep_on_substring in request.prompt:
            await asyncio.sleep(5.0)
        marker = next(m for m in replies if request.prompt.lstrip().startswith(m))
        prompts[marker] = request.prompt
        return SimpleNamespace(
            success=True,
            content=replies[marker],
            confidence_score=0.9,
            finish_reason="stop",
            total_tokens=20,
            cost_estimate=0.01,
        )

    router = SimpleNamespace(
        route_and_generate=route_and_generate,
        registry=SimpleNamespace(
            providers={"deepseek": SimpleNamespace(estimate_cost=lambda *_: 0.01)}
        ),
    )
    decision = {"primary_model": {"provider": "deepseek", "name": "deepseek-chat"}}
    monkeypatch.setattr(
        "src.api.services.direct_execution_service.configured_providers",
        lambda: {"deepseek": True},
    )
    monkeypatch.setattr(
        LLMWorkerAgentBase,
        "_build_plan_route",
        lambda self, policy: _GenerationRoute(router, decision, True),
    )
    monkeypatch.setattr(
        "src.ai_brain.integration.masr_supervisor_bridge._mcp_tool_path_enabled",
        lambda: False,
    )
    classes: dict[str, type[Any]] = {
        "literature-review": _StubLiteratureWorker,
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


# ---------------------------------------------------------------------------
# 1. Trial honesty and provenance invariants
# ---------------------------------------------------------------------------


def test_trial_unknown_cost_is_never_zero_and_timeout_marks_usage_incomplete() -> None:
    timed_out = ComparisonTrial(
        case_id="c1",
        workflow_id=TEST_VERIFIED_SYNTHESIS_WORKFLOW_ID,
        workflow_version="2",
        outcome="timed_out",
        wall_seconds=30.0,
        cost_usd=Decimal("0.03"),
        usage_complete=True,
        evaluation_status="not_attempted",
        claim_support_rate=None,
        timeout_threshold_seconds=30.0,
    )
    assert timed_out.usage_complete is False
    assert timed_out.incomplete_usage_reason == "cancelled_or_timed_out_unsettled"
    assert timed_out.duration_source == DURATION_RUNNER_WAIT

    unpriced = ComparisonTrial(
        case_id="c2",
        workflow_id=DEFAULT_RESEARCH_WORKFLOW_ID,
        workflow_version="1",
        outcome="succeeded",
        wall_seconds=None,
        cost_usd=None,
        usage_complete=True,
        evaluation_status="not_attempted",
    )
    assert unpriced.cost_usd is None
    assert unpriced.usage_complete is False
    assert unpriced.incomplete_usage_reason == "missing_ledger_usage"
    assert unpriced.duration_source == DURATION_UNKNOWN


def test_trial_rejects_claim_support_rate_when_evaluation_is_not_a_verdict() -> None:
    for status in ("not_attempted", "error", "abstained"):
        with pytest.raises(ValueError, match="claim_support_rate"):
            ComparisonTrial(
                case_id="c1",
                workflow_id=DEFAULT_RESEARCH_WORKFLOW_ID,
                workflow_version="1",
                outcome="succeeded",
                wall_seconds=1.0,
                cost_usd=Decimal("0.01"),
                usage_complete=True,
                evaluation_status=status,
                claim_support_rate=0.95,
            )


def test_missing_duration_sets_mean_wall_seconds_none_and_keeps_complete_case_mean() -> (
    None
):
    policy = _default_policy(fixture_mode=True)
    baseline = [
        _trial("c1", DEFAULT_RESEARCH_WORKFLOW_ID, wall_seconds=1.0),
        _trial("c2", DEFAULT_RESEARCH_WORKFLOW_ID, wall_seconds=None),
    ]
    candidate = [
        _trial(
            "c1",
            TEST_VERIFIED_SYNTHESIS_WORKFLOW_ID,
            workflow_version="2",
            wall_seconds=2.0,
        ),
        _trial(
            "c2",
            TEST_VERIFIED_SYNTHESIS_WORKFLOW_ID,
            workflow_version="2",
            wall_seconds=4.0,
        ),
    ]
    report = build_comparison_report(
        baseline_trials=baseline,
        candidate_trials=candidate,
        policy=policy,
    )
    assert report.baseline.missing_duration_cases == 1
    assert report.baseline.mean_wall_seconds is None
    assert report.baseline.complete_case_mean_wall_seconds == pytest.approx(1.0)
    assert report.candidate.mean_wall_seconds == pytest.approx(3.0)
    assert report.deltas.mean_wall_seconds_delta is None


def test_extract_ledger_usage_returns_none_cost_when_unknown_usage_calls_nonzero() -> (
    None
):
    from src.core.budget import BudgetLedger
    from src.core.contracts import ExecutionBudget
    from src.evals.workflow_comparison import _extract_ledger_usage

    ledger = BudgetLedger(
        ExecutionBudget(
            max_cost_usd=Decimal("1.00"),
            max_total_tokens=10_000,
            max_tool_invocations=0,
            max_parallel_tasks=1,
            max_attempts_per_task=1,
            task_timeout_seconds=60,
        )
    )
    reservation = ledger.reserve_call(
        estimated_tokens=100, estimated_cost=Decimal("0.01")
    )
    ledger.settle(reservation, None)

    cost, complete, reason = _extract_ledger_usage(
        SimpleNamespace(_budget_ledger=ledger)
    )
    assert cost is None
    assert complete is False
    assert reason == "unknown_usage_calls=1"


def test_harness_enforces_policy_isolates_evaluator_errors_and_uses_fresh_idempotency_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "MULTI_DOMAIN_MERGE_STRATEGY", "concat")
    bridge, _ = _wired_comparison_bridge(
        monkeypatch,
        {
            "You are a writer": "WRITER-OK",
            "You are a data analyst": "ANALYTICS-OK",
            "Synthesize": (
                '{"integrated_findings": ["ok"], "comprehensive_narrative": "ok"}'
            ),
        },
    )
    masr = MASRouter(config={"enable_caching": False})
    exec_service = DirectExecutionService(
        masr_router=masr,
        supervisor_bridge=bridge,
        supervisor_factory=Mock(),
    )
    launch_service = WorkflowLaunchService(
        get_test_workflow_catalog(), execution_service=exec_service
    )

    seen_keys: list[str] = []
    real_launch = launch_service.launch

    async def recording_launch(*args: Any, **kwargs: Any) -> Any:
        seen_keys.append(str(kwargs["idempotency_key"]))
        return await real_launch(*args, **kwargs)

    monkeypatch.setattr(launch_service, "launch", recording_launch)

    def crashing_evaluator(
        _case: ComparisonCase, _status: Any
    ) -> tuple[str, float | None]:
        raise RuntimeError("evaluator crashed")

    harness = WorkflowComparisonHarness(
        launch_service=launch_service,
        execution_service=exec_service,
        tenant_context=TenantContext(user_id="eval-user", organization_id="eval-org"),
        evaluator=crashing_evaluator,
    )
    cases = [ComparisonCase(case_id="c1", objective="Evaluate empirical retrieval")]

    # Mismatched provider fails closed
    bad_provider_policy = ComparisonPolicy(
        provider="openai",
        model="gpt-4o",
        max_cost_usd=Decimal("0.50"),
        max_total_tokens=40_000,
        max_tool_invocations=5,
        task_timeout_seconds=60,
        fixture_mode=True,
    )
    with pytest.raises(ComparisonError, match="provider_allowlist"):
        asyncio.run(
            harness.compare(
                cases=cases,
                candidate_workflow_id=TEST_MULTI_DOMAIN_WORKFLOW_ID,
                policy=bad_provider_policy,
            )
        )

    # Non-empty tool_allowlist fails closed
    bad_tool_policy = ComparisonPolicy(
        provider="deepseek",
        model="deepseek-chat",
        max_cost_usd=Decimal("0.50"),
        max_total_tokens=40_000,
        max_tool_invocations=5,
        task_timeout_seconds=60,
        tool_allowlist=("academic_search",),
        fixture_mode=True,
    )
    with pytest.raises(ComparisonError, match="tool_allowlist"):
        asyncio.run(
            harness.compare(
                cases=cases,
                candidate_workflow_id=TEST_MULTI_DOMAIN_WORKFLOW_ID,
                policy=bad_tool_policy,
            )
        )

    # Evaluator crash is isolated as evaluation_status="error"; repeat runs get fresh keys
    r1 = asyncio.run(
        harness.compare(
            cases=cases,
            candidate_workflow_id=TEST_MULTI_DOMAIN_WORKFLOW_ID,
            policy=_default_policy(fixture_mode=True),
        )
    )
    r2 = asyncio.run(
        harness.compare(
            cases=cases,
            candidate_workflow_id=TEST_MULTI_DOMAIN_WORKFLOW_ID,
            policy=_default_policy(fixture_mode=True),
        )
    )
    assert r1.baseline_trials[0].evaluation_status == "error"
    assert r2.baseline_trials[0].evaluation_status == "error"
    assert r1.baseline_trials[0].claim_support_rate is None
    assert r1.baseline.evaluated_cases == 0
    assert r1.baseline.evaluation_error_cases == 1
    assert len(seen_keys) == 4
    assert len(set(seen_keys)) == 4

    # Admission BUDGET_EXCEEDED becomes a budget_exceeded trial instead of aborting
    tight_budget_policy = ComparisonPolicy(
        provider="deepseek",
        model="deepseek-chat",
        max_cost_usd=Decimal("0.50"),
        max_total_tokens=2_500,  # fits 1-worker baseline, fails 3-worker candidate
        max_tool_invocations=5,
        task_timeout_seconds=60,
        fixture_mode=True,
    )
    r_budget = asyncio.run(
        harness.compare(
            cases=cases,
            candidate_workflow_id=TEST_MULTI_DOMAIN_WORKFLOW_ID,
            policy=tight_budget_policy,
        )
    )
    assert r_budget.baseline.completed_cases == 1
    assert r_budget.candidate.failed_cases == 1
    assert r_budget.candidate_trials[0].outcome == "budget_exceeded"
    assert r_budget.candidate_trials[0].failure_code == "BUDGET_EXCEEDED"


# ---------------------------------------------------------------------------
# 2. Denominator retention, unknown cost handling, and JSON round-trip
# ---------------------------------------------------------------------------


def test_report_retains_failures_and_timeouts_in_every_denominator() -> None:
    policy = _default_policy(fixture_mode=False)
    baseline = [
        _trial(
            "c1",
            DEFAULT_RESEARCH_WORKFLOW_ID,
            cost_usd=Decimal("0.02"),
            wall_seconds=2.0,
            claim_support_rate=0.8,
        ),
        _trial(
            "c2",
            DEFAULT_RESEARCH_WORKFLOW_ID,
            cost_usd=Decimal("0.02"),
            wall_seconds=2.0,
            claim_support_rate=0.6,
        ),
        _trial(
            "c3",
            DEFAULT_RESEARCH_WORKFLOW_ID,
            cost_usd=Decimal("0.02"),
            wall_seconds=2.0,
            claim_support_rate=0.7,
        ),
        _trial(
            "c4",
            DEFAULT_RESEARCH_WORKFLOW_ID,
            cost_usd=Decimal("0.02"),
            wall_seconds=2.0,
            claim_support_rate=0.9,
        ),
    ]
    candidate = [
        _trial(
            "c1",
            TEST_VERIFIED_SYNTHESIS_WORKFLOW_ID,
            workflow_version="2",
            cost_usd=Decimal("0.04"),
            wall_seconds=4.0,
            claim_support_rate=1.0,
            verifier_rounds=2,
            workers_used=2,
        ),
        _trial(
            "c2",
            TEST_VERIFIED_SYNTHESIS_WORKFLOW_ID,
            workflow_version="2",
            cost_usd=Decimal("0.04"),
            wall_seconds=4.0,
            claim_support_rate=1.0,
            verifier_rounds=1,
            workers_used=2,
        ),
        _trial(
            "c3",
            TEST_VERIFIED_SYNTHESIS_WORKFLOW_ID,
            workflow_version="2",
            outcome="failed",
            cost_usd=Decimal("0.01"),
            wall_seconds=1.0,
            evaluation_status="not_attempted",
            claim_support_rate=None,
            verifier_rounds=1,
            workers_used=1,
            failure_code="WORKER_FAILED",
        ),
        _trial(
            "c4",
            TEST_VERIFIED_SYNTHESIS_WORKFLOW_ID,
            workflow_version="2",
            outcome="timed_out",
            cost_usd=None,
            wall_seconds=60.0,
            usage_complete=False,
            evaluation_status="not_attempted",
            claim_support_rate=None,
            verifier_rounds=0,
            workers_used=1,
            failure_code="DEADLINE_EXCEEDED",
            timeout_threshold_seconds=60.0,
        ),
    ]

    report = build_comparison_report(
        baseline_trials=baseline,
        candidate_trials=candidate,
        policy=policy,
        catalog_hash="cat-hash-1",
    )

    cand = report.candidate
    assert cand.total_cases == 4
    assert cand.completed_cases == 2
    assert cand.failed_cases == 1
    assert cand.timed_out_cases == 1
    assert cand.success_rate == pytest.approx(0.5)
    assert cand.failure_rate == pytest.approx(0.5)
    assert cand.timeout_rate == pytest.approx(0.25)
    # Failed/timed-out cases stay in the denominator (2.0 / 4 = 0.5, NOT 2.0 / 2 = 1.0)
    assert cand.claim_support_rate == pytest.approx(0.5)
    assert cand.complete_case_claim_support_rate == pytest.approx(1.0)
    assert cand.evaluation_pass_rate == pytest.approx(0.5)
    assert cand.evaluated_cases == 2
    assert cand.not_attempted_cases == 2
    assert cand.verifier_rounds_mean == pytest.approx(1.0)
    # Unknown cost on timed-out trial blocks complete mean_cost_usd; never treated as 0
    assert cand.usage_complete is False
    assert cand.missing_usage_cases == 1
    assert cand.mean_cost_usd is None
    assert cand.complete_case_mean_cost_usd == Decimal("0.03")
    assert cand.mean_wall_seconds == pytest.approx(17.25)
    assert cand.unconfirmed_duration_cases == 1

    # Round-trip JSON serialization is deterministic and preserves digest
    encoded = json.dumps(report.to_dict(), sort_keys=True)
    restored = WorkflowComparisonReport.from_dict(json.loads(encoded))
    assert restored == report
    assert restored.report_digest() == report.report_digest()
    assert restored.provenance["fixture_mode"] is False
    assert restored.provenance["judge_enabled"] is False
    assert restored.provenance["policy_digest"] == policy.policy_digest()


def test_not_attempted_evaluations_are_distinguished_from_passed() -> None:
    policy = _default_policy(fixture_mode=True)
    baseline = [
        _trial(
            "c1",
            DEFAULT_RESEARCH_WORKFLOW_ID,
            evaluation_status="not_attempted",
            claim_support_rate=None,
        )
    ]
    candidate = [
        _trial(
            "c1",
            TEST_VERIFIED_SYNTHESIS_WORKFLOW_ID,
            workflow_version="2",
            evaluation_status="not_attempted",
            claim_support_rate=None,
        )
    ]
    report = build_comparison_report(
        baseline_trials=baseline,
        candidate_trials=candidate,
        policy=policy,
    )
    assert report.baseline.evaluated_cases == 0
    assert report.baseline.not_attempted_cases == 1
    assert report.baseline.evaluation_pass_rate is None
    assert report.baseline.claim_support_rate is None
    assert report.candidate.evaluated_cases == 0
    assert report.candidate.not_attempted_cases == 1
    assert report.candidate.evaluation_pass_rate is None
    assert report.candidate.claim_support_rate is None


def test_report_rejects_mismatched_case_sets_or_same_workflow() -> None:
    policy = _default_policy()
    with pytest.raises(ComparisonError, match="identical case"):
        build_comparison_report(
            baseline_trials=[_trial("c1", DEFAULT_RESEARCH_WORKFLOW_ID)],
            candidate_trials=[
                _trial("c2", TEST_VERIFIED_SYNTHESIS_WORKFLOW_ID, workflow_version="2")
            ],
            policy=policy,
        )
    with pytest.raises(ComparisonError, match="distinct"):
        build_comparison_report(
            baseline_trials=[_trial("c1", DEFAULT_RESEARCH_WORKFLOW_ID)],
            candidate_trials=[_trial("c1", DEFAULT_RESEARCH_WORKFLOW_ID)],
            policy=policy,
        )


# ---------------------------------------------------------------------------
# 3. Deterministic runtime comparison through real WorkflowLaunchService
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_harness_compares_baseline_against_verified_synthesis_with_real_topology(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    draft_calls = 0
    verifier_calls = 0

    async def route_and_generate(request: Any, routing_decision: Any) -> Any:
        _ = routing_decision
        nonlocal draft_calls, verifier_calls
        prompt = request.prompt.lstrip()
        if prompt.startswith("You are a writer"):
            draft_calls += 1
            if "<REVISION_FEEDBACK" in prompt:
                content = "REVISED-DRAFT-SENTINEL"
            else:
                content = "INITIAL-DRAFT-SENTINEL"
            return SimpleNamespace(
                success=True,
                content=content,
                confidence_score=0.9,
                finish_reason="stop",
                total_tokens=30,
                cost_estimate=0.01,
            )
        if prompt.startswith("You are a rigorous fact-checker"):
            verifier_calls += 1
            verdict = (
                "VERDICT: REVISE\nISSUES:\n- Add empirical citation."
                if verifier_calls == 1
                else "VERDICT: PASS\nISSUES: None"
            )
            return SimpleNamespace(
                success=True,
                content=verdict,
                confidence_score=0.9,
                finish_reason="stop",
                total_tokens=20,
                cost_estimate=0.005,
            )
        if prompt.startswith("Synthesize"):
            assert "REVISED-DRAFT-SENTINEL" in prompt
            return SimpleNamespace(
                success=True,
                content=(
                    '{"integrated_findings": ["Verified synthesis finding"],'
                    ' "comprehensive_narrative": "Grounded narrative."}'
                ),
                confidence_score=0.92,
                finish_reason="stop",
                total_tokens=35,
                cost_estimate=0.01,
            )
        raise AssertionError(f"Unexpected prompt prefix: {prompt[:60]!r}")

    router = SimpleNamespace(
        route_and_generate=route_and_generate,
        registry=SimpleNamespace(
            providers={"deepseek": SimpleNamespace(estimate_cost=lambda *_: 0.01)}
        ),
    )
    decision = {"primary_model": {"provider": "deepseek", "name": "deepseek-chat"}}
    monkeypatch.setattr(
        "src.api.services.direct_execution_service.configured_providers",
        lambda: {"deepseek": True},
    )
    monkeypatch.setattr(
        LLMWorkerAgentBase,
        "_build_plan_route",
        lambda self, policy: _GenerationRoute(router, decision, True),
    )
    monkeypatch.setattr(
        "src.ai_brain.integration.masr_supervisor_bridge._mcp_tool_path_enabled",
        lambda: False,
    )
    classes: dict[str, type[Any]] = {
        "literature-review": _StubLiteratureWorker,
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

    masr = MASRouter(config={"enable_caching": False})
    exec_service = DirectExecutionService(
        masr_router=masr,
        supervisor_bridge=bridge,
        supervisor_factory=Mock(),
    )
    catalog = get_test_workflow_catalog()
    launch_service = WorkflowLaunchService(catalog, execution_service=exec_service)
    harness = WorkflowComparisonHarness(
        launch_service=launch_service,
        execution_service=exec_service,
        tenant_context=TenantContext(user_id="eval-user", organization_id="eval-org"),
    )
    cases = [
        ComparisonCase(
            case_id="case-1",
            objective="Compare dense vs hybrid retrieval under noisy queries",
        ),
    ]
    policy = _default_policy(fixture_mode=True)

    report = await harness.compare(
        cases=cases,
        candidate_workflow_id=TEST_VERIFIED_SYNTHESIS_WORKFLOW_ID,
        policy=policy,
    )

    assert report.baseline_workflow_id == DEFAULT_RESEARCH_WORKFLOW_ID
    assert report.candidate_workflow_id == TEST_VERIFIED_SYNTHESIS_WORKFLOW_ID
    assert report.case_ids == ("case-1",)
    assert report.baseline.total_cases == 1
    assert report.baseline.completed_cases == 1
    assert report.baseline.verifier_rounds_mean == 0.0
    assert report.candidate.total_cases == 1
    assert report.candidate.completed_cases == 1
    assert report.candidate.verifier_rounds_mean >= 2.0
    assert draft_calls == 2
    assert report.fixture_mode is True
    assert report.judge_enabled is False
    assert report.policy_digest == policy.policy_digest()
    assert report.provenance["catalog_hash"] == catalog.catalog_hash


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "candidate_id",
    [TEST_MULTI_DOMAIN_WORKFLOW_ID, TEST_DEBATE_WORKFLOW_ID],
)
async def test_harness_compares_baseline_against_multi_domain_and_debate_variants(
    monkeypatch: pytest.MonkeyPatch,
    candidate_id: str,
) -> None:
    monkeypatch.setattr(settings, "MULTI_DOMAIN_MERGE_STRATEGY", "concat")
    bridge, prompts = _wired_comparison_bridge(
        monkeypatch,
        {
            "You are a writer": "WRITER-SENTINEL-ALPHA",
            "You are an editor": "CRITIC-SENTINEL-BETA",
            "You are a data analyst": "ANALYTICS-SENTINEL-GAMMA",
            "Synthesize": (
                '{"integrated_findings": ["Merged finding"],'
                ' "comprehensive_narrative": "Merged narrative."}'
            ),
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
    harness = WorkflowComparisonHarness(
        launch_service=launch_service,
        execution_service=exec_service,
        tenant_context=TenantContext(user_id="eval-user", organization_id="eval-org"),
    )
    cases = [
        ComparisonCase(
            case_id="case-a",
            objective="Evaluate hybrid retrieval tradeoffs in literature synthesis",
        ),
        ComparisonCase(
            case_id="case-b",
            objective="Compare reproducibility protocols in empirical studies",
        ),
    ]

    report = await harness.compare(
        cases=cases,
        candidate_workflow_id=candidate_id,
        policy=_default_policy(fixture_mode=True),
    )

    assert report.baseline.total_cases == 2
    assert report.baseline.completed_cases == 2
    assert report.candidate.total_cases == 2
    assert report.candidate.completed_cases == 2
    assert report.candidate_trials[0].workers_used == 3
    if candidate_id == TEST_DEBATE_WORKFLOW_ID:
        assert "WRITER-SENTINEL-ALPHA" in prompts["You are an editor"]
        assert "WRITER-SENTINEL-ALPHA" in prompts["Synthesize"]
        assert "CRITIC-SENTINEL-BETA" in prompts["Synthesize"]


@pytest.mark.asyncio
async def test_harness_retains_failures_and_timeouts_in_runtime_comparison(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "MULTI_DOMAIN_MERGE_STRATEGY", "concat")
    bridge, _ = _wired_comparison_bridge(
        monkeypatch,
        {
            "You are a writer": "WRITER-OK",
            "You are a data analyst": "ANALYTICS-OK",
            "Synthesize": (
                '{"integrated_findings": ["ok"], "comprehensive_narrative": "ok"}'
            ),
        },
        fail_on_substring="FORCE_FAIL",
        sleep_on_substring="FORCE_TIMEOUT",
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
    harness = WorkflowComparisonHarness(
        launch_service=launch_service,
        execution_service=exec_service,
        tenant_context=TenantContext(user_id="eval-user", organization_id="eval-org"),
        poll_interval_seconds=0.01,
        trial_timeout_seconds=0.15,
    )
    cases = [
        ComparisonCase(case_id="c-ok", objective="Standard grounded research query"),
        ComparisonCase(case_id="c-fail", objective="Query with FORCE_FAIL condition"),
        ComparisonCase(
            case_id="c-timeout", objective="Query with FORCE_TIMEOUT condition"
        ),
    ]

    report = await harness.compare(
        cases=cases,
        candidate_workflow_id=TEST_MULTI_DOMAIN_WORKFLOW_ID,
        policy=_default_policy(fixture_mode=True),
    )

    assert report.baseline.total_cases == 3
    assert report.baseline.completed_cases == 1
    assert report.baseline.failed_cases == 1
    assert report.baseline.timed_out_cases == 1
    assert report.baseline.success_rate == pytest.approx(1 / 3)

    assert report.candidate.total_cases == 3
    assert report.candidate.completed_cases == 1
    assert report.candidate.failed_cases == 1
    assert report.candidate.timed_out_cases == 1
    assert report.candidate.success_rate == pytest.approx(1 / 3)
    timeout_trial = next(t for t in report.candidate_trials if t.case_id == "c-timeout")
    assert timeout_trial.outcome == "timed_out"
    assert timeout_trial.usage_complete is False
    assert timeout_trial.cost_usd is None
    assert timeout_trial.wall_seconds is not None and timeout_trial.wall_seconds > 0
    assert timeout_trial.duration_source == DURATION_RUNNER_WAIT
