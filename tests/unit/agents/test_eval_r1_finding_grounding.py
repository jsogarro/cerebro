"""Tests for scripts/eval_r1_finding_grounding.py evaluation logic."""

from __future__ import annotations

import json
from decimal import Decimal
from typing import Any
from unittest.mock import AsyncMock

import pytest

from scripts import eval_r1_finding_grounding as eval_mod
from src.agents.llm_worker_base import _GenerationRoute
from src.ai_brain.providers.base_provider import ModelResponse
from src.core.budget import (
    BudgetExceededError,
    BudgetLedger,
    estimate_prompt_tokens,
)
from src.core.contracts import ExecutionBudget


class _StubProvider:
    """Deterministic offline provider charging $0.01 per 1k tokens."""

    COST_PER_1K = 0.01

    def estimate_cost(
        self, prompt_tokens: int, completion_tokens: int, model_name: str
    ) -> float:
        del model_name
        return ((prompt_tokens + completion_tokens) / 1000.0) * self.COST_PER_1K


class _StubRegistry:
    def __init__(self, provider: _StubProvider) -> None:
        self.providers = {"stub": provider}


class _StubRouter:
    def __init__(
        self, provider: _StubProvider, *, extra_prompt_tokens: int = 1
    ) -> None:
        self.registry = _StubRegistry(provider)
        self._provider = provider
        self._extra_prompt_tokens = extra_prompt_tokens
        self.calls: list[str] = []

    async def route_and_generate(
        self, request: Any, routing_decision: dict[str, Any] | None = None
    ) -> ModelResponse:
        del routing_decision
        self.calls.append(request.prompt)
        refs = eval_mod._extract_shown_refs(request.prompt)
        is_r1 = '"finding": "string"' in request.prompt
        findings: list[Any] = (
            [{"finding": "Stub grounded finding.", "refs": refs[:1]}]
            if is_r1
            else [f"Stub baseline finding ({refs[0]})."]
        )
        prompt_tokens = (
            estimate_prompt_tokens(request.prompt) + self._extra_prompt_tokens
        )
        completion_tokens = request.max_tokens
        cost = self._provider.estimate_cost(
            prompt_tokens, completion_tokens, "stub-model"
        )
        return ModelResponse(
            request_id=f"req-{len(self.calls)}",
            model_name="stub-model",
            provider="stub",
            success=True,
            content=json.dumps(
                {
                    "literature_analysis": {
                        "key_findings": findings,
                        "research_gaps": ["Stub gap"],
                        "methodologies_used": ["Stub method"],
                        "quality_assessment": "Stub assessment",
                    }
                }
            ),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            cost_estimate=cost,
            confidence_score=0.9,
        )


@pytest.mark.asyncio
async def test_live_cost_cap_refuses_call_before_provider_when_worst_case_exceeds_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = eval_mod.QuerySpec(
        query="retrieval augmented generation faithfulness",
        domains=("ai",),
        max_sources=4,
    )
    stub_search = eval_mod._stub_search_result(spec, 1)
    monkeypatch.setattr(
        eval_mod, "_fetch_live_sources", AsyncMock(return_value=stub_search)
    )

    provider = _StubProvider()
    router = _StubRouter(provider, extra_prompt_tokens=1)
    route = _GenerationRoute(
        router=router,
        routing_decision={
            "primary_model": {"provider": "stub", "name": "stub-model"},
            "fallback_models": [],
        },
        fail_closed=True,
    )
    monkeypatch.setattr(
        eval_mod.LiteratureReviewAgent,
        "_build_plan_route",
        lambda self, policy: route,
    )

    # Compute the exact old len//3+1 reservation for the baseline prompt; with one
    # extra actual input token and full max_tokens output, admitting the call
    # would settle above this cap.
    probe_agent = eval_mod.LiteratureReviewAgent()
    probe_input = {
        "query": spec.query,
        "domains": list(spec.domains),
        "max_sources": spec.max_sources,
    }
    probe_selection = probe_agent._select_bounded_sources(
        probe_input, stub_search, None
    )
    baseline_prompt = eval_mod._render_baseline_v110_prompt(
        {**probe_input, "found_sources": probe_selection.rendered_sources}
    )
    old_reservation_tokens = estimate_prompt_tokens(baseline_prompt)
    tight_cap = Decimal(
        str(provider.estimate_cost(old_reservation_tokens, 2000, "stub-model"))
    )

    ledger = BudgetLedger(
        ExecutionBudget(
            max_cost_usd=tight_cap,
            max_total_tokens=1_000_000,
            max_tool_invocations=100,
            max_parallel_tasks=1,
            max_attempts_per_task=1,
            task_timeout_seconds=120,
        )
    )
    config = eval_mod.EvalRunConfig(
        live=True,
        provider="stub",
        model="stub-model",
        ledger=ledger,
    )

    with pytest.raises(BudgetExceededError):
        await eval_mod._run_query_pair(spec, 1, config)

    assert len(router.calls) == 0
    assert ledger.cost_used <= tight_cap


@pytest.mark.asyncio
async def test_live_cost_cap_admits_pair_when_worst_case_fits_and_stays_under_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = eval_mod.QuerySpec(
        query="retrieval augmented generation faithfulness",
        domains=("ai",),
        max_sources=4,
    )
    stub_search = eval_mod._stub_search_result(spec, 1)
    monkeypatch.setattr(
        eval_mod, "_fetch_live_sources", AsyncMock(return_value=stub_search)
    )

    provider = _StubProvider()
    router = _StubRouter(provider, extra_prompt_tokens=1)
    route = _GenerationRoute(
        router=router,
        routing_decision={
            "primary_model": {"provider": "stub", "name": "stub-model"},
            "fallback_models": [],
        },
        fail_closed=True,
    )
    monkeypatch.setattr(
        eval_mod.LiteratureReviewAgent,
        "_build_plan_route",
        lambda self, policy: route,
    )

    generous_cap = Decimal("1.00")
    ledger = BudgetLedger(
        ExecutionBudget(
            max_cost_usd=generous_cap,
            max_total_tokens=1_000_000,
            max_tool_invocations=100,
            max_parallel_tasks=1,
            max_attempts_per_task=1,
            task_timeout_seconds=120,
        )
    )
    config = eval_mod.EvalRunConfig(
        live=True,
        provider="stub",
        model="stub-model",
        ledger=ledger,
    )

    comparison = await eval_mod._run_query_pair(spec, 1, config)

    assert len(router.calls) == 2
    assert comparison.before.status == "success"
    assert comparison.after.status == "success"
    assert ledger.cost_used <= generous_cap


@pytest.mark.asyncio
async def test_baseline_arm_redacts_secrets_like_production_worker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = eval_mod.QuerySpec(
        query="cloud credential leakage",
        domains=("ai",),
        max_sources=1,
    )
    stub_search = eval_mod._stub_search_result(spec, 1)
    stub_search["sources"] = [
        {
            **stub_search["sources"][0],
            "abstract": "Example key AKIAIOSFODNN7EXAMPLE leaked in paper abstract.",
        }
    ]
    stub_search["total_found"] = 1
    monkeypatch.setattr(
        eval_mod, "_fetch_live_sources", AsyncMock(return_value=stub_search)
    )

    provider = _StubProvider()
    router = _StubRouter(provider, extra_prompt_tokens=0)
    route = _GenerationRoute(
        router=router,
        routing_decision={
            "primary_model": {"provider": "stub", "name": "stub-model"},
            "fallback_models": [],
        },
        fail_closed=True,
    )
    monkeypatch.setattr(
        eval_mod.LiteratureReviewAgent,
        "_build_plan_route",
        lambda self, policy: route,
    )

    config = eval_mod.EvalRunConfig(
        live=True,
        provider="stub",
        model="stub-model",
        ledger=None,
    )

    await eval_mod._run_query_pair(spec, 1, config)

    assert len(router.calls) == 2
    baseline_prompt, r1_prompt = router.calls
    assert "AKIAIOSFODNN7EXAMPLE" not in r1_prompt
    assert "[REDACTED]" in r1_prompt
    assert "AKIAIOSFODNN7EXAMPLE" not in baseline_prompt
    assert "[REDACTED]" in baseline_prompt


@pytest.mark.asyncio
async def test_empty_multi_database_search_records_no_sources_retrieved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = eval_mod.QuerySpec(
        query="obscure nonexistent multi db query",
        domains=("general",),
        max_sources=5,
    )
    monkeypatch.setattr(
        eval_mod.AcademicSearchTool,
        "execute",
        AsyncMock(
            return_value={
                "success": True,
                "results": [],
                "query": spec.query,
                "total": 0,
                "filters_applied": {},
                "excluded": {"out_of_range": 0, "unknown_year": 0},
                "sources": ["arxiv", "semantic_scholar"],
            }
        ),
    )

    config = eval_mod.EvalRunConfig(
        live=True,
        provider="stub",
        model="stub-model",
        ledger=None,
    )

    comparison = await eval_mod._run_query_pair(spec, 1, config)

    assert comparison.before.status == "failed"
    assert comparison.before.reason == "no_sources_retrieved"
    assert comparison.before.sources_shown == 0
    assert comparison.after.status == "failed"
    assert comparison.after.reason == "no_sources_retrieved"
    assert comparison.after.sources_shown == 0


def test_baseline_scorer_counts_malformed_findings_as_returned_and_ungrounded() -> None:
    returned, grounded = eval_mod._score_baseline_findings(
        [
            "Valid finding citing doi:10.1000/123.",
            {"text": "Wrong key citing doi:10.1000/123."},
            12345,
        ],
        {"doi:10.1000/123"},
    )
    assert (returned, grounded) == (3, 1)


def test_baseline_scorer_matches_refs_on_token_boundaries_not_substrings() -> None:
    shown = {"doi:10.1000/123", "catalog:a&amp;b"}
    findings = [
        "See doi:10.1000/1234",
        "See doi:10.1000/123.4",
        "See doi:10.1000/123-v2",
        "See doi:10.1000/123/suppl",
        "See xdoi:10.1000/123",
        "See catalog:a&amp;bc",
        "See doi:10.1000/123.",
        "Finding (doi:10.1000/123).",
        "Finding [doi:10.1000/123, doi:10.1000/999].",
        "See doi:10.1000/123: details follow.",
        "Finding (catalog:a&amp;b).",
    ]
    returned, grounded = eval_mod._score_baseline_findings(findings, shown)
    assert (returned, grounded) == (11, 5)


@pytest.mark.asyncio
async def test_baseline_arm_uses_v110_instruction_budget_at_context_boundary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.core.acquisition.search_result import select_bounded_sources
    from src.services.prompts.agent_prompts import render_agent_prompt

    spec = eval_mod.QuerySpec(
        query="inflation dynamics",
        domains=("economics",),
        max_sources=4,
    )
    stub_search = eval_mod._stub_search_result(spec, 1)
    # Two sources with short abstracts so the second source sits inside the 28-token
    # gap between v1.1.0 (460 tokens) and v1.2.0 (432 tokens) instruction overhead.
    stub_search["sources"] = [
        {**stub_search["sources"][0], "abstract": "Short abstract one."},
        {**stub_search["sources"][1], "abstract": "Short abstract two."},
    ]
    stub_search["total_found"] = 2

    base_input = {
        "query": spec.query,
        "domains": list(spec.domains),
        "max_sources": spec.max_sources,
    }
    v110_instr = estimate_prompt_tokens(
        eval_mod._render_baseline_v110_prompt({**base_input, "found_sources": " "})
    )
    v120_instr = estimate_prompt_tokens(
        render_agent_prompt("literature_review", {**base_input, "found_sources": " "})
    )
    assert v110_instr > v120_instr

    full_sel = select_bounded_sources(
        stub_search["sources"],
        query=spec.query,
        evidence_budget_tokens=10_000,
        source_evidence=stub_search["source_evidence"],
    )
    two_source_tokens = full_sel.diagnostics.evidence_tokens_used
    output_reserve = eval_mod.LiteratureReviewAgent()._resolve_output_reserve()
    # Fits both sources under v1.2.0, but under v1.1.0 the budget is strictly smaller
    # than two_source_tokens so v1.1.0 must omit the second source.
    boundary_window = output_reserve + v120_instr + two_source_tokens
    assert boundary_window - output_reserve - v110_instr < two_source_tokens

    monkeypatch.setattr(
        eval_mod, "_stub_search_result", lambda _spec, _idx: stub_search
    )
    monkeypatch.setattr(
        eval_mod.LiteratureReviewAgent,
        "_resolve_context_window",
        lambda self, task: boundary_window,
    )

    config = eval_mod.EvalRunConfig(
        live=False,
        provider="stub",
        model="stub-model",
        ledger=None,
    )
    comparison = await eval_mod._run_query_pair(spec, 1, config)

    assert comparison.after.sources_shown == 2
    assert comparison.before.sources_shown == 1
