"""Worker-level tests for CitationAgent allow_model_fallback=False and plan reserved keys."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any
from unittest.mock import AsyncMock

import pytest

from src.agents.citation_agent import CitationAgent
from src.agents.integrations.mcp_integration import MCPIntegration
from src.agents.integrations.mcp_tool_specs import TOOL_FORMAT_CITATIONS
from src.agents.llm_worker_base import RESERVED_RUNTIME_INPUT_KEYS
from src.agents.models import AgentResult, AgentTask
from src.ai_brain.integration.execution_plan_topology import (
    ExecutionPlanTopologyExecutor,
)
from src.core.contracts.execution_plan import (
    CollaborationMode,
    ExecutionBudget,
    ExecutionPlan,
    FallbackMode,
    ProviderModelPolicy,
    ProviderModelRoute,
    RoutingDecision,
    WorkerAssignment,
)
from src.core.tools.outbound import CITATION_OUTBOUND_HOSTS
from src.mcp.tools.citation_tool import CitationTool

_SOURCES: list[dict[str, Any]] = [
    {
        "title": "Zeta Models in Practice",
        "authors": ["Zara, A."],
        "year": 2024,
        "journal": "Journal of Systems",
        "doi": "10.1000/zeta",
    },
    {
        "title": "Alpha Foundations",
        "authors": ["Adams, B."],
        "year": 2023,
        "journal": "Review of Methods",
        "doi": "10.1000/alpha",
    },
]


class _InMemoryCache:
    """Minimal async cache client for worker cache-key isolation tests."""

    def __init__(self) -> None:
        self.store: dict[str, str] = {}

    async def get(self, key: str) -> str | None:
        return self.store.get(key)

    async def setex(self, key: str, _ttl: int, value: str) -> None:
        self.store[key] = value


class _OneShotCitationClient:
    """Wraps the real offline CitationTool and fails on any second format call."""

    def __init__(self, *, fail_all: bool = False) -> None:
        self._tool = CitationTool()
        self.fail_all = fail_all
        self.format_calls = 0

    async def health_check(self) -> dict[str, str]:
        return {"client": "healthy"}

    async def format_citations(
        self, sources: list[dict[str, Any]], style: str = "APA"
    ) -> dict[str, Any]:
        self.format_calls += 1
        if self.fail_all or self.format_calls > 1:
            return {"success": False, "error": "formatter unavailable"}
        return await self._tool.execute(sources=sources, style=style)

    async def resolve_doi(self, doi: str, allowed_hosts: Any = None) -> dict[str, Any]:
        del doi, allowed_hosts
        return {"resolved": False, "reason": "not_found", "record": None}


@pytest.mark.asyncio
async def test_no_integration_no_model_fallback_fails_without_model_call() -> None:
    """10c: Citation worker without integration and allow_model_fallback=False fails closed."""
    agent = CitationAgent(gemini_service=AsyncMock(), config={})
    model_stub = AsyncMock(side_effect=AssertionError("model must not be called"))
    agent._generate_structured_with_routing = model_stub  # type: ignore[method-assign]

    task = AgentTask(
        id="cite-no-mcp",
        agent_type="citation",
        input_data={
            "sources": _SOURCES,
            "style": "APA",
            "allow_model_fallback": False,
        },
    )

    result = await agent.execute(task)

    assert result.status == "failed"
    assert result.output.get("reason") == "citation_formatter_unavailable"
    assert "formatted_citations" not in result.output
    assert "bibliography" not in result.output
    model_stub.assert_not_awaited()


@pytest.mark.asyncio
async def test_failing_formatter_with_no_model_fallback_fails_without_model_or_local_build() -> (
    None
):
    """10b (worker level): Formatter failure + allow_model_fallback=False makes zero model calls."""
    client = _OneShotCitationClient(fail_all=True)
    integration = MCPIntegration(mcp_client=client, enable_fallback=False)
    agent = CitationAgent(
        gemini_service=AsyncMock(), config={"mcp_integration": integration}
    )
    model_stub = AsyncMock(side_effect=AssertionError("model must not be called"))
    agent._generate_structured_with_routing = model_stub  # type: ignore[method-assign]

    task = AgentTask(
        id="cite-fail-mcp",
        agent_type="citation",
        input_data={
            "sources": _SOURCES,
            "style": "APA",
            "allow_model_fallback": False,
        },
    )

    result = await agent.execute(task)

    assert result.status == "failed"
    assert result.output.get("reason") == "citation_formatter_unavailable"
    assert "formatted_citations" not in result.output
    assert "bibliography" not in result.output
    assert client.format_calls == 1
    model_stub.assert_not_awaited()


@pytest.mark.asyncio
async def test_denied_formatter_with_no_model_fallback_fails_without_model_call() -> (
    None
):
    """10b (worker level, denied): Empty grants deny formatter and never touch model."""
    client = _OneShotCitationClient(fail_all=False)
    integration = MCPIntegration(mcp_client=client, enable_fallback=False, grants=())
    agent = CitationAgent(
        gemini_service=AsyncMock(), config={"mcp_integration": integration}
    )
    model_stub = AsyncMock(side_effect=AssertionError("model must not be called"))
    agent._generate_structured_with_routing = model_stub  # type: ignore[method-assign]

    task = AgentTask(
        id="cite-denied-mcp",
        agent_type="citation",
        input_data={
            "sources": _SOURCES,
            "style": "APA",
            "allow_model_fallback": False,
        },
    )

    result = await agent.execute(task)

    assert result.status == "failed"
    assert result.output.get("reason") == "citation_formatter_unavailable"
    assert "formatted_citations" not in result.output
    assert "bibliography" not in result.output
    assert client.format_calls == 0
    model_stub.assert_not_awaited()


@pytest.mark.asyncio
async def test_no_model_path_makes_one_formatter_call_and_sorts_bibliography() -> None:
    """10h (worker level): Exactly one format_citations call; bibliography is sorted citations."""
    client = _OneShotCitationClient(fail_all=False)
    integration = MCPIntegration(mcp_client=client, enable_fallback=False)
    orig_format = integration.format_citations
    integration_calls = 0

    async def spy_format(*args: Any, **kwargs: Any) -> dict[str, Any]:
        nonlocal integration_calls
        integration_calls += 1
        if integration_calls > 1:
            return {"success": False, "error": "second call denied"}
        return await orig_format(*args, **kwargs)

    integration.format_citations = spy_format  # type: ignore[method-assign]
    agent = CitationAgent(
        gemini_service=AsyncMock(), config={"mcp_integration": integration}
    )
    model_stub = AsyncMock(side_effect=AssertionError("model must not be called"))
    agent._generate_structured_with_routing = model_stub  # type: ignore[method-assign]

    task = AgentTask(
        id="cite-one-shot",
        agent_type="citation",
        input_data={
            "sources": _SOURCES,
            "style": "APA",
            "allow_model_fallback": False,
        },
    )

    result = await agent.execute(task)

    assert result.status == "success"
    assert integration_calls == 1
    assert client.format_calls == 1
    formatted = result.output["formatted_citations"]
    assert len(formatted) == 2
    assert result.output["bibliography"] == sorted(formatted)
    model_stub.assert_not_awaited()


@pytest.mark.asyncio
async def test_cache_does_not_leak_model_fallback_result_to_no_model_task() -> None:
    """10d: Seeded fallback-allowed cache entry hits for default task, misses when flag is False."""
    cache = _InMemoryCache()
    agent = CitationAgent(gemini_service=AsyncMock(), cache_client=cache, config={})
    model_calls = 0

    async def fake_gemini(
        sources: list[dict[str, Any]], style: str, task: AgentTask | None = None
    ) -> dict[str, Any]:
        nonlocal model_calls
        del sources, task
        model_calls += 1
        return {
            "success": True,
            "formatted_citations": [
                {"citation": "Model Citation A", "source_id": "source_0"},
                {"citation": "Model Citation B", "source_id": "source_1"},
            ],
            "total_sources": 2,
            "citation_style": style,
        }

    agent._format_citations_with_gemini = fake_gemini  # type: ignore[method-assign]

    allowed_task = AgentTask(
        id="cite-cache-test",
        agent_type="citation",
        input_data={"sources": _SOURCES, "style": "APA"},
    )
    first = await agent.execute(allowed_task)
    assert first.status == "success"
    assert model_calls == 1

    # Confirm cache hit when fallback is allowed.
    second = await agent.execute(allowed_task)
    assert second.status == "success"
    assert model_calls == 1

    # Same task with allow_model_fallback=False must NOT receive the cached model result.
    no_model_task = AgentTask(
        id="cite-cache-test",
        agent_type="citation",
        input_data={
            "sources": _SOURCES,
            "style": "APA",
            "allow_model_fallback": False,
        },
    )
    third = await agent.execute(no_model_task)
    assert third.status == "failed"
    assert third.output.get("reason") == "citation_formatter_unavailable"
    assert model_calls == 1


@pytest.mark.asyncio
async def test_plan_path_strips_allow_model_fallback_from_client_input() -> None:
    """Test 6 (plan path): allow_model_fallback is reserved and stripped before worker dispatch."""
    assert "allow_model_fallback" in RESERVED_RUNTIME_INPUT_KEYS

    now = datetime.now(UTC)
    policy = ProviderModelPolicy(
        primary=ProviderModelRoute(provider="deepseek", model="deepseek-chat"),
        fallback_mode=FallbackMode.FAIL_CLOSED,
        fallbacks=(),
        provider_allowlist=("deepseek",),
        model_allowlist=("deepseek-chat",),
    )
    budget = ExecutionBudget(
        max_cost_usd=Decimal("1.00"),
        max_total_tokens=10_000,
        max_tool_invocations=5,
        max_parallel_tasks=1,
        max_attempts_per_task=1,
        task_timeout_seconds=60,
    )
    worker = WorkerAssignment(
        worker_id="cite-1",
        worker_type="citation",
        objective="format citations",
        output_schema={},
        permission_scopes=("research:read",),
        tool_allowlist=(TOOL_FORMAT_CITATIONS,),
        allowed_outbound_hosts=CITATION_OUTBOUND_HOSTS,
    )
    decision = RoutingDecision(
        routing_decision_id="rd-1",
        strategy="balanced",
        collaboration_mode=CollaborationMode.DIRECT,
        domains=("research",),
        supervisor_id=None,
        supervisor_type=None,
        workers=(worker,),
        edges=(),
        provider_model_policy=policy,
        budget=budget,
        stop_conditions=("complete",),
        evaluator_requirements=(),
    )
    plan = ExecutionPlan(
        execution_plan_id="plan-1",
        plan_version=1,
        run_id="run-1",
        workflow_definition_id="wf-1",
        workflow_definition_version="1",
        routing_policy_id="rp-1",
        routing_policy_version="1",
        routing_decision=decision,
        amendment=None,
        deadline=now + timedelta(minutes=5),
        compiled_at=now,
    )

    seen_input_keys: list[dict[str, Any]] = []

    async def run_worker(
        _worker: WorkerAssignment, worker_task: AgentTask
    ) -> AgentResult:
        seen_input_keys.append(dict(worker_task.input_data))
        return AgentResult(
            task_id=worker_task.id,
            status="success",
            output={"ok": True},
            confidence=0.9,
            execution_time=0.0,
        )

    executor = ExecutionPlanTopologyExecutor(
        worker_executor=run_worker,
        capability_checker=lambda _worker: True,
    )
    task = AgentTask(
        id="root-1",
        agent_type="citation",
        input_data={
            "query": "format",
            "sources": _SOURCES,
            "allow_model_fallback": False,
        },
        context={"organization_id": "tenant-1", "run_id": "run-1"},
    )

    await executor.execute(plan, task)

    assert len(seen_input_keys) == 1
    assert "allow_model_fallback" not in seen_input_keys[0]
