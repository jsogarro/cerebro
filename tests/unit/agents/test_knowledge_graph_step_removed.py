"""Regression and characterization tests for removing the heuristic knowledge-graph step."""

from __future__ import annotations

import hashlib
import importlib
import json
from copy import deepcopy
from decimal import Decimal
from typing import Any, cast
from unittest.mock import AsyncMock

import pytest

import src.mcp.tools as mcp_tools_pkg
from src.agents.comparative_analysis_agent import ComparativeAnalysisAgent
from src.agents.comparative_insight_synthesizer import ComparativeInsightSynthesizer
from src.agents.comparative_similarity_analyzer import SimilarityAnalyzer
from src.agents.integrations.mcp_integration import MCPIntegration
from src.agents.integrations.mcp_tool_specs import ResearchToolSet, build_specs
from src.agents.literature_review_agent import LiteratureReviewAgent
from src.agents.models import AgentTask
from src.api.services.workflow_catalog import default_workflow_entries
from src.core.acquisition.snapshots import SnapshotStore
from src.core.budget import BudgetLedger, ExecutionBudget
from src.core.capabilities import PINNED_VERSIONS_CONTEXT_KEY
from src.core.config import settings
from src.core.contracts.pinning import PinnedVersions
from src.security.content_sanitizer import ContentSanitizer
from src.services.prompts import agent_prompts


@pytest.fixture(autouse=True)
def _disable_live_provider_routing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "MULTI_PROVIDER_ROUTING_ENABLED", False)


def _strip_invocation_ids(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: _strip_invocation_ids(item)
            for key, item in value.items()
            if key != "tool_invocation_id"
        }
    if isinstance(value, list):
        return [_strip_invocation_ids(item) for item in value]
    return value


class _RecordingMCPIntegration:
    """Stub integration that records every method call made by an agent."""

    enable_fallback = False

    def __init__(
        self,
        *,
        search_result: dict[str, Any],
        stats_result: dict[str, Any] | None = None,
        citations_result: dict[str, Any] | None = None,
    ) -> None:
        self.calls: list[str] = []
        self._search_result = search_result
        self._stats_result = stats_result or {"success": False, "error": "stats failed"}
        self._citations_result = citations_result or {"success": True, "citations": []}

    async def search_academic_sources(self, **_kwargs: Any) -> dict[str, Any]:
        self.calls.append("search_academic_sources")
        return dict(self._search_result)

    async def analyze_statistics(self, **_kwargs: Any) -> dict[str, Any]:
        self.calls.append("analyze_statistics")
        return dict(self._stats_result)

    async def format_citations(self, **_kwargs: Any) -> dict[str, Any]:
        self.calls.append("format_citations")
        return dict(self._citations_result)

    async def build_knowledge_graph(self, **_kwargs: Any) -> dict[str, Any]:
        self.calls.append("build_knowledge_graph")
        return {
            "success": True,
            "graph": {"nodes": 1, "edges": 0},
            "entities": [{"id": "0", "text": "Comparison", "type": "entity"}],
            "relationships": [],
        }


def _literature_stub_client() -> AsyncMock:
    client = AsyncMock()
    client.health_check.return_value = {"client": "healthy"}
    client.search_academic.return_value = {
        "success": True,
        "results": [
            {
                "id": "paper-1",
                "title": "Transformer Scaling Laws",
                "authors": ["Alice Smith"],
                "year": 2024,
                "abstract": (
                    "Transformer Scaling Laws study compute efficiency across "
                    "neural architectures."
                ),
                "url": "https://example.org/paper-1",
                "doi": "10.1234/paper.1",
                "source": "arxiv",
                "relevance_score": 0.95,
            }
        ],
    }
    client.format_citations.return_value = {
        "success": True,
        "citations": ["Smith, A. (2024). Transformer Scaling Laws."],
    }
    client.build_knowledge_graph.return_value = {
        "success": True,
        "graph": {"nodes": 2, "edges": 0},
        "entities": [{"id": "0", "text": "Transformer", "type": "entity"}],
        "relationships": [],
    }
    return client


def _comparative_stub_client() -> AsyncMock:
    client = AsyncMock()
    client.health_check.return_value = {"client": "healthy"}
    client.search_academic.return_value = {
        "success": True,
        "results": [
            {
                "id": "comp-1",
                "title": "PostgreSQL vs SQLite Benchmarks",
                "authors": ["Bob Jones"],
                "year": 2024,
                "abstract": (
                    "PostgreSQL outperforms SQLite under concurrent writes while "
                    "SQLite leads embedded latency."
                ),
                "url": "https://example.org/comp-1",
                "source": "arxiv",
                "relevance_score": 0.9,
            }
        ],
    }
    client.analyze_statistics.return_value = {
        "success": True,
        "analysis": {"mean": 0.75, "std": 0.1},
    }
    client.format_citations.return_value = {
        "success": True,
        "citations": ["Jones, B. (2024). PostgreSQL vs SQLite Benchmarks."],
    }
    client.build_knowledge_graph.return_value = {
        "success": True,
        "graph": {"nodes": 2, "edges": 0},
        "entities": [{"id": "0", "text": "PostgreSQL", "type": "entity"}],
        "relationships": [{"source": "0", "target": "1", "type": "compared_with"}],
    }
    return client


def _literature_reply() -> str:
    return json.dumps(
        {
            "literature_analysis": {
                "key_findings": [
                    {
                        "finding": "Scaling laws predict loss across compute budgets.",
                        "refs": ["doi:10.1234/paper.1"],
                    }
                ],
                "research_gaps": ["Limited evaluation on small domain corpora."],
                "methodologies_used": ["Empirical scaling sweep"],
                "quality_assessment": (
                    "Peer-reviewed study with reproducible benchmarks."
                ),
            }
        }
    )


def _comparative_reply() -> str:
    return json.dumps(
        {
            "comparative_analysis": {
                "items_compared": ["PostgreSQL", "SQLite"],
                "comparison_matrix": {
                    "PostgreSQL": {"latency": 0.7, "concurrency": 0.95},
                    "SQLite": {"latency": 0.95, "concurrency": 0.4},
                },
                "strengths_weaknesses": {
                    "PostgreSQL": {
                        "strengths": ["High concurrency"],
                        "weaknesses": ["Higher ops overhead"],
                    },
                    "SQLite": {
                        "strengths": ["Zero setup"],
                        "weaknesses": ["Single writer"],
                    },
                },
                "recommendations": [
                    "Use PostgreSQL for multi-writer services",
                    "Use SQLite for embedded single-writer workloads",
                ],
                "trade_offs": ["PostgreSQL concurrency vs SQLite simplicity"],
            }
        }
    )


# Baseline outputs recorded on origin/main (2f7eac6a) before deleting the step.
_BEFORE_LITERATURE_CONFIDENCE = 0.935
_BEFORE_LITERATURE_OUTPUT: dict[str, Any] = {
    "analysis_status": "grounded",
    "data_source": "mcp_tools",
    "databases_searched": ["arxiv"],
    "evidence_status": "not_recorded",
    "formatted_citations": {
        "data_source": "mcp_tools",
        "degraded": False,
        "fallback": False,
        "formatted_citations": ["Smith, A. (2024). Transformer Scaling Laws."],
        "identity_bound": True,
        "style": "APA",
        "success": True,
        "tool_outcome": "succeeded",
        "total_sources": 1,
    },
    "full_text": [
        {
            "ref": "doi:10.1234/paper.1",
            "search_evidence_id": None,
            "status": "skipped_not_open_access",
        }
    ],
    "gap_analysis": {
        "coverage_assessment": "Limited coverage",
        "gap_categories": {"other": ["Limited evaluation on small domain corpora."]},
        "knowledge_graph_insights": {
            "entities_identified": 1,
            "entity_types": ["entity"],
            "research_coverage": "moderate",
        },
        "priority_gaps": ["Limited evaluation on small domain corpora."],
        "total_gaps": 1,
    },
    "key_findings": ["Scaling laws predict loss across compute budgets."],
    "knowledge_graph": {
        "data_source": "mcp_tools",
        "degraded": False,
        "entities": [{"id": "0", "text": "Transformer", "type": "entity"}],
        "fallback": False,
        "graph": {"edges": 0, "nodes": 2},
        "identity_bound": True,
        "relationships": [],
        "success": True,
        "tool_outcome": "succeeded",
    },
    "mcp_integration_status": {
        "enabled": True,
        "fallback_enabled": False,
        "status": "configured",
    },
    "methodologies_used": ["Empirical scaling sweep"],
    "quality_assessment": "Peer-reviewed study with reproducible benchmarks.",
    "research_gaps": ["Limited evaluation on small domain corpora."],
    "search_strategy": "Multi-database search across arxiv",
    "selection_diagnostics": {
        "budget_cap_tokens": None,
        "context_window_tokens": 100000,
        "deduped_count": 1,
        "eligible_count": 1,
        "evidence_budget_tokens": 97540,
        "evidence_tokens_used": 103,
        "instruction_tokens": 460,
        "omitted_count": 0,
        "omitted_sources": [],
        "output_reserve_tokens": 2000,
        "prompt_tokens_estimated": 563,
        "reason_counts": {},
        "retrieved_count": 1,
        "selected_count": 1,
        "sources": [
            {
                "duplicate_count": 0,
                "evidence_id": None,
                "excerpt_bytes": 104,
                "excerpt_sha256": (
                    "d80d3236631f00dc1ca17b40a410631e910150296259624c0defd1ff46cbd322"
                ),
                "locator": "bytes:0-104",
                "original_bytes": 104,
                "query_score": 0.9,
                "reason": None,
                "ref": "doi:10.1234/paper.1",
                "relevance_rank": 1,
                "status": "included",
            }
        ],
        "truncated_count": 0,
    },
    "source_evidence": {"enabled": False},
    "sources_found": [
        {
            "abstract": (
                "Transformer Scaling Laws study compute efficiency across "
                "neural architectures."
            ),
            "authors": ["Alice Smith"],
            "doi": "10.1234/paper.1",
            "id": "paper-1",
            "provenance": [
                {
                    "doi": "10.1234/paper.1",
                    "provider": "arxiv",
                    "provider_id": "paper-1",
                    "ref": "doi:10.1234/paper.1",
                    "url": "https://example.org/paper-1",
                }
            ],
            "ref": "doi:10.1234/paper.1",
            "relevance_score": 0.95,
            "selection_rank": 1,
            "selection_score": 0.9,
            "source": "arxiv",
            "title": "Transformer Scaling Laws",
            "url": "https://example.org/paper-1",
            "year": 2024,
        }
    ],
    "total_sources": 1,
}

_BEFORE_COMPARATIVE_CONFIDENCE = 0.9600000000000001
_BEFORE_COMPARATIVE_OUTPUT: dict[str, Any] = {
    "comparative_research": {
        "data_source": "mcp_tools",
        "databases_searched": ["arxiv", "pubmed"],
        "degraded": False,
        "excluded": {},
        "fallback": False,
        "filters_applied": {},
        "identity_bound": False,
        "search_strategy": "Multi-database search across arxiv, pubmed",
        "source_evidence": {"enabled": False},
        "sources": [
            {
                "abstract": (
                    "PostgreSQL outperforms SQLite under concurrent writes while "
                    "SQLite leads embedded latency."
                ),
                "authors": ["Bob Jones"],
                "id": "comp-1",
                "relevance_score": 0.9,
                "source": "arxiv",
                "title": "PostgreSQL vs SQLite Benchmarks",
                "url": "https://example.org/comp-1",
                "year": 2024,
            }
        ],
        "success": True,
        "tool_outcome": "succeeded",
        "total_found": 1,
    },
    "comparison_criteria": ["latency", "concurrency"],
    "comparison_matrix": {
        "PostgreSQL": {"concurrency": 1.0, "latency": 0.0},
        "SQLite": {"concurrency": 0.0, "latency": 1.0},
    },
    "correlation_disclaimer": "association, not causation",
    "correlation_summary": "No correlation pairs computed (association, not causation).",
    "data_source": "mcp_enhanced",
    "data_sources": {
        "relationship_entities": 1,
        "research_papers": 1,
        "statistical_tests": 2,
    },
    "enhanced_matrix": {
        "PostgreSQL": {"concurrency": 0.59, "latency": 0.54},
        "SQLite": {"concurrency": 0.48, "latency": 0.59},
    },
    "items_compared": ["PostgreSQL", "SQLite"],
    "mcp_integration_status": {
        "enabled": True,
        "fallback_enabled": False,
        "status": "configured",
        "tools_available": [
            "academic_search",
            "statistics",
            "knowledge_graph",
            "citation",
        ],
    },
    "methodology_citations": {
        "citations": [],
        "note": "No methodology-specific sources found",
        "success": True,
    },
    "rankings": {
        "concurrency": ["PostgreSQL", "SQLite"],
        "latency": ["SQLite", "PostgreSQL"],
        "overall": ["PostgreSQL", "SQLite"],
    },
    "recommendations": [
        "Use PostgreSQL for multi-writer services",
        "Use SQLite for embedded single-writer workloads",
    ],
    "relationship_insights": {
        "data_source": "mcp_tools",
        "degraded": False,
        "entities": [{"id": "0", "text": "PostgreSQL", "type": "entity"}],
        "fallback": False,
        "graph": {"edges": 0, "nodes": 2},
        "identity_bound": True,
        "relationships": [{"source": "0", "target": "1", "type": "compared_with"}],
        "success": True,
        "tool_outcome": "succeeded",
    },
    "statistical_analysis": {
        "correlation_analysis": {"analysis": {"mean": 0.75, "std": 0.1}},
        "data_quality": "high",
        "descriptive_stats": {"analysis": {"mean": 0.75, "std": 0.1}},
        "success": True,
        "tests_performed": ["descriptive_statistics", "correlation_analysis"],
    },
    "statistical_rankings": {
        "method": "statistical",
        "overall_with_confidence": [
            {"confidence": 0.7, "item": "PostgreSQL", "score": 0.5},
            {"confidence": 0.7, "item": "SQLite", "score": 0.5},
        ],
        "tests_used": ["descriptive_statistics", "correlation_analysis"],
    },
    "strengths_weaknesses": {
        "PostgreSQL": {
            "strengths": ["High concurrency"],
            "weaknesses": ["Higher ops overhead"],
        },
        "SQLite": {
            "strengths": ["Zero setup"],
            "weaknesses": ["Single writer"],
        },
    },
    "trade_off_analysis": {
        "entity_coverage": 1.0,
        "relationship_insights": {
            "entities_identified": 1,
            "relationship_types": ["compared_with"],
            "relationships_found": 1,
        },
        "severity": "high",
        "total_trade_offs": 1,
        "trade_off_categories": {
            "other": ["PostgreSQL concurrency vs SQLite simplicity"]
        },
    },
    "trade_offs": ["PostgreSQL concurrency vs SQLite simplicity"],
}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("search_ok", "stats_ok", "expected_data_source"),
    [
        (False, False, "fallback"),
        (True, False, "mcp_enhanced"),
        (False, True, "mcp_enhanced"),
        (True, True, "mcp_enhanced"),
    ],
    ids=[
        "neither_succeeded",
        "search_only_succeeded",
        "stats_only_succeeded",
        "both_succeeded",
    ],
)
async def test_comparative_data_source_matches_search_and_stats_outcomes(
    search_ok: bool,
    stats_ok: bool,
    expected_data_source: str,
) -> None:
    """Step 0: data_source is mcp_enhanced iff search or statistics succeeded."""
    stub = _RecordingMCPIntegration(
        search_result=(
            {"success": True, "sources": [], "total_found": 0}
            if search_ok
            else {"success": False, "sources": [], "total_found": 0}
        ),
        stats_result=(
            {"success": True, "analysis": {"mean": 0.5, "std_dev": 0.1}}
            if stats_ok
            else {"success": False, "error": "stats failed"}
        ),
    )
    agent = ComparativeAnalysisAgent(config={"mcp_integration": stub})
    agent._send_with_routing = AsyncMock(return_value=(_comparative_reply(), 0.9))

    task = AgentTask(
        id="k1-label-1",
        agent_type="comparative_analysis",
        input_data={
            "items": ["PostgreSQL", "SQLite"],
            "criteria": ["latency", "concurrency"],
            "comparison_data": {
                "latency": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
                "concurrency": [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1],
            },
        },
        context={},
    )

    result = await agent.execute(task)

    assert result.status == "success"
    assert result.output["data_source"] == expected_data_source


@pytest.mark.asyncio
async def test_literature_and_comparative_runs_never_call_build_knowledge_graph() -> (
    None
):
    """Step 1 & evaluation gate: zero graph calls and one fewer tool invocation."""
    lit_stub = _RecordingMCPIntegration(
        search_result={
            "success": True,
            "data_source": "mcp_tools",
            "sources": [
                {
                    "id": "paper-1",
                    "title": "Transformer Scaling Laws",
                    "authors": ["Alice Smith"],
                    "year": 2024,
                    "abstract": "Transformer scaling laws over compute budgets.",
                    "url": "https://example.org/paper-1",
                    "doi": "10.1234/paper.1",
                    "source": "arxiv",
                    "relevance_score": 0.95,
                }
            ],
            "total_found": 1,
        }
    )
    lit_agent = LiteratureReviewAgent(config={"mcp_integration": lit_stub})
    lit_agent._send_with_routing = AsyncMock(return_value=(_literature_reply(), 0.9))
    lit_task = AgentTask(
        id="k1-lit-1",
        agent_type="literature_review",
        input_data={"query": "transformer scaling laws", "domains": ["AI"]},
        context={},
    )
    lit_result = await lit_agent.execute(lit_task)

    assert lit_result.status == "success"
    assert "build_knowledge_graph" not in lit_stub.calls
    assert "knowledge_graph" not in lit_result.output
    assert "knowledge_graph_insights" not in lit_result.output["gap_analysis"]

    # Evaluation gate: mediated literature run drops from 3 to 2 of the 10 allowed.
    budget = ExecutionBudget(
        max_cost_usd=Decimal("1.00"),
        max_total_tokens=50_000,
        max_tool_invocations=10,
        max_parallel_tasks=1,
        max_attempts_per_task=1,
        task_timeout_seconds=120,
    )
    ledger = BudgetLedger(budget)
    mediated_mcp = MCPIntegration(
        mcp_client=_literature_stub_client(),
        enable_fallback=False,
        budget=ledger,
    )
    budgeted_agent = LiteratureReviewAgent(config={"mcp_integration": mediated_mcp})
    budgeted_agent._send_with_routing = AsyncMock(
        return_value=(_literature_reply(), 0.9)
    )
    budgeted_result = await budgeted_agent.execute(lit_task)
    assert budgeted_result.status == "success"
    assert ledger.tool_invocations == 2

    comp_stub = _RecordingMCPIntegration(
        search_result={
            "success": True,
            "sources": [
                {
                    "id": "comp-1",
                    "title": "PostgreSQL vs SQLite",
                    "authors": ["Bob Jones"],
                    "year": 2024,
                    "abstract": "PostgreSQL vs SQLite benchmark study.",
                    "url": "https://example.org/comp-1",
                    "source": "arxiv",
                    "relevance_score": 0.9,
                }
            ],
            "total_found": 1,
        },
        stats_result={"success": True, "analysis": {"mean": 0.75}},
    )
    comp_agent = ComparativeAnalysisAgent(config={"mcp_integration": comp_stub})
    comp_agent._send_with_routing = AsyncMock(return_value=(_comparative_reply(), 0.9))
    comp_task = AgentTask(
        id="k1-comp-1",
        agent_type="comparative_analysis",
        input_data={
            "items": ["PostgreSQL", "SQLite"],
            "criteria": ["latency", "concurrency"],
        },
        context={},
    )
    comp_result = await comp_agent.execute(comp_task)

    assert comp_result.status == "success"
    assert "build_knowledge_graph" not in comp_stub.calls
    assert "relationship_insights" not in comp_result.output
    assert "relationship_entities" not in comp_result.output["data_sources"]
    assert (
        "knowledge_graph"
        not in comp_result.output["mcp_integration_status"]["tools_available"]
    )
    assert "relationship_insights" not in comp_result.output["trade_off_analysis"]
    assert "entity_coverage" not in comp_result.output["trade_off_analysis"]


@pytest.mark.asyncio
async def test_knowledge_graph_tool_and_registrations_are_gone() -> None:
    """Step 2: the tool module, spec, allowlist entry, and helpers are removed."""

    async def _stub_client() -> Any:
        return ResearchToolSet()

    specs = build_specs(
        client=_stub_client,
        sanitizer=ContentSanitizer(),
        snapshot_store=cast(SnapshotStore, object()),
    )
    assert "mcp.build_knowledge_graph" not in {spec.name for spec in specs}

    (default_entry,) = default_workflow_entries()
    assert "mcp.build_knowledge_graph" not in default_entry.tool_allowlist

    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("src.mcp.tools.knowledge_graph_tool")

    assert not hasattr(mcp_tools_pkg, "KnowledgeGraphTool")
    assert "KnowledgeGraphTool" not in mcp_tools_pkg.__all__
    assert not hasattr(ResearchToolSet(), "knowledge_graph")
    assert not hasattr(MCPIntegration, "build_knowledge_graph")
    assert not hasattr(MCPIntegration, "_fallback_knowledge_graph")
    assert not hasattr(LiteratureReviewAgent, "_build_literature_knowledge_graph")
    assert not hasattr(LiteratureReviewAgent, "_assess_kg_coverage")
    assert not hasattr(ComparativeAnalysisAgent, "_build_comparison_knowledge_graph")
    assert not hasattr(
        ComparativeAnalysisAgent, "_analyze_trade_offs_with_relationships"
    )
    assert not hasattr(
        ComparativeInsightSynthesizer, "analyze_trade_offs_with_relationships"
    )

    integration = MCPIntegration(enable_fallback=False)
    status = await integration.get_tool_status()
    assert status["client_health"]["tools_available"] == 3
    assert "mcp.build_knowledge_graph" not in status["available_tools"]
    assert "mcp.build_knowledge_graph" not in status["registered_tools"]

    analyzer = SimilarityAnalyzer()
    without_graph = analyzer.calculate_confidence_with_mcp(
        items_count=2,
        criteria_count=2,
        matrix_completeness=1.0,
        trade_offs=["a"],
        recommendations=["b"],
        mcp_data_quality={"research_quality": True, "statistical_quality": True},
    )
    with_graph = analyzer.calculate_confidence_with_mcp(
        items_count=2,
        criteria_count=2,
        matrix_completeness=1.0,
        trade_offs=["a"],
        recommendations=["b"],
        mcp_data_quality={
            "research_quality": True,
            "statistical_quality": True,
            "graph_quality": True,
        },
    )
    assert with_graph == without_graph


@pytest.mark.asyncio
async def test_characterization_only_planned_keys_and_comparative_confidence_changed() -> (
    None
):
    """Step 3: fixed stubbed runs differ only in the planned deleted keys/bonus."""
    lit_mcp = MCPIntegration(
        mcp_client=_literature_stub_client(), enable_fallback=False
    )
    lit_agent = LiteratureReviewAgent(config={"mcp_integration": lit_mcp})
    lit_agent._send_with_routing = AsyncMock(return_value=(_literature_reply(), 0.9))
    lit_task = AgentTask(
        id="char-lit-1",
        agent_type="literature_review",
        input_data={"query": "transformer scaling laws", "domains": ["AI"]},
        context={},
    )
    lit_result = await lit_agent.execute(lit_task)

    expected_lit = deepcopy(_BEFORE_LITERATURE_OUTPUT)
    del expected_lit["knowledge_graph"]
    del expected_lit["gap_analysis"]["knowledge_graph_insights"]
    expected_lit["finding_sources"] = [
        {
            "evidence_ids": [],
            "finding": "Scaling laws predict loss across compute budgets.",
            "refs": ["doi:10.1234/paper.1"],
        }
    ]
    expected_lit["ungrounded_findings"] = []
    expected_lit["sources_cited"] = deepcopy(expected_lit["sources_found"])
    expected_lit["doi_confirmation"] = [
        {
            "ref": "doi:10.1234/paper.1",
            "doi": "10.1234/paper.1",
            "status": "failed",
            "evidence_id": None,
        }
    ]
    expected_lit["selection_diagnostics"].update(
        {
            "instruction_tokens": 432,
            "evidence_budget_tokens": 97568,
            "prompt_tokens_estimated": 535,
            "fulltext_sources": 0,
            "passages_shown": 0,
            "findings_total": 1,
            "findings_grounded": 1,
            "refs_not_shown": 0,
            "refs_unknown": 0,
            "library_candidates": 0,
            "library_shown": 0,
            "library_dropped_unverifiable": 0,
            "library_skipped_reason": "unavailable",
            "uploads_skipped_reason": None,
            "upload_passages_shown": 0,
            "upload_verbatim_withheld": 0,
        }
    )

    assert lit_result.status == "success"
    assert lit_result.confidence == pytest.approx(_BEFORE_LITERATURE_CONFIDENCE)
    assert _strip_invocation_ids(lit_result.output) == expected_lit

    comp_mcp = MCPIntegration(
        mcp_client=_comparative_stub_client(), enable_fallback=False
    )
    comp_agent = ComparativeAnalysisAgent(config={"mcp_integration": comp_mcp})
    comp_agent._send_with_routing = AsyncMock(return_value=(_comparative_reply(), 0.9))
    comp_task = AgentTask(
        id="char-comp-1",
        agent_type="comparative_analysis",
        input_data={
            "items": ["PostgreSQL", "SQLite"],
            "criteria": ["latency", "concurrency"],
            "comparison_data": {
                "latency": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
                "concurrency": [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1],
            },
        },
        context={},
    )
    comp_result = await comp_agent.execute(comp_task)

    expected_comp = deepcopy(_BEFORE_COMPARATIVE_OUTPUT)
    del expected_comp["relationship_insights"]
    del expected_comp["data_sources"]["relationship_entities"]
    expected_comp["mcp_integration_status"]["tools_available"].remove("knowledge_graph")
    del expected_comp["trade_off_analysis"]["relationship_insights"]
    del expected_comp["trade_off_analysis"]["entity_coverage"]

    assert comp_result.status == "success"
    assert _BEFORE_COMPARATIVE_CONFIDENCE - comp_result.confidence == pytest.approx(
        0.05
    )
    assert _strip_invocation_ids(comp_result.output) == expected_comp


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("search_ok", "comparison_data", "expected_data_source"),
    [
        (True, {}, "mcp_enhanced"),
        (
            False,
            {
                "latency": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
                "concurrency": [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1],
            },
            "fallback",
        ),
    ],
    ids=["absent_comparison_data", "failed_statistics_tool"],
)
async def test_comparative_preserves_statistical_rankings_and_confidence_without_stats_tests(
    search_ok: bool,
    comparison_data: dict[str, list[float]],
    expected_data_source: str,
) -> None:
    """K1 must preserve statistical rankings and cap confidence drop at 0.05."""
    stub = _RecordingMCPIntegration(
        search_result=(
            {"success": True, "sources": [], "total_found": 0}
            if search_ok
            else {"success": False, "sources": [], "total_found": 0}
        ),
        stats_result={"success": False, "error": "stats failed"},
    )
    agent = ComparativeAnalysisAgent(config={"mcp_integration": stub})
    agent._send_with_routing = AsyncMock(return_value=(_comparative_reply(), 0.9))

    input_data: dict[str, Any] = {
        "items": ["PostgreSQL", "SQLite"],
        "criteria": ["latency", "concurrency"],
    }
    if comparison_data:
        input_data["comparison_data"] = comparison_data

    result = await agent.execute(
        AgentTask(
            id="k1-stats-contract",
            agent_type="comparative_analysis",
            input_data=input_data,
            context={},
        )
    )

    assert result.status == "success"
    assert result.output["data_source"] == expected_data_source
    assert result.output["statistical_analysis"]["success"] is True
    assert result.output["statistical_analysis"]["tests_performed"] == []
    assert result.output["statistical_rankings"]["method"] == "statistical"
    assert "overall_with_confidence" in result.output["statistical_rankings"]
    assert result.output["statistical_rankings"]["tests_used"] == []
    assert _BEFORE_COMPARATIVE_CONFIDENCE - result.confidence == pytest.approx(0.05)


class _InMemoryCache:
    def __init__(self, initial: dict[str, str] | None = None) -> None:
        self.store: dict[str, str] = dict(initial or {})

    async def get(self, key: str) -> str | None:
        return self.store.get(key)

    async def setex(self, key: str, _ttl: int, value: str) -> None:
        self.store[key] = value


@pytest.mark.asyncio
async def test_comparative_cache_ignores_pre_k1_entries_and_isolates_tenant_and_input() -> (
    None
):
    """Pre-K1 cached results must never replay, and cache keys isolate tenant and inputs."""
    items = ["PostgreSQL", "SQLite"]
    criteria = ["latency", "concurrency"]
    legacy_key = hashlib.md5(
        "|".join(
            [
                "comparative_analysis",
                str(sorted(items)),
                str(sorted(criteria)),
                "False",
            ]
        ).encode(),
        usedforsecurity=False,
    ).hexdigest()
    pre_k1_payload = json.dumps(
        {
            "task_id": "k1-cache-legacy",
            "status": "success",
            "output": deepcopy(_BEFORE_COMPARATIVE_OUTPUT),
            "confidence": _BEFORE_COMPARATIVE_CONFIDENCE,
            "execution_time": 0.0,
            "metadata": {},
        }
    )
    cache = _InMemoryCache({legacy_key: pre_k1_payload})
    stub = _RecordingMCPIntegration(
        search_result={"success": False, "sources": [], "total_found": 0},
        stats_result={"success": False, "error": "stats failed"},
    )
    agent = ComparativeAnalysisAgent(
        cache_client=cache,
        config={"mcp_integration": stub},
    )
    agent._send_with_routing = AsyncMock(return_value=(_comparative_reply(), 0.9))

    task = AgentTask(
        id="k1-cache-legacy",
        agent_type="comparative_analysis",
        input_data={"items": items, "criteria": criteria},
        context={},
    )
    result = await agent.execute(task)

    assert result.status == "success"
    assert "relationship_insights" not in result.output
    assert result.output["data_source"] == "fallback"
    assert _BEFORE_COMPARATIVE_CONFIDENCE - result.confidence == pytest.approx(0.05)
    assert "search_academic_sources" in stub.calls

    # Cache key isolates tenant (organization_id), comparison_data, input context, and worker scope.
    from src.agents.delegation_contract import (
        DELEGATION_BRIEF_CONTEXT_KEY,
        DelegationContract,
    )
    from src.agents.llm_worker_base import REVISION_FEEDBACK_CONTEXT_KEY

    brief = DelegationContract(
        objective="Compare storage engines.",
        output_format="JSON",
        tool_guidance="Use statistical summaries only.",
        task_boundaries="Compare latency and concurrency.",
    )
    base_task = AgentTask(
        id="k1-key-1",
        agent_type="comparative_analysis",
        input_data={"items": items, "criteria": criteria},
        context={"organization_id": "org-a"},
    )
    variants = [
        base_task,
        AgentTask(
            id="k1-key-1",
            agent_type="comparative_analysis",
            input_data={"items": items, "criteria": criteria},
            context={"organization_id": "org-b"},
        ),
        AgentTask(
            id="k1-key-1",
            agent_type="comparative_analysis",
            input_data={"items": items, "criteria": criteria},
            context={},
        ),
        AgentTask(
            id="k1-key-1",
            agent_type="comparative_analysis",
            input_data={
                "items": items,
                "criteria": criteria,
                "comparison_data": {"latency": [0.1, 0.2]},
            },
            context={"organization_id": "org-a"},
        ),
        AgentTask(
            id="k1-key-1",
            agent_type="comparative_analysis",
            input_data={
                "items": items,
                "criteria": criteria,
                "context": "embedded workload",
            },
            context={"organization_id": "org-a"},
        ),
        AgentTask(
            id="k1-key-1",
            agent_type="comparative_analysis",
            input_data={"items": items, "criteria": criteria},
            context={
                "organization_id": "org-a",
                REVISION_FEEDBACK_CONTEXT_KEY: "tighten trade-offs",
            },
        ),
        AgentTask(
            id="k1-key-1",
            agent_type="comparative_analysis",
            input_data={"items": items, "criteria": criteria},
            context={
                "organization_id": "org-a",
                DELEGATION_BRIEF_CONTEXT_KEY: brief,
            },
        ),
        AgentTask(
            id="k1-key-1",
            agent_type="comparative_analysis",
            input_data={"items": items, "criteria": criteria},
            context={"organization_id": "org-a", "worker_scope": "plan-1:w-2"},
        ),
    ]
    keys = [agent._generate_cache_key(t) for t in variants]
    assert len(set(keys)) == len(variants)
    assert agent._generate_cache_key(base_task) == agent._generate_cache_key(
        AgentTask(
            id="k1-key-1",
            agent_type="comparative_analysis",
            input_data={"items": items, "criteria": criteria},
            context={"organization_id": "org-a"},
        )
    )


@pytest.mark.asyncio
def _admitted_comparative_pins() -> PinnedVersions:
    pin = agent_prompts.get_agent_prompt_pin("comparative_analysis")
    assert pin is not None
    return PinnedVersions(
        workflow_definition_id="wf-1",
        workflow_definition_version="1.0.0",
        routing_policy_id="rp-1",
        routing_policy_version="1.0.0",
        event_envelope_version="1.0",
        components=(pin,),
    )


async def test_comparative_bypasses_cache_for_mediated_and_durable_tasks() -> None:
    """Mediated MCPIntegration and durable tenant-scoped tasks must bypass result caching."""
    mediated_cache = _InMemoryCache()
    client = _comparative_stub_client()
    mediated_mcp = MCPIntegration(mcp_client=client, enable_fallback=False)
    mediated_agent = ComparativeAnalysisAgent(
        cache_client=mediated_cache,
        config={"mcp_integration": mediated_mcp},
    )
    mediated_agent._send_with_routing = AsyncMock(
        return_value=(_comparative_reply(), 0.9)
    )
    mediated_task = AgentTask(
        id="k1-mediated-1",
        agent_type="comparative_analysis",
        input_data={
            "items": ["PostgreSQL", "SQLite"],
            "criteria": ["latency", "concurrency"],
        },
        context={},
    )
    first = await mediated_agent.execute(mediated_task)
    second = await mediated_agent.execute(mediated_task)
    assert first.status == "success"
    assert second.status == "success"
    assert client.search_academic.await_count == 2
    assert mediated_cache.store == {}

    durable_cache = _InMemoryCache()
    stub = _RecordingMCPIntegration(
        search_result={"success": True, "sources": [], "total_found": 0},
        stats_result={"success": False, "error": "stats failed"},
    )
    durable_agent = ComparativeAnalysisAgent(
        cache_client=durable_cache,
        config={"mcp_integration": stub},
    )
    durable_agent._send_with_routing = AsyncMock(
        return_value=(_comparative_reply(), 0.9)
    )
    durable_task = AgentTask(
        id="k1-durable-1",
        agent_type="comparative_analysis",
        input_data={
            "items": ["PostgreSQL", "SQLite"],
            "criteria": ["latency", "concurrency"],
        },
        context={
            "run_id": "run-1",
            "task_id": "task-1",
            "attempt_id": "att-1",
            "organization_id": "org-a",
            PINNED_VERSIONS_CONTEXT_KEY: _admitted_comparative_pins(),
        },
    )
    durable_first = await durable_agent.execute(durable_task)
    durable_second = await durable_agent.execute(durable_task)
    assert durable_first.status == "success"
    assert durable_second.status == "success"
    assert stub.calls.count("search_academic_sources") == 2
    assert durable_cache.store == {}
