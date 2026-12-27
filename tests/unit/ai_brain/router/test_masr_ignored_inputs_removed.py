"""Contract tests for removed MASR ignored inputs and preserved routing behavior."""

from __future__ import annotations

from dataclasses import fields

import pytest

from src.ai_brain.router.masr import MASRouter
from src.ai_brain.router.query_analyzer import (
    ComplexityAnalysis,
    ComplexityLevel,
    QueryComplexityAnalyzer,
    QueryDomain,
)
from src.ai_brain.router.routing_metrics import RoutingMetricsCollector
from src.ai_brain.router.routing_types import CollaborationMode, RoutingStrategy
from src.models.masr_api_models import RoutingRequest

_TWO_DOMAIN_QUERY = (
    "Research academic literature on inflation and analyze the statistical "
    "metrics and trends"
)


def test_routing_request_omits_ignored_constraint_fields() -> None:
    assert "max_cost" not in RoutingRequest.model_fields
    assert "min_quality" not in RoutingRequest.model_fields
    assert "timeout_ms" not in RoutingRequest.model_fields


@pytest.mark.asyncio
async def test_complexity_analysis_and_analyzer_omit_decomposition() -> None:
    assert "decomposition" not in {f.name for f in fields(ComplexityAnalysis)}

    analyzer = QueryComplexityAnalyzer()
    assert not hasattr(analyzer, "decomposer")

    analysis = await analyzer.analyze(_TWO_DOMAIN_QUERY)
    assert analysis.domains == [QueryDomain.RESEARCH, QueryDomain.ANALYTICS]
    assert not hasattr(analysis, "decomposition")


def test_routing_metrics_collector_omits_adapt_from_decision() -> None:
    collector = RoutingMetricsCollector()
    assert not hasattr(collector, "adapt_from_decision")


def test_masr_router_omits_cost_threshold() -> None:
    router = MASRouter(config={"max_cost": 0.25})
    assert not hasattr(router, "cost_threshold")


@pytest.mark.asyncio
async def test_multi_domain_routing_decision_unchanged_without_decomposer() -> None:
    router = MASRouter(
        config={"enable_caching": False, "adaptive_routing_enabled": False}
    )

    decision = await router.route(_TWO_DOMAIN_QUERY)

    assert decision.complexity_analysis.domains == [
        QueryDomain.RESEARCH,
        QueryDomain.ANALYTICS,
    ]
    assert decision.complexity_analysis.score == pytest.approx(0.325)
    assert decision.complexity_analysis.level is ComplexityLevel.COMPLEX
    assert decision.complexity_analysis.subtask_count == 3
    assert decision.collaboration_mode is CollaborationMode.HIERARCHICAL
    assert decision.routing_strategy is RoutingStrategy.QUALITY_FOCUSED
    assert decision.agent_allocation.supervisor_type == "research"
    assert decision.agent_allocation.worker_count == 3
    assert decision.agent_allocation.worker_types == [
        "analysis_specialist",
        "research_specialist",
        "analytics_specialist",
        "validation_specialist",
    ]
    assert decision.optimization_result.primary_model.name == "deepseek-v3"
    assert [m.name for m in decision.optimization_result.fallback_models] == [
        "llama3.3:70b",
        "gemini-2.5-flash",
    ]
    assert decision.estimated_cost == pytest.approx(0.0039996)
    assert decision.estimated_latency_ms == 200
    assert decision.estimated_quality == pytest.approx(1.0)
    assert decision.confidence_score == pytest.approx(1.0)
    assert decision.fallback_strategy == "graceful_degradation"
