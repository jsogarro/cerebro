"""Tests for honest MASR routing status, allocations, and complexity uncertainty."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from src.ai_brain.router.masr import MASRouter
from src.ai_brain.router.query_analyzer import (
    ComplexityAnalysis,
    ComplexityFactors,
    ComplexityLevel,
    QueryDomain,
)
from src.api.services.masr_routing_service import MASRRoutingService
from src.models.masr_api_models import (
    ComplexityAnalysisRequest,
    RoutingRequest,
)


@pytest.mark.asyncio
async def test_router_status_active_supervisors_is_null_and_model_availability_kept() -> (
    None
):
    """Row 14: active_supervisors is None/null while model_availability stays populated."""
    service = MASRRoutingService(router=MASRouter(config={"enable_caching": False}))

    status = await service.get_router_status()
    assert status.active_supervisors is None
    assert status.model_dump()["active_supervisors"] is None
    assert set(status.model_availability.keys()) == {
        "deepseek",
        "gemini",
        "llama",
        "openrouter",
    }


@pytest.mark.asyncio
async def test_routing_decision_supervisor_allocations_is_null() -> None:
    """Row 15: supervisor_allocations is None/null rather than an always-empty list."""
    service = MASRRoutingService(router=MASRouter(config={"enable_caching": False}))

    decision = await service.get_routing_decision(
        RoutingRequest(query="Compare transformer architectures")
    )
    assert decision.supervisor_allocations is None
    assert decision.model_dump()["supervisor_allocations"] is None


@pytest.mark.asyncio
async def test_complexity_analysis_uses_analyzer_uncertainty() -> None:
    """Row 17: uncertainty_level reads analysis.uncertainty, not a 0.5 fallback."""
    router = MASRouter(config={"enable_caching": False})
    analysis = ComplexityAnalysis(
        score=0.4,
        level=ComplexityLevel.MODERATE,
        factors=ComplexityFactors(),
        domains=[QueryDomain.GENERAL],
        uncertainty=0.3,
    )
    router.route = AsyncMock(  # type: ignore[method-assign]
        return_value=SimpleNamespace(complexity_analysis=analysis)
    )
    service = MASRRoutingService(router=router)

    response = await service.analyze_complexity(
        ComplexityAnalysisRequest(
            query="A general query with known uncertainty",
            include_features=True,
            include_recommendations=False,
        )
    )
    assert response.features is not None
    assert response.features.uncertainty_level == pytest.approx(0.3)
