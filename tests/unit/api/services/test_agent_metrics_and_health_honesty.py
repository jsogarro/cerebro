"""Tests for honest Agent API metrics, catalogue, validation, uptime, health, and comparison."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from src.agents.models import AgentResult, AgentTask
from src.api.routes.agent_api import get_application_agent_research_kernel
from src.api.services.agent_execution_service import AgentExecutionService
from src.api.services.component_catalog import get_default_component_registry
from src.api.services.research_kernel import compose_application_research_kernel
from src.auth.models import TokenPayload
from src.middleware.auth_middleware import get_jwt_service
from src.models.agent_api_models import (
    AgentExecutionRequest,
    AgentType,
)

AUTH_TOKEN = "n16-agent-token"
AUTH_ORG_ID = "org-n16-agents"


class _StubJWTService:
    async def validate_token(self, token: str) -> TokenPayload:
        assert token == AUTH_TOKEN
        now = datetime.now(UTC)
        return TokenPayload(
            sub="user-n16",
            email="n16@example.com",
            organization_id=AUTH_ORG_ID,
            jti="jti-n16",
            iat=now,
            exp=now + timedelta(minutes=5),
        )


class _StubWorker:
    def __init__(
        self,
        *,
        status: str = "success",
        confidence: float = 0.8,
        raise_error: Exception | None = None,
    ) -> None:
        self._status = status
        self._confidence = confidence
        self._raise_error = raise_error

    async def execute(self, task: AgentTask) -> AgentResult:
        if self._raise_error is not None:
            raise self._raise_error
        return AgentResult(
            task_id=task.id,
            status=self._status,
            output={"summary": "stubbed"},
            confidence=self._confidence,
            execution_time=0.05,
        )


class _StubAgentFactory:
    def __init__(self, workers: dict[str, _StubWorker]) -> None:
        self._workers = workers
        self.component_registry = get_default_component_registry()

    def resolve_agent(
        self, worker_type: str, config: dict[str, Any] | None = None
    ) -> _StubWorker:
        del config
        return self._workers.get(worker_type, _StubWorker())


@pytest.fixture
def agent_service() -> AgentExecutionService:
    workers = {
        "literature_review": _StubWorker(status="success", confidence=0.9),
        "citation": _StubWorker(status="failed", confidence=0.2),
        "methodology": _StubWorker(
            raise_error=RuntimeError("boom"),
        ),
    }
    return AgentExecutionService(agent_factory=_StubAgentFactory(workers))


@pytest.fixture
def client(agent_service: AgentExecutionService) -> Iterator[TestClient]:
    from src.api.main import app

    kernel = compose_application_research_kernel(
        SimpleNamespace(component_registry=agent_service.component_registry),  # type: ignore[arg-type]
        agent_service,
    )
    app.dependency_overrides[get_application_agent_research_kernel] = lambda: kernel
    app.dependency_overrides[get_jwt_service] = _StubJWTService
    try:
        yield TestClient(app, headers={"Authorization": f"Bearer {AUTH_TOKEN}"})
    finally:
        app.dependency_overrides.pop(get_application_agent_research_kernel, None)
        app.dependency_overrides.pop(get_jwt_service, None)


@pytest.mark.asyncio
async def test_agent_metrics_unmeasured_fields_are_null_while_measured_stay_computed(
    agent_service: AgentExecutionService,
    client: TestClient,
) -> None:
    """Rows 1-7 return None and serialize to null; measured counters remain real."""
    await agent_service.execute_single_agent(
        AgentType.LITERATURE_REVIEW,
        AgentExecutionRequest(
            query="Analyze citation networks",
            organization_id=AUTH_ORG_ID,
        ),
    )

    metrics = await agent_service.get_agent_metrics(
        AgentType.LITERATURE_REVIEW, organization_id=AUTH_ORG_ID
    )
    assert metrics.total_executions == 1
    assert metrics.successful_executions == 1
    assert metrics.success_rate == pytest.approx(1.0)
    assert metrics.average_execution_time_ms >= 0.0
    assert metrics.average_quality_score == pytest.approx(0.9)

    assert metrics.average_cost_per_execution is None
    assert metrics.total_cost_last_30_days is None
    assert metrics.cost_efficiency_score is None
    assert metrics.peak_usage_hour is None
    assert metrics.most_common_domains is None
    assert metrics.complexity_distribution is None
    assert metrics.recent_success_rate is None
    assert metrics.recent_average_quality is None

    response = client.get("/api/v1/agents/literature-review/metrics")
    assert response.status_code == 200
    payload = response.json()
    for field in (
        "average_cost_per_execution",
        "total_cost_last_30_days",
        "cost_efficiency_score",
        "peak_usage_hour",
        "most_common_domains",
        "complexity_distribution",
        "recent_success_rate",
        "recent_average_quality",
    ):
        assert payload[field] is None, (
            f"expected {field} to be null, got {payload[field]!r}"
        )
    assert payload["total_executions"] == 1
    assert payload["success_rate"] == pytest.approx(1.0)


@pytest.mark.asyncio
async def test_catalogue_validation_uptime_and_single_agent_rounds_are_null(
    agent_service: AgentExecutionService,
    client: TestClient,
) -> None:
    """Rows 8-11: catalogue scores, validation cost, uptime, single-agent rounds are null."""
    # Row 8 + Row 10 via GET /api/v1/agents
    list_response = client.get("/api/v1/agents")
    assert list_response.status_code == 200
    list_body = list_response.json()
    assert list_body["system_uptime_seconds"] is None
    assert len(list_body["agents"]) == 10
    for agent_entry in list_body["agents"]:
        assert agent_entry["reliability_score"] is None
        assert agent_entry["quality_score"] is None

    # Row 9 via POST /api/v1/agents/{type}/validate
    validate_response = client.post(
        "/api/v1/agents/literature-review/validate",
        json={
            "agent_type": "literature-review",
            "query": "A sufficiently detailed query for validation testing",
            "parameters": {"max_sources": 10},
        },
    )
    assert validate_response.status_code == 200
    assert validate_response.json()["estimated_cost"] is None

    # Row 11: successful single-agent response and failed single-agent response
    ok_result = await agent_service.execute_single_agent(
        AgentType.LITERATURE_REVIEW,
        AgentExecutionRequest(query="Success path", organization_id=AUTH_ORG_ID),
    )
    assert ok_result.status == "success"
    assert ok_result.refinement_rounds is None

    failed_result = await agent_service.execute_single_agent(
        AgentType.METHODOLOGY,
        AgentExecutionRequest(query="Failure path", organization_id=AUTH_ORG_ID),
    )
    assert failed_result.status == "failed"
    assert failed_result.refinement_rounds is None


@pytest.mark.asyncio
async def test_agent_health_catalogue_and_stats_succeed_with_lifetime_success_rate(
    agent_service: AgentExecutionService,
    client: TestClient,
) -> None:
    """Step 2a: health, catalogue, and system stats return 200; health uses lifetime rate."""
    await agent_service.execute_single_agent(
        AgentType.LITERATURE_REVIEW,
        AgentExecutionRequest(query="Pass 1", organization_id=AUTH_ORG_ID),
    )
    await agent_service.execute_single_agent(
        AgentType.CITATION,
        AgentExecutionRequest(query="Fail 1", organization_id=AUTH_ORG_ID),
    )

    lit_health = client.get("/api/v1/agents/literature-review/health")
    assert lit_health.status_code == 200
    lit_body = lit_health.json()
    assert lit_body["success_rate_24h"] is None
    assert lit_body["error_rate"] == pytest.approx(0.0)
    assert lit_body["status"] == "healthy"

    cit_health = client.get("/api/v1/agents/citation/health")
    assert cit_health.status_code == 200
    cit_body = cit_health.json()
    assert cit_body["success_rate_24h"] is None
    assert cit_body["error_rate"] == pytest.approx(1.0)
    assert cit_body["status"] == "unavailable"

    assert client.get("/api/v1/agents").status_code == 200
    assert client.get("/api/v1/agents/system/stats").status_code == 200


@pytest.mark.asyncio
async def test_agent_comparison_ranks_measured_values_and_skips_null_cost_efficiency(
    agent_service: AgentExecutionService,
    client: TestClient,
) -> None:
    """Step 2b: comparison ranks lifetime success/quality and returns empty rankings for null metric."""
    await agent_service.execute_single_agent(
        AgentType.LITERATURE_REVIEW,
        AgentExecutionRequest(query="Measured run", organization_id=AUTH_ORG_ID),
    )

    success_resp = client.get(
        "/api/v1/agents/performance/comparison", params={"metric": "success_rate"}
    )
    assert success_resp.status_code == 200
    success_body = success_resp.json()
    assert success_body["best_performing"] == "literature-review"
    assert success_body["rankings"]["literature-review"] == 1
    assert success_body["comparison_data"]["literature-review"][
        "value"
    ] == pytest.approx(1.0)

    quality_resp = client.get(
        "/api/v1/agents/performance/comparison", params={"metric": "quality_score"}
    )
    assert quality_resp.status_code == 200
    quality_body = quality_resp.json()
    assert quality_body["best_performing"] == "literature-review"
    assert quality_body["comparison_data"]["literature-review"][
        "value"
    ] == pytest.approx(0.9)

    cost_resp = client.get(
        "/api/v1/agents/performance/comparison", params={"metric": "cost_efficiency"}
    )
    assert cost_resp.status_code == 200
    cost_body = cost_resp.json()
    assert all(
        entry["value"] is None for entry in cost_body["comparison_data"].values()
    )
    assert cost_body["rankings"] == {}
    assert cost_body["best_performing"] is None
