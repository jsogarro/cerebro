"""Tests for honest Supervisor stats and worker allocation optimization responses."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from src.api.services.supervisor_coordination_service import (
    SupervisorCoordinationService,
)
from src.auth.models import TokenPayload
from src.middleware.auth_middleware import get_jwt_service

AUTH_TOKEN = "n16-supervisor-token"


class _StubJWTService:
    async def validate_token(self, token: str) -> TokenPayload:
        assert token == AUTH_TOKEN
        now = datetime.now(UTC)
        return TokenPayload(
            sub="user-n16",
            email="n16@example.com",
            organization_id="org-n16-sup",
            jti="jti-n16-sup",
            iat=now,
            exp=now + timedelta(minutes=5),
        )


@pytest.fixture
def client() -> Iterator[TestClient]:
    from src.api.main import app

    service = SupervisorCoordinationService()
    missing = object()
    previous = getattr(app.state, "supervisor_coordination_service", missing)
    app.state.supervisor_coordination_service = service
    app.dependency_overrides[get_jwt_service] = _StubJWTService
    try:
        yield TestClient(app, headers={"Authorization": f"Bearer {AUTH_TOKEN}"})
    finally:
        app.dependency_overrides.pop(get_jwt_service, None)
        if previous is missing:
            del app.state.supervisor_coordination_service
        else:
            app.state.supervisor_coordination_service = previous


def test_supervisor_stats_cost_metrics_is_empty_mapping(client: TestClient) -> None:
    """Row 12: cost_metrics is exactly {} with no placeholder constants."""
    response = client.get("/api/v1/supervisors/research/stats")
    assert response.status_code == 200
    assert response.json()["cost_metrics"] == {}


def test_worker_allocation_optimization_returns_null_unmeasured_fields(
    client: TestClient,
) -> None:
    """Row 13: expected_performance and optimization_score are null; reasoning omits quality."""
    response = client.post(
        "/api/v1/supervisors/optimize-allocation",
        json={
            "task_requirements": {
                "complexity": 0.75,
                "domains": ["research"],
                "quality_target": 0.85,
            },
            "available_workers": 8,
            "optimization_goal": "quality",
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["expected_performance"] is None
    assert body["optimization_score"] is None
    allocation = body["recommended_allocation"]
    assert f"allocated {sum(allocation.values())} workers" in body["reasoning"]
    assert f"across {len(allocation)} types" in body["reasoning"]
    assert "expected quality" not in body["reasoning"].lower()
