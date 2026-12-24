"""
Tests for Agent Framework API

Tests the research-informed agent API endpoints including:
- Direct agent execution
- Chain-of-Agents patterns
- Mixture-of-Agents patterns
- Intelligent query routing via MASR
"""

from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi.testclient import TestClient

from src.api.services.agent_execution_service import AgentExecutionService
from src.auth.models import TokenPayload
from src.middleware.auth_middleware import get_jwt_service
from src.middleware.tenant_context import TenantContext, get_tenant_context
from src.models.agent_api_models import (
    AgentType,
)

AUTH_USER_ID = "user-1"
AUTH_ORG_ID = "11111111-1111-1111-1111-111111111111"
AUTH_TOKEN = "test-token"


class _TestJWTService:
    """Return the fixture tenant identity at the application auth boundary."""

    async def validate_token(self, token: str) -> TokenPayload:
        """Validate the deterministic test bearer token."""
        assert token == AUTH_TOKEN
        now = datetime.now(UTC)
        return TokenPayload(
            sub=AUTH_USER_ID,
            email="test@example.com",
            organization_id=AUTH_ORG_ID,
            jti="test-jti",
            iat=now,
            exp=now + timedelta(minutes=5),
        )


class TestAgentAPI:
    """Test suite for Agent Framework API endpoints."""

    @pytest.fixture
    def client(self) -> Iterator[TestClient]:
        """Create a raw-ASGI client with the established backend override."""
        from src.api.main import app
        from src.api.services.agent_execution_service import (
            get_application_agent_execution_service,
        )
        from src.models.agent_api_models import AgentExecutionResponse

        service = AgentExecutionService()

        async def execute_fixture_agent(
            agent_type: AgentType,
            _request: object,
            *,
            authority: object = None,
        ) -> AgentExecutionResponse:
            del authority
            now = datetime.now()
            return AgentExecutionResponse(
                execution_id=f"fixture-{agent_type.value}",
                agent_type=agent_type,
                status="completed",
                output={"fixture": True},
                confidence=0.9,
                quality_score=0.9,
                execution_time_seconds=0.01,
                started_at=now,
                completed_at=now,
            )

        service.execute_single_agent = AsyncMock(side_effect=execute_fixture_agent)
        app.dependency_overrides[get_application_agent_execution_service] = lambda: (
            service
        )
        app.dependency_overrides[get_jwt_service] = _TestJWTService
        # Agent execution resolves authority inside the caller's tenant; the
        # tenant dependency also opens a DB session these tests do not have.
        app.dependency_overrides[get_tenant_context] = lambda: TenantContext(
            user_id=AUTH_USER_ID, organization_id=AUTH_ORG_ID
        )
        try:
            yield TestClient(app, headers={"Authorization": f"Bearer {AUTH_TOKEN}"})
        finally:
            app.dependency_overrides.pop(
                get_application_agent_execution_service,
                None,
            )
            app.dependency_overrides.pop(get_jwt_service, None)
            app.dependency_overrides.pop(get_tenant_context, None)

    @pytest.fixture
    def mock_agent_execution_service(self) -> Mock:
        service = Mock(spec=AgentExecutionService)

        # Mock successful agent execution response
        from src.models.agent_api_models import AgentExecutionResponse

        mock_response = AgentExecutionResponse(
            execution_id="test-exec-123",
            agent_type=AgentType.LITERATURE_REVIEW,
            status="completed",
            output={"findings": ["Test finding 1", "Test finding 2"]},
            confidence=0.85,
            quality_score=0.87,
            execution_time_seconds=45.0,
            started_at=datetime.now(),
            completed_at=datetime.now(),
        )

        service.execute_single_agent = AsyncMock(return_value=mock_response)
        return service

    def test_list_agents(self, client: TestClient) -> None:
        """Test agent listing endpoint."""

        response = client.get("/api/v1/agents")

        assert response.status_code == 200
        data = response.json()

        assert "agents" in data
        assert "total_agents" in data
        assert data["total_agents"] > 0
        assert "system_health" in data

    def test_get_agent_info(self, client: TestClient) -> None:
        """Test individual agent info endpoint."""

        response = client.get("/api/v1/agents/literature-review")

        assert response.status_code == 200
        data = response.json()

        assert data["agent_type"] == "literature-review"
        assert "capabilities" in data
        assert "description" in data
        assert "average_execution_time_ms" in data

    def test_get_agent_info_not_found(self, client: TestClient) -> None:
        """Test agent info for non-existent agent."""

        response = client.get("/api/v1/agents/nonexistent-agent")

        assert response.status_code == 422  # Validation error for invalid enum

    def test_execute_single_agent(
        self,
        client: TestClient,
        mock_agent_execution_service: Mock,
    ) -> None:
        """Direct agent execution fails closed without a supplied authority
        reference, before reaching the agent backend."""
        from src.api.main import app
        from src.api.services.agent_execution_service import (
            get_application_agent_execution_service,
        )

        app.dependency_overrides[get_application_agent_execution_service] = lambda: (
            mock_agent_execution_service
        )

        request_data = {
            "query": "What are the impacts of AI on society?",
            "context": {"domain": "AI"},
            "parameters": {"max_sources": 25},
        }

        response = client.post(
            "/api/v1/agents/literature-review/execute", json=request_data
        )

        assert response.status_code == 422
        assert response.json()["error"]["code"] == "EXECUTION_AUTHORITY_REQUIRED"
        mock_agent_execution_service.execute_single_agent.assert_not_called()

    def test_execute_chain_of_agents(
        self,
        client: TestClient,
        mock_agent_execution_service: Mock,
    ) -> None:
        """Chain-of-Agents execution fails closed without a supplied authority
        reference, before reaching the agent backend."""
        from src.api.main import app
        from src.api.services.agent_execution_service import (
            get_application_agent_execution_service,
        )

        # Mock chain execution response
        from src.models.agent_api_models import ChainOfAgentsResponse

        mock_chain_response = ChainOfAgentsResponse(
            execution_id="chain-exec-123",
            status="completed",
            agent_chain=[AgentType.LITERATURE_REVIEW, AgentType.SYNTHESIS],
            intermediate_results=[{"step1": "result"}, {"step2": "result"}],
            final_result={"synthesized": "final result"},
            overall_confidence=0.88,
            total_execution_time_seconds=120.0,
            agent_execution_times=[60.0, 60.0],
            chain_quality_score=0.86,
            quality_improvement=0.05,
            started_at=datetime.now(),
            completed_at=datetime.now(),
        )

        mock_agent_execution_service.execute_chain_of_agents = AsyncMock(
            return_value=mock_chain_response
        )
        app.dependency_overrides[get_application_agent_execution_service] = lambda: (
            mock_agent_execution_service
        )

        request_data = {
            "query": "Analyze AI impact on education",
            "agent_chain": ["literature-review", "synthesis"],
            "pass_intermediate_results": True,
        }

        response = client.post("/api/v1/agents/chain", json=request_data)

        assert response.status_code == 422
        assert response.json()["error"]["code"] == "EXECUTION_AUTHORITY_REQUIRED"
        mock_agent_execution_service.execute_chain_of_agents.assert_not_called()

    def test_execute_mixture_of_agents(
        self,
        client: TestClient,
        mock_agent_execution_service: Mock,
    ) -> None:
        """Mixture-of-Agents execution fails closed without a supplied
        authority reference, before reaching the agent backend."""
        from src.api.main import app
        from src.api.services.agent_execution_service import (
            get_application_agent_execution_service,
        )

        # Mock mixture execution response
        from src.models.agent_api_models import MixtureOfAgentsResponse

        mock_mixture_response = MixtureOfAgentsResponse(
            execution_id="mixture-exec-123",
            status="completed",
            agent_types=[AgentType.LITERATURE_REVIEW, AgentType.METHODOLOGY],
            agent_results={
                "literature-review": {"findings": ["Finding 1"]},
                "methodology": {"methods": ["Method 1"]},
            },
            aggregated_result={"consensus": "Aggregated result"},
            consensus_score=0.89,
            aggregation_strategy="consensus",
            agent_weights={"literature-review": 0.6, "methodology": 0.4},
            consensus_achieved=True,
            total_execution_time_seconds=75.0,
            parallel_efficiency=1.6,  # 60s + 60s = 120s sequential, 75s parallel
            mixture_quality_score=0.85,
            inter_agent_agreement=0.92,
            started_at=datetime.now(),
            completed_at=datetime.now(),
        )

        mock_agent_execution_service.execute_mixture_of_agents = AsyncMock(
            return_value=mock_mixture_response
        )
        app.dependency_overrides[get_application_agent_execution_service] = lambda: (
            mock_agent_execution_service
        )

        request_data = {
            "query": "Analyze AI impact comprehensively",
            "agent_types": ["literature-review", "methodology"],
            "aggregation_strategy": "consensus",
            "weight_by_confidence": True,
        }

        response = client.post("/api/v1/agents/mixture", json=request_data)

        assert response.status_code == 422
        assert response.json()["error"]["code"] == "EXECUTION_AUTHORITY_REQUIRED"
        mock_agent_execution_service.execute_mixture_of_agents.assert_not_called()

    def test_agent_validation(self, client: TestClient) -> None:
        """Test agent input validation."""

        request_data = {
            "agent_type": "literature-review",
            "query": "Test query for validation",
            "parameters": {"max_sources": 25},
        }

        response = client.post(
            "/api/v1/agents/literature-review/validate", json=request_data
        )

        assert response.status_code == 200
        data = response.json()

        assert data["agent_type"] == "literature-review"
        assert "valid" in data
        assert "validation_score" in data
        assert "query_suitability" in data

    def test_agent_metrics(self, client: TestClient) -> None:
        """Test agent performance metrics."""

        response = client.get("/api/v1/agents/literature-review/metrics")

        assert response.status_code == 200
        data = response.json()

        assert data["agent_type"] == "literature-review"
        assert "total_executions" in data
        assert "success_rate" in data
        assert "average_execution_time_ms" in data

    def test_agent_health(self, client: TestClient) -> None:
        """Test agent health status."""

        response = client.get("/api/v1/agents/literature-review/health")

        assert response.status_code == 200
        data = response.json()

        assert data["agent_type"] == "literature-review"
        assert data["status"] in ["healthy", "degraded", "unhealthy", "unavailable"]
        assert "success_rate_24h" in data

    def test_system_stats(self, client: TestClient) -> None:
        """Test system statistics endpoint."""

        response = client.get("/api/v1/agents/system/stats")

        assert response.status_code == 200
        data = response.json()

        assert "service" in data
        assert "agent_metrics" in data
        assert "system_health" in data

    def test_active_executions(self, client: TestClient) -> None:
        """Test active executions monitoring."""

        response = client.get("/api/v1/agents/executions/active")

        assert response.status_code == 200
        data = response.json()

        assert "active_executions" in data
        assert "total_active" in data
        assert "capacity_utilization" in data

    # Convenience endpoint tests

    def test_literature_search_convenience(self, client: TestClient) -> None:
        """Convenience endpoints delegate to the authority-gated execute
        path internally; when the request supplies no authority_id/
        authority_version pair, they fail closed deterministically rather
        than reaching the backend (previously tolerated 200 or 500 — a
        placeholder for "we don't know what this returns," which
        fail-closed now answers)."""

        response = client.post(
            "/api/v1/agents/literature-review/search",
            params={
                "query": "AI ethics in healthcare",
                "max_sources": 30,
                "domains": ["ai", "healthcare"],
            },
        )

        assert response.status_code == 422
        assert response.json()["error"]["code"] == "EXECUTION_AUTHORITY_REQUIRED"

    def test_citation_format_convenience(self, client: TestClient) -> None:
        """Same fail-closed contract via the citation-format convenience
        endpoint when no authority reference is supplied."""

        response = client.post(
            "/api/v1/agents/citation/format",
            json={
                "sources": [
                    {"title": "Source 1", "authors": ["Author A"], "year": 2024},
                    {"title": "Source 2", "authors": ["Author B"], "year": 2023},
                ],
                "style": "APA",
            },
        )

        assert response.status_code == 422
        assert response.json()["error"]["code"] == "EXECUTION_AUTHORITY_REQUIRED"

    def test_research_workflow_convenience(self, client: TestClient) -> None:
        """Same fail-closed contract via the literature-analysis workflow
        convenience endpoint when no authority reference is supplied."""

        response = client.post(
            "/api/v1/agents/workflows/literature-analysis",
            params={
                "query": "AI impact on education",
                "domains": ["ai", "education"],
            },
        )

        assert response.status_code == 422
        assert response.json()["error"]["code"] == "EXECUTION_AUTHORITY_REQUIRED"

    def test_overlong_authority_reference_is_a_validation_error(
        self, client: TestClient
    ) -> None:
        """Authority values exceeding the ExecutionAuthorityReference bounds
        (255/100) must fail request validation with a 422, matching the
        direct execute routes whose request model enforces the same limits —
        not escape as a raw pydantic ValidationError into the catch-all 500
        handler."""

        response = client.post(
            "/api/v1/agents/literature-review/search",
            params={
                "query": "AI ethics in healthcare",
                "authority_id": "a" * 300,
                "authority_version": "1",
            },
        )
        assert response.status_code == 422
        assert response.json()["error"]["code"] == "VALIDATION_ERROR"

        response = client.post(
            "/api/v1/agents/citation/format",
            json={
                "sources": [{"title": "Source 1"}],
                "style": "APA",
                "authority_id": "authority-1",
                "authority_version": "v" * 200,
            },
        )
        assert response.status_code == 422
        assert response.json()["error"]["code"] == "VALIDATION_ERROR"


class TestAgentTypeResolution:
    """Regression tests for the Bypass API agent-type -> factory-key mapping.

    Previously ``agent_type_mapping`` held class names (e.g.
    ``"LiteratureReviewAgent"``) while ``AgentFactory`` registers snake_case
    keys (``"literature_review"``), so every direct/chain/mixture execution
    failed with "Unknown agent type".
    """

    def test_agent_type_mapping_uses_valid_factory_keys(self) -> None:
        from src.agents.factory import AgentFactory

        service = AgentExecutionService()
        valid_keys = set(AgentFactory.get_available_agent_types())

        for agent_type in AgentType:
            key = service.agent_type_mapping.get(agent_type)
            assert key is not None, f"{agent_type} is not mapped"
            assert key in valid_keys, (
                f"{agent_type} -> {key!r} is not a registered factory key "
                f"(valid: {sorted(valid_keys)})"
            )

    @pytest.mark.asyncio
    async def test_get_agent_instance_resolves_every_agent_type(self) -> None:
        service = AgentExecutionService()
        for agent_type in AgentType:
            agent = await service._get_agent_instance(agent_type)
            assert agent is not None


@pytest.mark.asyncio
async def test_agent_route_rejects_revoked_authority_even_when_previously_cached(
    tmp_path,
) -> None:
    import httpx
    from sqlalchemy.ext.asyncio import (
        AsyncSession,
        async_sessionmaker,
        create_async_engine,
    )

    from src.api.main import app
    from src.api.services.direct_execution_service import DirectExecutionService
    from src.api.services.execution_authority_resolver import (
        PersistedExecutionAuthorityResolver,
    )
    from src.api.services.research_kernel import (
        compose_application_research_kernel,
        get_application_agent_research_kernel,
    )
    from src.models.db.base import Base
    from src.models.db.execution_authority import AgentExecutionAuthority
    from src.models.execution_authority import ExecutionAuthorityReference
    from src.repositories.execution_authority_repository import (
        ExecutionAuthorityRepository,
    )
    from tests.integration.crash_fixtures import make_binding

    engine = create_async_engine(
        f"sqlite+aiosqlite:///{tmp_path / 'agent_revoked_auth.db'}"
    )
    async with engine.begin() as conn:
        await conn.run_sync(
            Base.metadata.create_all, tables=[AgentExecutionAuthority.__table__]
        )
    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    binding = make_binding(
        "agent-revoke-run",
        authority_id="agent-auth-revoked",
        org_id=AUTH_ORG_ID,
    )
    ref = ExecutionAuthorityReference(
        authority_id="agent-auth-revoked", authority_version="1"
    )
    async with factory() as session:
        await ExecutionAuthorityRepository(session).create(
            binding, organization_id=AUTH_ORG_ID, is_template=False
        )
        await session.commit()

    resolver = PersistedExecutionAuthorityResolver(session_factory=factory)
    # Prime the in-process cache before revocation.
    cached = await resolver.resolve_async(ref, organization_id=AUTH_ORG_ID)
    assert cached.run.run_id == "agent-revoke-run"
    assert (AUTH_ORG_ID, "agent-auth-revoked", "1") in resolver._bindings

    # Revoke/delete the authority in the database while the stale cache entry remains.
    async with factory() as session:
        await session.execute(
            AgentExecutionAuthority.__table__.delete().where(
                AgentExecutionAuthority.authority_id == "agent-auth-revoked"
            )
        )
        await session.commit()
    assert (AUTH_ORG_ID, "agent-auth-revoked", "1") in resolver._bindings

    direct_service = DirectExecutionService(
        masr_router=Mock(),
        supervisor_bridge=Mock(),
        supervisor_factory=Mock(),
        session_factory=factory,
        execution_authority_resolver=resolver,
    )
    agent_service = AgentExecutionService()
    agent_service.execute_single_agent = AsyncMock()
    kernel = compose_application_research_kernel(direct_service, agent_service)

    app.dependency_overrides[get_application_agent_research_kernel] = lambda: kernel
    app.dependency_overrides[get_jwt_service] = _TestJWTService
    app.dependency_overrides[get_tenant_context] = lambda: TenantContext(
        user_id=AUTH_USER_ID, organization_id=AUTH_ORG_ID
    )
    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://test",
            headers={"Authorization": f"Bearer {AUTH_TOKEN}"},
        ) as client:
            response = await client.post(
                "/api/v1/agents/literature-review/execute",
                json={
                    "query": "Summarize quantum error correction",
                    "authority_reference": {
                        "authority_id": "agent-auth-revoked",
                        "authority_version": "1",
                    },
                },
            )
        assert response.status_code == 422, response.text
        assert response.json()["error"]["code"] == "EXECUTION_AUTHORITY_UNAVAILABLE"
        agent_service.execute_single_agent.assert_not_called()
        assert (AUTH_ORG_ID, "agent-auth-revoked", "1") not in resolver._bindings
    finally:
        app.dependency_overrides.pop(get_application_agent_research_kernel, None)
        app.dependency_overrides.pop(get_jwt_service, None)
        app.dependency_overrides.pop(get_tenant_context, None)
        await direct_service.close()
        await engine.dispose()
