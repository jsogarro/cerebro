"""
Agent Framework API Routes

REST API endpoints for direct agent interaction following research-validated
patterns from "LLMs Working in Harmony" and other foundational papers.

Implements:
- Direct agent execution
- Chain-of-Agents (sequential execution)
- Mixture-of-Agents (parallel execution with aggregation)
- Agent capability discovery and performance monitoring
"""

import inspect
import statistics
from datetime import datetime
from typing import Annotated, Any, cast

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Body,
    Depends,
    HTTPException,
    Query,
    status,
)
from structlog import get_logger

from src.middleware.auth_middleware import get_current_token

from ...core.kernel import ResearchKernel
from ...core.pii_redactor import redact_pii
from ...middleware.tenant_context import (
    TenantContext,
    get_tenant_context,
    get_tenant_identity,
)
from ...models.agent_api_models import (
    AgentExecutionRequest,
    AgentExecutionResponse,
    AgentHealthStatus,
    AgentInfo,
    AgentListResponse,
    AgentMetricsResponse,
    AgentType,
    AgentValidationRequest,
    AgentValidationResponse,
    ChainOfAgentsRequest,
    ChainOfAgentsResponse,
    ExecutionMode,
    MixtureOfAgentsRequest,
    MixtureOfAgentsResponse,
)
from ...models.execution_authority import (
    ExecutionAuthorityBinding,
    ExecutionAuthorityReference,
)
from ..services.execution_authority_resolver import ExecutionAuthorityError
from ..services.research_kernel import (
    AgentExecutionBackend,
    AgentKernelOperations,
    ApplicationResearchKernel,
    get_application_agent_research_kernel,
    get_kernel_agent_operations,
    get_legacy_agent_research_kernel,
)

logger = get_logger()
router = APIRouter(prefix="/api/v1/agents", dependencies=[Depends(get_current_token)])
_AGENT_KERNEL_DEPENDENCY = Depends(get_application_agent_research_kernel)


def _resolved_agent_operations(
    execution_service: ApplicationResearchKernel | AgentExecutionBackend,
) -> AgentKernelOperations:
    """Preserve direct-call compatibility while HTTP uses app-owned state."""

    if execution_service is _AGENT_KERNEL_DEPENDENCY:
        kernel = get_legacy_agent_research_kernel()
    elif isinstance(execution_service, ResearchKernel):
        kernel = execution_service
    else:
        kernel = get_legacy_agent_research_kernel(execution_service)
    return get_kernel_agent_operations(kernel)


async def _require_agent_execution_authority(
    execution_service: ApplicationResearchKernel | AgentExecutionBackend,
    reference: ExecutionAuthorityReference | None,
    *,
    organization_id: str,
) -> ExecutionAuthorityBinding:
    """Fail closed on HTTP-kernel execution before reaching agent services.

    ``organization_id`` is the authenticated caller's tenant. When the backend
    exposes an async-capable authority resolver (``resolve_async``), resolves
    against tenant-scoped persistence so deleted/revoked authorities cannot be
    revived from stale cache state.
    """

    if reference is None:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={"code": "EXECUTION_AUTHORITY_REQUIRED"},
        )
    backend: Any = (
        getattr(execution_service.executor, "backend", None)
        if isinstance(execution_service, ResearchKernel)
        else None
    )
    authority_resolver = getattr(backend, "execution_authority_resolver", None)
    resolve_async = getattr(authority_resolver, "resolve_async", None)
    try:
        if inspect.iscoroutinefunction(resolve_async):
            return cast(
                ExecutionAuthorityBinding,
                await resolve_async(reference, organization_id=organization_id),
            )
        sync_resolver = getattr(backend, "_resolve_execution_authority", None)
        if sync_resolver is None:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail={"code": "EXECUTION_AUTHORITY_UNAVAILABLE"},
            )
        return cast(
            ExecutionAuthorityBinding,
            sync_resolver(reference, organization_id=organization_id),
        )
    except ExecutionAuthorityError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={"code": exc.code},
        ) from exc


def _optional_authority_reference(
    authority_id: str | None,
    authority_version: str | None,
) -> ExecutionAuthorityReference | None:
    """Build an authority reference from optional id/version, or None.

    Mirrors the CLI's --authority-id/--authority-version pairing (both or
    neither) so convenience endpoints — which have no full request model of
    their own to carry authority_reference — can still accept one.
    """

    if authority_id is None and authority_version is None:
        return None
    if not authority_id or not authority_version:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={"code": "AUTHORITY_REFERENCE_INCOMPLETE"},
        )
    return ExecutionAuthorityReference(
        authority_id=authority_id, authority_version=authority_version
    )


@router.get("", response_model=AgentListResponse)
async def list_agents(
    include_metrics: bool = Query(False, description="Include performance metrics"),
    execution_service: ApplicationResearchKernel | AgentExecutionBackend = (
        _AGENT_KERNEL_DEPENDENCY
    ),
    tenant_context: TenantContext = Depends(get_tenant_identity),
) -> AgentListResponse:
    """
    List all available agents with capabilities.

    Following research pattern: Agent capability discovery for optimal selection.
    """
    try:
        service = _resolved_agent_operations(execution_service)
        agents = await service.get_agent_list()

        system_stats = await service.get_service_stats(
            organization_id=tenant_context.organization_id
        )
        system_health = system_stats.get("system_health", "unknown")

        return AgentListResponse(
            agents=agents,
            total_agents=len(agents),
            total_capabilities=len(
                {cap for agent in agents for cap in agent.capabilities}
            ),
            supported_domains=list(
                {domain for agent in agents for domain in agent.optimal_domains}
            ),
            supported_execution_modes=list(ExecutionMode),
            system_health=system_health,
            total_system_executions=sum(
                metrics["total_executions"]
                for metrics in system_stats.get("agent_metrics", {}).values()
            ),
            system_uptime_seconds=None,
        )

    except Exception as e:
        logger.error(f"Failed to list agents: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve agent list",
        ) from e


@router.get("/{agent_type}", response_model=AgentInfo)
async def get_agent_info(
    agent_type: AgentType,
    execution_service: ApplicationResearchKernel | AgentExecutionBackend = (
        _AGENT_KERNEL_DEPENDENCY
    ),
) -> AgentInfo:
    """
    Get detailed information about a specific agent.

    Provides agent capabilities, performance characteristics, and API endpoints.
    """
    try:
        service = _resolved_agent_operations(execution_service)
        agents = await service.get_agent_list()

        agent_info = next(
            (agent for agent in agents if agent.agent_type == agent_type), None
        )

        if not agent_info:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Agent type {agent_type.value} not found",
            )

        return agent_info

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get agent info for {agent_type.value}: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve agent information",
        ) from e


@router.post("/{agent_type}/execute", response_model=AgentExecutionResponse)
async def execute_agent(
    agent_type: AgentType,
    request: AgentExecutionRequest,
    background_tasks: BackgroundTasks,
    execution_service: ApplicationResearchKernel | AgentExecutionBackend = (
        _AGENT_KERNEL_DEPENDENCY
    ),
    tenant_context: TenantContext = Depends(get_tenant_context),
) -> AgentExecutionResponse:
    """
    Execute single agent directly.

    Following research pattern: Direct agent interaction with performance tracking.
    Supports TalkHier refinement for quality assurance.
    """
    try:
        logger.info(
            "executing_agent_with_query",
            agent_type=agent_type.value,
            query_preview=redact_pii(request.query)[:100],
        )

        authority = await _require_agent_execution_authority(
            execution_service,
            request.authority_reference,
            organization_id=tenant_context.organization_id,
        )
        service = _resolved_agent_operations(execution_service)

        # Execute agent
        # Ownership comes from the token, never from the request body.
        request = request.model_copy(
            update={"organization_id": tenant_context.organization_id}
        )
        response = await service.execute_single_agent(
            agent_type, request, authority=authority
        )

        logger.info(
            "Agent execution completed",
            agent_type=agent_type.value,
            execution_id=response.execution_id,
            status=response.status,
            confidence=response.confidence,
            execution_time=response.execution_time_seconds,
        )

        return response

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Agent execution failed: {agent_type.value} - {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Agent execution failed: {e!s}",
        ) from e


@router.post("/chain", response_model=ChainOfAgentsResponse)
async def execute_chain_of_agents(
    request: ChainOfAgentsRequest,
    execution_service: ApplicationResearchKernel | AgentExecutionBackend = (
        _AGENT_KERNEL_DEPENDENCY
    ),
    tenant_context: TenantContext = Depends(get_tenant_context),
) -> ChainOfAgentsResponse:
    """
    Execute Chain-of-Agents (sequential execution pattern).

    Based on "LLMs Working in Harmony" research: Sequential agent execution
    where each agent builds on the results of the previous agent.

    Example chain: Literature Review → Methodology → Analysis → Synthesis
    """
    try:
        logger.info(
            f"Starting Chain-of-Agents execution: {[a.value for a in request.agent_chain]}"
        )

        authority = await _require_agent_execution_authority(
            execution_service,
            request.authority_reference,
            organization_id=tenant_context.organization_id,
        )
        service = _resolved_agent_operations(execution_service)

        # Execute chain
        # Ownership comes from the token, never from the request body.
        request = request.model_copy(
            update={"organization_id": tenant_context.organization_id}
        )
        response = await service.execute_chain_of_agents(request, authority=authority)

        logger.info(
            "Chain-of-Agents completed",
            execution_id=response.execution_id,
            agent_chain=[a.value for a in response.agent_chain],
            status=response.status,
            overall_confidence=response.overall_confidence,
            total_time=response.total_execution_time_seconds,
            quality_improvement=response.quality_improvement,
        )

        return response

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Chain-of-Agents execution failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Chain execution failed: {e!s}",
        ) from e


@router.post("/mixture", response_model=MixtureOfAgentsResponse)
async def execute_mixture_of_agents(
    request: MixtureOfAgentsRequest,
    execution_service: ApplicationResearchKernel | AgentExecutionBackend = (
        _AGENT_KERNEL_DEPENDENCY
    ),
    tenant_context: TenantContext = Depends(get_tenant_context),
) -> MixtureOfAgentsResponse:
    """
    Execute Mixture-of-Agents (parallel execution with aggregation).

    Based on "LLMs Working in Harmony" research: Parallel agent execution
    with intelligent result aggregation and consensus building.

    Example mixture: All agents process same query, results aggregated by consensus.
    """
    try:
        logger.info(
            f"Starting Mixture-of-Agents execution: {[a.value for a in request.agent_types]}"
        )

        authority = await _require_agent_execution_authority(
            execution_service,
            request.authority_reference,
            organization_id=tenant_context.organization_id,
        )
        service = _resolved_agent_operations(execution_service)

        # Execute mixture
        # Ownership comes from the token, never from the request body.
        request = request.model_copy(
            update={"organization_id": tenant_context.organization_id}
        )
        response = await service.execute_mixture_of_agents(request, authority=authority)

        logger.info(
            "Mixture-of-Agents completed",
            execution_id=response.execution_id,
            agent_types=[a.value for a in response.agent_types],
            status=response.status,
            consensus_score=response.consensus_score,
            parallel_efficiency=response.parallel_efficiency,
            total_time=response.total_execution_time_seconds,
        )

        return response

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Mixture-of-Agents execution failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Mixture execution failed: {e!s}",
        ) from e


@router.post("/{agent_type}/validate", response_model=AgentValidationResponse)
async def validate_agent_input(
    agent_type: AgentType, request: AgentValidationRequest
) -> AgentValidationResponse:
    """
    Validate input for specific agent type.

    Checks query suitability, parameter validation, and provides
    optimization suggestions before execution.
    """
    try:
        logger.info(f"Validating input for {agent_type.value}")

        # Basic validation logic (would be enhanced with actual agent validation)
        query_length = len(request.query)
        query_suitability = min(
            1.0, max(0.3, (query_length - 10) / 100)
        )  # Simple heuristic

        # Parameter validation (simplified)
        parameter_validation = {}
        for key, value in request.parameters.items():
            parameter_validation[key] = isinstance(
                value, (str, int, float, bool, list, dict)
            )

        validation_score = (
            query_suitability * 0.6
            + (sum(parameter_validation.values()) / max(len(parameter_validation), 1))
            * 0.4
        )

        recommendations = []
        if query_length < 20:
            recommendations.append(
                "Consider providing more detailed query for better results"
            )
        if query_length > 1000:
            recommendations.append(
                "Consider breaking down complex query into smaller parts"
            )

        return AgentValidationResponse(
            valid=validation_score >= 0.7,
            agent_type=agent_type,
            validation_score=validation_score,
            parameter_validation=parameter_validation,
            query_suitability=query_suitability,
            estimated_quality=min(validation_score + 0.1, 1.0),
            estimated_cost=None,
            recommendations=recommendations,
            parameter_suggestions={},
            validation_issues=[]
            if validation_score >= 0.7
            else ["Query or parameters need improvement"],
        )

    except Exception as e:
        logger.error(f"Validation failed for {agent_type.value}: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Validation failed",
        ) from e


@router.get("/{agent_type}/metrics", response_model=AgentMetricsResponse)
async def get_agent_metrics(
    agent_type: AgentType,
    execution_service: ApplicationResearchKernel | AgentExecutionBackend = (
        _AGENT_KERNEL_DEPENDENCY
    ),
    tenant_context: TenantContext = Depends(get_tenant_identity),
) -> AgentMetricsResponse:
    """
    Get performance metrics for specific agent.

    Provides comprehensive performance analytics following Anthropic
    engineering approach for agent evaluation and optimization.
    """
    try:
        service = _resolved_agent_operations(execution_service)
        metrics = await service.get_agent_metrics(
            agent_type, organization_id=tenant_context.organization_id
        )

        logger.debug(f"Retrieved metrics for {agent_type.value}")

        return metrics

    except Exception as e:
        logger.error(f"Failed to get metrics for {agent_type.value}: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve agent metrics",
        ) from e


@router.get("/{agent_type}/health", response_model=AgentHealthStatus)
async def get_agent_health(
    agent_type: AgentType,
    execution_service: ApplicationResearchKernel | AgentExecutionBackend = (
        _AGENT_KERNEL_DEPENDENCY
    ),
    tenant_context: TenantContext = Depends(get_tenant_identity),
) -> AgentHealthStatus:
    """
    Get health status for specific agent.

    Provides real-time health monitoring with performance indicators
    and recovery information.
    """
    try:
        service = _resolved_agent_operations(execution_service)
        health = await service.get_agent_health(
            agent_type, organization_id=tenant_context.organization_id
        )

        logger.debug(f"Retrieved health for {agent_type.value}: {health.status}")

        return health

    except Exception as e:
        logger.error(f"Failed to get health for {agent_type.value}: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve agent health",
        ) from e


@router.get("/system/stats")
async def get_system_stats(
    execution_service: ApplicationResearchKernel | AgentExecutionBackend = (
        _AGENT_KERNEL_DEPENDENCY
    ),
    tenant_context: TenantContext = Depends(get_tenant_identity),
) -> dict[str, Any]:
    """
    Get comprehensive system statistics.

    Provides system-wide performance metrics and health information
    for monitoring and optimization.
    """
    try:
        service = _resolved_agent_operations(execution_service)
        return await service.get_service_stats(
            organization_id=tenant_context.organization_id
        )

    except Exception as e:
        logger.error(f"Failed to get system stats: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve system statistics",
        ) from e


@router.get("/executions/active")
async def get_active_executions(
    execution_service: ApplicationResearchKernel | AgentExecutionBackend = (
        _AGENT_KERNEL_DEPENDENCY
    ),
    tenant_context: TenantContext = Depends(get_tenant_identity),
) -> dict[str, Any]:
    """
    Get information about the caller's organization's active agent executions.

    Useful for monitoring system load and debugging performance issues.
    """
    try:
        service = _resolved_agent_operations(execution_service)
        (
            execution_snapshot,
            max_concurrent_executions,
        ) = await service.get_active_execution_snapshot(
            organization_id=tenant_context.organization_id
        )

        active_executions = []
        for execution_id, execution_data in execution_snapshot.items():
            active_executions.append(
                {
                    "execution_id": execution_id,
                    "agent_type": execution_data.get("agent_type"),
                    "status": execution_data.get("status"),
                    "started_at": execution_data.get("started_at"),
                    "duration_seconds": (
                        datetime.now() - execution_data["started_at"]
                    ).total_seconds()
                    if execution_data.get("started_at")
                    else 0,
                }
            )

        return {
            "active_executions": active_executions,
            "total_active": len(active_executions),
            "capacity_utilization": len(active_executions) / max_concurrent_executions,
            "timestamp": datetime.now().isoformat(),
        }

    except Exception as e:
        logger.error(f"Failed to get active executions: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve active executions",
        ) from e


# Agent-specific optimized endpoints


@router.post("/literature-review/search", response_model=AgentExecutionResponse)
async def literature_search(
    query: str = Query(..., min_length=1, max_length=500),
    max_sources: int = Query(25, ge=5, le=100),
    domains: list[str] = Query(default=[]),
    authority_id: str | None = Query(
        None, max_length=255, description="Trusted execution authority identifier"
    ),
    authority_version: str | None = Query(
        None, max_length=100, description="Trusted execution authority version"
    ),
    execution_service: ApplicationResearchKernel | AgentExecutionBackend = (
        _AGENT_KERNEL_DEPENDENCY
    ),
    tenant_context: TenantContext = Depends(get_tenant_context),
) -> AgentExecutionResponse:
    """
    Optimized literature search endpoint.

    Specialized endpoint for literature review agent with common parameters
    exposed as query parameters for convenience.
    """
    request = AgentExecutionRequest(
        query=query,
        parameters={
            "max_sources": max_sources,
            "domains": domains,
        },
        user_id=None,
        session_id=None,
        authority_reference=_optional_authority_reference(
            authority_id, authority_version
        ),
    )

    return await execute_agent(
        AgentType.LITERATURE_REVIEW,
        request,
        BackgroundTasks(),
        execution_service,
        tenant_context,
    )


@router.post("/citation/format", response_model=AgentExecutionResponse)
async def format_citations(
    sources: Annotated[list[dict[str, Any]], Body(min_length=1)],
    style: str = Body("APA", pattern="^(APA|MLA|Chicago)$"),
    authority_id: str | None = Body(
        None, max_length=255, description="Trusted execution authority identifier"
    ),
    authority_version: str | None = Body(
        None, max_length=100, description="Trusted execution authority version"
    ),
    execution_service: ApplicationResearchKernel | AgentExecutionBackend = (
        _AGENT_KERNEL_DEPENDENCY
    ),
    tenant_context: TenantContext = Depends(get_tenant_context),
) -> AgentExecutionResponse:
    """
    Optimized citation formatting endpoint.

    Specialized endpoint for citation agent with style selection.
    """
    request = AgentExecutionRequest(
        query=f"Format citations in {style} style",
        parameters={
            "sources": sources,
            "style": style,
        },
        user_id=None,
        session_id=None,
        authority_reference=_optional_authority_reference(
            authority_id, authority_version
        ),
    )

    return await execute_agent(
        AgentType.CITATION,
        request,
        BackgroundTasks(),
        execution_service,
        tenant_context,
    )


@router.post("/synthesis/combine", response_model=AgentExecutionResponse)
async def synthesize_findings(
    findings: list[dict[str, Any]] = Body(..., min_length=2),
    synthesis_focus: str = Body(
        "comprehensive", pattern="^(comprehensive|comparative|thematic)$"
    ),
    authority_id: str | None = Body(
        None, max_length=255, description="Trusted execution authority identifier"
    ),
    authority_version: str | None = Body(
        None, max_length=100, description="Trusted execution authority version"
    ),
    execution_service: ApplicationResearchKernel | AgentExecutionBackend = (
        _AGENT_KERNEL_DEPENDENCY
    ),
    tenant_context: TenantContext = Depends(get_tenant_context),
) -> AgentExecutionResponse:
    """
    Optimized synthesis endpoint.

    Specialized endpoint for synthesis agent with focus selection.
    """
    request = AgentExecutionRequest(
        query=f"Synthesize findings with {synthesis_focus} focus",
        parameters={
            "findings": findings,
            "synthesis_focus": synthesis_focus,
        },
        user_id=None,
        session_id=None,
        authority_reference=_optional_authority_reference(
            authority_id, authority_version
        ),
    )

    return await execute_agent(
        AgentType.SYNTHESIS,
        request,
        BackgroundTasks(),
        execution_service,
        tenant_context,
    )


# Research workflow convenience endpoints


@router.post("/workflows/literature-analysis", response_model=ChainOfAgentsResponse)
async def literature_analysis_workflow(
    query: str = Query(..., min_length=10),
    domains: list[str] = Query(default=[]),
    max_sources: int = Query(25, ge=10, le=100),
    authority_id: str | None = Query(
        None, max_length=255, description="Trusted execution authority identifier"
    ),
    authority_version: str | None = Query(
        None, max_length=100, description="Trusted execution authority version"
    ),
    execution_service: ApplicationResearchKernel | AgentExecutionBackend = (
        _AGENT_KERNEL_DEPENDENCY
    ),
    tenant_context: TenantContext = Depends(get_tenant_context),
) -> ChainOfAgentsResponse:
    """
    Convenience endpoint for literature analysis workflow.

    Implements Chain-of-Agents pattern: Literature Review → Citation → Synthesis
    """
    request = ChainOfAgentsRequest(
        query=query,
        agent_chain=[
            AgentType.LITERATURE_REVIEW,
            AgentType.CITATION,
            AgentType.SYNTHESIS,
        ],
        context={
            "workflow_type": "literature_analysis",
        },
        parameters={
            "domains": domains,
            "max_sources": max_sources,
        },
        pass_intermediate_results=True,
        early_stopping=False,
        authority_reference=_optional_authority_reference(
            authority_id, authority_version
        ),
    )

    return await execute_chain_of_agents(request, execution_service, tenant_context)


@router.post(
    "/workflows/comprehensive-research", response_model=MixtureOfAgentsResponse
)
async def comprehensive_research_workflow(
    query: str = Query(..., min_length=10),
    domains: list[str] = Query(default=[]),
    analysis_depth: str = Query(
        "comprehensive", pattern="^(basic|comprehensive|exhaustive)$"
    ),
    authority_id: str | None = Query(
        None, max_length=255, description="Trusted execution authority identifier"
    ),
    authority_version: str | None = Query(
        None, max_length=100, description="Trusted execution authority version"
    ),
    execution_service: ApplicationResearchKernel | AgentExecutionBackend = (
        _AGENT_KERNEL_DEPENDENCY
    ),
    tenant_context: TenantContext = Depends(get_tenant_context),
) -> MixtureOfAgentsResponse:
    """
    Convenience endpoint for comprehensive research workflow.

    Implements Mixture-of-Agents pattern: All agents analyze query in parallel,
    results aggregated for comprehensive coverage.
    """
    # Select agents based on analysis depth
    agent_types = [AgentType.LITERATURE_REVIEW, AgentType.METHODOLOGY]

    if analysis_depth in ["comprehensive", "exhaustive"]:
        agent_types.extend([AgentType.COMPARATIVE_ANALYSIS, AgentType.SYNTHESIS])

    if analysis_depth == "exhaustive":
        agent_types.append(AgentType.CITATION)

    request = MixtureOfAgentsRequest(
        query=query,
        agent_types=agent_types,
        context={
            "analysis_depth": analysis_depth,
            "workflow_type": "comprehensive_research",
        },
        parameters={
            "domains": domains,
        },
        aggregation_strategy="consensus",
        weight_by_confidence=True,
        consensus_threshold=0.8,
        authority_reference=_optional_authority_reference(
            authority_id, authority_version
        ),
    )

    return await execute_mixture_of_agents(request, execution_service, tenant_context)


# System monitoring endpoints


@router.get("/health/summary")
async def get_agents_health_summary(
    execution_service: ApplicationResearchKernel | AgentExecutionBackend = (
        _AGENT_KERNEL_DEPENDENCY
    ),
    tenant_context: TenantContext = Depends(get_tenant_identity),
) -> dict[str, Any]:
    """Get health summary for all agents."""

    try:
        service = _resolved_agent_operations(execution_service)

        health_statuses = {}
        overall_health_scores = []

        for agent_type in AgentType:
            health = await service.get_agent_health(
                agent_type, organization_id=tenant_context.organization_id
            )
            health_statuses[agent_type.value] = {
                "status": health.status,
                "success_rate": health.success_rate_24h,
                "response_time": health.average_response_time_ms,
                "issues": health.current_issues,
            }

            status_scores = {
                "healthy": 1.0,
                "degraded": 0.7,
                "unhealthy": 0.3,
                "unavailable": 0.0,
            }
            overall_health_scores.append(status_scores.get(health.status, 0.0))

        overall_health_score = (
            statistics.mean(overall_health_scores) if overall_health_scores else 0.0
        )
        overall_status = (
            "healthy"
            if overall_health_score >= 0.8
            else "degraded"
            if overall_health_score >= 0.5
            else "unhealthy"
        )

        return {
            "overall_health": overall_status,
            "overall_health_score": overall_health_score,
            "agent_health": health_statuses,
            "total_agents": len(AgentType),
            "healthy_agents": sum(
                1
                for health in health_statuses.values()
                if health["status"] == "healthy"
            ),
            "timestamp": datetime.now().isoformat(),
        }

    except Exception as e:
        logger.error(f"Failed to get health summary: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve health summary",
        ) from e


# Performance analysis endpoints


@router.get("/performance/comparison")
async def compare_agent_performance(
    metric: str = Query(
        "quality_score",
        pattern="^(quality_score|execution_time|success_rate|cost_efficiency)$",
    ),
    execution_service: ApplicationResearchKernel | AgentExecutionBackend = (
        _AGENT_KERNEL_DEPENDENCY
    ),
    tenant_context: TenantContext = Depends(get_tenant_identity),
) -> dict[str, Any]:
    """
    Compare performance across all agent types.

    Enables optimization and A/B testing by providing comparative
    performance analysis across the agent ecosystem.
    """
    try:
        service = _resolved_agent_operations(execution_service)

        comparison_data = {}

        for agent_type in AgentType:
            metrics = await service.get_agent_metrics(
                agent_type, organization_id=tenant_context.organization_id
            )

            value: float | None
            if metric == "quality_score":
                value = (
                    metrics.average_quality_score
                    if metrics.successful_executions > 0
                    else None
                )
            elif metric == "execution_time":
                value = (
                    metrics.average_execution_time_ms
                    if metrics.total_executions > 0
                    else None
                )
            elif metric == "success_rate":
                value = metrics.success_rate if metrics.total_executions > 0 else None
            elif metric == "cost_efficiency":
                value = metrics.cost_efficiency_score
            else:
                value = None

            comparison_data[agent_type.value] = {
                "value": value,
                "total_executions": metrics.total_executions,
                "recent_executions": metrics.recent_executions,
            }

        ranked_agents: list[tuple[str, float]] = [
            (agent_type, float(data["value"]))
            for agent_type, data in comparison_data.items()
            if data["value"] is not None
        ]
        sorted_agents = sorted(
            ranked_agents,
            key=lambda x: x[1],
            reverse=metric != "execution_time",  # Lower is better for execution time
        )

        rankings = {
            agent_type: rank + 1 for rank, (agent_type, _) in enumerate(sorted_agents)
        }

        return {
            "metric": metric,
            "comparison_data": comparison_data,
            "rankings": rankings,
            "best_performing": sorted_agents[0][0] if sorted_agents else None,
            "analysis_timestamp": datetime.now().isoformat(),
        }

    except Exception as e:
        logger.error(f"Performance comparison failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Performance comparison failed",
        ) from e


__all__ = ["router"]
