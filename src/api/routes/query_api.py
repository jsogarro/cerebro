"""
Query API Routes - Primary Interface for Cerebro AI Brain

Primary API following research-validated routing patterns:
- Always routes through MASR for optimal agent selection
- Uses hierarchical supervisors for structured coordination
- Implements "MasRouter: Learning to Route LLMs" patterns
- Follows "Talk Structurally, Act Hierarchically" protocols

This is the RECOMMENDED API for most use cases, as it leverages
Cerebro's full intelligence and learning capabilities.
"""

import json
import uuid
from typing import Any

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Body,
    Depends,
    Header,
    HTTPException,
    Query,
    status,
)
from pydantic import BaseModel, Field
from structlog import get_logger

from src.auth.models import TokenPayload
from src.middleware.auth_middleware import get_current_token

from ...ai_brain.router.masr import RoutingStrategy
from ...core.kernel import ResearchKernel
from ...core.observability import set_llm_request_estimated_cost
from ...core.pii_redactor import redact_pii
from ...middleware.tenant_context import TenantContext, get_tenant_context
from ...models.execution_authority import ExecutionAuthorityReference
from ...models.research_project import ResearchDepth
from ..services.direct_execution_service import ResumeUnsupportedError
from ..services.launch_errors import (
    internal_error_exception,
    raise_launch_http_error,
    refuse_dry_run,
)
from ..services.masr_routing_service import MASRRoutingService
from ..services.research_kernel import (
    ApplicationResearchKernel,
    ResearchExecutionBackend,
    compose_application_research_kernel,
    execution_status_payload,
    get_application_research_kernel,
    get_kernel_execution_results,
    get_kernel_execution_status,
    get_legacy_research_kernel,
    resume_kernel_execution,
    start_intelligent_research,
)
from ..services.workflow_catalog import (
    DEFAULT_RESEARCH_WORKFLOW_ID,
    get_workflow_catalog,
)
from ..services.workflow_launch_service import (
    BudgetHint,
    WorkflowLaunchRejectedError,
    WorkflowLaunchRequest,
    WorkflowLaunchService,
    get_optional_workflow_launch_service,
)
from .masr_api import get_masr_routing_service

logger = get_logger()
router = APIRouter(prefix="/api/v1/query", dependencies=[Depends(get_current_token)])
_RESEARCH_KERNEL_DEPENDENCY = Depends(get_application_research_kernel)
_WORKFLOW_LAUNCH_SERVICE_DEPENDENCY = Depends(get_optional_workflow_launch_service)
_IDEMPOTENCY_KEY_HEADER = Header(default=None, alias="Idempotency-Key")


def _resolved_research_kernel(
    kernel: ApplicationResearchKernel | ResearchExecutionBackend,
) -> ApplicationResearchKernel:
    """Preserve direct-call compatibility while HTTP uses app-owned state."""

    if kernel is _RESEARCH_KERNEL_DEPENDENCY:
        return get_legacy_research_kernel()
    if isinstance(kernel, ResearchKernel):
        return kernel
    return compose_application_research_kernel(kernel)


def _resolved_workflow_launch_service(
    service: WorkflowLaunchService | None,
) -> WorkflowLaunchService | None:
    """Preserve direct-call compatibility when called outside FastAPI DI."""
    if service is _WORKFLOW_LAUNCH_SERVICE_DEPENDENCY:
        return None
    return service


def _resolved_header(value: str | None) -> str | None:
    """Unwrap FastAPI Header defaults when route functions are invoked directly."""
    return value if isinstance(value, str) else None


def _forward_launch_kwargs(
    workflow_launch_service: WorkflowLaunchService | None,
    idempotency_key: str | None,
) -> dict[str, Any]:
    """Forward optional launch parameters only when actually supplied."""
    kwargs: dict[str, Any] = {}
    resolved_service = _resolved_workflow_launch_service(workflow_launch_service)
    if resolved_service is not None:
        kwargs["workflow_launch_service"] = resolved_service
    resolved_key = _resolved_header(idempotency_key)
    if resolved_key is not None:
        kwargs["idempotency_key"] = resolved_key
    return kwargs


# Request Models for Primary Query API


class IntelligentQueryRequest(BaseModel):
    """Request model for intelligent query routing."""

    query: str = Field(..., min_length=1, max_length=2000, description="Research query")
    domains: list[str] = Field(
        default_factory=list, description="Domain hints (optional)"
    )
    context: dict[str, Any] = Field(
        default_factory=dict, description="Additional context"
    )

    # Routing preferences (optional - MASR will optimize if not specified)
    routing_strategy: RoutingStrategy | None = Field(
        None, description="Routing strategy preference"
    )
    quality_preference: float | None = Field(
        None, ge=0.0, le=1.0, description="Quality vs speed preference"
    )
    cost_preference: float | None = Field(
        None, ge=0.0, le=1.0, description="Cost sensitivity"
    )

    # Execution options
    enable_real_time_updates: bool = Field(
        default=True, description="Enable WebSocket progress updates"
    )
    timeout_seconds: int = Field(
        default=300, ge=60, le=1800, description="Maximum execution time"
    )

    # User context
    user_id: str | None = Field(
        None,
        json_schema_extra={"deprecated": True},
        description="Deprecated and ignored; caller identity always comes from the authenticated token",
    )
    session_id: str | None = Field(None, description="Session ID for context")
    authority_reference: ExecutionAuthorityReference | None = None

    # Canonical workflow launch controls (reference-free launches)
    workflow_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=255,
        description="Trusted catalog workflow ID (defaults to research.single-worker)",
    )
    workflow_version: str | None = Field(
        default=None, min_length=1, max_length=100, description="Workflow version"
    )
    dry_run: bool = Field(
        default=False,
        description="Refused with DRY_RUN_UNAVAILABLE (422) when true; submit false for a live run",
    )
    mode: str | None = Field(
        default=None, description="Optional collaboration mode hint"
    )
    budget: BudgetHint | None = Field(
        default=None, description="Optional budget ceiling narrowing hint"
    )
    provider_policy_id: str | None = Field(
        default=None, description="Optional authorized catalog provider policy ID"
    )
    parent_run_id: str | None = Field(
        default=None,
        description="Optional terminal parent run ID for explicit restart lineage",
    )


class AnalysisRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    analysis_type: str = Field(
        default="comprehensive",
        pattern="^(basic|comprehensive|comparative|methodological|exhaustive)$",
    )
    domains: list[str] = Field(default_factory=list)
    depth: ResearchDepth = Field(default=ResearchDepth.COMPREHENSIVE)

    # Analysis preferences
    include_methodology: bool = Field(default=True)
    include_citations: bool = Field(default=True)
    enable_comparison: bool = Field(default=True)

    # Context
    context: dict[str, Any] = Field(default_factory=dict)
    user_id: str | None = Field(
        None,
        deprecated=True,
        description="Deprecated and ignored; caller identity comes from the authenticated token",
    )
    authority_reference: ExecutionAuthorityReference | None = None
    workflow_id: str | None = Field(default=None, min_length=1, max_length=255)
    workflow_version: str | None = Field(default=None, min_length=1, max_length=100)
    dry_run: bool = False
    mode: str | None = None
    budget: BudgetHint | None = None
    provider_policy_id: str | None = None
    parent_run_id: str | None = None


class SynthesisRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    synthesis_focus: str = Field(
        default="comprehensive", pattern="^(comprehensive|thematic|comparative)$"
    )
    source_materials: list[dict[str, Any]] = Field(
        default_factory=list, description="Pre-existing materials to synthesize"
    )

    narrative_style: str = Field(
        default="academic", pattern="^(academic|executive|technical)$"
    )
    include_visualizations: bool = Field(default=True)
    citation_style: str = Field(default="APA", pattern="^(APA|MLA|Chicago)$")

    # Context
    context: dict[str, Any] = Field(default_factory=dict)
    user_id: str | None = Field(
        None,
        deprecated=True,
        description="Deprecated and ignored; caller identity comes from the authenticated token",
    )
    authority_reference: ExecutionAuthorityReference | None = None
    workflow_id: str | None = Field(default=None, min_length=1, max_length=255)
    workflow_version: str | None = Field(default=None, min_length=1, max_length=100)
    dry_run: bool = False
    mode: str | None = None
    budget: BudgetHint | None = None
    provider_policy_id: str | None = None
    parent_run_id: str | None = None


# Response Models


class IntelligentQueryResponse(BaseModel):
    """Response model for intelligent query execution."""

    execution_id: str
    query_id: str
    status: str  # pending, routing, executing, completed, failed
    run_id: str | None = None
    workflow_id: str | None = None
    workflow_version: str | None = None
    dry_run: bool = False
    replayed: bool = False
    parent_run_id: str | None = None

    # MASR routing information
    routing_decision: dict[str, Any]
    supervisor_type: str
    selected_agents: list[str]
    estimated_cost: float | None = None
    estimated_quality: float | None = None

    # Execution results
    results: dict[str, Any]
    quality_scores: dict[str, float]
    confidence: float | None = None

    # Performance metrics
    routing_time_ms: float | None = None
    execution_time_seconds: float
    total_time_seconds: float

    # Learning feedback
    routing_accuracy: float | None = None
    cost_accuracy: float | None = None

    # Metadata
    started_at: str
    completed_at: str | None = None


def _build_query_response(
    *,
    execution_id: str,
    project_id: str,
    status_value: str,
    execution_status: Any,
    run_id: str | None = None,
    workflow_id: str | None = None,
    workflow_version: str | None = None,
    dry_run: bool = False,
    replayed: bool = False,
    parent_run_id: str | None = None,
) -> IntelligentQueryResponse:
    routing_decision = (
        execution_status.routing_decision if execution_status else None
    ) or {}
    raw_run_id = (
        run_id if run_id is not None else getattr(execution_status, "run_id", None)
    )
    resolved_run_id = (
        str(raw_run_id) if isinstance(raw_run_id, (str, uuid.UUID)) else None
    )
    response = IntelligentQueryResponse(
        execution_id=execution_id,
        query_id=project_id,
        status=status_value,
        run_id=resolved_run_id,
        workflow_id=workflow_id,
        workflow_version=workflow_version,
        dry_run=dry_run,
        replayed=replayed,
        parent_run_id=parent_run_id,
        routing_decision=execution_status.routing_decision
        if execution_status and execution_status.routing_decision
        else {},
        supervisor_type=execution_status.supervisor_type
        if execution_status and execution_status.supervisor_type
        else "research",
        selected_agents=routing_decision.get("agent_allocation", {}).get(
            "worker_types", []
        ),
        estimated_cost=routing_decision.get("estimated_cost"),
        estimated_quality=routing_decision.get("estimated_quality"),
        results=execution_status.agent_results if execution_status else {},
        quality_scores=execution_status.quality_scores if execution_status else {},
        execution_time_seconds=execution_status.execution_time_seconds
        if execution_status
        else 0.0,
        total_time_seconds=execution_status.execution_time_seconds
        if execution_status
        else 0.0,
        started_at=execution_status.started_at.isoformat()
        if execution_status and getattr(execution_status, "started_at", None)
        else "",
    )
    if response.estimated_cost is not None:
        set_llm_request_estimated_cost(response.estimated_cost)
    return response


# Primary API Endpoints (90% of usage should go through these)


@router.post("/research", response_model=IntelligentQueryResponse)
async def intelligent_research_query(
    request: IntelligentQueryRequest,
    background_tasks: BackgroundTasks,
    execution_service: ApplicationResearchKernel | ResearchExecutionBackend = (
        _RESEARCH_KERNEL_DEPENDENCY
    ),
    tenant_context: TenantContext = Depends(get_tenant_context),
    workflow_launch_service: WorkflowLaunchService | None = (
        _WORKFLOW_LAUNCH_SERVICE_DEPENDENCY
    ),
    idempotency_key: str | None = _IDEMPOTENCY_KEY_HEADER,
) -> IntelligentQueryResponse:
    """
    Primary research endpoint using MASR intelligent routing.

    Reference-free launches (omitting ``authority_reference``) route through the
    trusted ``WorkflowLaunchService`` catalog and require an ``Idempotency-Key``
    header. Callers supplying an explicit ``authority_reference`` keep fixed-run
    replay semantics through ``start_intelligent_research``.
    """
    try:
        refuse_dry_run(request.dry_run)
        logger.info(
            "intelligent_research_query_started",
            query_preview=redact_pii(request.query)[:100],
        )

        resolved_launch_service = _resolved_workflow_launch_service(
            workflow_launch_service
        )
        resolved_idem_key = _resolved_header(idempotency_key)

        if request.authority_reference is None and resolved_launch_service is not None:
            launch_objective = request.query
            if request.context.get(
                "focus"
            ) == "methodology" and launch_objective.startswith("Methodology design: "):
                launch_objective = launch_objective.removeprefix("Methodology design: ")
            launch_inputs = dict(request.context)
            normalized_domains = sorted(
                {d.strip().lower() for d in request.domains if d.strip()}
            )
            if normalized_domains:
                launch_inputs["requested_domains"] = normalized_domains
            launch_request = WorkflowLaunchRequest(
                workflow_id=request.workflow_id or DEFAULT_RESEARCH_WORKFLOW_ID,
                workflow_version=request.workflow_version,
                objective=launch_objective,
                inputs=launch_inputs,
                dry_run=request.dry_run,
                mode=request.mode,
                budget=request.budget,
                provider_policy_id=request.provider_policy_id,
                parent_run_id=request.parent_run_id,
            )
            if normalized_domains:
                selection = resolved_launch_service.select(
                    launch_request,
                    requester=tenant_context.user_id,
                    idempotency_key=resolved_idem_key,
                )
                allowed_domains = {d.lower() for d in selection.entry.domains}
                if not set(normalized_domains).issubset(allowed_domains):
                    raise WorkflowLaunchRejectedError(
                        "WORKFLOW_SHAPE_UNSUPPORTED",
                        422,
                        "requested domains are not supported by the selected workflow",
                    )
            launch_result = await resolved_launch_service.launch(
                launch_request,
                tenant_context=tenant_context,
                idempotency_key=resolved_idem_key,
                context={
                    "routing_strategy": request.routing_strategy.value
                    if request.routing_strategy
                    else None,
                    "quality_preference": request.quality_preference,
                    "cost_preference": request.cost_preference,
                    "api_endpoint": "intelligent_research_query",
                },
            )
            exec_status = await resolved_launch_service.get_execution_status(
                launch_result.execution_id,
                organization_id=tenant_context.organization_id,
            )
            response = _build_query_response(
                execution_id=launch_result.execution_id,
                project_id=launch_result.project_id,
                status_value=launch_result.status,
                execution_status=exec_status,
                run_id=launch_result.run_id,
                workflow_id=launch_result.workflow_id,
                workflow_version=launch_result.workflow_version,
                dry_run=launch_result.dry_run,
                replayed=launch_result.replayed,
                parent_run_id=launch_result.parent_run_id,
            )
            logger.info(
                "Intelligent query launched",
                execution_id=launch_result.execution_id,
                run_id=launch_result.run_id,
                workflow_id=launch_result.workflow_id,
                replayed=launch_result.replayed,
            )
            return response

        execution_service = _resolved_research_kernel(execution_service)

        start_result = await start_intelligent_research(
            execution_service,
            tenant=tenant_context,
            query=request.query,
            domains=request.domains,
            authority_reference=request.authority_reference,
            context={
                **request.context,
                "routing_strategy": request.routing_strategy.value
                if request.routing_strategy
                else None,
                "quality_preference": request.quality_preference,
                "cost_preference": request.cost_preference,
                "api_endpoint": "intelligent_research_query",
            },
        )

        response = _build_query_response(
            execution_id=start_result.execution_id,
            project_id=start_result.project_id,
            status_value=start_result.status,
            execution_status=start_result.execution_status,
            run_id=start_result.run_id,
            replayed=start_result.replayed,
        )

        logger.info(
            "Intelligent query routed",
            execution_id=start_result.execution_id,
            supervisor_type=response.supervisor_type,
            estimated_cost=response.estimated_cost,
        )

        return response

    except Exception as exc:
        raise_launch_http_error(exc, operation="intelligent_research_query", log=logger)


@router.post("/analyze", response_model=IntelligentQueryResponse)
async def intelligent_analysis_query(
    request: AnalysisRequest,
    background_tasks: BackgroundTasks,
    execution_service: ApplicationResearchKernel | ResearchExecutionBackend = (
        _RESEARCH_KERNEL_DEPENDENCY
    ),
    tenant_context: TenantContext = Depends(get_tenant_context),
    workflow_launch_service: WorkflowLaunchService | None = (
        _WORKFLOW_LAUNCH_SERVICE_DEPENDENCY
    ),
    idempotency_key: str | None = _IDEMPOTENCY_KEY_HEADER,
) -> IntelligentQueryResponse:
    """
    Analysis-focused endpoint using the shared launch and authority contract.
    """
    try:
        refuse_dry_run(request.dry_run)
        logger.info(
            "intelligent_analysis_query_started",
            query_preview=redact_pii(request.query)[:100],
        )

        intelligent_request = IntelligentQueryRequest(
            query=request.query,
            domains=request.domains,
            context={
                **request.context,
                "analysis_type": request.analysis_type,
                "depth": request.depth.value,
                "include_methodology": request.include_methodology,
                "include_citations": request.include_citations,
                "enable_comparison": request.enable_comparison,
                "api_endpoint": "intelligent_analysis_query",
            },
            routing_strategy=RoutingStrategy.QUALITY_FOCUSED
            if request.analysis_type == "exhaustive"
            else None,
            quality_preference=None,
            cost_preference=None,
            user_id=None,
            session_id=None,
            authority_reference=request.authority_reference,
            workflow_id=request.workflow_id,
            workflow_version=request.workflow_version,
            dry_run=request.dry_run,
            mode=request.mode,
            budget=request.budget,
            provider_policy_id=request.provider_policy_id,
            parent_run_id=request.parent_run_id,
        )

        return await intelligent_research_query(
            intelligent_request,
            background_tasks,
            execution_service,
            tenant_context,
            **_forward_launch_kwargs(workflow_launch_service, idempotency_key),
        )

    except Exception as exc:
        raise_launch_http_error(exc, operation="intelligent_analysis_query", log=logger)


@router.post("/synthesize", response_model=IntelligentQueryResponse)
async def intelligent_synthesis_query(
    request: SynthesisRequest,
    background_tasks: BackgroundTasks,
    execution_service: ApplicationResearchKernel | ResearchExecutionBackend = (
        _RESEARCH_KERNEL_DEPENDENCY
    ),
    tenant_context: TenantContext = Depends(get_tenant_context),
    workflow_launch_service: WorkflowLaunchService | None = (
        _WORKFLOW_LAUNCH_SERVICE_DEPENDENCY
    ),
    idempotency_key: str | None = _IDEMPOTENCY_KEY_HEADER,
) -> IntelligentQueryResponse:
    """
    Synthesis-focused endpoint using the shared launch and authority contract.
    """
    try:
        refuse_dry_run(request.dry_run)
        logger.info(
            "intelligent_synthesis_query_started",
            query_preview=redact_pii(request.query)[:100],
        )

        intelligent_request = IntelligentQueryRequest(
            query=request.query,
            context={
                **request.context,
                "synthesis_focus": request.synthesis_focus,
                "source_materials": request.source_materials,
                "narrative_style": request.narrative_style,
                "include_visualizations": request.include_visualizations,
                "citation_style": request.citation_style,
                "api_endpoint": "intelligent_synthesis_query",
            },
            routing_strategy=RoutingStrategy.BALANCED,
            quality_preference=None,
            cost_preference=None,
            user_id=None,
            session_id=None,
            authority_reference=request.authority_reference,
            workflow_id=request.workflow_id,
            workflow_version=request.workflow_version,
            dry_run=request.dry_run,
            mode=request.mode,
            budget=request.budget,
            provider_policy_id=request.provider_policy_id,
            parent_run_id=request.parent_run_id,
        )

        return await intelligent_research_query(
            intelligent_request,
            background_tasks,
            execution_service,
            tenant_context,
            **_forward_launch_kwargs(workflow_launch_service, idempotency_key),
        )

    except Exception as exc:
        raise_launch_http_error(
            exc, operation="intelligent_synthesis_query", log=logger
        )


@router.get("/execution/{execution_id}/status")
async def get_execution_status(
    execution_id: str,
    execution_service: ApplicationResearchKernel | ResearchExecutionBackend = (
        _RESEARCH_KERNEL_DEPENDENCY
    ),
    tenant_context: TenantContext = Depends(get_tenant_context),
) -> dict[str, Any]:
    """
    Get real-time status of intelligent query execution.

    Scoped to the caller's tenant: an execution belonging to another
    organization is reported as not found, exactly like an execution id that
    was never issued.
    """
    try:
        execution_service = _resolved_research_kernel(execution_service)
        exec_status = await get_kernel_execution_status(
            execution_service,
            execution_id,
            organization_id=tenant_context.organization_id,
        )

        if not exec_status:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Execution {execution_id} not found",
            )

        return execution_status_payload(execution_id, exec_status)

    except HTTPException:
        raise
    except Exception as exc:
        raise internal_error_exception(
            exc,
            operation="get_execution_status",
            message="Failed to retrieve execution status",
            log=logger,
        ) from exc


@router.get("/execution/{execution_id}/results")
async def get_execution_results(
    execution_id: str,
    execution_service: ApplicationResearchKernel | ResearchExecutionBackend = (
        _RESEARCH_KERNEL_DEPENDENCY
    ),
    tenant_context: TenantContext = Depends(get_tenant_context),
) -> dict[str, Any]:
    """Get results from a completed execution inside the caller's tenant.

    An execution belonging to another organization is reported as not found,
    exactly like an execution id that was never issued.
    """

    try:
        execution_service = _resolved_research_kernel(execution_service)
        results = await get_kernel_execution_results(
            execution_service,
            execution_id,
            organization_id=tenant_context.organization_id,
        )

        if not results:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Execution {execution_id} not found or not completed",
            )

        return results

    except HTTPException:
        raise
    except Exception as exc:
        raise internal_error_exception(
            exc,
            operation="get_execution_results",
            message="Failed to retrieve execution results",
            log=logger,
        ) from exc


@router.post(
    "/execution/{project_id}/resume",
    responses={
        status.HTTP_409_CONFLICT: {
            "description": "RESUME_UNSUPPORTED: resume is not supported; start a new run."
        }
    },
)
async def resume_execution(
    project_id: str,
    execution_service: ApplicationResearchKernel | ResearchExecutionBackend = (
        _RESEARCH_KERNEL_DEPENDENCY
    ),
    tenant_context: TenantContext = Depends(get_tenant_context),
) -> dict[str, Any]:
    """
    Refuse to resume a project's execution: a checkpoint is a diagnostic
    snapshot, not resumable state. An interrupted run is failed
    (``PROCESS_INTERRUPTED``); start a new run to try again.
    """
    try:
        execution_service = _resolved_research_kernel(execution_service)

        try:
            project_uuid = uuid.UUID(project_id)
        except ValueError as ve:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid project_id format: {project_id}",
            ) from ve

        try:
            await resume_kernel_execution(
                execution_service,
                project_uuid,
                organization_id=tenant_context.organization_id,
            )
        except ResumeUnsupportedError as refusal:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail={"code": refusal.code, "message": str(refusal)},
            ) from refusal
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Project {project_id} not found",
        )

    except HTTPException:
        raise
    except Exception as exc:
        raise internal_error_exception(
            exc,
            operation="resume_execution",
            message="Failed to resume execution from checkpoint",
            log=logger,
        ) from exc


# Convenience endpoints that route through the shared launch/authority contract


@router.post("/literature")
async def intelligent_literature_query(
    query: str = Query(..., min_length=10, max_length=1950),
    domains: list[str] = Query(default=[]),
    max_sources: int = Query(50, ge=10, le=200),
    depth: ResearchDepth = ResearchDepth.COMPREHENSIVE,
    execution_service: ApplicationResearchKernel | ResearchExecutionBackend = (
        _RESEARCH_KERNEL_DEPENDENCY
    ),
    authority_reference: ExecutionAuthorityReference | None = Body(
        default=None, embed=True
    ),
    tenant_context: TenantContext = Depends(get_tenant_context),
    workflow_launch_service: WorkflowLaunchService | None = (
        _WORKFLOW_LAUNCH_SERVICE_DEPENDENCY
    ),
    idempotency_key: str | None = _IDEMPOTENCY_KEY_HEADER,
) -> IntelligentQueryResponse:
    """
    Literature-focused query through the shared launch and authority contract.
    """
    try:
        request = IntelligentQueryRequest(
            query=f"Literature review: {query}",
            domains=domains,
            context={
                "max_sources": max_sources,
                "depth": depth.value,
                "focus": "literature_review",
            },
            routing_strategy=RoutingStrategy.QUALITY_FOCUSED,
            quality_preference=None,
            cost_preference=None,
            user_id=None,
            session_id=None,
            authority_reference=authority_reference,
        )

        return await intelligent_research_query(
            request,
            BackgroundTasks(),
            execution_service,
            tenant_context,
            **_forward_launch_kwargs(workflow_launch_service, idempotency_key),
        )
    except Exception as exc:
        raise_launch_http_error(
            exc, operation="intelligent_literature_query", log=logger
        )


@router.post("/methodology")
async def intelligent_methodology_query(
    query: str = Query(..., min_length=10, max_length=1950),
    research_type: str = Query("mixed", pattern="^(quantitative|qualitative|mixed)$"),
    domains: list[str] = Query(default=[]),
    execution_service: ApplicationResearchKernel | ResearchExecutionBackend = (
        _RESEARCH_KERNEL_DEPENDENCY
    ),
    authority_reference: ExecutionAuthorityReference | None = Body(
        default=None, embed=True
    ),
    tenant_context: TenantContext = Depends(get_tenant_context),
    workflow_launch_service: WorkflowLaunchService | None = (
        _WORKFLOW_LAUNCH_SERVICE_DEPENDENCY
    ),
    idempotency_key: str | None = _IDEMPOTENCY_KEY_HEADER,
) -> IntelligentQueryResponse:
    """
    Methodology-focused query through the shared launch and authority contract.
    """
    try:
        request = IntelligentQueryRequest(
            query=f"Methodology design: {query}",
            domains=domains,
            context={
                "research_type": research_type,
                "focus": "methodology",
            },
            routing_strategy=RoutingStrategy.BALANCED,
            quality_preference=None,
            cost_preference=None,
            user_id=None,
            session_id=None,
            authority_reference=authority_reference,
        )

        return await intelligent_research_query(
            request,
            BackgroundTasks(),
            execution_service,
            tenant_context,
            **_forward_launch_kwargs(workflow_launch_service, idempotency_key),
        )
    except Exception as exc:
        raise_launch_http_error(
            exc, operation="intelligent_methodology_query", log=logger
        )


@router.post("/comparison")
async def intelligent_comparison_query(
    query: str = Query(..., min_length=10, max_length=1950),
    comparison_focus: str = Query(
        "approaches", pattern="^(approaches|theories|methods|findings)$"
    ),
    domains: list[str] = Query(default=[]),
    execution_service: ApplicationResearchKernel | ResearchExecutionBackend = (
        _RESEARCH_KERNEL_DEPENDENCY
    ),
    authority_reference: ExecutionAuthorityReference | None = Body(
        default=None, embed=True
    ),
    tenant_context: TenantContext = Depends(get_tenant_context),
    workflow_launch_service: WorkflowLaunchService | None = (
        _WORKFLOW_LAUNCH_SERVICE_DEPENDENCY
    ),
    idempotency_key: str | None = _IDEMPOTENCY_KEY_HEADER,
) -> IntelligentQueryResponse:
    """
    Comparison-focused query through the shared launch and authority contract.
    """
    try:
        request = IntelligentQueryRequest(
            query=f"Compare {comparison_focus}: {query}",
            domains=domains,
            context={
                "comparison_focus": comparison_focus,
                "focus": "comparative_analysis",
            },
            routing_strategy=RoutingStrategy.QUALITY_FOCUSED,
            quality_preference=None,
            cost_preference=None,
            user_id=None,
            session_id=None,
            authority_reference=authority_reference,
        )

        return await intelligent_research_query(
            request,
            BackgroundTasks(),
            execution_service,
            tenant_context,
            **_forward_launch_kwargs(workflow_launch_service, idempotency_key),
        )
    except Exception as exc:
        raise_launch_http_error(
            exc, operation="intelligent_comparison_query", log=logger
        )


# System intelligence endpoints


@router.get("/routing/strategies")
async def get_available_routing_strategies() -> dict[str, Any]:
    """
    Get available routing strategies and their characteristics.

    Exposes MASR routing intelligence for user understanding and optimization.
    """
    strategies = {
        "speed_first": {
            "description": "Optimize for minimum latency",
            "use_cases": ["Quick queries", "Real-time interaction"],
            "trade_offs": "Lower quality for faster response",
            "typical_cost": "Low",
            "typical_quality": "Good",
        },
        "cost_efficient": {
            "description": "Optimize for minimum cost",
            "use_cases": ["Large-scale processing", "Budget-conscious research"],
            "trade_offs": "Potentially lower quality/speed for cost savings",
            "typical_cost": "Minimal",
            "typical_quality": "Good",
        },
        "quality_focused": {
            "description": "Optimize for maximum quality",
            "use_cases": ["Academic research", "Critical analysis"],
            "trade_offs": "Higher cost and time for best results",
            "typical_cost": "Higher",
            "typical_quality": "Excellent",
        },
        "balanced": {
            "description": "Balance quality, cost, and speed",
            "use_cases": ["General research", "Most common queries"],
            "trade_offs": "Optimal trade-off across all factors",
            "typical_cost": "Moderate",
            "typical_quality": "Very Good",
        },
        "adaptive": {
            "description": "Learn optimal strategy from usage patterns",
            "use_cases": ["Personalized research", "Learning systems"],
            "trade_offs": "Improves over time, may vary initially",
            "typical_cost": "Variable",
            "typical_quality": "Improving",
        },
    }

    return {
        "available_strategies": strategies,
        "default_strategy": "balanced",
        "recommendation": "Use 'adaptive' for personalized optimization, 'quality_focused' for academic work",
    }


@router.get("/routing/recommend")
async def get_routing_recommendation(
    query: str = Query(..., min_length=1),
    context: str = Query("", description="Optional JSON context string"),
    workflow_id: str | None = Query(
        default=None, description="Optional trusted workflow ID to preview"
    ),
    workflow_version: str | None = Query(
        default=None, description="Optional workflow version to preview"
    ),
    service: MASRRoutingService = Depends(get_masr_routing_service),
    workflow_launch_service: WorkflowLaunchService | None = (
        _WORKFLOW_LAUNCH_SERVICE_DEPENDENCY
    ),
    token: TokenPayload = Depends(get_current_token),
) -> dict[str, Any]:
    """
    Get an honest catalog-constrained routing preview without admission or provider calls.

    Cost estimates come strictly from pinned model catalog pricing and the planned
    worker/supervisor composition; unmeasured execution time and quality are ``null``;
    routing scores are explicitly labeled as heuristic scores.
    """
    try:
        parsed_context: dict[str, Any] = {}
        if context:
            try:
                loaded = json.loads(context)
            except json.JSONDecodeError as exc:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail={
                        "code": "INVALID_CONTEXT",
                        "message": "context must be valid JSON",
                    },
                ) from exc
            if not isinstance(loaded, dict):
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail={
                        "code": "INVALID_CONTEXT",
                        "message": "context must be a JSON object",
                    },
                )
            parsed_context = loaded

        parsed_context.pop("organization_id", None)
        preview_context = dict(parsed_context)
        if isinstance(token, TokenPayload) and token.organization_id is not None:
            preview_context["organization_id"] = token.organization_id

        resolved_workflow_id = (
            workflow_id
            if isinstance(workflow_id, str)
            else DEFAULT_RESEARCH_WORKFLOW_ID
        )
        resolved_workflow_version = (
            workflow_version if isinstance(workflow_version, str) else None
        )
        launch_service = _resolved_workflow_launch_service(
            workflow_launch_service
        ) or WorkflowLaunchService(get_workflow_catalog())

        preview_request = WorkflowLaunchRequest(
            workflow_id=resolved_workflow_id,
            workflow_version=resolved_workflow_version,
            objective=query,
            inputs=parsed_context,
        )
        hierarchical_optimizer = getattr(service, "cost_optimizer", None)

        primary_preview = await launch_service.preview(
            preview_request,
            masr_router=service.router,
            context=preview_context,
            hierarchical_optimizer=hierarchical_optimizer,
        )

        def _format_preview(item: Any) -> dict[str, Any]:
            return {
                "suggested_strategy": item.strategy,
                "collaboration_mode": item.collaboration_mode,
                "expected_agents": list(item.worker_types),
                "estimated_cost": item.estimated_cost,
                "cost_source": item.cost_source,
                "pricing_provenance": item.pricing_provenance,
                "cost_breakdown": item.cost_breakdown,
                "estimated_time_seconds": None,
                "estimated_quality": None,
                "heuristic_routing_score": item.heuristic_routing_score,
                "score_kind": item.score_kind,
            }

        primary = _format_preview(primary_preview)
        alternatives: dict[str, dict[str, Any]] = {}
        if primary_preview.eligible:
            for strategy in RoutingStrategy:
                if strategy.value == primary_preview.strategy:
                    continue
                alt_preview = await launch_service.preview(
                    preview_request,
                    masr_router=service.router,
                    context=preview_context,
                    strategy_override=strategy,
                    hierarchical_optimizer=hierarchical_optimizer,
                )
                alternatives[strategy.value] = _format_preview(alt_preview)

        return {
            "workflow_id": primary_preview.workflow_id,
            "workflow_version": primary_preview.workflow_version,
            "catalog_hash": primary_preview.catalog_hash,
            "eligible": primary_preview.eligible,
            "rejection_code": primary_preview.rejection_code,
            "query_analysis": {
                "complexity": primary_preview.complexity,
                "estimated_domains": list(primary_preview.domains),
                "heuristic_routing_score": primary_preview.heuristic_routing_score,
                "score_kind": primary_preview.score_kind,
            },
            "routing_recommendation": primary,
            "alternative_strategies": alternatives,
            "explanation": (
                f"Catalog preview for {primary_preview.workflow_id} "
                f"v{primary_preview.workflow_version} using {primary['suggested_strategy']} "
                f"strategy; cost derives from {primary_preview.cost_source}, and "
                "unmeasured time and quality are omitted."
                if primary_preview.eligible
                else (
                    f"Query is ineligible for {primary_preview.workflow_id} "
                    f"v{primary_preview.workflow_version}: "
                    f"{primary_preview.rejection_code}"
                )
            ),
        }

    except Exception as exc:
        raise_launch_http_error(exc, operation="get_routing_recommendation", log=logger)


__all__ = ["router"]
