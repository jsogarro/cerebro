"""
MASR Dynamic Routing API Routes

REST API endpoints for MASR routing intelligence, following
"MasRouter: Learning to Route LLMs" research patterns.
"""

import uuid
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Request, status
from structlog import get_logger

from src.api.services.masr_routing_service import MASRRoutingService
from src.auth.models import TokenPayload
from src.middleware.auth_middleware import get_current_token
from src.models.masr_api_models import (
    ComplexityAnalysisRequest,
    ComplexityAnalysisResponse,
    CostEstimationRequest,
    CostEstimationResponse,
    MASRErrorResponse,
    ModelsListResponse,
    RouterStatus,
    RoutingDecisionResponse,
    RoutingFeedback,
    RoutingRequest,
    StrategiesListResponse,
    StrategyEvaluationRequest,
    StrategyEvaluationResponse,
)

logger = get_logger()


def _masr_internal_error(
    exc: Exception,
    *,
    operation: str,
    error: str,
    error_code: str,
    suggestions: list[str],
) -> HTTPException:
    """Return a generic 500 MASR error with correlation ID and zero raw exception text."""
    correlation_id = uuid.uuid4().hex
    logger.error(
        "masr_api_error",
        operation=operation,
        error_code=error_code,
        correlation_id=correlation_id,
        error_type=type(exc).__name__,
        exc_info=exc,
    )
    return HTTPException(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        detail=MASRErrorResponse(
            error=error,
            error_code=error_code,
            details={"correlation_id": correlation_id},
            suggestions=suggestions,
        ).model_dump(mode="json"),
    )


router = APIRouter(
    prefix="/api/v1/masr",
    dependencies=[Depends(get_current_token)],
    tags=["MASR Routing Intelligence"],
    responses={
        404: {"description": "Not found"},
        500: {"description": "Internal server error"},
    },
)


def get_masr_routing_service(request: Request) -> MASRRoutingService:
    """Resolve the service built from the FastAPI-owned MASR runtime."""

    service = getattr(request.app.state, "masr_routing_service", None)
    if not isinstance(service, MASRRoutingService):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="MASR runtime is unavailable",
        )
    return service


MASRServiceDependency = Annotated[
    MASRRoutingService,
    Depends(get_masr_routing_service),
]


@router.post(
    "/route",
    response_model=RoutingDecisionResponse,
    summary="Get intelligent routing decision",
    description=(
        "Get an intelligent routing decision for a query based on MASR analysis. "
        "Returns optimal supervisor allocation, model selection, and cost estimation."
    ),
    responses={
        200: {
            "description": "Successful routing decision",
            "model": RoutingDecisionResponse,
        },
        400: {"description": "Invalid request", "model": MASRErrorResponse},
    },
)
async def get_routing_decision(
    request: RoutingRequest,
    routing_service: MASRServiceDependency,
    token: Annotated[TokenPayload, Depends(get_current_token)],
) -> RoutingDecisionResponse:
    """
    Get intelligent routing decision for a query.

    This endpoint analyzes the query complexity, selects the optimal routing strategy,
    allocates supervisors and workers, and provides cost/latency estimates.
    """
    try:
        return await routing_service.get_routing_decision(
            request, organization_id=token.organization_id
        )
    except HTTPException:
        raise
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=MASRErrorResponse(
                error=str(e),
                error_code="INVALID_REQUEST",
                details={"request": request.model_dump(mode="json")},
                suggestions=["Check query format", "Verify strategy is valid"],
            ).model_dump(mode="json"),
        ) from e
    except Exception as e:
        raise _masr_internal_error(
            e,
            operation="get_routing_decision",
            error="Internal routing error",
            error_code="ROUTING_ERROR",
            suggestions=["Retry request", "Contact support if issue persists"],
        ) from e


@router.post(
    "/estimate-cost",
    response_model=CostEstimationResponse,
    summary="Estimate execution cost",
    description=(
        "Estimate the cost of executing a query with detailed breakdown. "
        "Includes model costs, coordination overhead, and confidence intervals."
    ),
)
async def estimate_cost(
    request: CostEstimationRequest,
    routing_service: MASRServiceDependency,
    token: Annotated[TokenPayload, Depends(get_current_token)],
) -> CostEstimationResponse:
    """
    Estimate execution cost with breakdown.

    Provides detailed cost analysis including:
    - Model inference costs
    - Coordination overhead
    - Memory operations
    - Confidence intervals
    - Optimization recommendations
    """
    try:
        return await routing_service.estimate_cost(
            request, organization_id=token.organization_id
        )
    except HTTPException:
        raise
    except Exception as e:
        raise _masr_internal_error(
            e,
            operation="estimate_cost",
            error="Cost estimation failed",
            error_code="ESTIMATION_ERROR",
            suggestions=["Try simpler query", "Check strategy selection"],
        ) from e


@router.post(
    "/evaluate-strategies",
    response_model=StrategyEvaluationResponse,
    summary="Evaluate routing strategies",
    description=(
        "Compare multiple routing strategies for a query. "
        "Returns pros, cons, and recommendations for each strategy."
    ),
)
async def evaluate_strategies(
    request: StrategyEvaluationRequest,
    routing_service: MASRServiceDependency,
    token: Annotated[TokenPayload, Depends(get_current_token)],
) -> StrategyEvaluationResponse:
    """
    Evaluate and compare routing strategies.

    Compares strategies based on:
    - Cost efficiency
    - Output quality
    - Execution latency
    - Custom weight preferences
    """
    try:
        return await routing_service.evaluate_strategies(
            request, organization_id=token.organization_id
        )
    except HTTPException:
        raise
    except Exception as e:
        raise _masr_internal_error(
            e,
            operation="evaluate_strategies",
            error="Strategy evaluation failed",
            error_code="EVALUATION_ERROR",
            suggestions=["Reduce number of strategies", "Simplify query"],
        ) from e


@router.post(
    "/analyze-complexity",
    response_model=ComplexityAnalysisResponse,
    summary="Analyze query complexity",
    description=(
        "Analyze the complexity of a query with detailed feature breakdown. "
        "Provides routing recommendations based on complexity analysis."
    ),
)
async def analyze_complexity(
    request: ComplexityAnalysisRequest,
    routing_service: MASRServiceDependency,
    token: Annotated[TokenPayload, Depends(get_current_token)],
) -> ComplexityAnalysisResponse:
    """
    Analyze query complexity with features.

    Returns:
    - Complexity level and score
    - Feature breakdown (reasoning depth, data requirements, etc.)
    - Recommended execution approach
    - Routing recommendations
    """
    try:
        return await routing_service.analyze_complexity(
            request, organization_id=token.organization_id
        )
    except HTTPException:
        raise
    except Exception as e:
        raise _masr_internal_error(
            e,
            operation="analyze_complexity",
            error="Complexity analysis failed",
            error_code="ANALYSIS_ERROR",
            suggestions=["Simplify query", "Break into sub-queries"],
        ) from e


@router.get(
    "/strategies",
    response_model=StrategiesListResponse,
    summary="List available strategies",
    description="Get list of available routing strategies with their characteristics.",
)
async def get_strategies(
    routing_service: MASRServiceDependency,
) -> StrategiesListResponse:
    """
    Get available routing strategies.

    Returns information about each strategy including:
    - Optimization focus
    - Use cases
    - Trade-offs
    - Recommendations
    """
    try:
        return await routing_service.get_available_strategies()
    except HTTPException:
        raise
    except Exception as e:
        raise _masr_internal_error(
            e,
            operation="get_strategies",
            error="Failed to retrieve strategies",
            error_code="STRATEGY_LIST_ERROR",
            suggestions=["Retry request"],
        ) from e


@router.get(
    "/models",
    response_model=ModelsListResponse,
    summary="List available models",
    description="Get list of available models and their tier classifications.",
)
async def get_models(routing_service: MASRServiceDependency) -> ModelsListResponse:
    """
    Get available models and tiers.

    Returns:
    - Model specifications
    - Tier classifications
    - Provider information
    - Capabilities and costs
    """
    try:
        return await routing_service.get_available_models()
    except HTTPException:
        raise
    except Exception as e:
        raise _masr_internal_error(
            e,
            operation="get_models",
            error="Failed to retrieve models",
            error_code="MODEL_LIST_ERROR",
            suggestions=["Retry request"],
        ) from e


@router.post(
    "/feedback",
    response_model=dict[str, Any],
    summary="Submit labelled routing feedback",
    description=(
        "Store manual routing feedback as labelled evaluation data only. "
        "Submissions never update live routing weights or bandit state."
    ),
)
async def submit_feedback(
    feedback: RoutingFeedback,
    routing_service: MASRServiceDependency,
    token: Annotated[TokenPayload, Depends(get_current_token)],
) -> dict[str, Any]:
    """Store manual routing feedback as labelled data only (no live learning)."""
    try:
        return await routing_service.submit_feedback(
            feedback, organization_id=token.organization_id
        )
    except HTTPException:
        raise
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=MASRErrorResponse(
                error=str(e),
                error_code="INVALID_FEEDBACK",
                details={"feedback": feedback.model_dump(mode="json")},
                suggestions=["Verify routing_id exists", "Check feedback format"],
            ).model_dump(mode="json"),
        ) from e
    except Exception as e:
        raise _masr_internal_error(
            e,
            operation="submit_feedback",
            error="Feedback submission failed",
            error_code="FEEDBACK_ERROR",
            suggestions=["Retry submission"],
        ) from e


@router.get(
    "/status",
    response_model=RouterStatus,
    summary="Get router status",
    description=(
        "Get MASR router health and performance status. "
        "Includes metrics, model availability, and learning statistics."
    ),
)
async def get_status(routing_service: MASRServiceDependency) -> RouterStatus:
    """
    Get router health and performance.

    Returns:
    - Overall health status
    - Performance metrics by strategy
    - Model availability
    - Learning system metrics
    - Active supervisor count
    """
    try:
        return await routing_service.get_router_status()
    except HTTPException:
        raise
    except Exception as e:
        raise _masr_internal_error(
            e,
            operation="get_status",
            error="Failed to retrieve status",
            error_code="STATUS_ERROR",
            suggestions=["Check service health"],
        ) from e


# WebSocket endpoint for real-time routing updates (future enhancement)
# @router.websocket("/ws")
# async def websocket_endpoint(websocket: WebSocket):
#     """
#     WebSocket for real-time routing updates.
#
#     Future enhancement for:
#     - Live routing decisions
#     - Performance metrics streaming
#     - Learning updates
#     """
#     pass
