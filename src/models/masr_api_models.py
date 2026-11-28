"""
MASR Dynamic Routing API Models

Request and response models for MASR routing intelligence endpoints.
Based on "MasRouter: Learning to Route LLMs" research patterns.
"""

from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from src.ai_brain.config.model_schemas import ModelTier
from src.ai_brain.router.query_analyzer import ComplexityLevel as QueryComplexity
from src.ai_brain.router.query_analyzer import QueryDomain
from src.ai_brain.router.routing_types import CollaborationMode, RoutingStrategy

# Request Models


class RoutingRequest(BaseModel):
    """Request for intelligent routing decision"""

    model_config = ConfigDict(use_enum_values=True)

    query: str = Field(description="The user query to route")
    context: dict[str, Any] | None = Field(
        default=None, description="Additional context for routing"
    )
    strategy: RoutingStrategy | None = Field(
        default=None, description="Override routing strategy"
    )
    max_cost: float | None = Field(default=None, description="Maximum cost constraint")
    min_quality: float | None = Field(
        default=None, description="Minimum quality requirement"
    )
    timeout_ms: int | None = Field(default=None, description="Timeout in milliseconds")


class CostEstimationRequest(BaseModel):
    """Request for cost estimation with breakdown"""

    model_config = ConfigDict(use_enum_values=True)

    query: str = Field(description="Query to estimate cost for")
    strategy: RoutingStrategy | None = Field(
        default=None, description="Routing strategy to use"
    )
    include_breakdown: bool = Field(
        default=True, description="Include detailed breakdown"
    )
    include_confidence: bool = Field(
        default=True, description="Include confidence intervals"
    )


class StrategyEvaluationRequest(BaseModel):
    """Request for strategy comparison and selection"""

    model_config = ConfigDict(use_enum_values=True)

    query: str = Field(description="Query to evaluate strategies for")
    strategies: list[RoutingStrategy] | None = Field(
        default=None, description="Strategies to evaluate (all if not specified)"
    )
    weights: dict[str, float] | None = Field(
        default=None, description="Custom weights for cost, quality, latency"
    )


class ComplexityAnalysisRequest(BaseModel):
    """Request for query complexity analysis"""

    query: str = Field(description="Query to analyze")
    include_features: bool = Field(
        default=True, description="Include feature breakdown"
    )
    include_recommendations: bool = Field(
        default=True, description="Include routing recommendations"
    )


class RoutingFeedback(BaseModel):
    """Feedback for routing decision learning"""

    routing_id: str = Field(description="ID of the routing decision")
    actual_cost: float = Field(description="Actual execution cost")
    actual_latency_ms: int = Field(description="Actual latency in milliseconds")
    quality_score: float = Field(ge=0, le=1, description="Quality score (0-1)")
    user_satisfaction: float | None = Field(
        default=None, ge=0, le=1, description="User satisfaction score (0-1)"
    )
    error_occurred: bool = Field(default=False, description="Whether an error occurred")
    error_message: str | None = Field(
        default=None, description="Error message if applicable"
    )


# Response Models


class ModelInfo(BaseModel):
    """Information about an available model"""

    model_config = ConfigDict(use_enum_values=True)

    provider: str = Field(description="Model provider (e.g., 'deepseek', 'llama')")
    model_id: str = Field(description="Model identifier")
    tier: ModelTier = Field(description="Model tier classification")
    cost_per_token: float = Field(description="Cost per token in USD")
    max_tokens: int = Field(description="Maximum context tokens")
    capabilities: list[str] = Field(description="Model capabilities")
    average_latency_ms: int = Field(description="Average latency in milliseconds")
    quality_score: float = Field(ge=0, le=1, description="Quality score (0-1)")


class SupervisorAllocation(BaseModel):
    """Supervisor allocation details"""

    supervisor_type: str = Field(description="Type of supervisor allocated")
    worker_count: int = Field(description="Number of workers allocated")
    refinement_rounds: int = Field(description="Number of refinement rounds")
    estimated_latency_ms: int = Field(description="Estimated execution time")


class CostBreakdown(BaseModel):
    """Detailed cost breakdown"""

    model_costs: float = Field(description="Cost for model inference")
    coordination_overhead: float = Field(description="Cost for coordination")
    memory_operations: float = Field(description="Cost for memory operations")
    total_cost: float = Field(description="Total estimated cost")
    supervisor_costs: float = Field(
        default=0.0, description="Supervisor instantiation and runtime costs"
    )
    communication_costs: float = Field(
        default=0.0, description="Inter-agent TalkHier communication costs"
    )
    confidence_interval: tuple[float, float] | None = Field(
        default=None, description="Heuristic range around estimated cost"
    )


class RoutingDecisionResponse(BaseModel):
    """Response with intelligent routing decision"""

    model_config = ConfigDict(use_enum_values=True)

    routing_id: str = Field(description="Unique routing decision ID")
    domain: QueryDomain = Field(description="Identified query domain")
    complexity: QueryComplexity = Field(description="Query complexity level")
    strategy: RoutingStrategy = Field(description="Selected routing strategy")
    collaboration_mode: CollaborationMode = Field(description="Collaboration mode")

    supervisor_allocations: list[SupervisorAllocation] = Field(
        description="Allocated supervisors and workers"
    )
    selected_models: list[ModelInfo] = Field(
        description="Selected models for execution"
    )

    estimated_cost: float | None = Field(
        default=None,
        description="Estimated total cost in USD from pinned catalog pricing",
    )
    estimated_latency_ms: int | None = Field(
        default=None,
        description="Measured latency in milliseconds, or null when unmeasured",
    )
    confidence_score: float = Field(
        ge=0,
        le=1,
        description="Heuristic routing score (0-1), not measured success probability",
    )

    reasoning: str = Field(description="Explanation of routing decision")
    alternatives: list[dict[str, Any]] | None = Field(
        default=None, description="Alternative routing options considered"
    )


class CostEstimationResponse(BaseModel):
    """Response with cost estimation and breakdown"""

    estimated_cost: float | None = Field(
        default=None,
        description="Total estimated cost in USD from pinned catalog pricing",
    )
    breakdown: CostBreakdown | None = Field(default=None, description="Cost breakdown")
    confidence_score: float = Field(
        ge=0, le=1, description="Heuristic routing score (0-1)"
    )
    cost_factors: dict[str, float] = Field(description="Individual cost factors")
    recommendations: list[str] = Field(description="Cost optimization recommendations")
    cost_source: str = Field(
        default="pinned_model_catalog",
        description="Provenance of the pricing estimate ('pinned_model_catalog' or 'unpriced')",
    )
    pricing_provenance: dict[str, Any] = Field(
        default_factory=dict,
        description="Pinned catalog model rate, digest, and planned topology counts",
    )
    score_kind: str = Field(
        default="heuristic",
        description="Identifies confidence_score as a heuristic score, not measured probability",
    )


class StrategyComparison(BaseModel):
    """Comparison of a routing strategy"""

    model_config = ConfigDict(use_enum_values=True)

    strategy: RoutingStrategy = Field(description="Routing strategy")
    estimated_cost: float | None = Field(
        default=None, description="Estimated cost from pinned model catalog"
    )
    estimated_quality: float | None = Field(
        default=None,
        ge=0,
        le=1,
        description="Measured quality (0-1), or null when unmeasured",
    )
    estimated_latency_ms: int | None = Field(
        default=None,
        description="Measured latency in ms, or null when unmeasured",
    )
    pros: list[str] = Field(description="Advantages of this strategy")
    cons: list[str] = Field(description="Disadvantages of this strategy")
    recommendation_score: float = Field(
        ge=0, le=1, description="Heuristic recommendation score (0-1)"
    )
    cost_source: str = Field(
        default="pinned_model_catalog",
        description="Pricing source ('pinned_model_catalog' or 'unpriced')",
    )
    pricing_provenance: dict[str, Any] = Field(
        default_factory=dict,
        description="Pinned catalog pricing metadata for this strategy",
    )
    score_kind: str = Field(
        default="heuristic",
        description="Identifies recommendation_score as a heuristic score",
    )


class StrategyEvaluationResponse(BaseModel):
    """Response with strategy evaluation results"""

    comparisons: list[StrategyComparison] = Field(description="Strategy comparisons")
    recommended_strategy: RoutingStrategy = Field(description="Recommended strategy")
    reasoning: str = Field(description="Reasoning for recommendation")
    trade_offs: dict[str, str] = Field(description="Key trade-offs to consider")


class ComplexityFeatures(BaseModel):
    """Features contributing to complexity"""

    query_length: int = Field(description="Query length in tokens")
    domain_count: int = Field(description="Number of domains involved")
    reasoning_depth: int = Field(description="Reasoning depth required (1-5)")
    data_requirements: list[str] = Field(description="Data requirements identified")
    coordination_needs: str = Field(description="Coordination requirements")
    uncertainty_level: float = Field(ge=0, le=1, description="Uncertainty level (0-1)")


class ComplexityAnalysisResponse(BaseModel):
    """Response with complexity analysis results"""

    model_config = ConfigDict(use_enum_values=True)

    complexity: QueryComplexity = Field(description="Overall complexity level")
    complexity_score: float = Field(ge=0, le=1, description="Complexity score (0-1)")
    features: ComplexityFeatures | None = Field(
        default=None, description="Detailed feature breakdown"
    )
    recommended_approach: str = Field(description="Recommended execution approach")
    routing_recommendations: list[str] = Field(description="Routing recommendations")


class AvailableStrategy(BaseModel):
    """Information about an available routing strategy"""

    model_config = ConfigDict(use_enum_values=True)

    strategy: RoutingStrategy = Field(description="Strategy identifier")
    name: str = Field(description="Human-readable name")
    description: str = Field(description="Strategy description")
    optimization_focus: str = Field(description="What this strategy optimizes for")
    use_cases: list[str] = Field(description="Recommended use cases")
    trade_offs: dict[str, str] = Field(description="Key trade-offs")


class RouterStatus(BaseModel):
    """MASR router health and performance status"""

    status: str = Field(description="Overall status (healthy/degraded/unhealthy)")
    uptime_seconds: int = Field(description="Router uptime in seconds")
    total_routes: int = Field(description="Total routing decisions made")
    average_latency_ms: float = Field(description="Average routing latency")
    success_rate: float = Field(ge=0, le=1, description="Routing success rate (0-1)")
    active_supervisors: int = Field(description="Currently active supervisors")

    performance_metrics: dict[str, dict[str, float]] = Field(
        description="Performance metrics by strategy"
    )
    model_availability: dict[str, bool | None] = Field(
        description="Model provider availability; null when configured but not probed"
    )
    learning_metrics: dict[str, Any] = Field(description="Learning system metrics")

    last_error: str | None = Field(default=None, description="Last error message")
    last_error_time: datetime | None = Field(
        default=None, description="Last error timestamp"
    )


# List Response Models


class StrategiesListResponse(BaseModel):
    """Response with available routing strategies"""

    strategies: list[AvailableStrategy] = Field(description="Available strategies")
    default_strategy: RoutingStrategy = Field(description="Default strategy")
    total_count: int = Field(description="Total number of strategies")


class ModelsListResponse(BaseModel):
    """Response with available models and tiers"""

    models: list[ModelInfo] = Field(description="Available models")
    tiers: dict[str, list[str]] = Field(description="Models grouped by tier")
    total_count: int = Field(description="Total number of models")
    providers: list[str] = Field(description="Available providers")


# Error Response


class MASRErrorResponse(BaseModel):
    """Error response from MASR router"""

    error: str = Field(description="Error message")
    error_code: str = Field(description="Error code")
    details: dict[str, Any] | None = Field(
        default=None, description="Additional error details"
    )
    suggestions: list[str] | None = Field(
        default=None, description="Suggestions to resolve"
    )
    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(UTC), description="Error timestamp"
    )
