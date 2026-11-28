"""
MASR Routing Service Layer

Service layer for MASR routing intelligence, providing high-level
interfaces to the MASR router and supervisor bridge systems.
Based on "MasRouter: Learning to Route LLMs" research patterns.
"""

import uuid
from collections import OrderedDict, deque
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from structlog import get_logger

if TYPE_CHECKING:
    from src.ai_brain.config.integration_service import ConfigurationIntegrationService

from src.ai_brain.config.model_schemas import ModelTier, RoutingStrategy
from src.ai_brain.config.supervisor_config import SupervisorConfigurationManager
from src.ai_brain.integration.masr_supervisor_bridge import MASRSupervisorBridge
from src.ai_brain.learning.supervision_feedback import SupervisionFeedbackLearner
from src.ai_brain.router.hierarchical_cost_model import HierarchicalCostOptimizer
from src.ai_brain.router.masr import MASRouter, RoutingDecision
from src.ai_brain.router.query_analyzer import (
    ComplexityAnalysis,
    ComplexityLevel,
    QueryDomain,
)
from src.core.kernel import TypedRegistry
from src.core.provider_readiness import provider_readiness
from src.models.masr_api_models import (
    AvailableStrategy,
    ComplexityAnalysisRequest,
    ComplexityAnalysisResponse,
    ComplexityFeatures,
    CostBreakdown,
    CostEstimationRequest,
    CostEstimationResponse,
    ModelInfo,
    ModelsListResponse,
    RouterStatus,
    RoutingDecisionResponse,
    RoutingFeedback,
    RoutingRequest,
    StrategiesListResponse,
    StrategyComparison,
    StrategyEvaluationRequest,
    StrategyEvaluationResponse,
    SupervisorAllocation,
)
from src.utils.type_coercion import coerce_float

logger = get_logger()

_MAX_LABELLED_FEEDBACK = 1000
_MAX_ROUTING_HISTORY = 1000


@dataclass(frozen=True)
class LabelledRoutingFeedback:
    """Manual routing feedback retained as labelled offline evaluation data only."""

    routing_id: str
    organization_id: str | None
    collaboration_mode: str
    routing_strategy: str | None
    worker_count: int
    actual_cost: float
    actual_latency_ms: int
    quality_score: float
    user_satisfaction: float | None
    error_occurred: bool
    error_message: str | None
    recorded_at: datetime
    label_source: str = "manual"
    eligible_for_live_learning: bool = False


class MASRRoutingService:
    """
    High-level service for MASR routing intelligence.

    Provides REST API access to MASR router capabilities including:
    - Intelligent routing decisions
    - Cost estimation and optimization
    - Strategy evaluation and selection
    - Query complexity analysis
    - Learning and feedback integration
    """

    def __init__(
        self,
        router: MASRouter | None = None,
        component_registry: TypedRegistry | None = None,
        bridge: MASRSupervisorBridge | None = None,
        model_config_service: "ConfigurationIntegrationService | None" = None,
    ) -> None:
        """Initialize MASR routing service with all components"""
        from src.ai_brain.router.cost_optimizer import CostOptimizer
        from src.api.services.component_catalog import get_default_component_registry

        # Core routing components
        self.router = router or MASRouter()
        self.model_config_service = model_config_service
        self.component_registry = (
            component_registry
            if component_registry is not None
            else get_default_component_registry()
        )
        self._owns_bridge = bridge is None
        self.bridge = (
            MASRSupervisorBridge(component_registry=self.component_registry)
            if bridge is None
            else bridge
        )
        if self.bridge.component_registry is not self.component_registry:
            raise ValueError("MASR routing bridge registry mismatch")
        if self.bridge.translator.component_registry is not self.component_registry:
            raise ValueError("MASR routing translator registry mismatch")
        if self.bridge.resource_pool.component_registry is not self.component_registry:
            raise ValueError("MASR routing resource pool registry mismatch")
        base_cost_optimizer = CostOptimizer()
        self.cost_optimizer = HierarchicalCostOptimizer(
            base_cost_optimizer=base_cost_optimizer
        )
        self.config_manager = SupervisorConfigurationManager()
        self.feedback_learner = SupervisionFeedbackLearner()

        # Tracking and metrics
        self.routing_history: OrderedDict[str, RoutingDecision] = OrderedDict()
        self._routing_owners: dict[str, str | None] = {}
        self.labelled_feedback: deque[LabelledRoutingFeedback] = deque(
            maxlen=_MAX_LABELLED_FEEDBACK
        )
        self.performance_metrics: dict[str, dict[str, float]] = {
            strategy.value: {
                "total_requests": 0,
                "success_rate": 1.0,
                "average_cost": 0,
                "average_latency_ms": 0,
                "average_quality": 0.85,
            }
            for strategy in RoutingStrategy
        }

        # Service start time for uptime tracking
        self.start_time = datetime.now(UTC)
        self.closed = False

    async def close(self) -> None:
        """Release state owned by this application-local service."""

        if self.closed:
            return
        self.closed = True
        self.routing_history.clear()
        self._routing_owners.clear()
        self.labelled_feedback.clear()
        if self._owns_bridge:
            try:
                await self.bridge.cleanup()
            except Exception as exc:
                logger.warning(
                    "masr_routing_bridge_shutdown_failed",
                    error=type(exc).__name__,
                )

    def _record_routing_history(
        self,
        routing_id: str,
        decision: RoutingDecision,
        *,
        organization_id: str | None,
    ) -> None:
        self.routing_history[routing_id] = decision
        self._routing_owners[routing_id] = organization_id
        while len(self.routing_history) > _MAX_ROUTING_HISTORY:
            evicted_id, _ = self.routing_history.popitem(last=False)
            self._routing_owners.pop(evicted_id, None)

    async def get_routing_decision(
        self,
        request: RoutingRequest,
        *,
        organization_id: str | None = None,
    ) -> RoutingDecisionResponse:
        """
        Get intelligent routing decision for a query.

        Args:
            request: Routing request with query and constraints
            organization_id: Owning organization for tenant-scoped feedback lookup

        Returns:
            RoutingDecisionResponse with routing decision and allocations
        """
        try:
            route_context = {
                k: v
                for k, v in (request.context or {}).items()
                if k != "organization_id"
            }
            if organization_id is not None:
                route_context["organization_id"] = organization_id
            decision = await self.router.route(
                request.query,
                context=route_context or None,
                strategy=request.strategy,
            )

            # Generate unique routing ID
            routing_id = str(uuid.uuid4())

            # Store for bounded tenant-scoped feedback tracking
            self._record_routing_history(
                routing_id, decision, organization_id=organization_id
            )

            supervisor_allocations = []
            if hasattr(decision.agent_allocation, "supervisors"):
                for supervisor in decision.agent_allocation.supervisors:
                    allocation = SupervisorAllocation(
                        supervisor_type=supervisor.get("type", "research"),
                        worker_count=supervisor.get("worker_count", 3),
                        refinement_rounds=supervisor.get("refinement_rounds", 1),
                        estimated_latency_ms=supervisor.get(
                            "estimated_latency_ms", 1000
                        ),
                    )
                    supervisor_allocations.append(allocation)

            # Get selected models info. The chosen tier lives on the optimization
            # result's ``primary_model`` (a cost-optimizer ModelTier); there is no
            # ``model_tier`` attribute, so the previous ``hasattr`` check always
            # failed and every response defaulted to STANDARD. Map the primary
            # model's tier to the service-level ModelTier by value.
            model_tier = ModelTier.STANDARD
            primary_model = getattr(decision.optimization_result, "primary_model", None)
            raw_tier = getattr(primary_model, "tier", None)
            if raw_tier is not None:
                try:
                    model_tier = ModelTier(raw_tier.value)
                except ValueError:
                    model_tier = ModelTier.STANDARD
            selected_models = self._get_model_info(model_tier)

            confidence_score = decision.confidence_score

            # Extract complexity from complexity_analysis
            complexity = (
                decision.complexity_analysis.level
                if hasattr(decision.complexity_analysis, "level")
                else None
            )
            if complexity is None:
                from src.ai_brain.router.query_analyzer import ComplexityLevel

                complexity = ComplexityLevel.MODERATE

            # Extract domain. ``domains`` may be empty if the analyzer did not
            # surface a primary domain; fall back to GENERAL so the response
            # type (``QueryDomain``, not ``QueryDomain | None``) is satisfied.
            domains = (
                decision.complexity_analysis.domains
                if hasattr(decision.complexity_analysis, "domains")
                else []
            )
            domain = domains[0] if domains else QueryDomain.GENERAL

            from src.api.services.workflow_launch_service import (
                compute_hierarchical_catalog_cost,
            )

            cost_result = compute_hierarchical_catalog_cost(
                decision,
                hierarchical_optimizer=self.cost_optimizer,
            )

            response = RoutingDecisionResponse(
                routing_id=routing_id,
                domain=domain,
                complexity=complexity,
                strategy=decision.routing_strategy,
                collaboration_mode=decision.collaboration_mode,
                supervisor_allocations=supervisor_allocations,
                selected_models=selected_models,
                estimated_cost=cost_result.estimated_cost,
                estimated_latency_ms=None,
                confidence_score=confidence_score,
                reasoning=self._generate_reasoning(decision),
                alternatives=self._get_alternatives(decision),
            )

            strategy_val = decision.routing_strategy
            self._update_metrics(strategy_val, success=True)

            return response

        except Exception as e:
            if request.strategy:
                self._update_metrics(request.strategy, success=False)
            raise e

    async def estimate_cost(
        self,
        request: CostEstimationRequest,
        *,
        organization_id: str | None = None,
    ) -> CostEstimationResponse:
        """
        Estimate cost for query execution using the hierarchical cost model and
        pinned model catalog pricing (G16). No provider calls are made.
        """
        from src.ai_brain.router.routing_types import RoutingExecutionPolicy
        from src.api.services.workflow_launch_service import (
            compute_hierarchical_catalog_cost,
        )

        route_context = (
            {"organization_id": organization_id}
            if organization_id is not None
            else None
        )
        decision = await self.router.route(
            request.query,
            context=route_context,
            strategy=request.strategy,
            execution_policy=RoutingExecutionPolicy.fixture(),
        )

        cost_result = compute_hierarchical_catalog_cost(
            decision,
            hierarchical_optimizer=self.cost_optimizer,
        )

        breakdown = None
        if request.include_breakdown and cost_result.estimated_cost is not None:
            variance = cost_result.cost_variance or 0.0
            ci = (
                (
                    max(0.0, round(cost_result.estimated_cost - variance, 8)),
                    round(cost_result.estimated_cost + variance, 8),
                )
                if request.include_confidence
                else None
            )
            breakdown = CostBreakdown(
                model_costs=cost_result.model_costs or 0.0,
                coordination_overhead=cost_result.coordination_overhead or 0.0,
                memory_operations=0.0,
                supervisor_costs=cost_result.supervisor_costs or 0.0,
                communication_costs=cost_result.communication_costs or 0.0,
                total_cost=cost_result.estimated_cost,
                confidence_interval=ci,
            )

        # Generate recommendations
        recommendations = self._generate_cost_recommendations(decision)

        # Extract complexity & actual model tier from primary_model
        complexity_value = (
            decision.complexity_analysis.level.value
            if hasattr(decision.complexity_analysis, "level")
            else "moderate"
        )
        model_tier = ModelTier.STANDARD
        primary_model = getattr(decision.optimization_result, "primary_model", None)
        raw_tier = getattr(primary_model, "tier", None)
        if raw_tier is not None:
            try:
                model_tier = ModelTier(raw_tier.value)
            except ValueError:
                model_tier = ModelTier.STANDARD

        model_tier_map = {
            ModelTier.BASIC: 1.0,
            ModelTier.STANDARD: 2.0,
            ModelTier.SPECIALIZED: 3.0,
            ModelTier.PREMIUM: 4.0,
        }
        return CostEstimationResponse(
            estimated_cost=cost_result.estimated_cost,
            breakdown=breakdown,
            confidence_score=decision.confidence_score,
            cost_factors={
                "query_complexity": coerce_float(
                    complexity_value, 0.5, min_val=0.0, max_val=1.0
                ),
                "model_tier": float(model_tier_map.get(model_tier, 2.0)),
                "supervisor_count": float(cost_result.supervisor_count),
                "total_workers": float(cost_result.worker_count),
                "refinement_rounds": float(cost_result.refinement_rounds),
            },
            recommendations=recommendations,
            cost_source=cost_result.cost_source,
            pricing_provenance=cost_result.pricing_provenance,
            score_kind="heuristic",
        )

    async def evaluate_strategies(
        self,
        request: StrategyEvaluationRequest,
        *,
        organization_id: str | None = None,
    ) -> StrategyEvaluationResponse:
        """
        Evaluate and compare routing strategies without making provider calls.

        Cost comes from pinned model catalog pricing and the hierarchical cost
        model; unmeasured quality and latency are reported as ``None``.
        """
        from src.ai_brain.router.routing_types import RoutingExecutionPolicy
        from src.api.services.workflow_launch_service import (
            compute_hierarchical_catalog_cost,
        )

        # Determine strategies to evaluate (normalize string values from use_enum_values)
        strategies = [
            RoutingStrategy(s) for s in (request.strategies or list(RoutingStrategy))
        ]

        # Evaluate each strategy
        comparisons = []
        best_strategy = None
        best_score = -1.0
        route_context = (
            {"organization_id": organization_id}
            if organization_id is not None
            else None
        )

        for strategy in strategies:
            decision = await self.router.route(
                request.query,
                context=route_context,
                strategy=strategy,
                execution_policy=RoutingExecutionPolicy.fixture(),
            )
            cost_result = compute_hierarchical_catalog_cost(
                decision,
                hierarchical_optimizer=self.cost_optimizer,
            )
            cost = cost_result.estimated_cost
            weights = request.weights or {"cost": 0.5, "heuristic": 0.5}
            cost_weight = float(weights.get("cost", 0.5))
            heuristic_weight = float(
                weights.get("heuristic", weights.get("quality", 0.5))
            )
            total_weight = cost_weight + heuristic_weight
            cost_score = (1.0 / (1.0 + cost)) if cost is not None else 0.0
            heuristic_score = max(0.0, min(1.0, float(decision.confidence_score)))
            recommendation_score = (
                (cost_weight * cost_score + heuristic_weight * heuristic_score)
                / total_weight
                if total_weight > 0
                else heuristic_score
            )
            recommendation_score = max(0.0, min(1.0, recommendation_score))

            if recommendation_score > best_score:
                best_score = recommendation_score
                best_strategy = strategy

            comparison = StrategyComparison(
                strategy=strategy,
                estimated_cost=cost,
                estimated_quality=None,
                estimated_latency_ms=None,
                pros=self._get_strategy_pros(strategy),
                cons=self._get_strategy_cons(strategy),
                recommendation_score=recommendation_score,
                cost_source=cost_result.cost_source,
                pricing_provenance=cost_result.pricing_provenance,
                score_kind="heuristic",
            )
            comparisons.append(comparison)

        if best_strategy is None:
            best_strategy = RoutingStrategy.BALANCED

        return StrategyEvaluationResponse(
            comparisons=comparisons,
            recommended_strategy=best_strategy,
            reasoning=self._generate_strategy_reasoning(best_strategy, comparisons),
            trade_offs=self._get_trade_offs(best_strategy),
        )

    async def analyze_complexity(
        self,
        request: ComplexityAnalysisRequest,
        *,
        organization_id: str | None = None,
    ) -> ComplexityAnalysisResponse:
        """
        Analyze query complexity with feature breakdown.

        Args:
            request: Complexity analysis request

        Returns:
            ComplexityAnalysisResponse with detailed analysis
        """
        route_context = (
            {"organization_id": organization_id}
            if organization_id is not None
            else None
        )
        decision = await self.router.route(request.query, context=route_context)

        analysis = decision.complexity_analysis

        complexity_score = self._calculate_complexity_score(analysis)

        features = None
        if request.include_features:
            domains = analysis.domains if hasattr(analysis, "domains") else []
            uncertainty = (
                analysis.uncertainty_level
                if hasattr(analysis, "uncertainty_level")
                else 0.5
            )
            features = ComplexityFeatures(
                query_length=len(request.query.split()),
                domain_count=len(domains),
                reasoning_depth=self._estimate_reasoning_depth(analysis),
                data_requirements=self._identify_data_requirements(request.query),
                coordination_needs=self._identify_coordination_needs(analysis),
                uncertainty_level=uncertainty,
            )

        # Generate recommendations
        routing_recommendations = []
        if request.include_recommendations:
            routing_recommendations = self._generate_routing_recommendations(analysis)

        # Extract complexity level
        complexity_level = analysis.level if hasattr(analysis, "level") else None
        if complexity_level is None:
            from src.ai_brain.router.query_analyzer import ComplexityLevel

            complexity_level = ComplexityLevel.MODERATE

        return ComplexityAnalysisResponse(
            complexity=complexity_level,
            complexity_score=complexity_score,
            features=features,
            recommended_approach=self._recommend_approach(analysis),
            routing_recommendations=routing_recommendations,
        )

    def get_labelled_feedback(self) -> list[LabelledRoutingFeedback]:
        """Return retained labelled feedback records for offline evaluation."""
        return list(self.labelled_feedback)

    async def submit_feedback(
        self,
        feedback: RoutingFeedback,
        *,
        organization_id: str | None = None,
    ) -> dict[str, Any]:
        """Store manual feedback as labelled evaluation data only (no live learning)."""
        if (
            feedback.routing_id not in self.routing_history
            or self._routing_owners.get(feedback.routing_id) != organization_id
        ):
            raise ValueError(f"Unknown routing ID: {feedback.routing_id}")

        original_decision = self.routing_history[feedback.routing_id]
        raw_mode = getattr(original_decision, "collaboration_mode", None)
        mode_value = str(getattr(raw_mode, "value", raw_mode))
        raw_strategy = getattr(original_decision, "routing_strategy", None)
        strategy_value = (
            None
            if raw_strategy is None
            else str(getattr(raw_strategy, "value", raw_strategy))
        )
        allocation = getattr(original_decision, "agent_allocation", None)
        worker_count = getattr(allocation, "worker_count", 1)

        # Manual submissions carry no proof of executed allocation or evaluator
        # verdict, so retain them as labelled data only and never feed live learning.
        self.labelled_feedback.append(
            LabelledRoutingFeedback(
                routing_id=feedback.routing_id,
                organization_id=organization_id,
                collaboration_mode=mode_value,
                routing_strategy=strategy_value,
                worker_count=int(worker_count),
                actual_cost=feedback.actual_cost,
                actual_latency_ms=feedback.actual_latency_ms,
                quality_score=feedback.quality_score,
                user_satisfaction=feedback.user_satisfaction,
                error_occurred=feedback.error_occurred,
                error_message=feedback.error_message,
                recorded_at=datetime.now(UTC),
            )
        )

        return {
            "status": "accepted",
            "routing_id": feedback.routing_id,
            "feedback_processed": True,
            "learning_updated": False,
            "recorded": False,
            "eligible": False,
            "duplicate": False,
            "source": "manual",
            "reason": "manual_feedback_has_no_executed_allocation_or_evaluator_proof",
        }

    async def get_available_strategies(self) -> StrategiesListResponse:
        """
        Get list of available routing strategies.

        Returns:
            StrategiesListResponse with strategy details
        """
        strategies = []

        for strategy in RoutingStrategy:
            available_strategy = AvailableStrategy(
                strategy=strategy,
                name=strategy.value.replace("_", " ").title(),
                description=self._get_strategy_description(strategy),
                optimization_focus=self._get_optimization_focus(strategy),
                use_cases=self._get_strategy_use_cases(strategy),
                trade_offs=self._get_trade_offs(strategy),
            )
            strategies.append(available_strategy)

        return StrategiesListResponse(
            strategies=strategies,
            default_strategy=RoutingStrategy.BALANCED,
            total_count=len(strategies),
        )

    async def get_available_models(self) -> ModelsListResponse:
        """
        Get list of available models and tiers.

        Returns:
            ModelsListResponse with model information
        """
        models = []
        tiers: dict[str, list[str]] = {}

        model_configs = self._get_model_configurations()

        for config in model_configs:
            model_info = ModelInfo(
                provider=config["provider"],
                model_id=config["model_id"],
                tier=config["tier"],
                cost_per_token=config["cost_per_token"],
                max_tokens=config["max_tokens"],
                capabilities=config["capabilities"],
                average_latency_ms=config["average_latency_ms"],
                quality_score=config["quality_score"],
            )
            models.append(model_info)

            # Group by tier
            tier_name = config["tier"].value
            if tier_name not in tiers:
                tiers[tier_name] = []
            tiers[tier_name].append(config["model_id"])

        return ModelsListResponse(
            models=models,
            tiers=tiers,
            total_count=len(models),
            providers=list({m.provider for m in models}),
        )

    async def get_router_status(self) -> RouterStatus:
        """
        Get MASR router health and performance status.

        Returns:
            RouterStatus with health and metrics
        """
        uptime = (datetime.now(UTC) - self.start_time).total_seconds()

        _total_routes = sum(
            m["total_requests"] for m in self.performance_metrics.values()
        )

        latencies = [
            m["average_latency_ms"]
            for m in self.performance_metrics.values()
            if m["total_requests"] > 0
        ]
        avg_latency = sum(latencies) / len(latencies) if latencies else 0

        success_rates = [
            m["success_rate"]
            for m in self.performance_metrics.values()
            if m["total_requests"] > 0
        ]
        avg_success_rate = (
            sum(success_rates) / len(success_rates) if success_rates else 1.0
        )

        active_supervisors = getattr(self.bridge, "active_supervisor_count", 0)

        model_availability = self._check_model_availability()

        total_routes_int = int(
            sum(m["total_requests"] for m in self.performance_metrics.values())
        )

        # Determine overall status
        if avg_success_rate < 0.8 or all(
            v is False for v in model_availability.values()
        ):
            status = "degraded"
        else:
            status = "healthy"

        learning_metrics = await self.router.get_adaptive_status()

        return RouterStatus(
            status=status,
            uptime_seconds=int(uptime),
            total_routes=total_routes_int,
            average_latency_ms=avg_latency,
            success_rate=avg_success_rate,
            active_supervisors=active_supervisors,
            performance_metrics={
                strategy: {
                    "requests": int(metrics["total_requests"]),
                    "success_rate": float(metrics["success_rate"]),
                    "avg_cost": float(metrics["average_cost"]),
                    "avg_latency_ms": float(metrics["average_latency_ms"]),
                    "avg_quality": float(metrics["average_quality"]),
                }
                for strategy, metrics in self.performance_metrics.items()
            },
            model_availability=model_availability,
            learning_metrics=learning_metrics,
            last_error=None,
            last_error_time=None,
        )

    def _get_model_info(self, tier: ModelTier) -> list[ModelInfo]:
        """Get model information for a tier"""
        configs = self._get_model_configurations()
        return [ModelInfo(**config) for config in configs if config["tier"] == tier]

    def _calculate_confidence(self, decision: RoutingDecision) -> float:
        """Calculate routing confidence score"""
        return decision.confidence_score

    def _generate_reasoning(self, decision: RoutingDecision) -> str:
        """Generate reasoning explanation for routing decision"""
        complexity = (
            decision.complexity_analysis.level
            if hasattr(decision.complexity_analysis, "level")
            else "moderate"
        )
        complexity_value = (
            complexity.value if hasattr(complexity, "value") else str(complexity)
        )
        domains = (
            decision.complexity_analysis.domains
            if hasattr(decision.complexity_analysis, "domains")
            else []
        )
        domain_str = (
            domains[0].value if domains and hasattr(domains[0], "value") else "general"
        )
        strategy = decision.routing_strategy
        strategy_value = strategy.value if hasattr(strategy, "value") else str(strategy)

        reasoning = f"Query analyzed as {complexity_value} complexity "
        reasoning += f"in {domain_str} domain. "
        reasoning += f"Selected {strategy_value} strategy "
        reasoning += f"optimizing for {self._get_optimization_focus(strategy)}. "
        worker_count = (
            decision.agent_allocation.worker_count
            if hasattr(decision.agent_allocation, "worker_count")
            else 1
        )
        reasoning += f"Allocated {worker_count} worker(s) "
        reasoning += f"with {decision.collaboration_mode.value} collaboration mode."
        return reasoning

    def _get_alternatives(
        self, decision: RoutingDecision
    ) -> list[dict[str, Any]] | None:
        """Get alternative routing strategies not selected (unmeasured unless evaluated)."""
        alternatives = []

        current_strategy = decision.routing_strategy

        for strategy in RoutingStrategy:
            if strategy != current_strategy:
                alternatives.append(
                    {
                        "strategy": strategy.value,
                        "estimated_cost": None,
                        "estimated_latency": None,
                        "cost_source": "not_evaluated",
                        "reason_not_selected": self._get_rejection_reason(
                            strategy, current_strategy
                        ),
                    }
                )

        return alternatives[:3]

    def _update_metrics(self, strategy: RoutingStrategy, success: bool) -> None:
        """Update performance metrics for a strategy"""
        metrics = self.performance_metrics[strategy.value]
        metrics["total_requests"] += 1

        if success:
            alpha = 0.1
            metrics["success_rate"] = (
                alpha * 1.0 + (1 - alpha) * metrics["success_rate"]
            )
        else:
            metrics["success_rate"] = 0.1 * 0.0 + 0.9 * metrics["success_rate"]

    def _update_performance_from_feedback(
        self, strategy: RoutingStrategy, feedback: RoutingFeedback
    ) -> None:
        """Update performance metrics from feedback"""
        metrics = self.performance_metrics[strategy.value]

        alpha = 0.1
        metrics["average_cost"] = (
            alpha * feedback.actual_cost + (1 - alpha) * metrics["average_cost"]
        )
        metrics["average_latency_ms"] = (
            alpha * feedback.actual_latency_ms
            + (1 - alpha) * metrics["average_latency_ms"]
        )
        metrics["average_quality"] = (
            alpha * feedback.quality_score + (1 - alpha) * metrics["average_quality"]
        )

    def _get_model_configurations(self) -> list[dict[str, Any]]:
        get_snapshot = getattr(self.router, "get_catalog_snapshot", None)
        if callable(get_snapshot):
            snapshot = get_snapshot()
            models = getattr(snapshot, "models", None)
            if models:
                configs: list[dict[str, Any]] = []
                for spec in models.values():
                    try:
                        tier = ModelTier(spec.tier.value)
                    except ValueError:
                        tier = ModelTier.STANDARD
                    caps = (
                        list(spec.capabilities)
                        if spec.capabilities
                        else list(spec.strengths)
                    )
                    configs.append(
                        {
                            "provider": spec.provider,
                            "model_id": spec.name,
                            "tier": tier,
                            "cost_per_token": spec.cost_per_1k_tokens,
                            "max_tokens": spec.context_window,
                            "capabilities": caps,
                            "average_latency_ms": spec.avg_latency_ms,
                            "quality_score": spec.quality_score,
                        }
                    )
                if configs:
                    return configs

        fallback_configs: list[dict[str, Any]] = [
            {
                "provider": "deepseek",
                "model_id": "deepseek-v3",
                "tier": ModelTier.PREMIUM,
                "cost_per_token": 0.002,
                "max_tokens": 128000,
                "capabilities": ["reasoning", "code", "analysis"],
                "average_latency_ms": 500,
                "quality_score": 0.95,
            },
            {
                "provider": "llama",
                "model_id": "llama3.3:70b",
                "tier": ModelTier.STANDARD,
                "cost_per_token": 0.001,
                "max_tokens": 8192,
                "capabilities": ["general", "conversation"],
                "average_latency_ms": 300,
                "quality_score": 0.85,
            },
            {
                "provider": "gemini",
                "model_id": "gemini-pro",
                "tier": ModelTier.STANDARD,
                "cost_per_token": 0.0015,
                "max_tokens": 32000,
                "capabilities": ["multimodal", "analysis"],
                "average_latency_ms": 400,
                "quality_score": 0.90,
            },
        ]
        return fallback_configs

    def _generate_cost_recommendations(self, decision: RoutingDecision) -> list[str]:
        """Generate cost optimization recommendations"""
        recommendations = []

        if decision.estimated_cost > 0.5:
            recommendations.append(
                "Consider using cost_efficient strategy for similar queries"
            )

        complexity = (
            decision.complexity_analysis.level
            if hasattr(decision.complexity_analysis, "level")
            else None
        )
        if complexity == ComplexityLevel.SIMPLE:
            recommendations.append(
                "Simple queries can use budget tier models effectively"
            )

        worker_count = (
            decision.agent_allocation.worker_count
            if hasattr(decision.agent_allocation, "worker_count")
            else 1
        )
        if worker_count > 2:
            recommendations.append(
                "Multiple supervisors increase coordination overhead"
            )

        return recommendations

    def _estimate_quality(
        self, strategy: RoutingStrategy, analysis: ComplexityAnalysis
    ) -> float:
        """Estimate quality for a strategy"""
        base_quality = {
            RoutingStrategy.COST_EFFICIENT: 0.75,
            RoutingStrategy.QUALITY_FOCUSED: 0.95,
            RoutingStrategy.BALANCED: 0.85,
            RoutingStrategy.SPEED_FIRST: 0.80,
        }.get(strategy, 0.85)

        # Adjust for complexity
        if hasattr(analysis, "level") and analysis.level == ComplexityLevel.COMPLEX:
            base_quality *= 0.9

        return min(base_quality, 1.0)

    def _get_strategy_pros(self, strategy: RoutingStrategy) -> list[str]:
        """Get advantages of a strategy"""
        pros_map = {
            RoutingStrategy.COST_EFFICIENT: [
                "Lowest cost per query",
                "Efficient resource utilization",
                "Good for high-volume queries",
            ],
            RoutingStrategy.QUALITY_FOCUSED: [
                "Highest output quality",
                "Best for critical tasks",
                "Multiple refinement rounds",
            ],
            RoutingStrategy.BALANCED: [
                "Good cost-quality trade-off",
                "Versatile for most queries",
                "Adaptive to complexity",
            ],
            RoutingStrategy.SPEED_FIRST: [
                "Fastest response time",
                "Minimal coordination overhead",
                "Best for real-time needs",
            ],
        }
        return pros_map.get(strategy, [])

    def _get_strategy_cons(self, strategy: RoutingStrategy) -> list[str]:
        """Get disadvantages of a strategy"""
        cons_map = {
            RoutingStrategy.COST_EFFICIENT: [
                "May sacrifice quality",
                "Limited refinement",
                "Not ideal for complex tasks",
            ],
            RoutingStrategy.QUALITY_FOCUSED: [
                "Higher cost per query",
                "Longer execution time",
                "May be overkill for simple tasks",
            ],
            RoutingStrategy.BALANCED: [
                "Not optimal for any single metric",
                "May need tuning for specific use cases",
            ],
            RoutingStrategy.SPEED_FIRST: [
                "Higher cost for speed",
                "May sacrifice depth of analysis",
                "Limited collaboration",
            ],
        }
        return cons_map.get(strategy, [])

    def _get_strategy_description(self, strategy: RoutingStrategy) -> str:
        descriptions = {
            RoutingStrategy.COST_EFFICIENT: "Minimizes cost while maintaining acceptable quality",
            RoutingStrategy.QUALITY_FOCUSED: "Maximizes output quality regardless of cost",
            RoutingStrategy.BALANCED: "Balances cost, quality, and speed",
            RoutingStrategy.SPEED_FIRST: "Minimizes latency for real-time responses",
        }
        return descriptions.get(strategy, "")

    def _get_optimization_focus(self, strategy: RoutingStrategy) -> str:
        """Get what a strategy optimizes for"""
        focus_map = {
            RoutingStrategy.COST_EFFICIENT: "cost reduction",
            RoutingStrategy.QUALITY_FOCUSED: "output quality",
            RoutingStrategy.BALANCED: "overall efficiency",
            RoutingStrategy.SPEED_FIRST: "response time",
        }
        return focus_map.get(strategy, "balanced performance")

    def _get_strategy_use_cases(self, strategy: RoutingStrategy) -> list[str]:
        """Get recommended use cases for a strategy"""
        use_cases = {
            RoutingStrategy.COST_EFFICIENT: [
                "High-volume batch processing",
                "Non-critical queries",
                "Budget-constrained operations",
            ],
            RoutingStrategy.QUALITY_FOCUSED: [
                "Research and analysis",
                "Critical decision support",
                "Publication-quality content",
            ],
            RoutingStrategy.BALANCED: [
                "General purpose queries",
                "Mixed workloads",
                "Default production use",
            ],
            RoutingStrategy.SPEED_FIRST: [
                "Real-time interactions",
                "User-facing applications",
                "Time-critical operations",
            ],
        }
        return use_cases.get(strategy, [])

    def _get_trade_offs(self, strategy: RoutingStrategy) -> dict[str, str]:
        """Get key trade-offs for a strategy"""
        trade_offs = {
            RoutingStrategy.COST_EFFICIENT: {
                "benefit": "60% cost reduction",
                "trade_off": "15-20% quality reduction",
            },
            RoutingStrategy.QUALITY_FOCUSED: {
                "benefit": "95%+ quality score",
                "trade_off": "2-3x higher cost",
            },
            RoutingStrategy.BALANCED: {
                "benefit": "Good all-around performance",
                "trade_off": "Not optimal for specific needs",
            },
            RoutingStrategy.SPEED_FIRST: {
                "benefit": "<1s response time",
                "trade_off": "Higher cost and reduced depth",
            },
        }
        return trade_offs.get(strategy, {})

    def _generate_strategy_reasoning(
        self, strategy: RoutingStrategy, comparisons: list[StrategyComparison]
    ) -> str:
        """Generate reasoning for strategy recommendation"""
        reasoning = f"{strategy.value} strategy is recommended because it "
        reasoning += f"optimizes for {self._get_optimization_focus(strategy)}. "

        best_comp = max(comparisons, key=lambda c: c.recommendation_score)
        reasoning += f"It scores {best_comp.recommendation_score:.2f} based on "
        reasoning += "weighted evaluation of cost, quality, and latency factors."

        return reasoning

    def _calculate_complexity_score(self, analysis: Any) -> float:
        """Calculate normalized complexity score"""
        if hasattr(analysis, "score"):
            return float(analysis.score)
        return 0.5

    def _estimate_reasoning_depth(self, analysis: Any) -> int:
        """Estimate reasoning depth required"""
        if hasattr(analysis, "level"):
            level = analysis.level
            if level == ComplexityLevel.SIMPLE:
                return 1
            elif level == ComplexityLevel.MODERATE:
                return 2
            elif level == ComplexityLevel.COMPLEX:
                return 3
        return 2

    def _identify_data_requirements(self, query: str) -> list[str]:
        """Identify data requirements from query"""
        requirements = []

        keywords = {
            "research": "Academic literature access",
            "analyze": "Data analysis capabilities",
            "compare": "Comparative data sets",
            "statistics": "Statistical data access",
            "visualize": "Visualization capabilities",
        }

        query_lower = query.lower()
        for keyword, requirement in keywords.items():
            if keyword in query_lower:
                requirements.append(requirement)

        return requirements or ["General knowledge base"]

    def _identify_coordination_needs(self, analysis: Any) -> str:
        """Identify coordination requirements"""
        if hasattr(analysis, "level"):
            level = analysis.level
            if level == ComplexityLevel.SIMPLE:
                return "Minimal coordination - single agent sufficient"
            elif level == ComplexityLevel.MODERATE:
                return "Moderate coordination - 2-3 agents working sequentially"
            elif level == ComplexityLevel.COMPLEX:
                return "High coordination - multiple agents with refinement"
            else:
                return "Extensive coordination - multi-supervisor orchestration"
        return "Moderate coordination - 2-3 agents working sequentially"

    def _recommend_approach(self, analysis: Any) -> str:
        """Recommend execution approach based on analysis"""
        if hasattr(analysis, "level"):
            level = analysis.level
            if level == ComplexityLevel.SIMPLE:
                return "Direct single-agent execution with minimal overhead"
            elif level == ComplexityLevel.MODERATE:
                return "Chain-of-Agents pattern with sequential coordination"
            elif level == ComplexityLevel.COMPLEX:
                return "Hierarchical supervision with multiple refinement rounds"
            else:
                return "Multi-supervisor orchestration with cross-domain synthesis"
        return "Chain-of-Agents pattern with sequential coordination"

    def _generate_routing_recommendations(self, analysis: Any) -> list[str]:
        """Generate routing recommendations based on analysis"""
        recommendations = []

        # Complexity-based recommendations
        if hasattr(analysis, "level"):
            level = analysis.level
            if level == ComplexityLevel.SIMPLE:
                recommendations.append("Use speed-optimized routing for quick response")
                recommendations.append("Single supervisor allocation is sufficient")
            elif level == ComplexityLevel.COMPLEX:
                recommendations.append(
                    "Consider quality-focused strategy for best results"
                )
                recommendations.append("Multiple refinement rounds recommended")

        # Uncertainty-based recommendations
        if hasattr(analysis, "uncertainty") and analysis.uncertainty > 0.7:
            recommendations.append("Enable fallback mechanisms for high uncertainty")
            recommendations.append("Consider ensemble voting for critical decisions")

        # Domain-based recommendations
        if hasattr(analysis, "domains") and analysis.domains:
            first_domain = analysis.domains[0]
            if first_domain == QueryDomain.RESEARCH:
                recommendations.append(
                    "Allocate research supervisor with citation agents"
                )
            elif first_domain == QueryDomain.ANALYTICS:
                recommendations.append("Include data analysis and visualization agents")

        return recommendations

    def _get_rejection_reason(
        self, strategy: RoutingStrategy, selected: RoutingStrategy
    ) -> str:
        """Get reason why a strategy wasn't selected"""
        if (
            strategy == RoutingStrategy.COST_EFFICIENT
            and selected == RoutingStrategy.QUALITY_FOCUSED
        ):
            return "Quality requirements exceeded cost-efficient capabilities"
        elif (
            strategy == RoutingStrategy.QUALITY_FOCUSED
            and selected == RoutingStrategy.COST_EFFICIENT
        ):
            return "Cost constraints made quality-focused approach infeasible"
        elif (
            strategy == RoutingStrategy.SPEED_FIRST
            and selected != RoutingStrategy.SPEED_FIRST
        ):
            return "Query complexity requires more thorough processing"
        else:
            return f"Selected strategy better optimizes for {self._get_optimization_focus(selected)}"

    def _check_model_availability(self) -> dict[str, bool | None]:
        """Configured providers are unknown (None): readiness is never probed here."""
        return provider_readiness()
