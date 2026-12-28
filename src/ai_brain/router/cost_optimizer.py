"""
Cost Optimization Engine for MASR

Optimizes model selection based on cost-performance trade-offs, analyzing:
- Model costs per 1K tokens for different providers
- Expected token usage based on query complexity
- Performance requirements and quality thresholds
- Latency constraints and real-time requirements
- Fallback strategies and error handling costs
- Multi-model ensemble cost optimization

Supports immutable YAML-backed catalog snapshots and atomic runtime reloads.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from functools import cached_property
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import yaml  # type: ignore[import-untyped]
from structlog import get_logger

from src.core.contracts.base import canonical_sha256
from src.core.contracts.generation import is_judge_model

from .query_analyzer import QueryDomain

if TYPE_CHECKING:
    from ..config.model_config_manager import ModelConfigManager
    from ..config.model_schemas import ModelConfiguration, ModelSpecification

logger = get_logger()

_DOMAIN_TRAITS = {
    "research": ("reasoning", "analysis", "general_purpose"),
    "content": ("creative_writing", "general_purpose", "text_generation"),
    "analytics": ("reasoning", "math", "analysis"),
    "service": ("general_purpose", "concise", "chat"),
    "multimodal": ("multimodal", "vision"),
}


def _catalog_number(value: float) -> float | str:
    return (
        str(value) if isinstance(value, float) and not math.isfinite(value) else value
    )


class OptimizationStrategy(Enum):
    """Cost optimization strategies."""

    COST_MINIMIZED = "cost_minimized"  # Cheapest option meeting requirements
    BALANCED = "balanced"  # Balance cost and performance
    PERFORMANCE_OPTIMIZED = (
        "performance_optimized"  # Best performance regardless of cost
    )
    LATENCY_OPTIMIZED = "latency_optimized"  # Fastest response time


class ModelTier(Enum):
    """Model performance tiers."""

    BASIC = "basic"  # Simple tasks, lowest cost
    STANDARD = "standard"  # General purpose, balanced
    PREMIUM = "premium"  # Complex reasoning, highest quality
    SPECIALIZED = "specialized"  # Domain-specific models
    TESTING = "testing"  # Synthetic / test models


@dataclass
class ModelSpec:
    """Specification for a foundation model."""

    name: str
    provider: str
    tier: ModelTier
    cost_per_1k_tokens: float
    avg_latency_ms: int
    context_window: int
    strengths: list[str] = field(default_factory=list)
    weaknesses: list[str] = field(default_factory=list)
    availability: float = 0.99  # SLA availability
    rate_limit: int = 1000  # requests per minute
    supports_streaming: bool = False
    quality_score: float = 0.8  # Overall quality rating 0-1
    capabilities: tuple[str, ...] = ()
    optimal_domains: tuple[str, ...] = ()

    def __hash__(self) -> int:
        return hash((self.name, self.provider))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ModelSpec):
            return NotImplemented
        return self.name == other.name and self.provider == other.provider

    def supports_domains(self, domains: Iterable[QueryDomain | str] | None) -> bool:
        if (
            not domains
            or "general_purpose" in self.strengths
            or "general" in self.optimal_domains
        ):
            return True

        model_traits = set(self.strengths) | set(self.capabilities)
        for domain in domains:
            name = domain.value if hasattr(domain, "value") else str(domain)
            if name not in self.optimal_domains and model_traits.isdisjoint(
                _DOMAIN_TRAITS.get(name, ("general_purpose",))
            ):
                return False
        return True


@dataclass(frozen=True)
class RouterCatalogSnapshot:
    """Immutable model catalog snapshot pinned per routing decision."""

    catalog_hash: str
    models: Mapping[str, ModelSpec]
    source: str = "legacy"

    @cached_property
    def routing_sha256(self) -> str | None:
        # Candidate order breaks ties in primary and fallback selection.
        try:
            return canonical_sha256(
                [
                    {
                        "name": model.name,
                        "provider": model.provider,
                        "cost": _catalog_number(model.cost_per_1k_tokens),
                        "latency": _catalog_number(model.avg_latency_ms),
                        "context_window": _catalog_number(model.context_window),
                        "quality": _catalog_number(model.quality_score),
                        "availability": _catalog_number(model.availability),
                        "domains": [
                            domain.value
                            for domain in QueryDomain
                            if model.supports_domains((domain,))
                        ],
                    }
                    for model in self.models.values()
                ]
            )
        except Exception:  # slop-ok: swallowed-exception Optional evidence must not change route selection.
            logger.warning("routing_catalog_fingerprint_failed", exc_info=True)
            return None


def _compute_models_hash(models: Mapping[str, ModelSpec], source: str) -> str:
    payload = {
        "source": source,
        "models": {
            name: {
                "name": spec.name,
                "provider": spec.provider,
                "tier": spec.tier.value,
                "cost_per_1k_tokens": spec.cost_per_1k_tokens,
                "avg_latency_ms": spec.avg_latency_ms,
                "context_window": spec.context_window,
                "strengths": list(spec.strengths),
                "weaknesses": list(spec.weaknesses),
                "availability": spec.availability,
                "rate_limit": spec.rate_limit,
                "supports_streaming": spec.supports_streaming,
                "quality_score": spec.quality_score,
                "capabilities": list(spec.capabilities),
                "optimal_domains": list(spec.optimal_domains),
            }
            for name, spec in sorted(models.items())
        },
    }
    canonical = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _spec_from_model_specification(
    model_name: str, model_spec: ModelSpecification
) -> ModelSpec:
    optimal_domains: tuple[str, ...] = ()
    if isinstance(model_spec.optimal_for, dict):
        raw_domains = model_spec.optimal_for.get("domains")
        if isinstance(raw_domains, list):
            optimal_domains = tuple(str(d) for d in raw_domains)
    capabilities = tuple(
        cap.value if hasattr(cap, "value") else str(cap)
        for cap in model_spec.capabilities
    )
    return ModelSpec(
        name=model_name,
        provider=model_spec.provider,
        tier=ModelTier(model_spec.tier.value),
        cost_per_1k_tokens=model_spec.cost_per_1k_tokens,
        avg_latency_ms=model_spec.avg_latency_ms,
        context_window=model_spec.context_window,
        strengths=list(model_spec.strengths),
        weaknesses=list(model_spec.weaknesses),
        availability=model_spec.availability,
        rate_limit=model_spec.rate_limit,
        supports_streaming=model_spec.supports_streaming,
        quality_score=model_spec.quality_score,
        capabilities=capabilities,
        optimal_domains=optimal_domains,
    )


@dataclass
class CostEstimate:
    """Cost estimate for a specific model configuration."""

    model_name: str
    estimated_tokens: int
    cost_per_request: float
    total_monthly_cost: float  # Based on usage projections
    latency_estimate_ms: int
    quality_score: float
    confidence: float  # Confidence in estimate
    fallback_costs: float = 0.0  # Cost of fallback if primary fails


@dataclass
class OptimizationResult:
    """Result of cost optimization analysis."""

    primary_model: ModelSpec
    fallback_models: list[ModelSpec] = field(default_factory=list)
    estimated_cost: CostEstimate | None = None
    strategy_used: OptimizationStrategy = OptimizationStrategy.BALANCED
    reasoning: str = ""
    alternatives: list[tuple[ModelSpec, CostEstimate]] = field(default_factory=list)
    risk_factors: list[str] = field(default_factory=list)
    catalog_hash: str | None = None


class CostOptimizer:
    """
    Optimizes model selection for cost-effectiveness while meeting
    performance and quality requirements.

    Integrates with the complexity analyzer to make informed routing
    decisions based on query requirements and cost constraints.
    """

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        model_config_manager: ModelConfigManager | None = None,
    ):
        """Initialize cost optimizer with dynamic model configuration."""
        self.config = config or {}
        self.model_config_manager = model_config_manager

        # Dynamic model specifications
        self.models: dict[str, ModelSpec] = {}
        self._models_loaded = False

        # Optimization parameters
        self.cost_optimization_enabled = bool(self.config.get("enabled", True))
        self.max_cost_per_request = self.config.get("max_cost_per_request", 0.10)
        self.quality_threshold = self.config.get("min_quality_score", 0.7)
        self.latency_threshold_ms = self.config.get("max_latency_ms", 5000)

        # Usage projections for monthly cost calculations
        self.projected_monthly_requests = self.config.get("monthly_requests", 100000)

        # Strategy preferences
        self.default_strategy = OptimizationStrategy(
            self.config.get("default_strategy", "balanced")
        )

        # Initialize an immutable snapshot immediately so callers always observe
        # a valid catalog hash without performing I/O in __init__.
        from ..config.model_config_manager import ModelCatalogSnapshot

        initial_manager_snapshot = (
            getattr(model_config_manager, "current_snapshot", None)
            if model_config_manager is not None
            else None
        )
        if isinstance(initial_manager_snapshot, ModelCatalogSnapshot):
            self._active_snapshot = self.build_snapshot_from_config(
                initial_manager_snapshot.config,
                catalog_hash=initial_manager_snapshot.catalog_hash,
            )
            self.models = dict(self._active_snapshot.models)
            self._models_loaded = True
        else:
            legacy_models = self._initialize_models_legacy()
            self._active_snapshot = RouterCatalogSnapshot(
                catalog_hash=_compute_models_hash(legacy_models, source="legacy"),
                models=MappingProxyType(legacy_models),
                source="legacy",
            )
            if model_config_manager is None:
                self.models = dict(legacy_models)
                self._models_loaded = True

    @property
    def active_snapshot(self) -> RouterCatalogSnapshot:
        """Return the active immutable catalog snapshot."""
        return self._active_snapshot

    @property
    def catalog_hash(self) -> str:
        """Return the SHA-256 hash of the active catalog snapshot."""
        return self._active_snapshot.catalog_hash

    def build_snapshot_from_config(
        self,
        config: ModelConfiguration,
        *,
        catalog_hash: str | None = None,
    ) -> RouterCatalogSnapshot:
        """Build and validate an immutable catalog snapshot without mutating state."""
        from ..config.model_config_manager import compute_catalog_hash

        converted = {
            name: _spec_from_model_specification(name, spec)
            for name, spec in config.get_routable_workers().items()
        }

        if not converted:
            raise ValueError(
                "Model catalog must contain at least one enabled routable model"
            )

        resolved_hash = catalog_hash or compute_catalog_hash(config)
        return RouterCatalogSnapshot(
            catalog_hash=resolved_hash,
            models=MappingProxyType(converted),
            source="yaml",
        )

    def apply_snapshot(self, snapshot: RouterCatalogSnapshot) -> None:
        """Atomically swap the active catalog snapshot without mutating old views."""
        if not snapshot.models:
            raise ValueError("Cannot apply an empty model catalog snapshot")
        self._active_snapshot = snapshot
        self.models = dict(snapshot.models)
        self._models_loaded = True

    async def load_models(self) -> bool:
        """Load model specifications from configuration manager."""

        if not self.model_config_manager:
            logger.warning(
                "No model configuration manager available, using legacy models"
            )
            legacy_models = self._initialize_models_legacy()
            self.apply_snapshot(
                RouterCatalogSnapshot(
                    catalog_hash=_compute_models_hash(legacy_models, source="legacy"),
                    models=MappingProxyType(legacy_models),
                    source="legacy",
                )
            )
            return True

        try:
            snapshot = await self.model_config_manager.get_snapshot()
            new_snapshot = self.build_snapshot_from_config(
                snapshot.config,
                catalog_hash=snapshot.catalog_hash,
            )
            self.apply_snapshot(new_snapshot)
            logger.info(
                "Loaded models from configuration",
                model_count=len(self.models),
                catalog_hash=new_snapshot.catalog_hash,
            )
            return True

        except (OSError, ValueError, yaml.YAMLError, RuntimeError) as e:
            logger.error(f"Failed to load models from configuration: {e}")
            return False

    async def reload_models(self) -> None:
        """Reload models from configuration (for hot-reload support)."""
        if not self.model_config_manager:
            await self.load_models()
            return
        snapshot = await self.model_config_manager.get_snapshot()
        new_snapshot = self.build_snapshot_from_config(
            snapshot.config,
            catalog_hash=snapshot.catalog_hash,
        )
        self.apply_snapshot(new_snapshot)

    def _initialize_models_legacy(self) -> dict[str, ModelSpec]:
        """Initialize available model specifications."""
        models = {}

        models["llama3.3:70b"] = ModelSpec(
            name="llama3.3:70b",
            provider="llama",
            tier=ModelTier.STANDARD,
            cost_per_1k_tokens=0.0008,
            avg_latency_ms=30,
            context_window=128000,
            strengths=["general_purpose", "cost_effective", "fast"],
            weaknesses=["basic_reasoning"],
            availability=0.99,
            rate_limit=10000,
            supports_streaming=True,
            quality_score=0.75,
        )

        models["deepseek-v3"] = ModelSpec(
            name="deepseek-v3",
            provider="deepseek",
            tier=ModelTier.PREMIUM,
            cost_per_1k_tokens=0.002,
            avg_latency_ms=50,
            context_window=200000,
            strengths=["reasoning", "math", "analysis", "code"],
            weaknesses=["creative_writing"],
            availability=0.95,
            rate_limit=1000,
            supports_streaming=True,
            quality_score=0.92,
        )

        models["gemini-2.5-flash"] = ModelSpec(
            name="gemini-2.5-flash",
            provider="gemini",
            tier=ModelTier.STANDARD,
            cost_per_1k_tokens=0.001,
            avg_latency_ms=100,
            context_window=1000000,
            strengths=["multimodal", "general_purpose", "reliable"],
            weaknesses=["math", "code"],
            availability=0.99,
            rate_limit=5000,
            supports_streaming=False,
            quality_score=0.85,
        )

        custom_models = self.config.get("custom_models", {})
        for name, spec in custom_models.items():
            models[name] = ModelSpec(**spec)

        return models

    async def ensure_models_loaded(self) -> None:
        """Ensure model specifications are loaded."""
        if not self._models_loaded:
            loaded = await self.load_models()
            if not loaded:
                raise RuntimeError(
                    "Failed to load model catalog from configuration manager"
                )

    async def optimize(
        self,
        complexity_analysis: Any,  # ComplexityAnalysis from query analyzer
        strategy: OptimizationStrategy | None = None,
        constraints: dict[str, Any] | None = None,
        *,
        catalog_snapshot: RouterCatalogSnapshot | None = None,
    ) -> OptimizationResult:
        """
        Optimize model selection based on complexity analysis and constraints.

        When ``catalog_snapshot`` is provided, optimization runs strictly
        against that pinned immutable snapshot so concurrent reloads cannot
        affect in-flight routing decisions.
        """
        strategy = strategy or self.default_strategy
        constraints = constraints or {}
        effective_strategy = strategy
        if not self.cost_optimization_enabled and strategy in {
            OptimizationStrategy.COST_MINIMIZED,
            OptimizationStrategy.BALANCED,
        }:
            effective_strategy = OptimizationStrategy.PERFORMANCE_OPTIMIZED

        logger.info(
            f"Optimizing model selection with {effective_strategy.value} strategy"
        )

        if catalog_snapshot is None:
            await self.ensure_models_loaded()
            pinned_snapshot = self._active_snapshot
        else:
            pinned_snapshot = catalog_snapshot

        candidate_models = await self._filter_candidates(
            complexity_analysis,
            constraints,
            models=pinned_snapshot.models,
        )

        if not candidate_models:
            raise ValueError("No models meet the specified requirements")

        cost_estimates = await self._calculate_costs(
            candidate_models, complexity_analysis
        )

        primary_model, primary_estimate = await self._select_optimal_model(
            cost_estimates, effective_strategy, constraints
        )

        fallback_models = await self._select_fallback_models(
            candidate_models, primary_model, cost_estimates
        )

        alternatives = [
            (model, est)
            for model, est in cost_estimates.items()
            if model != primary_model
        ][:3]

        risk_factors = self._assess_risk_factors(
            primary_model, complexity_analysis, constraints
        )

        reasoning = self._generate_reasoning(
            primary_model, primary_estimate, effective_strategy, alternatives
        )
        if not self.cost_optimization_enabled and effective_strategy != strategy:
            reasoning = f"Cost optimization disabled; {reasoning}"

        result = OptimizationResult(
            primary_model=primary_model,
            fallback_models=fallback_models,
            estimated_cost=primary_estimate,
            strategy_used=effective_strategy,
            reasoning=reasoning,
            alternatives=alternatives,
            risk_factors=risk_factors,
            catalog_hash=pinned_snapshot.catalog_hash,
        )

        logger.info(
            f"Selected {primary_model.name} with estimated cost "
            f"${primary_estimate.cost_per_request:.4f}/request"
        )

        return result

    async def _filter_candidates(
        self,
        complexity_analysis: Any,
        constraints: dict[str, Any],
        *,
        models: Mapping[str, ModelSpec] | None = None,
    ) -> list[ModelSpec]:
        """Filter models based on basic requirements."""
        candidates = []

        max_cost = constraints.get("max_cost_per_request", self.max_cost_per_request)
        max_latency = constraints.get("max_latency_ms", self.latency_threshold_ms)
        min_quality = constraints.get("min_quality_score", self.quality_threshold)
        required_context = constraints.get(
            "min_context_window", complexity_analysis.estimated_tokens * 2
        )

        allowed_providers = constraints.get("provider_allowlist")
        source_models = models if models is not None else self.models

        for model in source_models.values():
            if is_judge_model(model.name):
                continue
            if allowed_providers and model.provider not in allowed_providers:
                continue
            estimated_cost = (
                model.cost_per_1k_tokens * complexity_analysis.estimated_tokens / 1000
            )

            if (
                estimated_cost <= max_cost
                and model.avg_latency_ms <= max_latency
                and model.quality_score >= min_quality
                and model.context_window >= required_context
                and model.supports_domains(complexity_analysis.domains)
            ):
                candidates.append(model)

        return candidates

    async def _calculate_costs(
        self, candidates: list[ModelSpec], complexity_analysis: Any
    ) -> dict[ModelSpec, CostEstimate]:
        """Calculate cost estimates for candidate models."""
        estimates = {}

        for model in candidates:
            estimated_tokens = complexity_analysis.estimated_tokens
            cost_per_request = (model.cost_per_1k_tokens * estimated_tokens) / 1000

            monthly_cost = cost_per_request * self.projected_monthly_requests

            retry_factor = 1.1  # 10% retry rate assumption
            if complexity_analysis.uncertainty > 0.5:
                retry_factor = 1.2

            cost_per_request *= retry_factor
            monthly_cost *= retry_factor

            quality_score = model.quality_score
            if self._is_perfect_domain_fit(model, complexity_analysis):
                quality_score = min(quality_score + 0.1, 1.0)

            estimate = CostEstimate(
                model_name=model.name,
                estimated_tokens=estimated_tokens,
                cost_per_request=cost_per_request,
                total_monthly_cost=monthly_cost,
                latency_estimate_ms=model.avg_latency_ms,
                quality_score=quality_score,
                confidence=1.0 - complexity_analysis.uncertainty,
                fallback_costs=cost_per_request * 0.05,
            )

            estimates[model] = estimate

        return estimates

    def _is_perfect_domain_fit(
        self, model: ModelSpec, complexity_analysis: Any
    ) -> bool:
        """Check if model is a perfect fit for the query domain."""
        reasoning_types = complexity_analysis.reasoning_types

        perfect_fits = {
            "deepseek-v3": ["analytical", "logical", "mathematical"],
            "gemini-2.5-flash": ["multimodal", "general"],
        }

        model_perfect_types = perfect_fits.get(model.name, [])
        return any(
            reasoning_type in model_perfect_types for reasoning_type in reasoning_types
        )

    async def _select_optimal_model(
        self,
        cost_estimates: dict[ModelSpec, CostEstimate],
        strategy: OptimizationStrategy,
        constraints: dict[str, Any],
    ) -> tuple[ModelSpec, CostEstimate]:
        """Select the optimal model based on strategy."""

        if strategy == OptimizationStrategy.COST_MINIMIZED:
            return min(cost_estimates.items(), key=lambda x: x[1].cost_per_request)

        elif strategy == OptimizationStrategy.PERFORMANCE_OPTIMIZED:
            return max(cost_estimates.items(), key=lambda x: x[1].quality_score)

        elif strategy == OptimizationStrategy.LATENCY_OPTIMIZED:
            return min(cost_estimates.items(), key=lambda x: x[1].latency_estimate_ms)

        else:  # BALANCED

            def score_model(item: tuple[ModelSpec, CostEstimate]) -> float:
                _model, estimate = item
                cost_score = 1 - min(
                    estimate.cost_per_request / self.max_cost_per_request, 1.0
                )
                quality_score = estimate.quality_score
                latency_score = 1 - min(
                    estimate.latency_estimate_ms / self.latency_threshold_ms, 1.0
                )

                weights = constraints.get(
                    "balance_weights", {"cost": 0.4, "quality": 0.4, "latency": 0.2}
                )

                return float(
                    cost_score * float(weights["cost"])
                    + quality_score * float(weights["quality"])
                    + latency_score * float(weights["latency"])
                )

            return max(cost_estimates.items(), key=score_model)

    async def _select_fallback_models(
        self,
        candidates: list[ModelSpec],
        primary_model: ModelSpec,
        cost_estimates: dict[ModelSpec, CostEstimate],
    ) -> list[ModelSpec]:
        """Select appropriate fallback models."""
        remaining = [m for m in candidates if m != primary_model]

        remaining.sort(
            key=lambda m: (
                -m.availability,
                cost_estimates[m].cost_per_request,
            )
        )

        return remaining[:2]

    def _assess_risk_factors(
        self, model: ModelSpec, complexity_analysis: Any, constraints: dict[str, Any]
    ) -> list[str]:
        """Assess risk factors for the selected model."""
        risks = []

        if model.availability < 0.98:
            risks.append(f"Low availability SLA ({model.availability:.1%})")

        if model.rate_limit < 1000:
            risks.append("Restrictive rate limits may cause delays")

        if complexity_analysis.score > 0.7 and model.quality_score < 0.85:
            risks.append("Model quality may not meet complex query requirements")

        if model.cost_per_1k_tokens > 0.0015:
            risks.append("Higher cost model - monitor usage carefully")

        if model.context_window < complexity_analysis.estimated_tokens * 3:
            risks.append("Limited context window for complex queries")

        return risks

    def _generate_reasoning(
        self,
        model: ModelSpec,
        estimate: CostEstimate,
        strategy: OptimizationStrategy,
        alternatives: list[tuple[ModelSpec, CostEstimate]],
    ) -> str:
        """Generate human-readable reasoning for the selection."""
        reasoning_parts = []

        reasoning_parts.append(f"Selected {model.name} for {strategy.value} strategy")

        reasoning_parts.append(
            f"Estimated cost: ${estimate.cost_per_request:.4f} per request "
            f"(${estimate.total_monthly_cost:.2f} monthly)"
        )

        reasoning_parts.append(f"Quality score: {estimate.quality_score:.2f}")

        reasoning_parts.append(f"Expected latency: {estimate.latency_estimate_ms}ms")

        if alternatives:
            alt_model, alt_estimate = alternatives[0]
            cost_diff = alt_estimate.cost_per_request - estimate.cost_per_request
            if cost_diff > 0:
                reasoning_parts.append(
                    f"Saves ${cost_diff:.4f} per request vs {alt_model.name}"
                )
            else:
                reasoning_parts.append(
                    f"Costs ${-cost_diff:.4f} more than {alt_model.name} "
                    f"for better quality/performance"
                )

        return ". ".join(reasoning_parts)


__all__ = [
    "CostEstimate",
    "CostOptimizer",
    "ModelSpec",
    "ModelTier",
    "OptimizationResult",
    "OptimizationStrategy",
    "RouterCatalogSnapshot",
]
