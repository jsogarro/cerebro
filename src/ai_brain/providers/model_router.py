"""
Model Router Implementation

Intelligent routing system that selects the optimal model provider based on
MASR decisions, handles fallback strategies, and manages provider health
monitoring. This is the execution layer that implements the routing decisions
from the MASR system.
"""

from collections.abc import AsyncGenerator
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

import httpx
from structlog import get_logger

from src.core.config import settings
from src.core.contracts.generation import (
    GENERATION_POLICY_UNSUPPORTED,
    GenerationPolicyUnsupportedError,
    is_judge_model,
)
from src.core.kernel import TypedRegistry
from src.core.kernel.component_keys import PROVIDER_KEYS
from src.services.model_invocation import MODEL_PRICING

from .base_provider import (
    BaseProvider,
    ModelCapability,
    ModelRequest,
    ModelResponse,
    ProviderHealthStatus,
    log_sanitized_provider_error,
    mark_provider_dispatch,
    sanitize_provider_error,
    track_provider_dispatch,
)

logger = get_logger(__name__)

_REQUEST_FAULTS = frozenset({"validation_error", "model_error", "empty_response"})


@dataclass(frozen=True)
class _FallbackModel:
    """Fallback target matching the attribute contract read by route_and_generate."""

    provider: str
    name: str | None = None


class _RouterStateError(RuntimeError):
    """Static router-owned availability message (never carries provider content)."""

    error_type: str = "routing_failure"


class _UnsupportedRouteError(_RouterStateError):
    """No enabled, priced model satisfies the requested route capability."""

    error_type: str = "unsupported_route"


@dataclass
class ProviderRegistry:
    """Registry of available model providers."""

    providers: dict[str, BaseProvider] = field(default_factory=dict)
    provider_configs: dict[str, dict[str, Any]] = field(default_factory=dict)
    health_status: dict[str, ProviderHealthStatus] = field(default_factory=dict)
    last_health_check: dict[str, datetime] = field(default_factory=dict)


@dataclass
class RoutingDecision:
    """Routing decision with provider and model selection."""

    provider_name: str
    model_name: str
    confidence: float
    fallback_providers: list[str] = field(default_factory=list)
    routing_reason: str = ""


class ModelRouter:
    """
    Intelligent model router that executes MASR routing decisions.

    Manages multiple model providers, handles fallback strategies,
    monitors provider health, and provides unified access to all
    foundation models in the Cerebro system.
    """

    def __init__(
        self,
        config: dict[str, Any],
        component_registry: TypedRegistry | None = None,
    ):
        """Initialize model router with configuration."""
        self.config = config
        if component_registry is None:
            from src.api.services.component_catalog import (
                get_default_component_registry,
            )

            component_registry = get_default_component_registry()
        self.component_registry = component_registry

        # Provider registry
        self.registry = ProviderRegistry()

        # Routing configuration
        self.health_check_interval = config.get(
            "health_check_interval", settings.MODEL_ROUTER_HEALTH_CHECK_INTERVAL
        )
        self.max_retries = config.get("max_retries", 3)
        self.fallback_enabled = config.get("enable_fallback", True)

        # Performance tracking
        self.request_count = 0
        self.success_count = 0
        self.fallback_count = 0

        self._initialize_providers()

    def _initialize_providers(self) -> None:
        """Initialize all configured providers."""

        provider_configs = self.config.get("providers", {})

        for provider_name, provider_config in provider_configs.items():
            if not provider_config.get("enabled", True):
                logger.info("Skipping disabled provider", provider_name=provider_name)
                continue

            try:
                provider_key = PROVIDER_KEYS.get(provider_name)
                if provider_key is None:
                    logger.warning("Unknown provider type", provider_name=provider_name)
                    continue
                provider_class = self.component_registry.resolve(provider_key)

                provider = provider_class(provider_config)

                self.registry.providers[provider_name] = provider
                self.registry.provider_configs[provider_name] = provider_config

                logger.info("Initialized provider", provider_name=provider_name)

            except (LookupError, ValueError, TypeError) as e:
                logger.error(
                    "Failed to initialize provider",
                    provider_name=provider_name,
                    error=str(e),
                    exc_info=True,
                )

    @track_provider_dispatch
    async def route_and_generate(
        self, request: ModelRequest, routing_decision: dict[str, Any] | None = None
    ) -> ModelResponse:
        """
        Route request and generate response using optimal provider.

        Args:
            request: The model request to process
            routing_decision: Optional routing decision from MASR

        Returns:
            ModelResponse from the selected provider
        """

        self.request_count += 1

        try:
            # Determine routing if not provided
            if not routing_decision:
                routing_decision = await self._make_routing_decision(request)

            # Extract routing information
            primary_provider = routing_decision.get("primary_model", {}).get("provider")
            primary_model = routing_decision.get("primary_model", {}).get("name")
            fallback_models = routing_decision.get("fallback_models", [])

            # Attempt generation with primary provider
            response = await self._try_provider(
                request, primary_provider, primary_model
            )

            if self._is_usable_text_response(response):
                self.success_count += 1
                return response

            billed_failure = response if self._has_reported_usage(response) else None
            refusal = (
                response
                if response.error_type == GENERATION_POLICY_UNSUPPORTED
                else None
            )
            dispatch_count = int(not response.request_unsent)

            # Try fallback providers if enabled
            if self.fallback_enabled and fallback_models:
                logger.info(
                    "Primary provider failed, trying fallbacks",
                    provider_name=primary_provider,
                )

                for fallback_model in fallback_models:
                    fallback_provider = fallback_model.provider
                    fallback_model_name = fallback_model.name

                    try:
                        response = await self._try_provider(
                            request, fallback_provider, fallback_model_name
                        )

                        if self._is_usable_text_response(response):
                            self.fallback_count += 1
                            self.success_count += 1
                            return response
                        dispatch_count += int(not response.request_unsent)
                        if response.error_type == GENERATION_POLICY_UNSUPPORTED:
                            refusal = response
                        if self._has_reported_usage(response):
                            billed_failure = response

                    except (ValueError, RuntimeError) as e:
                        if not isinstance(e, _RouterStateError):
                            dispatch_count += 1
                        safe_error = sanitize_provider_error(fallback_provider, e)
                        logger.warning(
                            "Fallback provider failed",
                            provider_name=fallback_provider,
                            error=safe_error,
                        )
                        continue

            # All providers failed
            logger.error("All providers failed for request")
            if billed_failure is not None and dispatch_count == 1:
                if billed_failure.success:
                    billed_failure.success = False
                    billed_failure.error_type = (
                        billed_failure.error_type or "empty_response"
                    )
                    billed_failure.error_message = (
                        billed_failure.error_message
                        or "Response contained no text content"
                    )
                return billed_failure
        except _RouterStateError as e:
            logger.warning("routing_unavailable", error=str(e))
            response = self._create_failure_response(
                request, str(e), error_type=e.error_type
            )
            response.request_unsent = True
            return response
        except (ValueError, RuntimeError) as e:
            safe_error = log_sanitized_provider_error(
                logger, "Routing failed", "router", e
            )
            return self._create_failure_response(request, safe_error)
        return refusal or self._create_failure_response(request, "All providers failed")

    async def _try_provider(
        self, request: ModelRequest, provider_name: str, model_name: str
    ) -> ModelResponse:
        """Try to generate response using specific provider."""

        provider = self.registry.providers.get(provider_name)
        if not provider:
            raise _RouterStateError("Provider not available")

        try:
            self._check_generation_policy(request, provider)
        except GenerationPolicyUnsupportedError as exc:
            refusal = provider._create_error_response(
                request, exc, GENERATION_POLICY_UNSUPPORTED
            )
            refusal.request_unsent = True
            return refusal

        if self._is_observed_unhealthy(provider_name):
            raise _RouterStateError(f"Provider {provider_name} is unhealthy")

        response = await provider.generate(request, model_name)
        if not response.request_unsent:
            mark_provider_dispatch(response.seed_sent)

        self._record_outcome(provider_name, response)

        return response

    @staticmethod
    def _check_generation_policy(request: ModelRequest, provider: BaseProvider) -> None:
        if request.generation_strict and not provider.strict_generation_supported:
            raise GenerationPolicyUnsupportedError(
                f"{provider.provider_name} cannot enforce strict generation"
            )

    @staticmethod
    def _is_usable_text_response(response: ModelResponse) -> bool:
        return bool(
            response.success
            and isinstance(response.content, str)
            and response.content.strip()
        )

    @staticmethod
    def _has_reported_usage(response: ModelResponse) -> bool:
        total = response.total_tokens
        return (
            isinstance(total, int)
            and not isinstance(total, bool)
            and total > 0
            and not response.usage_estimated
        )

    @staticmethod
    def _spec_has_capability(spec: Any, capability: ModelCapability) -> bool:
        return any(
            (cap.value if hasattr(cap, "value") else str(cap)) == capability.value
            for cap in spec.capabilities
        )

    async def _configured_capable_models(
        self,
        provider_name: str,
        provider: BaseProvider,
        manager: Any,
        capability: ModelCapability,
    ) -> list[tuple[str, str]]:
        if getattr(provider, "_config_loaded", False):
            provider_cfg = getattr(provider, "_provider_config", None)
            if provider_cfg is not None and not provider_cfg.enabled:
                return []
            specs = getattr(provider, "_model_specs", {})
        else:
            provider_cfg = await manager.get_provider_configuration(provider_name)
            if not provider_cfg or not provider_cfg.enabled:
                return []
            specs = await manager.get_models_for_provider(provider_name)
        return [
            (provider_name, model_id)
            for model_id, spec in specs.items()
            if spec.enabled
            and model_id in MODEL_PRICING
            and self._spec_has_capability(spec, capability)
        ]

    @staticmethod
    def _legacy_model_matches(
        provider: BaseProvider, model_id: str, capability: ModelCapability
    ) -> bool:
        if model_id not in MODEL_PRICING:
            return False
        if capability is not ModelCapability.MULTIMODAL:
            return True
        supports_mm = getattr(provider, "supports_multimodal", None)
        if callable(supports_mm):
            return bool(supports_mm(model_id))
        spec_map = getattr(provider, "_legacy_model_specs", None)
        if spec_map is None:
            spec_map = getattr(provider, "model_specs", None)
        if isinstance(spec_map, dict) and model_id in spec_map:
            explicit_caps = spec_map[model_id].get("capabilities")
            if explicit_caps is not None:
                return any(
                    (cap.value if hasattr(cap, "value") else str(cap))
                    == capability.value
                    for cap in explicit_caps
                )
        return True

    def _legacy_capable_models(
        self,
        provider_name: str,
        provider: BaseProvider,
        capability: ModelCapability,
        *,
        request: ModelRequest | None = None,
    ) -> list[tuple[str, str]]:
        config_loaded = bool(getattr(provider, "_config_loaded", False))
        raw_caps = list(getattr(provider, "supported_capabilities", ()))
        if not config_loaded and not raw_caps:
            legacy_caps = getattr(provider, "_get_supported_capabilities_legacy", None)
            if callable(legacy_caps):
                raw_caps = list(legacy_caps())
        if capability not in raw_caps:
            return []

        resolve_model = getattr(provider, "resolve_model_name", None)
        if request is not None and callable(resolve_model):
            raw_models = [str(resolve_model(request))]
        else:
            raw_models = list(getattr(provider, "supported_models", ()))
            if not config_loaded and not raw_models:
                legacy_models = getattr(provider, "_get_supported_models_legacy", None)
                if callable(legacy_models):
                    raw_models = list(legacy_models())
        return [
            (provider_name, model_id)
            for model_id in raw_models
            if self._legacy_model_matches(provider, model_id, capability)
        ]

    async def _select_capable_models(
        self,
        available_providers: list[str],
        capability: ModelCapability,
        preferred_providers: tuple[str, ...] = (),
        *,
        request: ModelRequest | None = None,
    ) -> list[tuple[str, str]]:
        """Return ``(provider, model)`` pairs that are enabled, priced, and capable."""
        ordered = [p for p in preferred_providers if p in available_providers] + [
            p for p in available_providers if p not in preferred_providers
        ]
        candidates: list[tuple[str, str]] = []
        for provider_name in ordered:
            provider = self.registry.providers[provider_name]
            manager = getattr(provider, "model_config_manager", None)
            if manager is not None:
                candidates.extend(
                    await self._configured_capable_models(
                        provider_name, provider, manager, capability
                    )
                )
            else:
                candidates.extend(
                    self._legacy_capable_models(
                        provider_name, provider, capability, request=request
                    )
                )
        return [
            (name, model) for name, model in candidates if not is_judge_model(model)
        ]

    async def _make_routing_decision(self, request: ModelRequest) -> dict[str, Any]:
        """Make routing decision when not provided by MASR."""

        # Simple fallback routing logic
        # In production, this would integrate with MASR

        available_providers = [
            name
            for name in self.registry.providers
            if not self._is_observed_unhealthy(name)
        ]

        if not available_providers:
            raise _RouterStateError("No healthy providers available")

        if request.domain == "multimodal":
            candidates = await self._select_capable_models(
                available_providers,
                ModelCapability.MULTIMODAL,
                preferred_providers=("gemini",),
                request=request,
            )
            if not candidates:
                raise _UnsupportedRouteError(
                    "No enabled, priced model supports multimodal requests"
                )
            selected_provider, selected_model = candidates[0]
            return {
                "primary_model": {
                    "provider": selected_provider,
                    "name": selected_model,
                },
                "fallback_models": [
                    _FallbackModel(provider=fp, name=fm) for fp, fm in candidates[1:3]
                ],
            }

        primary_model: str | None
        # Simple heuristic-based selection
        if request.complexity_score and request.complexity_score > 0.7:
            # Complex query - prefer DeepSeek if available
            if "deepseek" in available_providers:
                primary_provider = "deepseek"
                primary_model = "deepseek-v3"
            else:
                primary_provider = available_providers[0]
                primary_model = None

        else:
            # General query - prefer Llama for cost efficiency
            if "llama" in available_providers:
                primary_provider = "llama"
                primary_model = "llama3.3:70b"
            else:
                primary_provider = available_providers[0]
                primary_model = None

        fallback_providers = [p for p in available_providers if p != primary_provider]

        return {
            "primary_model": {"provider": primary_provider, "name": primary_model},
            "fallback_models": [
                _FallbackModel(provider=fp, name=None) for fp in fallback_providers[:2]
            ],
        }

    def _record_outcome(self, provider_name: str, response: ModelResponse) -> None:
        """Let real requests, not paid probes, tell us a provider is down.

        Request-specific rejections say nothing about the provider, so they
        neither mark nor clear it.
        """
        if response.error_type in _REQUEST_FAULTS:
            return
        now = datetime.now()
        status = self.registry.health_status.setdefault(
            provider_name, ProviderHealthStatus(provider_name=provider_name)
        )
        status.healthy = response.success
        self.registry.last_health_check[provider_name] = now
        if not response.success:
            safe_error = (
                response.error_message
                if isinstance(response.error_message, str)
                and response.error_message.startswith(
                    ("DeepSeek ", "OpenRouter ", "Gemini ", "Llama ", "router ")
                )
                else f"{provider_name} error: {response.error_type or 'provider_error'}"
            )
            status.last_error = safe_error
            status.recent_errors.append(f"{now}: {safe_error}")

    def _is_observed_unhealthy(self, provider_name: str) -> bool:
        """Whether an explicit probe recently found the provider down.

        Request paths must not probe: a probe is a paid model call. A provider
        nobody has probed is attempted, and the call's own outcome decides.
        """
        status = self.registry.health_status.get(provider_name)
        checked = self.registry.last_health_check.get(provider_name)
        if status is None or checked is None or status.healthy:
            return False
        return datetime.now() - checked <= timedelta(seconds=self.health_check_interval)

    async def _get_provider_health(self, provider_name: str) -> ProviderHealthStatus:
        """Get provider health status with caching."""

        now = datetime.now()
        last_check = self.registry.last_health_check.get(provider_name)

        if not last_check or now - last_check > timedelta(
            seconds=self.health_check_interval
        ):
            provider = self.registry.providers.get(provider_name)
            if provider:
                try:
                    health_status = await provider.health_check()
                    self.registry.health_status[provider_name] = health_status
                    self.registry.last_health_check[provider_name] = now
                except (httpx.HTTPError, RuntimeError, ValueError) as e:
                    logger.error(
                        "Health check failed",
                        provider_name=provider_name,
                        error=str(e),
                        exc_info=True,
                    )
                    health_status = ProviderHealthStatus(
                        provider_name=provider_name, healthy=False, last_error=str(e)
                    )
                    self.registry.health_status[provider_name] = health_status
                    self.registry.last_health_check[provider_name] = now

        return self.registry.health_status.get(
            provider_name,
            ProviderHealthStatus(provider_name=provider_name, healthy=False),
        )

    def _create_failure_response(
        self,
        request: ModelRequest,
        error_message: str,
        error_type: str = "routing_failure",
    ) -> ModelResponse:
        return ModelResponse(
            request_id=request.request_id,
            provider="router",
            success=False,
            error_message=error_message,
            error_type=error_type,
            confidence_score=0.0,
        )

    async def get_available_models(self) -> dict[str, list[str]]:
        """Get all available models from all providers."""

        available_models = {}

        for provider_name, provider in self.registry.providers.items():
            if not self._is_observed_unhealthy(provider_name):
                available_models[provider_name] = provider.supported_models

        return available_models

    async def get_model_info(
        self, provider_name: str, model_name: str
    ) -> dict[str, Any] | None:
        """Get detailed information about a specific model."""

        provider = self.registry.providers.get(provider_name)
        if not provider:
            return None

        return provider.get_model_info(model_name)

    async def get_provider_metrics(self) -> dict[str, Any]:
        providers_dict: dict[str, Any] = {}
        metrics: dict[str, Any] = {
            "router": {
                "total_requests": self.request_count,
                "successful_requests": self.success_count,
                "fallback_requests": self.fallback_count,
                "success_rate": self.success_count / max(self.request_count, 1),
            },
            "providers": providers_dict,
        }

        for provider_name, provider in self.registry.providers.items():
            provider_metrics: dict[str, Any] = provider.get_metrics()
            health_status = self.registry.health_status.get(provider_name)

            if health_status:
                provider_metrics["health"] = {
                    "healthy": health_status.healthy,
                    "last_check": health_status.last_check,
                    "api_status": health_status.api_status,
                    "error_rate": health_status.error_rate,
                }

            metrics["providers"][provider_name] = provider_metrics

        return metrics

    async def health_check_all_providers(self) -> dict[str, ProviderHealthStatus]:
        """Perform health check on all providers."""

        health_results = {}

        for provider_name in self.registry.providers:
            health_results[provider_name] = await self._get_provider_health(
                provider_name
            )

        return health_results

    async def stream_response(
        self, request: ModelRequest, routing_decision: dict[str, Any] | None = None
    ) -> AsyncGenerator[str, None]:
        """Stream response using optimal provider."""

        # Determine routing if not provided
        if not routing_decision:
            try:
                routing_decision = await self._make_routing_decision(request)
            except _RouterStateError as e:
                yield f"Error: {e}"
                return

        # Extract routing information
        primary_provider = routing_decision.get("primary_model", {}).get("provider")
        primary_model = routing_decision.get("primary_model", {}).get("name")

        provider = self.registry.providers.get(primary_provider)
        if not provider:
            yield f"Error: Provider {primary_provider} not available"
            return

        self._check_generation_policy(request, provider)
        if self._is_observed_unhealthy(primary_provider):
            yield f"Error: Provider {primary_provider} is unhealthy"
            return

        async for chunk in provider.stream(request, primary_model):
            yield chunk

    def add_provider(self, provider_name: str, provider_config: dict[str, Any]) -> None:
        """Dynamically add a new provider."""

        try:
            provider_key = PROVIDER_KEYS.get(provider_name)
            if provider_key is None:
                raise ValueError(f"Unknown provider type: {provider_name}")
            provider_class = self.component_registry.resolve(provider_key)

            provider = provider_class(provider_config)

            self.registry.providers[provider_name] = provider
            self.registry.provider_configs[provider_name] = provider_config

            logger.info("Added provider", provider_name=provider_name)

        except Exception as e:
            logger.error(
                "Failed to add provider",
                provider_name=provider_name,
                error=str(e),
                exc_info=True,
            )
            raise

    def remove_provider(self, provider_name: str) -> None:
        """Remove a provider from the registry."""

        if provider_name in self.registry.providers:
            del self.registry.providers[provider_name]
            del self.registry.provider_configs[provider_name]

            if provider_name in self.registry.health_status:
                del self.registry.health_status[provider_name]

            if provider_name in self.registry.last_health_check:
                del self.registry.last_health_check[provider_name]

            logger.info("Removed provider", provider_name=provider_name)

    async def close(self) -> None:
        """Clean up all provider resources."""

        for provider in self.registry.providers.values():
            if hasattr(provider, "close"):
                try:
                    await provider.close()
                except (OSError, RuntimeError, httpx.HTTPError) as e:
                    logger.warning("Error closing provider", error=str(e))


__all__ = ["ModelRouter", "ProviderRegistry", "RoutingDecision"]
