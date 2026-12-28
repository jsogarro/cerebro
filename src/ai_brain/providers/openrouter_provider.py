"""
OpenRouter Provider Implementation

Provides unified multi-provider routing through OpenRouter's OpenAI-compatible API.
Enables access to Claude, Llama, DeepSeek, Gemini, and other models through a single
integration point with graceful fallback to GeminiService when unavailable.
"""

import asyncio
from collections.abc import AsyncGenerator
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any
from urllib.parse import urljoin

import httpx
from structlog import get_logger

from src.core.contracts.generation import is_judge_model

from .base_provider import (
    BaseProvider,
    ModelCapability,
    ModelRequest,
    ModelResponse,
    ProviderHealthStatus,
    ProviderHttpError,
    log_sanitized_provider_error,
    post_provider_json,
    resolve_reported_usage,
    track_provider_dispatch,
)

if TYPE_CHECKING:
    from ..config.model_config_manager import ModelConfigManager

logger = get_logger(__name__)


@dataclass
class SlugValidationResult:
    """Result of model slug validation against OpenRouter catalog."""

    valid_slugs: dict[str, str]  # tier -> slug
    invalid_slugs: dict[str, str]  # tier -> slug
    validation_error: str | None = None


class OpenRouterProvider(BaseProvider):
    """
    OpenRouter multi-provider integration using OpenAI-compatible API.

    Provides single-key access to Claude, Llama, DeepSeek, Gemini, and other models
    through OpenRouter's unified endpoint. Supports configurable tier mapping for
    intelligent model selection based on MASR routing decisions.

    Key capabilities:
    - Cost-optimized model selection via tier mapping
    - Graceful fallback to GeminiService when unavailable
    - OpenAI-compatible HTTP interface
    - Dynamic model configuration support
    """

    strict_generation_supported = True

    def __init__(
        self,
        config: dict[str, Any],
        model_config_manager: "ModelConfigManager | None" = None,
    ) -> None:
        """Initialize OpenRouter provider."""
        super().__init__(config, model_config_manager)

        # API configuration
        self.api_endpoint = config.get(
            "endpoint", "https://openrouter.ai/api/v1/chat/completions"
        )
        self.api_key = config.get("api_key")

        # HTTP client for OpenRouter API
        self.client: httpx.AsyncClient | None = None

        # Tier mapping: maps cost optimization tier -> OpenRouter model ID
        # Default mapping provides sensible model choices per tier
        self.tier_mapping = config.get(
            "tier_mapping",
            {
                "simple": "deepseek/deepseek-chat",  # Cost-minimized
                "balanced": "anthropic/claude-sonnet-4.6",  # Mid-tier
                "complex": "anthropic/claude-sonnet-4.6",  # Quality-focused
            },
        )

        # Slug validation configuration
        self.validate_slugs_on_startup = config.get("validate_slugs_on_startup", True)
        self.stale_slugs: dict[str, str] = {}  # tier -> invalid slug

        # Legacy model specifications (backward compatibility)
        self._legacy_model_specs = {
            "deepseek/deepseek-chat": {
                "context_window": 200000,
                "cost_per_1k_tokens": 0.002,
                "max_output_tokens": 8000,
                "strengths": ["cost_efficient", "fast", "general"],
            },
            "anthropic/claude-sonnet-4.6": {
                "context_window": 200000,
                "cost_per_1k_tokens": 0.015,
                "max_output_tokens": 8000,
                "strengths": ["quality", "reasoning", "complex"],
            },
            "google/gemini-pro-1.5": {
                "context_window": 100000,
                "cost_per_1k_tokens": 0.001,
                "max_output_tokens": 8000,
                "strengths": ["multimodal", "balanced", "reliable"],
            },
        }

    def _get_provider_name(self) -> str:
        return "openrouter"

    def _get_supported_capabilities_legacy(self) -> list[ModelCapability]:
        """Legacy hard-coded capabilities for backward compatibility."""
        return [
            ModelCapability.TEXT_GENERATION,
            ModelCapability.CHAT,
            ModelCapability.CODE_GENERATION,
            ModelCapability.REASONING,
            ModelCapability.ANALYSIS,
            ModelCapability.MULTIMODAL,
        ]

    def _get_supported_models_legacy(self) -> list[str]:
        """Legacy hard-coded models for backward compatibility."""
        return list(self._legacy_model_specs.keys())

    async def validate_model_slugs(self) -> SlugValidationResult:
        """Validate that all tier_mapping slugs exist in OpenRouter's catalog.

        Fetches the live model catalog from OpenRouter and checks each slug
        in tier_mapping against it. Returns a structured result with valid/invalid
        slugs and any validation errors.

        Network failures are non-fatal - they return a validation_error but don't
        crash the provider initialization.

        Returns:
            SlugValidationResult with valid/invalid slug breakdown
        """
        valid_slugs: dict[str, str] = {}
        invalid_slugs: dict[str, str] = {}
        validation_error: str | None = None

        try:
            # Derive models endpoint from chat completions endpoint
            # https://openrouter.ai/api/v1/chat/completions -> https://openrouter.ai/api/v1/models
            models_url = self.api_endpoint.replace("/chat/completions", "/models")

            if not self.client:
                raise RuntimeError("HTTP client not initialized")

            # Fetch the model catalog (no API key required for public catalog)
            response = await self.client.get(models_url, timeout=10.0)
            response.raise_for_status()
            catalog_data: dict[str, Any] = response.json()

            # Extract model IDs from catalog
            # Response format: {"data": [{"id": "anthropic/claude-sonnet-4.6", ...}, ...]}
            catalog_models = catalog_data.get("data", [])
            available_slugs = {
                model.get("id") for model in catalog_models if model.get("id")
            }

            for tier, slug in self.tier_mapping.items():
                if slug in available_slugs:
                    valid_slugs[tier] = slug
                else:
                    invalid_slugs[tier] = slug

        except httpx.HTTPError as e:
            validation_error = f"Network error fetching model catalog: {e}"
            logger.warning(
                "OpenRouter model catalog fetch failed - skipping slug validation",
                error=str(e),
            )
        except (RuntimeError, ValueError, AttributeError, TypeError) as e:
            validation_error = f"Unexpected validation error: {e}"
            logger.warning(
                "OpenRouter slug validation failed unexpectedly",
                error=str(e),
                exc_info=True,
            )

        return SlugValidationResult(
            valid_slugs=valid_slugs,
            invalid_slugs=invalid_slugs,
            validation_error=validation_error,
        )

    async def load_configuration(self) -> None:
        """Load OpenRouter-specific configuration."""
        await super().load_configuration()

        # Configure API settings from provider configuration
        if self._provider_config:
            self.api_endpoint = self._provider_config.api_endpoint

            if self._provider_config.api_key_env:
                import os

                self.api_key = os.getenv(self._provider_config.api_key_env)

            # Configure HTTP client with provider settings
            timeout_ms = getattr(self._provider_config, "timeout_ms", 60000)
            pool_size = getattr(self._provider_config, "connection_pool_size", 10)

            self.client = httpx.AsyncClient(
                timeout=httpx.Timeout(timeout_ms / 1000.0),
                limits=httpx.Limits(
                    max_keepalive_connections=pool_size, max_connections=pool_size * 2
                ),
            )

        if not self.api_key:
            logger.warning(
                "OpenRouter API key not configured - provider will not function"
            )

        if not self.client:
            # Fallback client configuration
            self.client = httpx.AsyncClient(
                timeout=httpx.Timeout(60.0),
                limits=httpx.Limits(max_keepalive_connections=10, max_connections=100),
            )

        if self.validate_slugs_on_startup and self.api_key and self.client:
            validation_result = await self.validate_model_slugs()

            # Network/validation errors are warnings (non-blocking)
            if validation_result.validation_error:
                # Already logged by validate_model_slugs
                pass
            elif validation_result.invalid_slugs:
                # LOUD ERROR-LEVEL LOGGING for stale slugs
                # This is the critical diagnostic path - silent failures are forbidden
                self.stale_slugs = validation_result.invalid_slugs
                logger.error(
                    "OpenRouter tier_mapping contains STALE MODEL SLUGS - these models are not available in the current catalog",
                    stale_slugs=validation_result.invalid_slugs,
                    valid_slugs=validation_result.valid_slugs,
                    provider="openrouter",
                )
            else:
                # All slugs valid
                logger.info(
                    "OpenRouter model slug validation passed",
                    validated_tiers=list(validation_result.valid_slugs.keys()),
                )

    def _get_model_context_window_legacy(self, model_name: str) -> int:
        """Legacy method using hard-coded specifications."""
        spec = self._legacy_model_specs.get(model_name, {})
        context_window: Any = spec.get("context_window", 100000)
        return int(context_window)

    def _get_model_cost_legacy(self, model_name: str) -> float:
        """Legacy method using hard-coded specifications."""
        spec = self._legacy_model_specs.get(model_name, {})
        cost: Any = spec.get("cost_per_1k_tokens", 0.002)
        return float(cost)

    def _select_model_from_tier(self, tier: str | None) -> str:
        """Select OpenRouter model ID based on routing tier.

        Maps cost optimization tiers (simple/balanced/complex) to specific
        OpenRouter model IDs via configurable tier_mapping.

        Args:
            tier: Routing tier from MASR optimization (simple/balanced/complex)

        Returns:
            OpenRouter model ID string
        """
        default_model = "anthropic/claude-sonnet-4.6"
        model = str(
            self.tier_mapping.get(
                tier, self.tier_mapping.get("balanced", default_model)
            )
        )
        return default_model if is_judge_model(model) else model

    def resolve_model_name(
        self, request: ModelRequest, model_name: str | None = None
    ) -> str:
        """Resolve the concrete OpenRouter model slug for a request."""
        if model_name:
            return model_name
        # ModelRequest.metadata is a dataclass field(default_factory=dict), so
        # it is always a dict — but tolerate metadata=None defensively.
        metadata = request.metadata or {}
        return self._select_model_from_tier(metadata.get("tier"))

    @track_provider_dispatch
    async def generate(
        self, request: ModelRequest, model_name: str | None = None
    ) -> ModelResponse:
        """Generate response using OpenRouter API.

        Args:
            request: ModelRequest with query and parameters
            model_name: Optional explicit model override

        Returns:
            ModelResponse with generated content and metadata
        """
        # Ensure configuration is loaded
        await self.ensure_configuration_loaded()

        if not await self.validate_request(request):
            return self._create_error_response(
                request, ValueError("Invalid request"), "validation_error"
            )

        selected_model = self.resolve_model_name(request, model_name)

        start_time = datetime.now()

        try:
            payload = self._build_request_payload(request, selected_model)

            response_data = await self._make_api_request(payload)

            # Process response
            model_response = self._process_api_response(
                response_data, request, selected_model, start_time
            )
            if request.generation_strict:
                upstream, cache_hit = await self._generation_evidence(response_data)
                model_response.metadata.update(
                    upstream_provider=upstream, upstream_cache_hit=cache_hit
                )

            return await self._postprocess_response(model_response, request)

        except (
            httpx.HTTPError,
            RuntimeError,
            ValueError,
            KeyError,
            IndexError,
            TypeError,
        ) as e:
            safe_error = log_sanitized_provider_error(
                logger, "OpenRouter generation failed", "OpenRouter", e
            )
            return self._create_error_response(
                request, ProviderHttpError(safe_error), "generation_error"
            )

    def _build_request_payload(
        self, request: ModelRequest, model_name: str
    ) -> dict[str, Any]:
        """Build OpenAI-compatible request payload for OpenRouter API."""
        messages = []

        if request.system_prompt:
            messages.append({"role": "system", "content": request.system_prompt})

        if request.messages:
            # Already in messages format
            messages.extend(request.messages)
        elif request.prompt:
            messages.append({"role": "user", "content": request.prompt})

        payload: dict[str, Any] = {
            "model": model_name,
            "messages": messages,
            "max_tokens": request.max_tokens,
            **request.sampling_params(),
        }

        if request.top_k is not None:
            payload["top_k"] = request.top_k
        if request.seed is not None:
            payload["seed"] = request.seed
        if request.reasoning_effort is not None:
            payload["reasoning_effort"] = request.reasoning_effort
        if request.include_usage:
            payload["usage"] = {"include": True}
        if request.generation_strict:
            payload["provider"] = {"require_parameters": True}

        # Add response_format if specified (structured output support)
        # Prefer metadata["response_format"] for OpenAI-compatible dict format
        if hasattr(request, "metadata") and request.metadata.get("response_format"):
            payload["response_format"] = request.metadata["response_format"]

        return payload

    async def _generation_evidence(
        self, chat: dict[str, Any]
    ) -> tuple[str | None, bool | None]:
        generation_id = chat.get("id")
        if isinstance(generation_id, str) and generation_id and self.client is not None:
            for attempt in range(2):
                if attempt:
                    await asyncio.sleep(0.5)
                try:
                    response = await self.client.get(
                        urljoin(self.api_endpoint, "../generation"),
                        params={"id": generation_id},
                        headers={"Authorization": f"Bearer {self.api_key}"},
                    )
                    response.raise_for_status()
                    body = response.json()
                except (httpx.HTTPError, ValueError):
                    continue
                record = body.get("data") if isinstance(body, dict) else None
                if isinstance(record, dict) and record:
                    cache_hit = (
                        record["response_cache_source_id"] is not None
                        if "response_cache_source_id" in record
                        else None
                    )
                    return record.get("provider_name"), cache_hit
        return chat.get("provider"), None

    async def _make_api_request(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Make HTTP request to OpenRouter API.

        Args:
            payload: OpenAI-compatible request payload

        Returns:
            Parsed JSON response

        Raises:
            Exception: On API errors or network failures
        """
        if not self.client:
            raise RuntimeError("HTTP client not initialized")

        if not self.api_key:
            raise ValueError("OpenRouter API key not configured")

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://cerebro-ai.internal",
            "X-Title": "Cerebro AI Brain",
        }

        response = await post_provider_json(
            self.client, self.api_endpoint, headers, payload, payload.get("seed")
        )

        status_code = getattr(response, "status_code", None)
        if isinstance(status_code, int) and status_code != 200:
            await response.aread()
            raise ProviderHttpError.from_response("OpenRouter", response)
        response.raise_for_status()
        json_response: dict[str, Any] = response.json()
        return json_response

    def _process_api_response(
        self,
        response_data: dict[str, Any],
        request: ModelRequest,
        model_name: str,
        start_time: datetime,
    ) -> ModelResponse:
        """Process OpenRouter API response into ModelResponse.

        Args:
            response_data: Parsed JSON response from OpenRouter
            request: Original ModelRequest
            model_name: Model ID used for generation
            start_time: Request start timestamp

        Returns:
            ModelResponse with parsed content and metadata
        """
        end_time = datetime.now()
        latency_ms = int((end_time - start_time).total_seconds() * 1000)

        # Extract content from OpenAI-compatible response
        choices = response_data.get("choices", [])
        if not choices:
            return self._create_error_response(
                request, ValueError("No choices in response"), "empty_response"
            )

        message = choices[0].get("message") or {}
        raw_content = message.get("content")
        content = raw_content if isinstance(raw_content, str) else ""
        has_usable_text = isinstance(raw_content, str) and bool(raw_content.strip())

        # Extract token usage
        raw_usage = response_data.get("usage")
        usage = raw_usage if isinstance(raw_usage, dict) else {}
        metadata = {
            "model_observed": response_data.get("model"),
            "generation_id": response_data.get("id"),
        }
        if usage.get("cost") is not None:
            metadata["provider_cost_usd"] = usage["cost"]
        for details_key, token_key in (
            ("completion_tokens_details", "reasoning_tokens"),
            ("prompt_tokens_details", "cached_tokens"),
        ):
            details = usage.get(details_key)
            if isinstance(details, dict) and details.get(token_key) is not None:
                metadata[token_key] = details[token_key]
        reported_usage = resolve_reported_usage(
            usage.get("prompt_tokens"),
            usage.get("completion_tokens"),
            usage.get("total_tokens"),
            content=content,
        )
        usage_estimated = reported_usage is None
        if reported_usage is None:
            prompt_tokens, completion_tokens, total_tokens = 0, 0, 0
        else:
            prompt_tokens, completion_tokens, total_tokens = reported_usage

        cost = self._calculate_cost(prompt_tokens, completion_tokens, model_name)

        # Extract finish reason
        finish_reason = choices[0].get("finish_reason") or "completed"

        if not has_usable_text:
            return ModelResponse(
                request_id=request.request_id,
                content=content,
                model_name=model_name,
                provider=self.provider_name,
                completion_tokens=completion_tokens,
                prompt_tokens=prompt_tokens,
                total_tokens=total_tokens,
                usage_estimated=usage_estimated,
                latency_ms=latency_ms,
                processing_time_ms=latency_ms,
                confidence_score=0.0,
                success=False,
                error_message="OpenRouter error: empty_response",
                error_type="empty_response",
                metadata=metadata,
                cost_estimate=cost,
                finish_reason=finish_reason,
            )

        # Estimate confidence based on response characteristics
        confidence = self._estimate_confidence(content, request)

        return ModelResponse(
            request_id=request.request_id,
            content=content,
            model_name=model_name,
            provider=self.provider_name,
            completion_tokens=completion_tokens,
            prompt_tokens=prompt_tokens,
            total_tokens=total_tokens,
            usage_estimated=usage_estimated,
            latency_ms=latency_ms,
            processing_time_ms=latency_ms,
            confidence_score=confidence,
            metadata=metadata,
            success=True,
            cost_estimate=cost,
            finish_reason=finish_reason,
        )

    def _estimate_confidence(self, content: str | None, request: ModelRequest) -> float:
        """Estimate confidence score for the response.

        Simple heuristic based on response characteristics.
        More sophisticated scoring could incorporate model-specific signals.

        Args:
            content: Generated content
            request: Original request

        Returns:
            Confidence score between 0.0 and 1.0
        """
        base_confidence = 0.85
        text = content or ""

        # Adjust based on response length
        if len(text) < 10:
            base_confidence -= 0.2
        elif len(text) > 100:
            base_confidence += 0.05

        # Adjust based on complexity
        if request.complexity_score > 0.7:
            base_confidence -= 0.05

        return min(max(base_confidence, 0.0), 1.0)

    async def stream(
        self, request: ModelRequest, model_name: str | None = None
    ) -> AsyncGenerator[str, None]:
        """Stream response - not implemented for OpenRouter.

        Falls back to non-streaming generation and yields the full result.

        Args:
            request: ModelRequest with query and parameters
            model_name: Optional explicit model override

        Yields:
            Response content as a single chunk
        """
        response = await self.generate(request, model_name)

        if (
            response.success
            and isinstance(response.content, str)
            and response.content.strip()
        ):
            yield response.content
        else:
            yield f"Error: {response.error_message or 'empty response'}"

    async def health_check(self) -> ProviderHealthStatus:
        """Perform OpenRouter-specific health check.

        Tests API connectivity with a simple generation request.
        Also exposes stale_slugs state for monitoring.

        Returns:
            ProviderHealthStatus with current health information
        """
        # Test with a simple request
        test_request = ModelRequest(
            prompt="What is 2+2?",
            max_tokens=10,
            timeout_seconds=15,
            metadata={"tier": "simple"},  # health probe uses the cheap tier
        )

        start_time = datetime.now()
        response = await self.generate(test_request)
        latency = (datetime.now() - start_time).total_seconds() * 1000

        self.health_status.healthy = response.success
        self.health_status.last_check = datetime.now()
        self.health_status.avg_latency_ms = latency

        if response.success:
            if "4" in response.content:
                self.health_status.api_status = "operational"
            else:
                self.health_status.api_status = "degraded"
        else:
            self.health_status.api_status = "error"
            self.health_status.last_error = response.error_message

        # Surface stale slugs in health status metadata for monitoring/alerting
        if self.stale_slugs:
            if self.health_status.api_status == "operational":
                self.health_status.api_status = "degraded"
            if not hasattr(self.health_status, "metadata"):
                self.health_status.metadata = {}  # type: ignore[attr-defined]
            self.health_status.metadata["stale_slugs"] = self.stale_slugs  # type: ignore[attr-defined]

        return self.health_status

    async def validate_request(self, request: ModelRequest) -> bool:
        """Validate OpenRouter-specific request requirements.

        Args:
            request: ModelRequest to validate

        Returns:
            True if request is valid, False otherwise
        """
        if not await super().validate_request(request):
            return False

        # OpenRouter-specific validations
        if request.max_tokens > 8000:
            return False  # General output limit for most models
        if request.seed is not None and (
            type(request.seed) is not int or not 0 <= request.seed < 2**31
        ):
            return False

        estimated_tokens = len((request.prompt or "").split()) * 1.3
        return estimated_tokens <= 100000

    async def close(self) -> None:
        """Clean up HTTP client resources."""
        if self.client:
            await self.client.aclose()
            self.client = None


__all__ = ["OpenRouterProvider"]
