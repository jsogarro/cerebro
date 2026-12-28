"""
Gemini Provider Implementation

Integrates with Google's Gemini models for multimodal capabilities and
reliable general-purpose text generation. Builds on the existing Gemini
service in the research platform.
"""

import asyncio
from collections.abc import AsyncGenerator
from datetime import datetime
from typing import TYPE_CHECKING, Any

from structlog import get_logger

from .base_provider import (
    BaseProvider,
    ModelCapability,
    ModelRequest,
    ModelResponse,
    ProviderHealthStatus,
    ProviderHttpError,
    log_sanitized_provider_error,
    resolve_reported_usage,
    track_provider_dispatch,
)

if TYPE_CHECKING:
    from src.services.gemini_service import GeminiGenerationOptions, GeminiService

try:
    from src.services.gemini_service import (
        GeminiGenerationOptions as GeminiGenerationOptionsClass,
    )
    from src.services.gemini_service import GeminiService as GeminiServiceClass

    GEMINI_SERVICE_AVAILABLE = True
except ImportError:
    # Optional dep fallback: rebind names to None when the real classes are unavailable.
    GeminiServiceClass = None  # type: ignore[assignment,misc]
    GeminiGenerationOptionsClass = None  # type: ignore[assignment,misc]
    GEMINI_SERVICE_AVAILABLE = False

logger = get_logger(__name__)


class GeminiProvider(BaseProvider):
    """
    Google Gemini model provider for multimodal and general-purpose tasks.

    Builds on the existing research platform's Gemini integration while
    extending it to support the AI Brain's routing and optimization features.

    Gemini excels at:
    - Multimodal understanding (text, images, documents)
    - General-purpose text generation
    - Reliable and consistent performance
    - Good balance of cost and quality
    """

    def __init__(self, config: dict[str, Any]):
        """Initialize Gemini provider."""
        super().__init__(config)

        # Gemini-specific configuration
        self.api_key = config.get("api_key")
        self.default_model = config.get("default_model", "gemini-2.5-flash")

        if not self.api_key:
            raise ValueError("Gemini API key is required")

        self.gemini_service: GeminiService | None = None
        if GEMINI_SERVICE_AVAILABLE and GeminiServiceClass is not None:
            self.gemini_service = GeminiServiceClass(self.api_key)
        else:
            logger.warning("GeminiService not available, using direct API calls")

        # Model specifications
        self.model_specs = {
            "gemini-2.5-flash": {
                "context_window": 1000000,
                "cost_per_1k_tokens": 0.001,
                "max_output_tokens": 65536,
                "capabilities": [
                    "text_generation",
                    "chat",
                    "reasoning",
                    "analysis",
                    "multimodal",
                ],
                "strengths": ["general_purpose", "reliable", "balanced", "multimodal"],
            },
            "gemini-pro": {
                "context_window": 100000,
                "cost_per_1k_tokens": 0.001,
                "max_output_tokens": 8000,
                "capabilities": ["text_generation", "chat", "reasoning", "analysis"],
                "strengths": ["general_purpose", "reliable", "balanced"],
            },
            "gemini-pro-vision": {
                "context_window": 100000,
                "cost_per_1k_tokens": 0.0015,
                "max_output_tokens": 8000,
                "capabilities": ["text_generation", "multimodal", "vision"],
                "strengths": ["multimodal", "vision", "image_analysis"],
            },
            "gemini-ultra": {
                "context_window": 100000,
                "cost_per_1k_tokens": 0.003,
                "max_output_tokens": 8000,
                "capabilities": [
                    "text_generation",
                    "chat",
                    "reasoning",
                    "analysis",
                    "multimodal",
                ],
                "strengths": ["high_quality", "complex_reasoning", "premium"],
            },
        }

    def _get_provider_name(self) -> str:
        return "gemini"

    def _get_supported_capabilities_legacy(self) -> list[ModelCapability]:
        return [
            ModelCapability.TEXT_GENERATION,
            ModelCapability.CHAT,
            ModelCapability.REASONING,
            ModelCapability.ANALYSIS,
            ModelCapability.MULTIMODAL,
        ]

    def _get_supported_models_legacy(self) -> list[str]:
        return list(self.model_specs.keys())

    def _get_model_context_window(self, model_name: str) -> int:
        if self._config_loaded and model_name in self._model_specs:
            return int(self._model_specs[model_name].context_window)
        context = self.model_specs.get(model_name, {}).get("context_window", 100000)
        if isinstance(context, int):
            return context
        return 100000

    def _get_model_max_output_tokens(self, model_name: str) -> int:
        limit = self.model_specs.get(model_name, {}).get("max_output_tokens", 8000)
        if isinstance(limit, int):
            return limit
        return 8000

    def _get_model_cost_legacy(self, model_name: str) -> float:
        cost = self.model_specs.get(model_name, {}).get("cost_per_1k_tokens", 0.001)
        if isinstance(cost, (int, float)):
            return float(cost)
        return 0.001

    @track_provider_dispatch
    async def generate(
        self, request: ModelRequest, model_name: str | None = None
    ) -> ModelResponse:
        """Generate response using Gemini models."""

        await self.ensure_configuration_loaded()

        model_name = model_name or self.default_model

        if not await self.validate_request(request, model_name=model_name):
            return self._create_error_response(
                request, ValueError("Invalid request"), "validation_error"
            )

        if not self.supports_model(model_name):
            return self._create_error_response(
                request, ValueError(f"Unsupported model: {model_name}"), "model_error"
            )

        start_time = datetime.now()

        try:
            # Use existing Gemini service if available
            if self.gemini_service:
                response = await self._generate_via_service(
                    request, model_name, start_time
                )
            else:
                response = await self._generate_via_direct_api(
                    request, model_name, start_time
                )

            return await self._postprocess_response(response, request)

        except Exception as e:
            safe_error = log_sanitized_provider_error(
                logger, "Gemini generation failed", "Gemini", e
            )
            return self._create_error_response(
                request, ProviderHttpError(safe_error), "generation_error"
            )

    def _resolve_max_output_tokens(
        self, requested_max_tokens: int, model_name: str
    ) -> int:
        if self._config_loaded and model_name in self._model_specs:
            configured_limit = int(self._model_specs[model_name].max_output_tokens)
            return min(requested_max_tokens, configured_limit)
        legacy_limit = self.model_specs.get(model_name, {}).get("max_output_tokens")
        if isinstance(legacy_limit, int):
            return min(requested_max_tokens, legacy_limit)
        return requested_max_tokens

    async def _generate_via_service(
        self, request: ModelRequest, model_name: str, start_time: datetime
    ) -> ModelResponse:
        """Generate using existing GeminiService."""

        if request.messages:
            # Use chat format
            prompt = self._convert_messages_to_prompt(request.messages)
        else:
            prompt = request.prompt

        if request.system_prompt:
            prompt = f"{request.system_prompt}\n\n{prompt}"

        if not self.gemini_service:
            raise ValueError("GeminiService not available")

        options: GeminiGenerationOptions | None = None
        if GeminiGenerationOptionsClass is not None:
            options = GeminiGenerationOptionsClass(
                model_name=model_name,
                max_output_tokens=self._resolve_max_output_tokens(
                    request.max_tokens, model_name
                ),
                temperature=request.temperature,
                top_p=request.top_p,
                top_k=request.top_k,
                use_model_sampling_defaults=False,
            )

        try:
            # The provider records this call itself, so the service must not.
            generated = await self.gemini_service.generate_content_result(
                prompt, record_metrics=False, options=options
            )
            service_text = generated.content

            end_time = datetime.now()
            latency_ms = int((end_time - start_time).total_seconds() * 1000)

            reported_usage = resolve_reported_usage(
                generated.prompt_tokens,
                generated.completion_tokens,
                generated.total_tokens,
                content=service_text,
            )
            usage_estimated = reported_usage is None
            if reported_usage is None:
                prompt_tokens = int(len(prompt.split()) * 1.3)
                completion_tokens = int(len(service_text.split()) * 1.3)
                total_tokens = prompt_tokens + completion_tokens
            else:
                prompt_tokens, completion_tokens, total_tokens = reported_usage

            cost = self._calculate_cost(prompt_tokens, completion_tokens, model_name)
            confidence = self._calculate_confidence_score(service_text, request)

            return ModelResponse(
                request_id=request.request_id,
                content=service_text,
                model_name=model_name,
                provider=self.provider_name,
                completion_tokens=completion_tokens,
                prompt_tokens=prompt_tokens,
                total_tokens=total_tokens,
                usage_estimated=usage_estimated,
                latency_ms=latency_ms,
                processing_time_ms=latency_ms,
                confidence_score=confidence,
                success=True,
                cost_estimate=cost,
                finish_reason=generated.finish_reason or "completed",
            )

        except Exception as e:
            safe_error = log_sanitized_provider_error(
                logger, "Gemini service call failed", "Gemini", e
            )
            raise ProviderHttpError(safe_error) from None

    async def _generate_via_direct_api(
        self, request: ModelRequest, model_name: str, start_time: datetime
    ) -> ModelResponse:
        """Generate using direct API calls (fallback)."""

        # This would implement direct Google AI API calls
        # For now, return a placeholder response
        end_time = datetime.now()
        latency_ms = int((end_time - start_time).total_seconds() * 1000)

        return ModelResponse(
            request_id=request.request_id,
            content="Direct API not implemented - please configure GeminiService",
            model_name=model_name,
            provider=self.provider_name,
            success=False,
            error_message="Direct API not implemented",
            error_type="not_implemented",
            latency_ms=latency_ms,
        )

    def _convert_messages_to_prompt(self, messages: list[dict[str, str]]) -> str:
        """Convert chat messages to a single prompt for Gemini."""
        prompt_parts = []

        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")

            if role == "system":
                prompt_parts.append(f"System: {content}")
            elif role == "user":
                prompt_parts.append(f"User: {content}")
            elif role == "assistant":
                prompt_parts.append(f"Assistant: {content}")

        return "\n\n".join(prompt_parts)

    def _calculate_confidence_score(self, content: str, request: ModelRequest) -> float:
        """Calculate confidence score for Gemini response."""

        base_confidence = 0.85  # Base confidence for Gemini (reliable)

        # Adjust based on response quality indicators
        if len(content) < 10:
            base_confidence -= 0.2
        elif len(content) > 100:
            base_confidence += 0.05

        # Gemini is generally reliable across task types
        if request.complexity_score > 0.7:
            base_confidence -= 0.05  # Slight decrease for very complex tasks

        # Multimodal requests (if supported)
        domain_str = request.domain if request.domain else ""
        if "vision" in domain_str or "image" in (request.prompt or "").lower():
            model_name_meta = (
                request.metadata.get("model_name", "")
                if hasattr(request, "metadata")
                else ""
            )
            if "gemini-pro-vision" in model_name_meta:
                base_confidence += 0.1  # Gemini Vision is strong

        return min(max(base_confidence, 0.0), 1.0)

    async def stream(
        self, request: ModelRequest, model_name: str | None = None
    ) -> AsyncGenerator[str, None]:
        """Stream response using Gemini models."""

        # Gemini typically doesn't support streaming in the same way
        # Fall back to generating full response and yielding it
        model_name = model_name or self.default_model

        response = await self.generate(request, model_name)

        if response.success:
            # Simulate streaming by yielding chunks
            content = response.content
            chunk_size = 20  # words per chunk
            words = content.split()

            for i in range(0, len(words), chunk_size):
                chunk_words = words[i : i + chunk_size]
                chunk = " ".join(chunk_words)
                yield chunk + " "

                # Small delay to simulate streaming
                await asyncio.sleep(0.1)
        else:
            yield f"Error: {response.error_message}"

    async def health_check(self) -> ProviderHealthStatus:
        """Perform Gemini-specific health check."""

        # Test with a simple request
        test_request = ModelRequest(
            prompt="What is 1 + 1?", max_tokens=10, timeout_seconds=15
        )

        start_time = datetime.now()
        response = await self.generate(test_request)
        latency = (datetime.now() - start_time).total_seconds() * 1000

        self.health_status.healthy = response.success
        self.health_status.last_check = datetime.now()
        self.health_status.avg_latency_ms = latency

        # Gemini-specific health indicators
        if response.success:
            if "2" in response.content:
                self.health_status.api_status = "operational"
            else:
                self.health_status.api_status = "degraded"
        else:
            self.health_status.api_status = "error"
            self.health_status.last_error = response.error_message

        return self.health_status

    async def validate_request(
        self, request: ModelRequest, model_name: str | None = None
    ) -> bool:
        """Validate Gemini-specific request requirements."""

        if not await super().validate_request(request):
            return False

        resolved_model = model_name or self.default_model
        if request.max_tokens > self._get_model_max_output_tokens(resolved_model):
            return False

        estimated_tokens = len((request.prompt or "").split()) * 1.3
        return estimated_tokens <= self._get_model_context_window(resolved_model)

    def get_model_info(self, model_name: str) -> dict[str, Any] | None:
        """Get Gemini model information."""

        if not self.supports_model(model_name):
            return None

        spec = self.model_specs.get(model_name, {})

        base_info: dict[str, Any] = {
            "name": model_name,
            "provider": self.provider_name,
            "capabilities": list(self.supported_capabilities),
            "context_window": spec.get("context_window"),
            "cost_per_1k_tokens": spec.get("cost_per_1k_tokens"),
            "max_output_tokens": spec.get("max_output_tokens"),
            "strengths": spec.get("strengths", []),
            "limitations": [
                "No streaming support",
                "Rate limited API",
                "Less specialized than domain-specific models",
            ],
        }

        if model_name in {"gemini-2.5-flash", "gemini-pro"}:
            base_info["best_for"] = [
                "General text generation",
                "Balanced cost/performance",
                "Reliable responses",
                "Research tasks",
            ]
        elif model_name == "gemini-pro-vision":
            base_info["best_for"] = [
                "Image analysis",
                "Multimodal tasks",
                "Document processing",
                "Visual reasoning",
            ]
            base_info["capabilities"].append(ModelCapability.MULTIMODAL)
        elif model_name == "gemini-ultra":
            base_info["best_for"] = [
                "Complex reasoning",
                "High-quality outputs",
                "Critical applications",
                "Premium tasks",
            ]

        return base_info

    def supports_multimodal(self, model_name: str) -> bool:
        """Check if a specific model supports multimodal inputs."""
        if self._config_loaded and self.model_config_manager is not None:
            spec = self._model_specs.get(model_name)
            if spec is None or not spec.enabled:
                return False
            return any(
                (cap.value if hasattr(cap, "value") else str(cap))
                == ModelCapability.MULTIMODAL.value
                for cap in spec.capabilities
            )
        legacy_spec = self.model_specs.get(model_name)
        if legacy_spec is not None:
            capabilities = legacy_spec.get("capabilities")
            if isinstance(capabilities, (list, tuple, set)):
                return any(
                    (cap.value if hasattr(cap, "value") else str(cap))
                    == ModelCapability.MULTIMODAL.value
                    for cap in capabilities
                )
        return "vision" in model_name or "ultra" in model_name

    def get_rate_limits(self) -> dict[str, int]:
        """Get current rate limits for Gemini API."""
        return {
            "requests_per_minute": 60,
            "requests_per_day": 1500,
            "tokens_per_minute": 100000,
        }


__all__ = ["GeminiProvider"]
