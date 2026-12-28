"""
Base Provider Interface for Foundation Models

Defines the abstract interface that all foundation model providers must implement.
This ensures consistent behavior across different model providers while allowing
for provider-specific optimizations and capabilities.

Now supports dynamic model configuration loading from YAML files instead of
hard-coded specifications.
"""

import asyncio
import json
import re
import uuid
from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator, Callable, Coroutine
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from enum import Enum
from functools import wraps
from typing import TYPE_CHECKING, Any, ClassVar, Optional, ParamSpec, TypeGuard

import httpx
import yaml  # type: ignore[import-untyped]
from structlog import get_logger

from src.core.observability import LLMCallMetrics, record_llm_call
from src.services.model_invocation import MODEL_PRICING

if TYPE_CHECKING:
    from ..config.model_config_manager import ModelConfigManager
    from ..config.model_schemas import ModelSpecification, ProviderConfiguration

logger = get_logger(__name__)

_SAFE_ERROR_TOKEN_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,64}$")


def _safe_error_token(value: object) -> str | None:
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    if isinstance(value, str):
        stripped = value.strip()
        if stripped and _SAFE_ERROR_TOKEN_RE.match(stripped):
            return stripped
    return None


def _is_token_count(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def resolve_reported_usage(
    prompt_tokens: object,
    completion_tokens: object,
    total_tokens: object,
    *,
    content: str | None,
) -> tuple[int, int, int] | None:
    """Return ``(prompt, completion, total)`` only for a complete, consistent breakdown."""
    if not (_is_token_count(prompt_tokens) and _is_token_count(completion_tokens)):
        return None
    if total_tokens is None:
        resolved_total = prompt_tokens + completion_tokens
    elif _is_token_count(total_tokens):
        resolved_total = total_tokens
    else:
        return None
    if resolved_total <= 0 or prompt_tokens + completion_tokens != resolved_total:
        return None
    if content and completion_tokens == 0:
        return None
    return prompt_tokens, completion_tokens, resolved_total


class ProviderHttpError(RuntimeError):
    """Content-free provider error carrying only HTTP status and safe error type/code tokens."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        provider_error_type: str | None = None,
        provider_error_code: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.provider_error_type = provider_error_type
        self.provider_error_code = provider_error_code

    @classmethod
    def from_payload(
        cls,
        provider: str,
        status_code: int,
        payload: object,
    ) -> "ProviderHttpError":
        status = int(status_code)
        err_type: str | None = None
        err_code: str | None = None
        if isinstance(payload, dict):
            err_obj = payload.get("error")
            if isinstance(err_obj, dict):
                err_type = _safe_error_token(
                    err_obj.get("type") or err_obj.get("status")
                )
                err_code = _safe_error_token(err_obj.get("code"))
            else:
                err_type = _safe_error_token(payload.get("type"))
                err_code = _safe_error_token(payload.get("code"))
        parts = [f"{provider} API error: status={status}"]
        if err_type is not None:
            parts.append(f"type={err_type}")
        if err_code is not None:
            parts.append(f"code={err_code}")
        return cls(
            " ".join(parts),
            status_code=status,
            provider_error_type=err_type,
            provider_error_code=err_code,
        )

    @classmethod
    def from_response(
        cls, provider: str, response: httpx.Response
    ) -> "ProviderHttpError":
        try:
            payload = json.loads(response.content.decode("utf-8", errors="replace"))
        except (ValueError, TypeError):
            payload = None
        return cls.from_payload(provider, response.status_code, payload)


def sanitize_provider_error(provider: str, error: BaseException) -> str:
    """Return a content-free error description with only status, type, and code tokens."""
    if isinstance(error, ProviderHttpError):
        return str(error)
    if isinstance(error, httpx.HTTPStatusError) and error.response is not None:
        return str(ProviderHttpError.from_response(provider, error.response))
    status_val = getattr(error, "status_code", None)
    if not isinstance(status_val, int):
        code_attr = getattr(error, "code", None)
        if isinstance(code_attr, int) and not isinstance(code_attr, bool):
            status_val = code_attr
    err_type = _safe_error_token(
        getattr(error, "provider_error_type", None) or getattr(error, "status", None)
    )
    err_code = _safe_error_token(getattr(error, "provider_error_code", None))
    parts = [f"{provider} error: {type(error).__name__}"]
    if isinstance(status_val, int) and not isinstance(status_val, bool):
        parts.append(f"status={status_val}")
    if err_type is not None:
        parts.append(f"type={err_type}")
    if err_code is not None:
        parts.append(f"code={err_code}")
    return " ".join(parts)


def log_sanitized_provider_error(
    log: Any, event: str, provider: str, error: BaseException
) -> str:
    """Log only the sanitized provider error without raw bodies or tracebacks."""
    safe_error = sanitize_provider_error(provider, error)
    log.error(event, error=safe_error)
    return safe_error


class ModelCapability(Enum):
    """Supported model capabilities."""

    TEXT_GENERATION = "text_generation"
    TEXT_COMPLETION = "text_completion"
    CHAT = "chat"
    CODE_GENERATION = "code_generation"
    REASONING = "reasoning"
    ANALYSIS = "analysis"
    MULTIMODAL = "multimodal"
    STREAMING = "streaming"
    FUNCTION_CALLING = "function_calling"


class ResponseFormat(Enum):
    """Supported response formats."""

    TEXT = "text"
    JSON = "json"
    STRUCTURED = "structured"
    STREAMING = "streaming"


@dataclass
class ModelRequest:
    """Standardized request format for all model providers."""

    # Request identification
    request_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: datetime = field(default_factory=datetime.now)

    # Core request data
    prompt: str = ""
    messages: list[dict[str, str]] = field(default_factory=list)  # For chat models
    system_prompt: str | None = None

    # Generation parameters
    max_tokens: int = 1000
    temperature: float | None = 0.7
    top_p: float | None = 0.9
    top_k: int | None = None

    # Response configuration
    response_format: ResponseFormat = ResponseFormat.TEXT
    stream: bool = False

    # Context and constraints
    context_window_usage: float = 0.0  # Percentage of context window used
    quality_requirements: dict[str, Any] = field(default_factory=dict)

    # Performance constraints
    timeout_seconds: int = 30
    max_retries: int = 2
    priority: str = "normal"  # low, normal, high, critical

    # Metadata
    user_id: str | None = None
    session_id: str | None = None
    domain: str | None = None
    complexity_score: float = 0.5
    metadata: dict[str, Any] = field(default_factory=dict)
    seed: int | None = None
    generation_strict: bool = False
    cache_bypass: bool = False
    reasoning_effort: str | None = None
    include_usage: bool = False

    def sampling_params(self) -> dict[str, float]:
        return {
            key: value
            for key, value in (("temperature", self.temperature), ("top_p", self.top_p))
            if value is not None
        }


@dataclass
class ModelResponse:
    """Standardized response format from all model providers."""

    # Response identification
    request_id: str
    response_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: datetime = field(default_factory=datetime.now)

    # Core response data
    content: str = ""
    structured_content: dict[str, Any] | None = None

    # Generation metadata
    model_name: str = ""
    provider: str = ""
    completion_tokens: int = 0
    prompt_tokens: int = 0
    total_tokens: int = 0

    # Performance metrics
    latency_ms: int = 0
    processing_time_ms: int = 0
    queue_time_ms: int = 0

    # Quality metrics
    confidence_score: float = 0.0
    quality_indicators: dict[str, float] = field(default_factory=dict)

    # Status and error handling
    success: bool = True
    error_message: str | None = None
    error_type: str | None = None
    retry_count: int = 0

    # True when the token counts are the adapter's own estimate, not the
    # provider's report; an estimate is never charged as measured usage.
    usage_estimated: bool = False

    # Cost information
    cost_estimate: float = 0.0
    cost_breakdown: dict[str, float] = field(default_factory=dict)

    # Additional metadata
    finish_reason: str = "completed"  # completed, length, stop, error
    metadata: dict[str, Any] = field(default_factory=dict)
    # The router refused every candidate before dispatch.
    request_unsent: bool = False
    seed_sent: int | None = None


@dataclass
class _Dispatch:
    sent: bool = False
    seed: int | None = None


_dispatch: ContextVar[_Dispatch | None] = ContextVar("provider_dispatch", default=None)
_Params = ParamSpec("_Params")


def mark_provider_dispatch(seed: int | None = None) -> None:
    dispatch = _dispatch.get()
    if dispatch is not None:
        dispatch.sent = True
        dispatch.seed = seed


@dataclass
class _GenerationBody(httpx.AsyncByteStream):
    content: bytes
    seed: int | None

    async def __aiter__(self) -> AsyncGenerator[bytes]:
        # The transport pulls the body after client-side admission and before
        # a lost response can obscure that the request may have been billed.
        mark_provider_dispatch(self.seed)
        yield self.content


async def post_provider_json(
    client: httpx.AsyncClient,
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    seed: int | None,
) -> httpx.Response:
    content = httpx.Request("POST", url, json=payload).content
    response = await client.post(
        url,
        headers={**headers, "Content-Length": str(len(content))},
        content=_GenerationBody(content, seed),
    )
    # A transport can return a response without consuming the request body.
    mark_provider_dispatch(seed)
    return response


def track_provider_dispatch(
    generate: Callable[_Params, Coroutine[Any, Any, ModelResponse]],
) -> Callable[_Params, Coroutine[Any, Any, ModelResponse]]:
    """Carry transport evidence through local refusals and adapter error responses."""

    @wraps(generate)
    async def tracked(*args: _Params.args, **kwargs: _Params.kwargs) -> ModelResponse:
        dispatch = _Dispatch()
        token = _dispatch.set(dispatch)
        try:
            response = await generate(*args, **kwargs)
            response.request_unsent = not dispatch.sent
            response.seed_sent = dispatch.seed
            return response
        finally:
            _dispatch.reset(token)
            if dispatch.sent:
                mark_provider_dispatch(dispatch.seed)

    return tracked


@dataclass
class ProviderHealthStatus:
    """Health status information for a model provider."""

    provider_name: str
    healthy: bool = True
    last_check: datetime = field(default_factory=datetime.now)

    # Performance metrics
    avg_latency_ms: float = 0.0
    success_rate: float = 1.0
    requests_per_minute: int = 0

    # Capacity information
    current_load: float = 0.0  # 0.0 - 1.0
    queue_length: int = 0
    available_capacity: float = 1.0

    # Error information
    recent_errors: list[str] = field(default_factory=list)
    last_error: str | None = None
    error_rate: float = 0.0

    # Provider-specific status
    api_status: str = "operational"
    rate_limit_remaining: int | None = None
    rate_limit_reset: datetime | None = None


class BaseProvider(ABC):
    """
    Abstract base class for all foundation model providers.

    Defines the interface that must be implemented by all provider classes
    to ensure consistent behavior and enable the model router to work
    seamlessly with different providers.

    Now supports dynamic model configuration loading from the ModelConfigManager.
    """

    strict_generation_supported: ClassVar[bool] = False

    def __init__(
        self,
        config: dict[str, Any],
        model_config_manager: Optional["ModelConfigManager"] = None,
    ):
        """
        Initialize the provider with configuration.

        Args:
            config: Provider-specific configuration
            model_config_manager: Optional model configuration manager
        """
        self.config = config
        self.model_config_manager = model_config_manager
        self.provider_name = self._get_provider_name()

        # Dynamic configuration support
        self._provider_config: ProviderConfiguration | None = None
        self._model_specs: dict[str, ModelSpecification] = {}
        self._config_loaded = False
        self._config_lock = asyncio.Lock()

        # Legacy support - will be populated from configuration
        self.supported_capabilities: list[ModelCapability] = []
        self.supported_models: list[str] = []

        # Performance tracking
        self.request_count = 0
        self.error_count = 0
        self.total_latency_ms = 0

        # Health monitoring
        self.last_health_check = datetime.now()
        self.health_status = ProviderHealthStatus(provider_name=self.provider_name)

        logger.info("Initialized provider", provider_name=self.provider_name)

    @abstractmethod
    def _get_provider_name(self) -> str:
        """Return the name of this provider."""
        pass

    async def load_configuration(self) -> None:
        """Load model configurations for this provider."""

        if not self.model_config_manager:
            # Fallback to legacy hard-coded configuration
            self.supported_capabilities = self._get_supported_capabilities_legacy()
            self.supported_models = self._get_supported_models_legacy()
            self._config_loaded = True
            logger.warning(
                "Provider using legacy configuration",
                provider_name=self.provider_name,
            )
            return

        try:
            self._provider_config = (
                await self.model_config_manager.get_provider_configuration(
                    self.provider_name
                )
            )

            if not self._provider_config or not self._provider_config.enabled:
                logger.warning(
                    f"Provider {self.provider_name} is disabled or not configured"
                )
                self.supported_models = []
                self.supported_capabilities = []
                self._config_loaded = True
                return

            self._model_specs = await self.model_config_manager.get_models_for_provider(
                self.provider_name
            )

            self.supported_models = list(self._model_specs.keys())

            # Collect all capabilities from models
            capabilities_set = set()
            for model_spec in self._model_specs.values():
                capabilities_set.update(model_spec.capabilities)

            # Convert to legacy format for compatibility
            from ..config.model_schemas import ModelCapability as ConfigCapability

            legacy_capability_mapping = {
                ConfigCapability.TEXT_GENERATION: ModelCapability.TEXT_GENERATION,
                ConfigCapability.CHAT: ModelCapability.CHAT,
                ConfigCapability.CODE_GENERATION: ModelCapability.CODE_GENERATION,
                ConfigCapability.REASONING: ModelCapability.REASONING,
                ConfigCapability.ANALYSIS: ModelCapability.ANALYSIS,
                ConfigCapability.MULTIMODAL: ModelCapability.MULTIMODAL,
                ConfigCapability.STREAMING: ModelCapability.STREAMING,
                ConfigCapability.FUNCTION_CALLING: ModelCapability.FUNCTION_CALLING,
            }

            self.supported_capabilities = []
            for config_cap in capabilities_set:
                if isinstance(config_cap, str):
                    try:
                        config_cap_enum = ConfigCapability(config_cap)
                        if config_cap_enum in legacy_capability_mapping:
                            self.supported_capabilities.append(
                                legacy_capability_mapping[config_cap_enum]
                            )
                    except ValueError:
                        logger.warning("Unknown capability", capability=config_cap)

            self._config_loaded = True
            logger.info(
                "Loaded provider configuration",
                provider_name=self.provider_name,
                model_count=len(self.supported_models),
                capability_count=len(self.supported_capabilities),
            )

        except (OSError, ValueError, yaml.YAMLError, RuntimeError) as e:
            logger.error(
                "Failed to load provider configuration",
                provider_name=self.provider_name,
                error=str(e),
                exc_info=True,
            )
            # Fallback to legacy configuration
            self.supported_capabilities = self._get_supported_capabilities_legacy()
            self.supported_models = self._get_supported_models_legacy()
            self._config_loaded = True

    def _get_supported_capabilities_legacy(self) -> list[ModelCapability]:
        """
        Legacy method for hard-coded capabilities.
        Should be implemented by subclasses for backward compatibility.
        """
        return []

    def _get_supported_models_legacy(self) -> list[str]:
        """
        Legacy method for hard-coded models.
        Should be implemented by subclasses for backward compatibility.
        """
        return []

    @abstractmethod
    async def generate(
        self, request: ModelRequest, model_name: str | None = None
    ) -> ModelResponse:
        """
        Generate a response using the specified model.

        Args:
            request: The model request to process
            model_name: Specific model to use (optional)

        Returns:
            ModelResponse with generated content and metadata
        """
        pass

    async def stream(
        self, request: ModelRequest, model_name: str | None = None
    ) -> AsyncGenerator[str, None]:
        """
        Stream a response using the specified model.

        Args:
            request: The model request to process
            model_name: Specific model to use (optional)

        Yields:
            Partial response content as it's generated
        """
        # Default implementation falls back to non-streaming
        response = await self.generate(request, model_name)
        yield response.content

    async def health_check(self) -> ProviderHealthStatus:
        """
        Check the health status of this provider.

        Returns:
            ProviderHealthStatus with current health information
        """
        # Basic health check with a simple request
        test_request = ModelRequest(prompt="Hello", max_tokens=5, timeout_seconds=10)

        start_time = datetime.now()
        response = await self.generate(test_request)
        latency = (datetime.now() - start_time).total_seconds() * 1000

        self.health_status.healthy = response.success
        self.health_status.last_check = datetime.now()
        self.health_status.avg_latency_ms = latency

        if not response.success:
            self.health_status.last_error = response.error_message
            self.health_status.recent_errors.append(
                f"{datetime.now()}: {response.error_message}"
            )
            # Keep only recent errors (last 10)
            self.health_status.recent_errors = self.health_status.recent_errors[-10:]

        return self.health_status

    def supports_capability(self, capability: ModelCapability) -> bool:
        """Check if this provider supports a specific capability."""
        return capability in self.supported_capabilities

    def supports_model(self, model_name: str) -> bool:
        """Check if this provider supports a specific model."""
        return model_name in self.supported_models

    def get_model_info(self, model_name: str) -> dict[str, Any] | None:
        """Get information about a specific model."""
        if not self.supports_model(model_name):
            return None

        return {
            "name": model_name,
            "provider": self.provider_name,
            "capabilities": self.supported_capabilities,
            "context_window": self._get_model_context_window(model_name),
            "cost_per_1k_tokens": self._get_model_cost(model_name),
        }

    def _get_model_context_window(self, model_name: str) -> int:
        """Get context window size for a specific model."""

        if self._config_loaded and model_name in self._model_specs:
            return int(self._model_specs[model_name].context_window)

        # Fallback to legacy implementation
        return self._get_model_context_window_legacy(model_name)

    def _get_model_cost(self, model_name: str) -> float:
        """Get cost per 1K tokens for a specific model."""

        if self._config_loaded and model_name in self._model_specs:
            return float(self._model_specs[model_name].cost_per_1k_tokens)

        # Fallback to legacy implementation
        return self._get_model_cost_legacy(model_name)

    def _get_model_context_window_legacy(self, model_name: str) -> int:
        """Legacy method for model context window."""
        return 4000

    def _get_model_cost_legacy(self, model_name: str) -> float:
        """Legacy method for model cost."""
        return 0.001

    def get_model_specification(
        self, model_name: str
    ) -> Optional["ModelSpecification"]:
        """Get complete model specification from configuration."""

        if self._config_loaded and model_name in self._model_specs:
            return self._model_specs[model_name]

        return None

    def get_provider_configuration(self) -> Optional["ProviderConfiguration"]:
        return self._provider_config

    async def ensure_configuration_loaded(self) -> None:
        """Ensure configuration is loaded before operations."""

        if self._config_loaded:
            return
        async with self._config_lock:
            if not self._config_loaded:
                await self.load_configuration()

    async def reload_configuration(self) -> None:
        """Reload configuration from the manager."""

        self._config_loaded = False
        await self.load_configuration()

    async def _preprocess_request(self, request: ModelRequest) -> ModelRequest:
        """Preprocess request before sending to model."""
        # Default implementation does no preprocessing
        return request

    async def _postprocess_response(
        self, response: ModelResponse, request: ModelRequest
    ) -> ModelResponse:
        """Postprocess response before returning."""
        self.request_count += 1
        if not response.success:
            self.error_count += 1
        self.total_latency_ms += response.latency_ms

        self.health_status.success_rate = (self.request_count - self.error_count) / max(
            self.request_count, 1
        )

        if self.request_count > 0:
            self.health_status.avg_latency_ms = (
                self.total_latency_ms / self.request_count
            )

        record_llm_call(
            LLMCallMetrics(
                provider=response.provider or self.provider_name,
                model=response.model_name,
                prompt_tokens=response.prompt_tokens,
                completion_tokens=response.completion_tokens,
                latency_ms=response.latency_ms,
                cost_usd=response.cost_estimate,
                request_id=response.request_id,
                success=response.success,
            )
        )

        return response

    def estimate_cost(
        self, prompt_tokens: int, completion_tokens: int, model_name: str | None
    ) -> Decimal:
        """Public reservation price of a call from published per-token rates."""
        if (
            isinstance(prompt_tokens, bool)
            or isinstance(completion_tokens, bool)
            or prompt_tokens < 0
            or completion_tokens < 0
        ):
            raise ValueError("token counts must be non-negative integers")
        pricing = MODEL_PRICING.get(model_name) if isinstance(model_name, str) else None
        if pricing is None:
            raise ValueError(f"no published pricing for model {model_name!r}")
        return (
            Decimal(prompt_tokens) * pricing.input_usd_per_token
            + Decimal(completion_tokens) * pricing.output_usd_per_token
        )

    def _calculate_cost(
        self, prompt_tokens: int, completion_tokens: int, model_name: str
    ) -> float:
        """Calculate cost for token usage."""
        pricing = MODEL_PRICING.get(model_name)
        if pricing is not None:
            return float(
                Decimal(prompt_tokens) * pricing.input_usd_per_token
                + Decimal(completion_tokens) * pricing.output_usd_per_token
            )
        total_tokens = prompt_tokens + completion_tokens
        cost_per_1k = self._get_model_cost(model_name)
        return (total_tokens / 1000) * cost_per_1k

    def _create_error_response(
        self, request: ModelRequest, error: Exception, error_type: str = "unknown"
    ) -> ModelResponse:
        return ModelResponse(
            request_id=request.request_id,
            model_name=getattr(request, "model_name", "unknown"),
            provider=self.provider_name,
            success=False,
            error_message=str(error),
            error_type=error_type,
            latency_ms=0,
            confidence_score=0.0,
        )

    async def validate_request(self, request: ModelRequest) -> bool:
        """Validate that the request can be processed by this provider."""
        # Basic validation
        if not request.prompt and not request.messages:
            return False

        if request.max_tokens <= 0:
            return False

        return request.temperature is None or 0 <= request.temperature <= 2

    def get_metrics(self) -> dict[str, Any]:
        """Get provider performance metrics."""
        return {
            "provider": self.provider_name,
            "total_requests": self.request_count,
            "error_count": self.error_count,
            "success_rate": self.health_status.success_rate,
            "avg_latency_ms": self.health_status.avg_latency_ms,
            "supported_models": self.supported_models,
            "health_status": self.health_status.healthy,
        }


__all__ = [
    "BaseProvider",
    "ModelCapability",
    "ModelRequest",
    "ModelResponse",
    "ProviderHealthStatus",
    "ResponseFormat",
    "resolve_reported_usage",
]
