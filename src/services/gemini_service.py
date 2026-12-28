"""
Gemini service for AI-powered research capabilities.

This service integrates with Google's Gemini API following functional programming principles.
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

import httpx
from langchain_google_genai import ChatGoogleGenerativeAI
from structlog import get_logger

from src.core.generation_record import ObserverFailureBoundary
from src.core.observability import LLMCallMetrics, record_llm_call
from src.core.tools.circuit import CircuitBreaker
from src.services.gemini_config import GeminiConfig
from src.services.gemini_limiter import RateLimiter
from src.services.model_invocation import (
    ModelCallResult,
    ModelInvocationContext,
    invoke_model,
)

logger = get_logger()


class GeminiCircuitOpenError(RuntimeError):
    """Recent calls kept failing, so this one was not attempted."""


@dataclass(frozen=True)
class GeminiResult:
    """One Gemini generation with the metadata the provider reported.

    A token count the provider did not report is ``None``, never zero.
    """

    content: str
    finish_reason: str | None
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None


@dataclass(frozen=True)
class GeminiGenerationOptions:
    """Per-request model and sampling overrides for a single GeminiService call."""

    model_name: str | None = None
    max_output_tokens: int | None = None
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    use_model_sampling_defaults: bool = True


def _invoke_kwargs(options: GeminiGenerationOptions | None) -> dict[str, Any]:
    if options is None:
        return {}
    candidates: dict[str, Any] = {
        "max_output_tokens": options.max_output_tokens,
        "temperature": options.temperature,
        "top_p": options.top_p,
        "top_k": options.top_k,
    }
    kwargs = {key: value for key, value in candidates.items() if value is not None}
    if not options.use_model_sampling_defaults:
        # The SDK omits explicit None but fills absent kwargs from the shared model.
        kwargs.update(temperature=options.temperature, top_p=options.top_p)
    return kwargs


async def invoke_gemini(
    ctx: ModelInvocationContext,
    gemini: GeminiService,
    prompt: str,
    options: GeminiGenerationOptions | None = None,
) -> ModelCallResult:
    from src.ai_brain.providers.base_provider import ModelRequest

    async def call(_remaining: float | None) -> Any:
        generated = await gemini.generate_content_result(prompt, options=options)
        return SimpleNamespace(
            success=True,
            content=generated.content,
            finish_reason=generated.finish_reason,
            prompt_tokens=generated.prompt_tokens,
            completion_tokens=generated.completion_tokens,
            total_tokens=generated.total_tokens,
            model_name=gemini.model_name,
            provider="gemini",
            cost_estimate=None,
        )

    request = None
    model_requested = None
    if ctx.observer is not None:
        with ObserverFailureBoundary():
            kwargs = _invoke_kwargs(options)
            config = getattr(gemini, "config", None)
            model_requested = (
                options.model_name
                if options and options.model_name
                else gemini.model_name
            )
            request = ModelRequest(
                prompt=prompt,
                temperature=kwargs.get(
                    "temperature", getattr(config, "temperature", None)
                ),
                top_p=kwargs.get("top_p", getattr(config, "top_p", None)),
            )
    return await invoke_model(
        ctx,
        call,
        request=request,
        model_requested=model_requested,
        estimated_tokens=len(prompt.encode("utf-8"))
        + (
            options.max_output_tokens if options and options.max_output_tokens else 2000
        ),
        price=None,
    )


_PROVIDER_SIDE_HTTP = frozenset({408, 429})


def _is_provider_side(error: BaseException) -> bool:
    """Whether a failure says the provider is unhealthy, not that the request was bad.

    Walks the cause chain because the SDK wrappers re-raise. Unclassified
    errors are the caller's: one tenant's oversized or malformed prompt must
    not open the breaker every other tenant shares.
    """
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, TimeoutError | OSError | httpx.TransportError):
            return True
        code = getattr(current, "code", None)
        if isinstance(code, int) and not isinstance(code, bool):
            return code >= 500 or code in _PROVIDER_SIDE_HTTP
        current = current.__cause__ or current.__context__
    return False


def _reported_count(usage: Any, key: str) -> int | None:
    value = usage.get(key) if isinstance(usage, Mapping) else None
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _result_from(message: Any) -> GeminiResult:
    usage = getattr(message, "usage_metadata", None)
    metadata = getattr(message, "response_metadata", None)
    finish = metadata.get("finish_reason") if isinstance(metadata, Mapping) else None
    return GeminiResult(
        content=str(message.text),
        finish_reason=finish if isinstance(finish, str) else None,
        prompt_tokens=_reported_count(usage, "input_tokens"),
        completion_tokens=_reported_count(usage, "output_tokens"),
        total_tokens=_reported_count(usage, "total_tokens"),
    )


class GeminiService:
    """
    Service for interacting with Google's Gemini API.

    This service follows functional programming principles:
    - All data transformations are pure functions
    - Immutable configuration
    - Side effects isolated in specific methods
    """

    def __init__(
        self,
        api_key: str | None = None,
        model_name: str | None = None,
        config: GeminiConfig | None = None,
        **kwargs: Any,
    ):
        """
        Initialize Gemini service.

        Args:
            api_key: Gemini API key (reads from env if not provided)
            model_name: Gemini model to use
            config: Complete configuration object
            **kwargs: Additional configuration overrides
        """
        # Use provided config or create from environment
        if config:
            self.config = config
        elif api_key:
            overrides = dict(kwargs)
            if model_name is not None:
                overrides["model_name"] = model_name
            self.config = replace(GeminiConfig.from_env(api_key=api_key), **overrides)
        else:
            self.config = GeminiConfig.from_env()

        # Store individual attributes for compatibility
        self.api_key = self.config.api_key
        self.model_name = self.config.model_name

        self.model = self._build_model(self.config.model_name)
        self._models: dict[str, ChatGoogleGenerativeAI] = {}

        self.rate_limiter = RateLimiter(
            rate_limit=kwargs.get("rate_limit", self.config.rate_limit),
            rate_period=kwargs.get("rate_period", self.config.rate_period),
            max_concurrent=kwargs.get("max_concurrent", self.config.max_concurrent),
        )

        # One breaker per service: a provider that keeps failing is not re-called
        # until its cooldown ends, and the refusal is its own error, not a value.
        self.circuit = CircuitBreaker()

        logger.info("gemini_service_initialized", model=self.config.model_name)

    def _build_model(self, model_name: str) -> ChatGoogleGenerativeAI:
        return ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=self.config.api_key,
            temperature=self.config.temperature,
            top_p=self.config.top_p,
            top_k=self.config.top_k,
            max_output_tokens=self.config.max_output_tokens,
            # The SDK default is 6 resends, each billed under one reservation.
            max_retries=1,
        )

    def _model_for(self, model_name: str | None) -> ChatGoogleGenerativeAI:
        if model_name is None or model_name == self.model_name:
            return self.model
        cached = self._models.get(model_name)
        if cached is None:
            cached = self._build_model(model_name)
            self._models[model_name] = cached
        return cached

    async def generate_content_result(
        self,
        prompt: str,
        *,
        record_metrics: bool = True,
        options: GeminiGenerationOptions | None = None,
    ) -> GeminiResult:
        """One Gemini call, one attempt, with the metadata the provider reported.

        Retrying is the caller's decision: a hidden retry here would spend again
        under a reservation that covers a single call. ``record_metrics=False``
        is for a caller that records the call itself (the provider adapter).
        """
        if not self.circuit.allows(datetime.now(UTC)):
            raise GeminiCircuitOpenError("gemini circuit is open")
        requested_model = options.model_name if options is not None else None
        effective_model = requested_model or self.model_name
        epoch = self.circuit.epoch
        started = time.monotonic()
        try:
            target_model = self._model_for(requested_model)
            invoke_kwargs = _invoke_kwargs(options)
        except BaseException as exc:
            from src.ai_brain.providers.base_provider import (
                log_sanitized_provider_error,
            )

            if isinstance(exc, Exception) and _is_provider_side(exc):
                self.circuit.record_failure(datetime.now(UTC), epoch=epoch)
            else:
                self.circuit.record_abandoned()
            log_sanitized_provider_error(logger, "gemini_api_error", "Gemini", exc)
            if record_metrics and isinstance(exc, Exception):
                self._record_call(
                    None, started, success=False, model_name=effective_model
                )
            raise
        try:
            async with self.rate_limiter.acquire():
                from src.ai_brain.providers.base_provider import mark_provider_dispatch

                mark_provider_dispatch()
                message = await target_model.ainvoke(prompt, **invoke_kwargs)
            result = _result_from(message)
        except BaseException as exc:
            from src.ai_brain.providers.base_provider import (
                ProviderHttpError,
                log_sanitized_provider_error,
            )

            if isinstance(exc, Exception) and _is_provider_side(exc):
                self.circuit.record_failure(datetime.now(UTC), epoch=epoch)
            else:
                # Cancelled or caller-caused: no evidence about the provider,
                # but a half-open trial slot must still go back.
                self.circuit.record_abandoned()
            safe_error = log_sanitized_provider_error(
                logger, "gemini_api_error", "Gemini", exc
            )
            if record_metrics and isinstance(exc, Exception):
                self._record_call(
                    None, started, success=False, model_name=effective_model
                )
            if (
                isinstance(exc, Exception)
                and not isinstance(exc, (GeminiCircuitOpenError, ProviderHttpError))
                and (
                    hasattr(exc, "response")
                    or isinstance(getattr(exc, "status_code", None), int)
                    or isinstance(getattr(exc, "code", None), int)
                )
            ):
                raise ProviderHttpError(safe_error) from None
            raise
        self.circuit.record_success(epoch=epoch)
        if record_metrics:
            self._record_call(result, started, success=True, model_name=effective_model)
        return result

    def _record_call(
        self,
        result: GeminiResult | None,
        started: float,
        *,
        success: bool,
        model_name: str | None = None,
    ) -> None:
        # Cost is not priced here, so it is recorded as 0.0 on the counter and
        # never presented as a measurement; budgets price calls at the provider.
        record_llm_call(
            LLMCallMetrics(
                provider="gemini",
                model=model_name or self.model_name,
                prompt_tokens=(result.prompt_tokens or 0) if result else 0,
                completion_tokens=(result.completion_tokens or 0) if result else 0,
                latency_ms=int((time.monotonic() - started) * 1000),
                cost_usd=0.0,
                success=success,
            )
        )

    async def _generate_content(
        self, prompt: str, *, options: GeminiGenerationOptions | None = None
    ) -> str:
        return (await self.generate_content_result(prompt, options=options)).content

    async def generate_content(self, prompt: str) -> str:
        """
        Public interface to generate content from Gemini.

        Used by all agent implementations to call the LLM.

        Args:
            prompt: The prompt to send to Gemini.

        Returns:
            Generated text response.
        """
        return await self._generate_content(prompt)

    async def generate_structured_content(
        self,
        prompt: str,
        schema: type[Any],
        max_retries: int = 0,
        *,
        max_output_tokens: int | None = None,
        invocation_context: ModelInvocationContext | None = None,
    ) -> Any:
        """
        Generate structured content from Gemini using Pydantic schema validation.

        Args:
            prompt: The prompt to send to Gemini.
            schema: Pydantic model class for output validation.
            max_retries: Extra calls allowed after a parse failure; each is a new
                billed request, so the default is none.
            max_output_tokens: Optional per-call output token cap forwarded on
                every attempt.

        Returns:
            Validated Pydantic model instance.

        Raises:
            Exception: If parsing fails after all retries.
        """
        from langchain_core.output_parsers import PydanticOutputParser

        parser = PydanticOutputParser(pydantic_object=schema)

        # Enhance prompt with format instructions
        format_instructions = parser.get_format_instructions()
        enhanced_prompt = f"{prompt}\n\n{format_instructions}"
        options = (
            GeminiGenerationOptions(max_output_tokens=max_output_tokens)
            if max_output_tokens is not None
            else None
        )

        async def generate() -> str:
            if invocation_context is None:
                return await self._generate_content(enhanced_prompt, options=options)
            result = await invoke_gemini(
                invocation_context, self, enhanced_prompt, options
            )
            if invocation_context.governed and not result.succeeded:
                raise ValueError(f"Gemini structured generation {result.status.value}")
            return result.content or ""

        last_error = None
        for attempt in range(max_retries + 1):
            try:
                response = await generate()
                parsed = parser.parse(response)
                logger.debug(
                    "structured_output_parsed",
                    attempt=attempt + 1,
                )
                return parsed

            except Exception as e:
                last_error = e
                logger.warning(
                    "structured_output_parse_failed",
                    attempt=attempt + 1,
                    max_attempts=max_retries + 1,
                    error=str(e),
                )
                if attempt < max_retries:
                    continue
                else:
                    logger.error(
                        "structured_output_parse_exhausted",
                        error=str(last_error),
                    )
                    raise

        # Should never reach here, but for type safety
        raise last_error if last_error else Exception("Unexpected parse failure")
