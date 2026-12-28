"""The one wrapper every governed external model call passes through.

Reserve, check guard and deadline, commit the dispatch marker, invoke, normalize,
settle: in that order, once per attempt. The reservation lives here and nowhere
else (not in the service, not in the provider), so a call cannot be counted
twice or not at all.

An attempt that may have reached the provider is never assumed free: an error,
a cancellation or a response without usage settles as unknown and keeps its
reservation as an uncertain bound. Only a call that provably never left, or one
the provider documents as unbilled, costs nothing.

There is exactly one attempt unless the caller raises ``max_attempts``. A retry
is taken only after :class:`UnbilledTransportError`, and each attempt gets its
own reservation and journal row.
"""

import asyncio
import hashlib
import uuid
from collections.abc import Awaitable, Callable, Collection, Mapping
from dataclasses import dataclass, field
from decimal import Decimal
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Protocol

from pydantic import TypeAdapter, ValidationError
from sqlalchemy.exc import SQLAlchemyError
from structlog import get_logger

from src.core.budget import (
    BudgetDimension,
    BudgetExceededError,
    BudgetLedger,
    ReportedUsage,
)
from src.core.generation_record import (
    COMPLETE_REASONS,
    FILTERED_REASONS,
    TRUNCATED_REASONS,
    GenerationObserver,
    GenerationRecord,
    Identifier,
    ObserverFailureBoundary,
    exported_finish_reason,
)
from src.core.kernel.component_keys import PROVIDER_KEYS
from src.core.otel import record_provider_span_outcome, trace_provider_span
from src.core.tracing import end_model_attempt, start_model_attempt

if TYPE_CHECKING:
    from src.ai_brain.providers.base_provider import ModelRequest

logger = get_logger()

MODEL_INVOCATION_CONTEXT_KEY = "model_invocation_context"
"""Task-context key under which a run's owner supplies its ``ModelInvocationContext``."""


class CallStatus(StrEnum):
    COMPLETE = "complete"
    TRUNCATED = "truncated"
    FILTERED = "filtered"
    EMPTY = "empty"
    FAILED = "failed"


class UsageCertainty(StrEnum):
    UNSENT = "unsent"
    REPORTED = "reported"
    UNKNOWN = "unknown"


class UnbilledTransportError(RuntimeError):
    """The request failed before reaching the provider, which documents no charge."""


class DeadlineExceededError(RuntimeError):
    """No time is left to start another external call."""


@dataclass(frozen=True)
class ModelPricing:
    """Published per-token rates (USD) and maximum output token allowance."""

    input_usd_per_token: Decimal
    output_usd_per_token: Decimal
    max_output_tokens: int


# Standard paid-tier Gemini API rates and output limit for gemini-2.5-flash.
# Input: $0.30 / 1M tokens; Output (including thinking): $2.50 / 1M tokens;
# Max output tokens: 65,536.
# Source: https://ai.google.dev/gemini-api/docs/pricing and
# https://ai.google.dev/gemini-api/docs/models (checked 2026-12-24).
MODEL_PRICING: dict[str, ModelPricing] = {
    # Judge rates are the highest OpenRouter lists across each model's providers,
    # so a reservation covers whichever provider serves. Output is capped by
    # OpenRouterProvider.
    # https://openrouter.ai/openai/gpt-5.4-mini (checked 2026-12-27)
    "openai/gpt-5.4-mini": ModelPricing(
        input_usd_per_token=Decimal("1.50") / Decimal(1_000_000),
        output_usd_per_token=Decimal("9") / Decimal(1_000_000),
        max_output_tokens=8_000,
    ),
    # https://openrouter.ai/x-ai/grok-4.3 (checked 2026-12-27)
    "x-ai/grok-4.3": ModelPricing(
        input_usd_per_token=Decimal("2.50") / Decimal(1_000_000),
        output_usd_per_token=Decimal("5") / Decimal(1_000_000),
        max_output_tokens=8_000,
    ),
    "gemini-2.5-flash": ModelPricing(
        input_usd_per_token=Decimal("0.30") / Decimal(1_000_000),
        output_usd_per_token=Decimal("2.50") / Decimal(1_000_000),
        max_output_tokens=65_536,
    ),
    # The deepseek-v3 catalog key routes to deepseek-v4-pro. Reservations use
    # peak cache-miss input and output rates and Cerebro's 8,000-token cap.
    # Source: https://api-docs.deepseek.com/quick_start/pricing (checked 2026-12-27).
    "deepseek-v3": ModelPricing(
        input_usd_per_token=Decimal("1.32") / Decimal(1_000_000),
        output_usd_per_token=Decimal("3.96") / Decimal(1_000_000),
        max_output_tokens=8_000,
    ),
    # Self-hosted Ollama models have no per-token API charge; max_output_tokens
    # matches configs/models/base.yaml.
    "llama3.3:70b": ModelPricing(
        input_usd_per_token=Decimal(0),
        output_usd_per_token=Decimal(0),
        max_output_tokens=4_000,
    ),
    "llama3.3:8b": ModelPricing(
        input_usd_per_token=Decimal(0),
        output_usd_per_token=Decimal(0),
        max_output_tokens=4_000,
    ),
    # OpenRouter default tier slugs (OPENROUTER_TIER_MAPPING):
    # deepseek/deepseek-chat uses the published provider ceiling across
    # OpenRouter's listed hosts (DeepInfra standard: $0.32 / $0.89 per 1M;
    # StreamLake undiscounted: $0.286 / $1.143 per 1M, discounted $0.2574 /
    # $1.029 per 1M) so reservations never under-price; max_output_tokens
    # matches OpenRouterProvider.validate_request.
    # Source: https://openrouter.ai/deepseek/deepseek-chat (checked 2026-12-27).
    "deepseek/deepseek-chat": ModelPricing(
        input_usd_per_token=Decimal("0.32") / Decimal(1_000_000),
        output_usd_per_token=Decimal("1.143") / Decimal(1_000_000),
        max_output_tokens=8_000,
    ),
    # anthropic/claude-sonnet-4.6 uses the published OpenRouter standard
    # routing rate ($3.00 input / $15.00 output per 1M tokens);
    # max_output_tokens matches OpenRouterProvider.validate_request.
    # Source: https://openrouter.ai/anthropic/claude-sonnet-4.6 (checked 2026-12-27).
    "anthropic/claude-sonnet-4.6": ModelPricing(
        input_usd_per_token=Decimal("3.00") / Decimal(1_000_000),
        output_usd_per_token=Decimal("15.00") / Decimal(1_000_000),
        max_output_tokens=8_000,
    ),
}


@dataclass(frozen=True)
class CallPrice:
    """The reservation's price at the pinned catalog rate, with its provenance.

    ``fixture`` marks an explicitly configured zero-price route (a local or test
    model); an unpriced route is ``None`` and is refused, never read as free.
    """

    cost_usd: Decimal
    digest: str
    fixture: bool = False


@dataclass(frozen=True)
class ModelCallResult:
    status: CallStatus
    content: str | None
    finish_reason: str | None
    provider: str | None
    model: str | None
    request_id: str | None
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None
    cost_usd: Decimal | None
    usage_certainty: UsageCertainty
    attempts: int
    error: str | None = None
    # The provider's own response, for callers not yet moved to this type.
    response: Any = field(default=None, compare=False, repr=False)

    @property
    def succeeded(self) -> bool:
        return self.status is CallStatus.COMPLETE


class CallJournal(Protocol):
    """The slice of ``ModelCallReservationRepository`` the wrapper drives."""

    async def reserve(
        self,
        call_id: str,
        *,
        tokens: int,
        cost_usd: Decimal,
        price_digest: str,
        fencing_token: int | None = None,
        attempt_ref: str | None = None,
    ) -> None: ...

    async def mark_may_have_sent(
        self, call_id: str, *, fencing_token: int | None = None
    ) -> None: ...

    async def settle_known(
        self,
        call_id: str,
        *,
        tokens: int,
        cost_usd: Decimal,
        fencing_token: int | None = None,
    ) -> bool: ...

    async def settle_unknown(
        self, call_id: str, *, fencing_token: int | None = None
    ) -> bool: ...

    async def release_unsent(
        self, call_id: str, *, fencing_token: int | None = None
    ) -> bool: ...


def _no_guard() -> None:
    return None


def _no_deadline() -> float | None:
    return None


@dataclass(frozen=True)
class ModelInvocationContext:
    """What a governed call needs from its owner: budget, lifetime and identity."""

    ledger: BudgetLedger | None = None
    journal: CallJournal | None = None
    # Seconds left before the owner's deadline, or None when it has none.
    remaining_seconds: Callable[[], float | None] = _no_deadline
    # Raises when the owner was cancelled or lost its lease.
    guard: Callable[[], None] = _no_guard
    fencing_token: int | None = None
    attempt_ref: str | None = None
    max_attempts: int = 1
    trace_parent: str | None = None
    observer: GenerationObserver | None = None
    workflow_attempt: int | None = None

    @property
    def governed(self) -> bool:
        return (
            self.ledger is not None
            or self.journal is not None
            or self.guard is not _no_guard
            or self.remaining_seconds is not _no_deadline
        )

    @classmethod
    def for_ledger(
        cls, ledger: BudgetLedger, *, observer: GenerationObserver | None = None
    ) -> "ModelInvocationContext":
        """Build the in-memory call context with the configured attempt cap."""
        from src.core.config import settings

        return cls(
            ledger=ledger,
            observer=observer,
            max_attempts=settings.MODEL_ROUTER_MAX_RETRIES,
        )


def price_digest(*parts: object) -> str:
    return hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()


def normalize_response(response: Any, *, attempts: int = 1) -> ModelCallResult:
    """Turn a provider response into a result; only a complete, non-empty one succeeds."""
    content = getattr(response, "content", None)
    raw_finish = getattr(response, "finish_reason", None)
    # A provider that reports no reason is taken at its word that it finished.
    finish = raw_finish if isinstance(raw_finish, str) else None
    total = getattr(response, "total_tokens", None)
    reported = (
        isinstance(total, int)
        and not isinstance(total, bool)
        and total > 0
        and not getattr(response, "usage_estimated", False)
    )
    error = getattr(response, "error_message", None)
    if not getattr(response, "success", False):
        status = CallStatus.FAILED
    elif finish in TRUNCATED_REASONS:
        status, error = CallStatus.TRUNCATED, f"finish reason {finish!r}"
    elif finish in FILTERED_REASONS:
        status, error = CallStatus.FILTERED, f"finish reason {finish!r}"
    elif finish is not None and finish not in COMPLETE_REASONS:
        status, error = CallStatus.FAILED, "unrecognized finish reason"
    elif not isinstance(content, str) or not content.strip():
        status, error = CallStatus.EMPTY, "response had no content"
    else:
        status = CallStatus.COMPLETE
    cost = getattr(response, "cost_estimate", None)
    certainty = UsageCertainty.REPORTED if reported else UsageCertainty.UNKNOWN
    if (
        status is CallStatus.FAILED
        and getattr(response, "request_unsent", False) is True
    ):
        certainty = UsageCertainty.UNSENT
    return ModelCallResult(
        status=status,
        content=content if isinstance(content, str) else None,
        finish_reason=finish,
        provider=getattr(response, "provider", None) or None,
        model=getattr(response, "model_name", None) or None,
        request_id=getattr(response, "request_id", None),
        prompt_tokens=getattr(response, "prompt_tokens", None) if reported else None,
        completion_tokens=(
            getattr(response, "completion_tokens", None) if reported else None
        ),
        total_tokens=total if reported else None,
        cost_usd=Decimal(str(cost)) if reported and cost is not None else None,
        usage_certainty=certainty,
        attempts=attempts,
        error=error,
        response=response,
    )


def _usage(result: ModelCallResult) -> ReportedUsage | None:
    if result.usage_certainty is UsageCertainty.UNSENT:
        return ReportedUsage(0, Decimal(0))
    if result.usage_certainty is UsageCertainty.UNKNOWN:
        return None
    assert result.total_tokens is not None
    if result.cost_usd is None:
        # Tokens without a cost are not a complete measurement.
        return None
    return ReportedUsage(total_tokens=result.total_tokens, cost_usd=result.cost_usd)


def _unpriced() -> BudgetExceededError:
    return BudgetExceededError(
        BudgetDimension.COST,
        limit=0,
        used=0,
        detail="route has no pinned price, so its spend cannot be bounded",
    )


async def invoke_model(
    ctx: ModelInvocationContext,
    call: Callable[[float | None], Awaitable[Any]],
    *,
    estimated_tokens: int,
    price: CallPrice | None,
    request: "ModelRequest | None" = None,
    model_requested: str | None = None,
) -> ModelCallResult:
    """Run one governed model call; ``call`` receives the seconds left, if bounded."""
    if (ctx.ledger is not None or ctx.journal is not None) and price is None:
        raise _unpriced()
    workflow_attempt = ctx.workflow_attempt
    if workflow_attempt is None and ctx.observer is not None:
        with ObserverFailureBoundary():
            workflow_attempt = ctx.observer.attempt
    attempts = 0
    while True:
        attempts += 1
        try:
            return await _attempt(
                ctx,
                call,
                estimated_tokens=estimated_tokens,
                price=price,
                n=attempts,
                workflow_attempt=workflow_attempt,
                request=request,
                model_requested=model_requested,
            )
        except UnbilledTransportError:
            if attempts >= ctx.max_attempts:
                raise


async def _attempt(
    ctx: ModelInvocationContext,
    call: Callable[[float | None], Awaitable[Any]],
    *,
    estimated_tokens: int,
    price: CallPrice | None,
    n: int,
    workflow_attempt: int | None,
    request: "ModelRequest | None",
    model_requested: str | None,
) -> ModelCallResult:
    ledger, journal = ctx.ledger, ctx.journal
    remaining = _check_live(ctx)
    reservation = None
    call_id = uuid.uuid4().hex
    if ledger is not None:
        assert price is not None
        reservation = ledger.reserve_call(estimated_tokens, price.cost_usd)
    marked = False
    try:
        if journal is not None:
            assert price is not None
            await journal.reserve(
                call_id,
                tokens=estimated_tokens,
                cost_usd=price.cost_usd,
                price_digest=price.digest,
                fencing_token=ctx.fencing_token,
                attempt_ref=ctx.attempt_ref,
            )
            try:
                remaining = _check_live(ctx)
                await journal.mark_may_have_sent(
                    call_id, fencing_token=ctx.fencing_token
                )
                marked = True
            except BaseException:
                await _best_effort(
                    journal.release_unsent(call_id, fencing_token=ctx.fencing_token)
                )
                raise
    except BaseException:
        if ledger is not None and reservation is not None:
            ledger.release(reservation)
        raise

    usage: ReportedUsage | None = ReportedUsage(0, Decimal(0))
    result = None

    async def settle_and_observe() -> None:
        await _settle(ctx, call_id, reservation, usage, marked)
        if (
            ctx.observer is not None
            and workflow_attempt is not None
            and request is not None
            and result is not None
            and result.usage_certainty is not UsageCertainty.UNSENT
        ):
            with ObserverFailureBoundary():
                _observe(
                    ctx.observer,
                    workflow_attempt,
                    call_id,
                    request,
                    model_requested,
                    result,
                )

    try:
        span = start_model_attempt(
            ctx.trace_parent,
            {"call_id": call_id, "attempt": n, "estimated_tokens": estimated_tokens},
        )
        with trace_provider_span(call_id=call_id, attempt=n) as otel_span:
            usage = None
            try:
                if ledger is not None:
                    ledger.model_calls_by_attempt[ctx.workflow_attempt] += 1
                response = await call(remaining)
            except UnbilledTransportError as exc:
                if ledger is not None:
                    ledger.model_calls_by_attempt[ctx.workflow_attempt] -= 1
                usage = ReportedUsage(0, Decimal(0))
                end_model_attempt(span, metadata={"outcome": type(exc).__name__})
                record_provider_span_outcome(otel_span, outcome=type(exc).__name__)
                raise
            except BaseException as exc:
                end_model_attempt(span, metadata={"outcome": type(exc).__name__})
                record_provider_span_outcome(otel_span, outcome=type(exc).__name__)
                raise
            try:
                result = normalize_response(response, attempts=n)
                if (
                    ledger is not None
                    and result.usage_certainty is UsageCertainty.UNSENT
                ):
                    ledger.model_calls_by_attempt[ctx.workflow_attempt] -= 1
                usage = _usage(result)
            except Exception as exc:
                # The provider answered, so the call may have been billed: a response
                # we cannot read is unknown spend, never free.
                end_model_attempt(span, metadata={"outcome": type(exc).__name__})
                record_provider_span_outcome(otel_span, outcome=type(exc).__name__)
                raise
            end_model_attempt(span, **_span_update(result))
            record_provider_span_outcome(
                otel_span,
                provider=result.provider,
                model=result.model,
                response_id=result.request_id,
                finish_reason=exported_finish_reason(result.finish_reason),
                input_tokens=result.prompt_tokens,
                output_tokens=result.completion_tokens,
                outcome=result.status.value,
                usage_certainty=result.usage_certainty.value,
            )
    finally:
        await asyncio.shield(settle_and_observe())
    return result


def _generation_id_sha256(value: object) -> str | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        return hashlib.sha256(value.encode("utf-8")).hexdigest()
    except UnicodeEncodeError:
        return None


_IDENTIFIER = TypeAdapter(Identifier)


def _reported_identifier(value: object, trusted: Collection[str]) -> str | None:
    try:
        identifier = _IDENTIFIER.validate_python(value, strict=True)
    except ValidationError:
        return None
    if identifier in trusted:
        return identifier
    return "sha256:" + hashlib.sha256(identifier.encode("utf-8")).hexdigest()


def _observe(
    observer: GenerationObserver,
    attempt: int,
    call_id: str,
    request: "ModelRequest",
    model_requested: str | None,
    result: ModelCallResult,
) -> None:
    metadata = getattr(result.response, "metadata", None)
    if not isinstance(metadata, Mapping):
        metadata = {}

    observer.record(
        GenerationRecord(
            call_id=call_id,
            attempt=attempt,
            seed=getattr(result.response, "seed_sent", None),
            strict=request.generation_strict,
            cache_bypass=request.cache_bypass,
            temperature=request.temperature,
            top_p=request.top_p,
            reasoning_effort=request.reasoning_effort,
            model_requested=_reported_identifier(model_requested, MODEL_PRICING),
            model_observed=_reported_identifier(
                metadata.get("model_observed"), MODEL_PRICING
            ),
            upstream_provider=_reported_identifier(
                metadata.get("upstream_provider"), PROVIDER_KEYS
            ),
            generation_id_sha256=_generation_id_sha256(metadata.get("generation_id")),
            upstream_cache_hit=metadata.get("upstream_cache_hit"),
            prompt_sha256=hashlib.sha256(request.prompt.encode("utf-8")).hexdigest(),
            finish_reason=result.finish_reason,
        )
    )


def _span_update(result: ModelCallResult) -> dict[str, Any]:
    """Metadata and usage only: never content, request text or provider error prose."""
    update: dict[str, Any] = {
        "model": result.model,
        "metadata": {
            "outcome": result.status.value,
            "provider": result.provider,
            "finish_reason": exported_finish_reason(result.finish_reason),
            "usage_certainty": result.usage_certainty.value,
            "request_id": result.request_id,
        },
    }
    if result.usage_certainty is UsageCertainty.REPORTED:
        counts = {
            "input": result.prompt_tokens,
            "output": result.completion_tokens,
            "total": result.total_tokens,
        }
        update["usage_details"] = {k: v for k, v in counts.items() if v is not None}
        if result.cost_usd is not None:
            update["cost_details"] = {"total": float(result.cost_usd)}
    return update


def _check_live(ctx: ModelInvocationContext) -> float | None:
    """Raise if the owner is cancelled or out of time; else return the time left."""
    ctx.guard()
    remaining = ctx.remaining_seconds()
    if remaining is not None and remaining <= 0:
        raise DeadlineExceededError("the owner's deadline has passed")
    return remaining


async def _settle(
    ctx: ModelInvocationContext,
    call_id: str,
    reservation: Any,
    usage: ReportedUsage | None,
    marked: bool,
) -> None:
    # Ledger first: it is in-process and cannot fail, so the run's budget is
    # right even if the journal write that follows is lost.
    if ctx.ledger is not None and reservation is not None:
        ctx.ledger.settle(reservation, usage)
    if ctx.journal is None or not marked:
        return
    if usage is None:
        await _best_effort(
            ctx.journal.settle_unknown(call_id, fencing_token=ctx.fencing_token)
        )
    else:
        await _best_effort(
            ctx.journal.settle_known(
                call_id,
                tokens=usage.total_tokens,
                cost_usd=usage.cost_usd,
                fencing_token=ctx.fencing_token,
            )
        )


async def _best_effort(write: Awaitable[Any]) -> None:
    # The provider has already been paid by now, so losing a journal write must
    # not discard its response; the row stays open and reconciliation settles it
    # conservatively as unknown.
    try:
        await write
    except (SQLAlchemyError, OSError):
        logger.exception("model_call_journal_write_failed")


__all__ = [
    "MODEL_INVOCATION_CONTEXT_KEY",
    "MODEL_PRICING",
    "CallJournal",
    "CallPrice",
    "CallStatus",
    "DeadlineExceededError",
    "ModelCallResult",
    "ModelInvocationContext",
    "ModelPricing",
    "UnbilledTransportError",
    "UsageCertainty",
    "invoke_model",
    "normalize_response",
    "price_digest",
]
