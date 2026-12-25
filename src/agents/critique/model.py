"""The single seam between the critique panel and a model provider."""

from __future__ import annotations

import os
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Any, Protocol

from langchain_google_genai import ChatGoogleGenerativeAI

# Mirrors langchain_google_genai.chat_models._REFUSAL_FINISH_REASONS; a test pins the equality.
REFUSAL_FINISH_REASONS = frozenset({"SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST"})

_TRACING_VARS = (
    "LANGCHAIN_TRACING_V2",
    "LANGCHAIN_TRACING",
    "LANGSMITH_TRACING",
    "LANGSMITH_TRACING_V2",
)


class TracingEnabledRefusal(RuntimeError):  # noqa: N818 - name fixed by the packet contract
    """LangChain tracing would ship the manuscript to a third party."""


class ProviderCallError(RuntimeError):
    """A provider call failed; the message is only the exception type name."""


class UngovernedModelCallError(RuntimeError):
    """A provider send was attempted without a bound model-call governor."""


UngovernedModelCall = UngovernedModelCallError


@dataclass(frozen=True)
class ModelReply:
    text: str
    finish_reason: str
    input_tokens: int | None
    output_tokens: int | None
    total_tokens: int | None = None


ModelSend = Callable[[str], Awaitable[ModelReply]]
ModelGovernor = Callable[[str, ModelSend], Awaitable[ModelReply]]


class ReviewModel(Protocol):
    model_id: str
    temperature: float

    async def complete(self, prompt: str) -> ModelReply: ...


def content_tracing_enabled() -> bool:
    """Return True when LangChain/LangSmith or Langfuse tracing is enabled."""
    for var in (*_TRACING_VARS, "LANGFUSE_ENABLED"):
        if os.environ.get(var, "").strip().lower() in {"true", "1"}:
            return True
    try:
        from src.core.config import settings

        if bool(settings.LANGFUSE_ENABLED):
            return True
    except (ImportError, ValueError, AttributeError):
        pass
    return False


def refuse_if_tracing() -> None:
    for var in (*_TRACING_VARS, "LANGFUSE_ENABLED"):
        if os.environ.get(var, "").strip().lower() in {"true", "1"}:
            raise TracingEnabledRefusal(var)
    langfuse_enabled = False
    try:
        from src.core.config import settings

        langfuse_enabled = bool(settings.LANGFUSE_ENABLED)
    except (ImportError, ValueError, AttributeError):
        pass
    if langfuse_enabled:
        raise TracingEnabledRefusal("LANGFUSE_ENABLED")


class GeminiReviewModel:
    """One provider request per ``complete``: the chat model must not retry."""

    def __init__(
        self,
        chat: ChatGoogleGenerativeAI,
        rate_limiter: Any,
        *,
        govern: ModelGovernor | None = None,
    ) -> None:
        # max_retries=0 means "SDK default" and 6 means six resends of the whole manuscript.
        if chat.max_retries != 1:
            raise ValueError(
                "chat.max_retries must be 1 so one call is one provider request"
            )
        if chat.temperature is None:
            raise ValueError("chat.temperature must be set")
        if chat.max_output_tokens is None or chat.max_output_tokens <= 0:
            raise ValueError("chat.max_output_tokens must be a positive integer")
        self._chat = chat
        self._limiter = rate_limiter
        self._govern = govern
        self.model_id = chat.model
        self.temperature = chat.temperature
        self.max_output_tokens = chat.max_output_tokens

    def governed(self, govern: ModelGovernor) -> GeminiReviewModel:
        """Return a copy bound to ``govern``."""
        return GeminiReviewModel(self._chat, self._limiter, govern=govern)

    async def _send(self, prompt: str) -> ModelReply:
        message = await self._chat.ainvoke(prompt)
        usage: Mapping[str, Any] = message.usage_metadata or {}
        return ModelReply(
            message.text,
            str((message.response_metadata or {}).get("finish_reason", "")),
            usage.get("input_tokens"),
            usage.get("output_tokens"),
            usage.get("total_tokens"),
        )

    async def complete(self, prompt: str) -> ModelReply:
        refuse_if_tracing()
        if self._govern is None:
            raise UngovernedModelCall("GeminiReviewModel requires a bound governor")
        try:
            async with self._limiter.acquire():
                return await self._govern(prompt, self._send)
        except Exception as exc:
            raise ProviderCallError(type(exc).__name__) from None
