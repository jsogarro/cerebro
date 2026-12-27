"""The API the live smoke serves: the real app, refusing to start unless it can spend only a smoke's budget.

Only docker-compose.live.yml points uvicorn here. Every refusal is a startup
error, so a stack that could spend more than the smoke cap never serves a request.
Requests under /__live__/ go to a separate control application whose only
credential is LIVE_CONTROL_TOKEN.
"""

from __future__ import annotations

import hmac
import os
from collections.abc import Awaitable, Callable
from decimal import Decimal, InvalidOperation
from typing import Any, NoReturn

MAX_SMOKE_USD = Decimal("0.25")
CONTROL_TOKEN_MIN_LENGTH = 32
_INTERACTIONS_VAR = "LANGCHAIN_GOOGLE_USE_INTERACTIONS_API"


def _refuse(reason: str) -> NoReturn:
    raise RuntimeError(f"live smoke refused: {reason}")


def _smoke_cap() -> Decimal:
    for variable in ("CI", "GITHUB_ACTIONS"):
        if variable in os.environ:
            _refuse(f"{variable} is set")
    if os.environ.get("LIVE_SMOKE_ACK_SPEND") != "1":
        _refuse("LIVE_SMOKE_ACK_SPEND must be 1")
    try:
        cap = Decimal(os.environ.get("LIVE_SMOKE_MAX_USD", ""))
    except InvalidOperation:
        cap = None
    if cap is None or not cap.is_finite() or not (Decimal(0) <= cap <= MAX_SMOKE_USD):
        _refuse(f"LIVE_SMOKE_MAX_USD must be a number from 0 to {MAX_SMOKE_USD}")
    if _INTERACTIONS_VAR in os.environ:
        _refuse(f"{_INTERACTIONS_VAR} must not be set")
    if len(os.environ.get("LIVE_CONTROL_TOKEN", "")) < CONTROL_TOKEN_MIN_LENGTH:
        _refuse(
            f"LIVE_CONTROL_TOKEN must be at least {CONTROL_TOKEN_MIN_LENGTH} characters"
        )
    return cap


_CAP = _smoke_cap()

# The product app is imported only after the guards above have passed.
from fastapi import FastAPI, Request, Response  # noqa: E402
from fastapi.responses import JSONResponse  # noqa: E402
from langchain_google_genai.chat_models import _serving_model  # noqa: E402

from src.api.main import app as product_app  # noqa: E402
from src.core.config import settings  # noqa: E402
from src.services.critique_service import build_review_model  # noqa: E402
from src.services.gemini_service import GeminiService  # noqa: E402

ASGIApp = Callable[
    [
        dict[str, Any],
        Callable[[], Awaitable[dict[str, Any]]],
        Callable[[dict[str, Any]], Awaitable[None]],
    ],
    Awaitable[None],
]


def _inspect_product_chats() -> tuple[str, str]:
    """The research model and the one model serving both product chats."""
    critique_chat = build_review_model()._chat
    research_chat = GeminiService().model
    serving: set[str] = set()
    for chat in (critique_chat, research_chat):
        if chat._use_interactions_api({}):
            _refuse("a product chat routes to the Interactions API")
        serving.add(_serving_model(chat.model, use_vertexai=chat._use_vertexai))
    if len(serving) != 1:
        _refuse("critique and research must be served by the same model")
    return research_chat.model, serving.pop()


if settings.RESEARCH_WORKFLOW_PROVIDER != "gemini":
    _refuse("RESEARCH_WORKFLOW_PROVIDER must be gemini")
if Decimal(str(settings.COST_DAILY_BUDGET_LIMIT)) != _CAP:
    _refuse("COST_DAILY_BUDGET_LIMIT must equal LIVE_SMOKE_MAX_USD")
RESEARCH_MODEL, SERVING_MODEL = _inspect_product_chats()


def _build_control_app() -> FastAPI:
    token = os.environ["LIVE_CONTROL_TOKEN"]
    control = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @control.middleware("http")
    async def _require_token(
        request: Request, call_next: Callable[[Request], Any]
    ) -> Response:
        provided = request.headers.get("X-Live-Control-Token")
        if not provided or not hmac.compare_digest(provided, token):
            return JSONResponse({"detail": "Not Found"}, status_code=404)
        response: Response = await call_next(request)
        return response

    @control.get("/__live__/limits")
    async def limits() -> dict[str, Any]:
        return {
            "live": True,
            "research_provider": settings.RESEARCH_WORKFLOW_PROVIDER,
            "model": RESEARCH_MODEL,
            "serving_model": SERVING_MODEL,
            "interactions_api": False,
            "daily_cap_usd": str(_CAP),
        }

    return control


def _build_dispatcher(product: ASGIApp, control: ASGIApp) -> ASGIApp:
    async def dispatch(
        scope: dict[str, Any],
        receive: Callable[[], Awaitable[dict[str, Any]]],
        send: Callable[[dict[str, Any]], Awaitable[None]],
    ) -> None:
        if scope.get("type") == "http" and str(scope.get("path", "")).startswith(
            "/__live__/"
        ):
            await control(scope, receive, send)
            return
        await product(scope, receive, send)

    return dispatch


app = _build_dispatcher(product_app, _build_control_app())
