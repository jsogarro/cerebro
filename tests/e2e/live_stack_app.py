"""The API the live smoke serves: the real app, refusing to start unless it can spend only a smoke's budget.

Only docker-compose.live.yml points uvicorn here. Every refusal is a startup
error, so a stack that could spend more than the smoke cap never serves a request.
Requests under /__live__/ go to a separate control application whose only
credential is LIVE_CONTROL_TOKEN.
"""

from __future__ import annotations

import asyncio
import hmac
import os
from collections.abc import Awaitable, Callable
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Annotated, Any, NoReturn

MAX_SMOKE_USD = Decimal("0.25")
CONTROL_TOKEN_MIN_LENGTH = 32
_INTERACTIONS_VAR = "LANGCHAIN_GOOGLE_USE_INTERACTIONS_API"
_PINNED_RESEARCH_MODEL = "gemini-2.5-flash"
_PINNED_SERVING_MODEL = "gemini-3.5-flash-lite"
_FORBIDDEN_PROVIDER_KEYS = ("DEEPSEEK_API_KEY", "OPENROUTER_API_KEY")
_JUDGE_MAX_TOTAL_TOKENS = 64_000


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


def _judge_cap(research_cap: Decimal) -> Decimal | None:
    raw = os.environ.get("LIVE_SMOKE_JUDGE_MAX_USD", "").strip()
    if not raw:
        return None
    if os.environ.get("LIVE_SMOKE_RESEARCH_ONLY") != "1":
        _refuse("LIVE_SMOKE_JUDGE_MAX_USD requires LIVE_SMOKE_RESEARCH_ONLY=1")
    try:
        cap = Decimal(raw)
    except InvalidOperation:
        cap = None
    if (
        cap is None
        or not cap.is_finite()
        or cap <= Decimal(0)
        or (research_cap + cap) > MAX_SMOKE_USD
    ):
        _refuse(
            f"LIVE_SMOKE_JUDGE_MAX_USD must be > 0 and sum with LIVE_SMOKE_MAX_USD <= {MAX_SMOKE_USD}"
        )
    return cap


_CAP = _smoke_cap()
_JUDGE_CAP = _judge_cap(_CAP)

# The product app is imported only after the guards above have passed.
from fastapi import Depends, FastAPI, HTTPException, Request, Response  # noqa: E402
from fastapi.responses import JSONResponse  # noqa: E402
from jose import JWTError  # noqa: E402
from langchain_google_genai.chat_models import _serving_model  # noqa: E402
from pydantic import BaseModel, ConfigDict, Field, SecretStr  # noqa: E402

from src.ai_brain.providers.openrouter_provider import OpenRouterProvider  # noqa: E402
from src.api.main import app as product_app  # noqa: E402
from src.api.services.evidence_service import RunNotFoundError  # noqa: E402
from src.auth.jwt_service import JWTServiceUnavailableError  # noqa: E402
from src.core.budget import BudgetLedger  # noqa: E402
from src.core.config import settings  # noqa: E402
from src.core.contracts.execution_plan import ExecutionBudget  # noqa: E402
from src.evals.judges.claim_support import ClaimSupportEvaluator, JudgeCallResult  # noqa: E402
from src.evals.judges.harness import PRIMARY_JUDGE_MODEL, OpenRouterClaimJudge  # noqa: E402
from src.evals.judges.service import StructuredClaimSupportService  # noqa: E402
from src.middleware.auth_middleware import get_jwt_service  # noqa: E402
from src.middleware.tenant_context import (  # noqa: E402
    TenantContext,
    require_organization_id,
)
from src.models.db.session import get_session_factory, tenant_session  # noqa: E402
from src.repositories.tenant_scope import (  # noqa: E402
    get_run_organization_id,
    normalize_organization_id,
)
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
for _forbidden_key in _FORBIDDEN_PROVIDER_KEYS:
    if os.environ.get(_forbidden_key, "").strip():
        _refuse(f"{_forbidden_key} must not be set in the live stack")
if Decimal(str(settings.COST_DAILY_BUDGET_LIMIT)) != _CAP:
    _refuse("COST_DAILY_BUDGET_LIMIT must equal LIVE_SMOKE_MAX_USD")
RESEARCH_MODEL, SERVING_MODEL = _inspect_product_chats()


class _JudgeClaimsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    openrouter_api_key: SecretStr
    max_usd: Decimal
    pass_key: str = Field(default="live-smoke", min_length=1, max_length=64)


class _OneAttemptClaimJudge(OpenRouterClaimJudge):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.known_calls = 0

    async def _attempt_call(
        self, *args: Any, **kwargs: Any
    ) -> tuple[JudgeCallResult, bool]:
        before_unknown = self._ledger.unknown_usage_calls
        before_tokens = self._ledger.tokens_used
        result, _ = await super()._attempt_call(*args, **kwargs)
        if (
            self._ledger.unknown_usage_calls == before_unknown
            and self._ledger.tokens_used > before_tokens
        ):
            self.known_calls += 1
        return result, False


async def _require_tenant(request: Request) -> TenantContext:
    header = request.headers.get("authorization", "")
    scheme, sep, token = header.partition(" ")
    if not sep or scheme.lower() != "bearer" or not token.strip():
        raise HTTPException(status_code=401, detail="Authentication required")
    jwt_service = await get_jwt_service()
    try:
        payload = await jwt_service.validate_token(token)
    except JWTServiceUnavailableError as exc:
        raise HTTPException(
            status_code=503, detail="Authentication service unavailable"
        ) from exc
    except (JWTError, ValueError) as exc:
        raise HTTPException(status_code=401, detail="Invalid token") from exc
    return TenantContext(
        user_id=payload.sub,
        organization_id=require_organization_id(payload),
    )


def _validate_judge_request(body: _JudgeClaimsRequest) -> tuple[str, Decimal]:
    if _JUDGE_CAP is None:
        raise HTTPException(
            status_code=400, detail="judge cap is not configured on this stack"
        )
    api_key = body.openrouter_api_key.get_secret_value().strip()
    if not api_key:
        raise HTTPException(status_code=400, detail="openrouter_api_key is required")
    max_usd = body.max_usd
    if (
        not max_usd.is_finite()
        or max_usd <= Decimal(0)
        or max_usd > _JUDGE_CAP
        or (_CAP + max_usd) > MAX_SMOKE_USD
    ):
        raise HTTPException(
            status_code=400,
            detail="judge max_usd exceeds remaining smoke budget",
        )
    if (
        settings.RESEARCH_WORKFLOW_PROVIDER != "gemini"
        or RESEARCH_MODEL != _PINNED_RESEARCH_MODEL
        or SERVING_MODEL != _PINNED_SERVING_MODEL
        or any(os.environ.get(var, "").strip() for var in _FORBIDDEN_PROVIDER_KEYS)
    ):
        raise HTTPException(
            status_code=400, detail="live stack is not pinned to Gemini only"
        )
    return api_key, max_usd


def _build_control_app() -> FastAPI:
    token = os.environ["LIVE_CONTROL_TOKEN"]
    control = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    judge_lock = asyncio.Lock()
    judged_run_id: str | None = None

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
        payload: dict[str, Any] = {
            "live": True,
            "research_provider": settings.RESEARCH_WORKFLOW_PROVIDER,
            "model": RESEARCH_MODEL,
            "serving_model": SERVING_MODEL,
            "interactions_api": False,
            "daily_cap_usd": str(_CAP),
        }
        if _JUDGE_CAP is not None:
            payload["judge_cap_usd"] = str(_JUDGE_CAP)
        return payload

    @control.post("/__live__/runs/{run_id}/judge-claims")
    async def judge_claims(
        run_id: str,
        body: _JudgeClaimsRequest,
        tenant: Annotated[TenantContext, Depends(_require_tenant)],
    ) -> dict[str, Any]:
        nonlocal judged_run_id
        api_key, max_usd = _validate_judge_request(body)
        generator_pin = f"gemini/{RESEARCH_MODEL}"
        async with judge_lock:
            if judged_run_id is not None:
                raise HTTPException(
                    status_code=409,
                    detail="live judge already ran for this stack",
                )
            tenant_org_id = normalize_organization_id(tenant.organization_id)
            session_factory = get_session_factory()
            async with tenant_session(
                session_factory, tenant.organization_id
            ) as session:
                run_org = await get_run_organization_id(session, run_id)
            if run_org is None or run_org != tenant_org_id:
                raise HTTPException(status_code=404, detail="Run not found")
            judged_run_id = run_id
            budget = ExecutionBudget(
                max_cost_usd=max_usd,
                max_total_tokens=_JUDGE_MAX_TOTAL_TOKENS,
                max_tool_invocations=0,
                max_parallel_tasks=1,
                max_attempts_per_task=1,
                task_timeout_seconds=120,
            )
            ledger = BudgetLedger(budget, tool_class_limits={})
            provider = OpenRouterProvider(
                {"api_key": api_key, "validate_slugs_on_startup": False}
            )
            try:
                await provider.ensure_configuration_loaded()
                provider.api_key = api_key
                judge = _OneAttemptClaimJudge(
                    provider,
                    ledger=ledger,
                    generator_pins=(generator_pin,),
                    model=PRIMARY_JUDGE_MODEL,
                )
                service = StructuredClaimSupportService(
                    session_factory=lambda: tenant_session(
                        session_factory, tenant.organization_id
                    ),
                    evaluator=ClaimSupportEvaluator(judge),
                    snapshot_root=Path(settings.SOURCE_SNAPSHOT_DIR),
                )
                outcome = await service.evaluate_run(
                    run_id,
                    organization_id=tenant.organization_id,
                    pass_key=body.pass_key,
                )
            except RunNotFoundError as exc:
                raise HTTPException(status_code=404, detail="Run not found") from exc
            finally:
                provider.api_key = None
                await provider.close()

        return {
            "run_id": outcome.run_id,
            "artifact_id": outcome.artifact_id,
            "model": PRIMARY_JUDGE_MODEL,
            "generator_pin": generator_pin,
            "judged_count": outcome.judged_count,
            "recorded_count": outcome.recorded_count,
            "abstentions": [
                {"claim_id": item.claim_id, "error_code": item.error_code}
                for item in outcome.abstentions
            ],
            "skipped_reason": outcome.skipped_reason,
            "max_usd": str(max_usd),
            "known_calls": judge.known_calls,
            "unknown_calls": ledger.unknown_usage_calls,
            "open_calls": len(ledger._open),
            "total_tokens": ledger.tokens_used,
            "cost_usd": str(ledger.cost_used),
            "unknown_cost_usd": str(ledger.unknown_cost_usd),
            "budget_exceeded": ledger.exceeded is not None,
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
