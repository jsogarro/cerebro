"""The API the e2e stack serves: the real app with the review model replaced.

Only the e2e compose override points uvicorn here, so no deployment can serve a
fixture model by accident, and the critique journey makes no provider call.
When E2E_CONTROL=1 is set, requests under /__e2e__/ are dispatched to a separate
control FastAPI application ahead of the product auth middleware.
"""

from __future__ import annotations

import importlib
import json
import os
import pkgutil
import re
from collections.abc import Callable
from typing import Any
from urllib.parse import unquote

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse

# Enable the offline fixture DeepSeek adapter by default without adding keys or
# enabling live providers, while respecting explicit DEEPSEEK_ENABLED=false.
os.environ.setdefault("DEEPSEEK_ENABLED", "true")

from src.agents.critique.model import ModelReply
from src.api.main import app as product_app
from src.api.routes.critiques import get_review_model
from src.core.config import settings
from src.core.evaluation.dispatcher import EvaluationDispatcher
from src.models.db.session import get_session_factory, tenant_session
from tests.e2e import stack_fixtures
from tests.e2e.fixture_workbench import (
    ExcerptDelayBarrier,
    LateEvaluationGate,
    PurgeEvidenceRequest,
    get_fixture_external_request_count,
    get_fixture_model_call_count,
    install_fixture_workbench_adapters,
    is_fixture_workbench_installed,
    is_outbound_network_blocked,
    purge_fixture_evidence,
    run_deferred_fixture_evaluation,
    trigger_fixture_late_evaluation,
)
from tests.e2e.stack_fixtures.control import (
    build_dispatcher,
    maybe_build_control_app,
)

install_fixture_workbench_adapters()

_ORIG_DISPATCHER_EVALUATE_RUN = EvaluationDispatcher.evaluate_run
_LATE_EVAL_BYPASS_RUNS: set[str] = set()
_LATE_EVAL_GATE = LateEvaluationGate()
_EXCERPT_DELAY_BARRIER = ExcerptDelayBarrier()
_EXCERPT_PATH_RE = re.compile(
    r"^/api/v1/runs/(?P<run_id>[^/]+)/evidence/(?P<evidence_id>[^/]+)/excerpt$"
)


async def _fixture_evaluate_run(
    self: EvaluationDispatcher,
    *args: Any,
    **kwargs: Any,
) -> int:
    return await run_deferred_fixture_evaluation(
        self,
        _ORIG_DISPATCHER_EVALUATE_RUN,
        *args,
        bypass_run_ids=_LATE_EVAL_BYPASS_RUNS,
        late_eval_gate=_LATE_EVAL_GATE,
        **kwargs,
    )


EvaluationDispatcher.evaluate_run = _fixture_evaluate_run  # type: ignore[method-assign]


async def _handle_purge_evidence(request: Request) -> Response:
    body = await request.json()
    run_id = str(body.get("run_id") or "").strip()
    evidence_id = str(body.get("evidence_id") or "").strip()
    organization_id = str(body.get("organization_id") or "").strip()
    mark_upload_purged = bool(body.get("mark_upload_purged", False))
    if not run_id or not evidence_id or not organization_id:
        return JSONResponse(
            {"detail": "run_id, evidence_id, and organization_id are required"},
            status_code=400,
        )

    status_code, payload = await purge_fixture_evidence(
        get_session_factory(),
        PurgeEvidenceRequest(
            run_id=run_id,
            evidence_id=evidence_id,
            organization_id=organization_id,
            mark_upload_purged=mark_upload_purged,
            snapshot_dir=settings.SOURCE_SNAPSHOT_DIR,
        ),
        session_context=tenant_session,
    )
    return JSONResponse(payload, status_code=status_code)


async def _handle_trigger_late_evaluation(request: Request) -> Response:
    body = await request.json()
    run_id = str(body.get("run_id") or "").strip()
    organization_id = str(body.get("organization_id") or "").strip()
    if not run_id or not organization_id:
        return JSONResponse(
            {"detail": "run_id and organization_id are required"}, status_code=400
        )

    status_code, payload = await trigger_fixture_late_evaluation(
        get_session_factory(),
        run_id=run_id,
        organization_id=organization_id,
        bypass_run_ids=_LATE_EVAL_BYPASS_RUNS,
        late_eval_gate=_LATE_EVAL_GATE,
        session_context=tenant_session,
    )
    return JSONResponse(payload, status_code=status_code)


async def _handle_excerpt_delay(request: Request, action: str) -> Response:
    body = await request.json()
    run_id = str(body.get("run_id") or "").strip()
    evidence_id = str(body.get("evidence_id") or "").strip()
    if not run_id or not evidence_id:
        return JSONResponse(
            {"detail": "run_id and evidence_id are required"}, status_code=400
        )
    if action == "arm":
        _EXCERPT_DELAY_BARRIER.arm(run_id, evidence_id)
        return JSONResponse(
            {"armed": True, "run_id": run_id, "evidence_id": evidence_id}
        )
    if action == "wait":
        timeout_s = float(body.get("timeout_s", 10.0))
        held = await _EXCERPT_DELAY_BARRIER.wait_arrived(
            run_id, evidence_id, timeout_s=timeout_s
        )
        return JSONResponse(
            {"held": held, "run_id": run_id, "evidence_id": evidence_id},
            status_code=200 if held else 408,
        )
    if action == "release":
        released = _EXCERPT_DELAY_BARRIER.release(run_id, evidence_id)
        return JSONResponse(
            {"released": released, "run_id": run_id, "evidence_id": evidence_id}
        )
    return JSONResponse({"detail": f"unknown action: {action}"}, status_code=400)


@product_app.middleware("http")
async def _e2e_fixture_status_middleware(
    request: Request, call_next: Callable[[Request], Any]
) -> Response:
    if request.method == "GET" and request.url.path == "/_e2e/fixture-status":
        payload: dict[str, Any] = {
            "fixture_providers": is_fixture_workbench_installed(),
            "provider_mode": "fixture",
        }
        if request.query_params.get("detail") == "1":
            payload.update(
                {
                    "research_report_v2_enabled": bool(
                        settings.RESEARCH_REPORT_V2_ENABLED
                    ),
                    "claim_support_fixture_manifest_set": bool(
                        settings.CLAIM_SUPPORT_FIXTURE_MANIFEST
                    ),
                    "claim_support_fixture_manifest_sha256_set": bool(
                        settings.CLAIM_SUPPORT_FIXTURE_MANIFEST_SHA256
                    ),
                    "check_password_breaches": bool(settings.CHECK_PASSWORD_BREACHES),
                    "outbound_blocked": is_outbound_network_blocked(),
                    "model_call_count": get_fixture_model_call_count(),
                    "external_request_count": get_fixture_external_request_count(),
                    "fixture_mutation": os.environ.get("FIXTURE_MUTATION", ""),
                }
            )
        return JSONResponse(payload)
    if request.method == "POST" and request.url.path == "/_e2e/purge-evidence":
        return await _handle_purge_evidence(request)
    if request.method == "POST" and request.url.path == "/_e2e/evaluate-run":
        return await _handle_trigger_late_evaluation(request)
    if request.method == "POST" and request.url.path in {
        "/_e2e/excerpt-delay/arm",
        "/_e2e/excerpt-delay/wait",
        "/_e2e/excerpt-delay/release",
    }:
        action = request.url.path.rsplit("/", 1)[-1]
        return await _handle_excerpt_delay(request, action)
    response: Response = await call_next(request)
    if request.method == "GET" and request.query_params.get("citation_handle"):
        match = _EXCERPT_PATH_RE.match(request.url.path)
        if match is not None:
            await _EXCERPT_DELAY_BARRIER.maybe_hold(
                unquote(match.group("run_id")),
                unquote(match.group("evidence_id")),
            )
    return response


_REPLY = json.dumps(
    {
        "issues": [
            {
                "quote": "We was testing the claim.",
                "problem": "The verb does not agree with its subject.",
                "severity": "minor",
                "fix": "Write 'We were testing the claim.'",
                "category": "other",
            }
        ],
        "summary": "fixture",
        "complete": True,
    }
)


class FixtureReviewModel:
    model_id = "gemini-2.5-flash"
    temperature = 0.0

    async def complete(self, prompt: str) -> ModelReply:
        return ModelReply(_REPLY, "STOP", 10, 5)


product_app.dependency_overrides[get_review_model] = lambda: FixtureReviewModel


def _load_stack_fixtures(product: FastAPI, control: FastAPI | None) -> None:
    names = sorted(mod.name for mod in pkgutil.iter_modules(stack_fixtures.__path__))
    for name in names:
        module = importlib.import_module(f"{stack_fixtures.__name__}.{name}")
        install = getattr(module, "install", None)
        if callable(install):
            install(product, control)


control_app = maybe_build_control_app(product_app)
_load_stack_fixtures(product_app, control_app)
app = build_dispatcher(product_app, control_app)
