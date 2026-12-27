"""The API the e2e stack serves: the real app with the review model replaced.

Only the e2e compose override points uvicorn here, so no deployment can serve a
fixture model by accident, and the critique journey makes no provider call.
When E2E_CONTROL=1 is set, requests under /__e2e__/ are dispatched to a separate
control FastAPI application ahead of the product auth middleware.
"""

from __future__ import annotations

import importlib
import json
import pkgutil
from collections.abc import Callable
from typing import Any

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse

from src.agents.critique.model import ModelReply
from src.api.main import app as product_app
from src.api.routes.critiques import get_review_model
from tests.e2e import stack_fixtures
from tests.e2e.fixture_workbench import (
    install_fixture_workbench_adapters,
    is_fixture_workbench_installed,
)
from tests.e2e.stack_fixtures.control import (
    build_dispatcher,
    maybe_build_control_app,
)

install_fixture_workbench_adapters()


@product_app.middleware("http")
async def _e2e_fixture_status_middleware(
    request: Request, call_next: Callable[[Request], Any]
) -> Response:
    if request.method == "GET" and request.url.path == "/_e2e/fixture-status":
        return JSONResponse(
            {
                "fixture_providers": is_fixture_workbench_installed(),
                "provider_mode": "fixture",
            }
        )
    response: Response = await call_next(request)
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
