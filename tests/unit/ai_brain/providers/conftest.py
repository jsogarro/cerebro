import json
from decimal import Decimal
from types import SimpleNamespace

import httpx
import pytest

from src.ai_brain.providers.openrouter_provider import OpenRouterProvider
from src.core.budget import BudgetLedger
from src.core.contracts import ExecutionBudget


@pytest.fixture
def ledger():
    return BudgetLedger(
        ExecutionBudget(
            max_cost_usd=Decimal("1"),
            max_total_tokens=1000,
            max_tool_invocations=0,
            max_parallel_tasks=1,
            max_attempts_per_task=1,
            task_timeout_seconds=10,
        )
    )


@pytest.fixture
async def openrouter_wire():
    chat = {
        "id": "gen-42",
        "model": "served-model",
        "choices": [{"message": {"content": "result"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
    }
    payloads = []
    lookups = []
    replies = []

    def handle(request):
        if request.method == "POST":
            assert request.url.path == "/api/v1/chat/completions"
            payloads.append(json.loads(request.content))
            return httpx.Response(200, json=chat)
        assert request.method == "GET"
        assert request.url.path == "/api/v1/generation"
        assert request.headers["Authorization"] == "Bearer test-key"
        lookups.append(request.url.params["id"])
        status, data = replies.pop(0)
        return httpx.Response(status, json={"data": data})

    provider = OpenRouterProvider(
        {"api_key": "test-key", "validate_slugs_on_startup": False}
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        provider.client = client
        yield SimpleNamespace(
            provider=provider,
            chat=chat,
            payloads=payloads,
            lookups=lookups,
            replies=replies,
        )
