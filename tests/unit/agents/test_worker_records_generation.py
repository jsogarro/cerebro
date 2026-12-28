import hashlib

import pytest

from src.agents.llm_worker_base import PlanProviderUnavailableError
from src.agents.models import AgentTask
from src.ai_brain.providers.base_provider import ModelRequest
from src.core.budget import BUDGET_LEDGER_CONTEXT_KEY
from src.core.contracts.generation import GENERATION_OBSERVER_CONTEXT_KEY
from src.core.generation_record import GenerationObserver
from src.services.model_invocation import (
    MODEL_INVOCATION_CONTEXT_KEY,
    ModelInvocationContext,
)
from tests.test_budget_enforcement import _Worker
from tests.test_provider_invocation_contract import (
    _Journal,
    _ledger,
    _response,
    _Shape,
    _structured_route,
)


def _task(**context):
    return AgentTask(id="t", agent_type="test", input_data={}, context=context)


@pytest.mark.parametrize("metered", [False, True], ids=["no-budget-ledger", "journal"])
async def test_record_uses_the_built_request_and_response(metered):
    observer = GenerationObserver()
    journal = _Journal() if metered else None
    ctx = ModelInvocationContext(
        observer=observer, ledger=_ledger() if metered else None, journal=journal
    )
    task = _task(**{MODEL_INVOCATION_CONTEXT_KEY: ctx})
    request = ModelRequest(
        prompt="private query µ",
        seed=41,
        generation_strict=True,
        cache_bypass=True,
        temperature=None,
        top_p=None,
        reasoning_effort="low",
    )
    metadata = {
        "model_observed": "served",
        "generation_id": "upstream-id",
        "upstream_provider": "upstream",
        "upstream_cache_hit": False,
    }
    route = _structured_route(_response(metadata=metadata))
    result = await _Worker()._route_call(route, request, task, route.routing_decision)
    assert result.succeeded
    sent = route.router.route_and_generate.await_args.args[0]
    [record] = observer.payload()["records"]
    call_id = record["call_id"]
    assert call_id
    if journal is not None:
        assert journal.events[-1] == ("settle_known", call_id)
    assert record == {
        **metadata,
        "call_id": call_id,
        "attempt": 1,
        "seed": sent.seed,
        "strict": True,
        "cache_bypass": True,
        "temperature": None,
        "top_p": None,
        "reasoning_effort": "low",
        "model_requested": "m",
        "finish_reason": "completed",
        "prompt_sha256": hashlib.sha256(sent.prompt.encode()).hexdigest(),
    }


async def test_legacy_truncation_retry_records_each_assembled_request(monkeypatch):
    observer = GenerationObserver()
    task = _task(**{GENERATION_OBSERVER_CONTEXT_KEY: observer})
    route = _structured_route(
        _response(content='{"a": 1}', finish_reason="length"),
        _response(content='{"a": 2}'),
        fail_closed=False,
    )
    worker = _Worker()
    monkeypatch.setattr(worker, "_select_generation_route", lambda _: route)
    result = await worker._generate_structured_with_routing("private", _Shape, task)
    assert result.a == 2
    first, second = observer.payload()["records"]
    assert first["finish_reason"] == "length"
    assert second["finish_reason"] == "completed"
    assert first["call_id"] != second["call_id"]
    for record, call in zip(
        (first, second), route.router.route_and_generate.await_args_list, strict=True
    ):
        assert (
            record["prompt_sha256"]
            == hashlib.sha256(call.args[0].prompt.encode()).hexdigest()
        )
        assert record["upstream_cache_hit"] is None


async def test_ledger_only_task_carries_its_observer():
    observer = GenerationObserver()
    ledger = _ledger()
    task = _task(
        **{BUDGET_LEDGER_CONTEXT_KEY: ledger, GENERATION_OBSERVER_CONTEXT_KEY: observer}
    )
    route = _structured_route(_response())
    result = await _Worker()._route_call(
        route, ModelRequest(prompt="p"), task, route.routing_decision
    )
    assert result.succeeded and ledger.tokens_used == result.total_tokens
    assert len(observer.payload()["records"]) == 1


@pytest.mark.parametrize(
    "unsent", [False, True], ids=["router-raises", "refused-before-send"]
)
async def test_no_record_when_no_provider_response(monkeypatch, unsent):
    observer = GenerationObserver()
    ctx = ModelInvocationContext(observer=observer)
    task = _task(**{MODEL_INVOCATION_CONTEXT_KEY: ctx})
    route = _structured_route(_response(success=False, request_unsent=True))
    if not unsent:
        route.router.route_and_generate.side_effect = RuntimeError("offline")
    worker = _Worker()
    monkeypatch.setattr(worker, "_select_generation_route", lambda _: route)
    with pytest.raises(PlanProviderUnavailableError):
        await worker._generate_with_routing("p", task)
    assert observer.payload()["records"] == []


async def test_observation_failure_preserves_settled_result(monkeypatch):
    observer = GenerationObserver()

    def unavailable(_record):
        raise RuntimeError("observation failed")

    monkeypatch.setattr(observer, "record", unavailable)
    journal = _Journal()
    ctx = ModelInvocationContext(observer=observer, journal=journal)
    task = _task(**{MODEL_INVOCATION_CONTEXT_KEY: ctx})
    route = _structured_route(_response())
    result = await _Worker()._route_call(
        route, ModelRequest(prompt="p"), task, route.routing_decision
    )
    assert result.succeeded
    assert journal.names == ["reserve", "mark", "settle_known"]
