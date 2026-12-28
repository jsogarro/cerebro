import asyncio
import hashlib
import json
from unittest.mock import AsyncMock, Mock

import pytest
from langchain_core.messages import AIMessage
from structlog.testing import capture_logs

from src.agents.llm_worker_base import PlanProviderUnavailableError
from src.agents.models import AgentTask
from src.ai_brain.providers.base_provider import ModelRequest
from src.core.budget import BUDGET_LEDGER_CONTEXT_KEY
from src.core.contracts.generation import GENERATION_OBSERVER_CONTEXT_KEY
from src.core.generation_record import GenerationObserver
from src.services.gemini_service import GeminiService
from src.services.model_invocation import (
    MODEL_INVOCATION_CONTEXT_KEY,
    ModelInvocationContext,
    UnbilledTransportError,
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
        "model_observed": "m",
        "generation_id": "gen-1700000000-a1b2c3d4e5f6g7h8",
        "upstream_provider": "deepseek",
        "upstream_cache_hit": False,
    }
    route = _structured_route(_response(metadata=metadata, seed_sent=41))
    result = await _Worker()._route_call(route, request, task, route.routing_decision)
    assert result.succeeded
    sent = route.router.route_and_generate.await_args.args[0]
    [record] = observer.payload()["records"]
    call_id = record["call_id"]
    assert call_id
    if journal is not None:
        assert journal.events[-1] == ("settle_known", call_id)
    model_fingerprint = "sha256:" + hashlib.sha256(b"m").hexdigest()
    assert record == {
        "model_observed": model_fingerprint,
        "upstream_provider": metadata["upstream_provider"],
        "upstream_cache_hit": metadata["upstream_cache_hit"],
        "generation_id_sha256": hashlib.sha256(
            metadata["generation_id"].encode()
        ).hexdigest(),
        "call_id": call_id,
        "attempt": 1,
        "seed": sent.seed,
        "strict": True,
        "cache_bypass": True,
        "temperature": None,
        "top_p": None,
        "reasoning_effort": "low",
        "model_requested": model_fingerprint,
        "finish_reason": "completed",
        "prompt_sha256": hashlib.sha256(sent.prompt.encode()).hexdigest(),
    }


async def test_legacy_truncation_retry_records_each_assembled_request(monkeypatch):
    observer = GenerationObserver()
    task = _task(
        **{MODEL_INVOCATION_CONTEXT_KEY: ModelInvocationContext(observer=observer)}
    )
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


async def test_legacy_retry_keeps_prompt_derived_model_out_of_route_and_records(
    monkeypatch,
):
    marker = "CASE-PRIVATE-731"
    observer = GenerationObserver()
    route = _structured_route(
        _response(
            content='{"a": 1}',
            finish_reason="length",
            model_name=marker,
            metadata={"model_observed": marker},
        ),
        _response(content='{"a": 2}', metadata={"model_observed": marker}),
        fail_closed=False,
    )
    worker = _Worker()
    monkeypatch.setattr(worker, "_select_generation_route", lambda _: route)
    result = await worker._generate_structured_with_routing(
        f"Summarize case {marker}",
        _Shape,
        _task(**{GENERATION_OBSERVER_CONTEXT_KEY: observer}),
    )
    assert result.a == 2
    first, retry = observer.payload()["records"]
    assert marker not in json.dumps(retry)
    assert retry["model_requested"] == first["model_requested"]
    assert (
        retry["model_observed"]
        == "sha256:" + hashlib.sha256(marker.encode()).hexdigest()
    )
    _, retry_call = route.router.route_and_generate.await_args_list
    assert retry_call.kwargs["routing_decision"]["primary_model"]["name"] == "m"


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
    ledger = _ledger()
    ctx = ModelInvocationContext(observer=observer, ledger=ledger, workflow_attempt=1)
    task = _task(**{MODEL_INVOCATION_CONTEXT_KEY: ctx})
    route = _structured_route(_response(success=False, request_unsent=True))
    if not unsent:
        route.router.route_and_generate.side_effect = RuntimeError("offline")
    worker = _Worker()
    monkeypatch.setattr(worker, "_select_generation_route", lambda _: route)
    with pytest.raises(PlanProviderUnavailableError):
        await worker._generate_with_routing("p", task)
    assert observer.payload()["records"] == []
    assert ledger.model_calls_by_attempt[1] == (0 if unsent else 1)


@pytest.mark.parametrize("error", [RuntimeError, asyncio.CancelledError])
async def test_observation_failure_preserves_settled_result(monkeypatch, error):
    observer = GenerationObserver()

    unavailable = Mock(side_effect=error("private prompt sentinel"))
    monkeypatch.setattr(observer, "record", unavailable)
    journal = _Journal()
    ctx = ModelInvocationContext(observer=observer, journal=journal)
    task = _task(**{MODEL_INVOCATION_CONTEXT_KEY: ctx})
    route = _structured_route(_response())
    with capture_logs() as logs:
        result = await _Worker()._route_call(
            route,
            ModelRequest(prompt="private prompt sentinel"),
            task,
            route.routing_decision,
        )
    assert result.succeeded
    assert journal.names == ["reserve", "mark", "settle_known"]
    unavailable.assert_called_once()
    assert unavailable.call_args.args[0].call_id == journal.events[-1][1]
    [warning] = [
        entry for entry in logs if entry["event"] == "generation_observation_failed"
    ]
    assert warning.get("error_type") == error.__name__
    assert not warning.get("exc_info") and warning["log_level"] != "exception"
    assert "private prompt sentinel" not in str(warning)


@pytest.mark.parametrize("assigned_attempt", [None, 1])
async def test_transport_retry_keeps_original_workflow_attempt(assigned_attempt):
    observer = GenerationObserver()
    ledger = _ledger()
    ctx = ModelInvocationContext(
        observer=observer,
        ledger=ledger,
        workflow_attempt=assigned_attempt,
        max_attempts=2,
    )
    task = _task(**{MODEL_INVOCATION_CONTEXT_KEY: ctx})
    route = _structured_route(_response())

    async def send(*args, **kwargs):
        if route.router.route_and_generate.await_count == 1:
            observer.start_attempt(2)
            raise UnbilledTransportError
        return _response()

    route.router.route_and_generate.side_effect = send
    await _Worker()._route_call(
        route, ModelRequest(prompt="p"), task, route.routing_decision
    )
    [record] = observer.payload()["records"]
    assert record["attempt"] == 1
    assert ledger.model_calls_by_attempt[assigned_attempt] == 1


@pytest.mark.parametrize(
    "metadata",
    [
        {
            "model_observed": object(),
            "generation_id": "gen-42",
            "upstream_cache_hit": "yes",
        },
        {
            "model_observed": "private prompt sentinel",
            "generation_id": "x" * 257,
            "upstream_provider": "private prompt sentinel",
        },
        {
            "model_observed": "a" * 256,
            "upstream_provider": ["upstream"],
            "generation_id": "gen-42",
        },
        None,
    ],
)
async def test_optional_metadata_cannot_drop_or_leak_a_record(metadata):
    observer = GenerationObserver()
    route = _structured_route(_response(metadata=metadata))
    await _Worker()._route_call(
        route,
        ModelRequest(prompt="PRIVATE_PROMPT_SENTINEL"),
        _task(**{GENERATION_OBSERVER_CONTEXT_KEY: observer}),
        route.routing_decision,
    )
    [record] = observer.payload()["records"]
    assert record["call_id"] and record["prompt_sha256"]
    assert (
        record["model_observed"]
        is record["upstream_provider"]
        is record["upstream_cache_hit"]
        is None
    )
    assert record["generation_id_sha256"] == (
        hashlib.sha256(metadata["generation_id"].encode()).hexdigest()
        if metadata
        else None
    )
    assert "private prompt sentinel" not in json.dumps(record)
    assert "PRIVATE_PROMPT_SENTINEL" not in json.dumps(record)


@pytest.mark.parametrize(
    ("prompt", "generation_id"),
    [
        ("Look up case PRIVATECASE731", "gen-1730000000-PRIVATECASE731"),
        ("PRIVATE_CASE_731", "gen-PRIVATE_CASE_731"),
        ("private", "unrecognized-id"),
        ("1234567890", "gen-1234567890"),
        ("café", "réponse-731"),
    ],
)
async def test_generation_record_hashes_provider_id(prompt, generation_id):
    observer = GenerationObserver()
    route = _structured_route(_response(metadata={"generation_id": generation_id}))
    await _Worker()._route_call(
        route,
        ModelRequest(prompt=prompt),
        _task(**{GENERATION_OBSERVER_CONTEXT_KEY: observer}),
        route.routing_decision,
    )
    [record] = observer.payload()["records"]
    assert generation_id not in json.dumps(record, ensure_ascii=False)
    assert "generation_id" not in record
    assert (
        record["generation_id_sha256"]
        == hashlib.sha256(generation_id.encode("utf-8")).hexdigest()
    )


@pytest.mark.parametrize("served", ["m-2026-11-23", "gemini-2.5-flash"])
async def test_served_model_mismatch_and_upstream_have_stable_fingerprints(
    monkeypatch, served
):
    observer = GenerationObserver()
    reported = {"model_observed": served, "upstream_provider": "DeepInfra"}
    route = _structured_route(_response(metadata=reported))
    monkeypatch.setitem(route.routing_decision["primary_model"], "name", "deepseek-v3")
    await _Worker()._route_call(
        route,
        ModelRequest(prompt="deepseek-v3"),
        _task(**{GENERATION_OBSERVER_CONTEXT_KEY: observer}),
        route.routing_decision,
    )
    [record] = observer.payload()["records"]
    assert record["model_observed"] == (
        served
        if served == "gemini-2.5-flash"
        else "sha256:" + hashlib.sha256(served.encode()).hexdigest()
    )
    assert (
        record["upstream_provider"]
        == "sha256:" + hashlib.sha256(b"DeepInfra").hexdigest()
    )
    assert record["model_requested"] == "deepseek-v3"


@pytest.mark.parametrize(
    ("prompt", "observed", "upstream"),
    [
        ("CASE-PRIVATE-731", "CASE-PRIVATE-731", "CASE-PRIVATE-731"),
        ("CASE-PRIVATE-731", "vendor/CASE-PRIVATE-731", "provider-CASE-PRIVATE-731"),
        ("Summarize case CASE-PRIVATE-731", "CASE-PRIVATE-731", "CASE-PRIVATE-731"),
    ],
)
async def test_partial_prompt_echo_is_omitted_from_observation(
    prompt, observed, upstream
):
    observer = GenerationObserver()
    route = _structured_route(
        _response(metadata={"model_observed": observed, "upstream_provider": upstream})
    )
    await _Worker()._route_call(
        route,
        ModelRequest(prompt=prompt),
        _task(**{GENERATION_OBSERVER_CONTEXT_KEY: observer}),
        route.routing_decision,
    )
    [record] = observer.payload()["records"]
    assert "CASE-PRIVATE-731" not in json.dumps(record)
    assert (
        record["model_observed"]
        == "sha256:" + hashlib.sha256(observed.encode()).hexdigest()
    )
    assert (
        record["upstream_provider"]
        == "sha256:" + hashlib.sha256(upstream.encode()).hexdigest()
    )


@pytest.mark.parametrize("generation_id", [None, "", 42, "\ud800"])
async def test_invalid_provider_id_keeps_record_with_null_digest(generation_id):
    observer = GenerationObserver()
    route = _structured_route(_response(metadata={"generation_id": generation_id}))
    await _Worker()._route_call(
        route,
        ModelRequest(prompt="p"),
        _task(**{GENERATION_OBSERVER_CONTEXT_KEY: observer}),
        route.routing_decision,
    )
    [record] = observer.payload()["records"]
    assert record["generation_id_sha256"] is None


@pytest.mark.parametrize(
    "cancel", [False, True], ids=["late-attempt", "cancel-settlement"]
)
async def test_record_survives_delayed_settlement(monkeypatch, cancel):
    observer = GenerationObserver()
    journal = _Journal()
    entered, release, settled = asyncio.Event(), asyncio.Event(), asyncio.Event()
    settle_known = journal.settle_known

    async def delayed(call_id, **kwargs):
        entered.set()
        await release.wait()
        changed = await settle_known(call_id, **kwargs)
        settled.set()
        return changed

    monkeypatch.setattr(journal, "settle_known", delayed)
    task = _task(
        **{
            MODEL_INVOCATION_CONTEXT_KEY: ModelInvocationContext(
                observer=observer, journal=journal
            )
        }
    )
    route = _structured_route(_response())
    call = asyncio.create_task(
        _Worker()._route_call(
            route, ModelRequest(prompt="p"), task, route.routing_decision
        )
    )
    await asyncio.wait_for(entered.wait(), timeout=2)
    observer.start_attempt(2)
    if cancel:
        call.cancel()
    release.set()
    if cancel:
        with pytest.raises(asyncio.CancelledError):
            await call
    else:
        await call
    await asyncio.wait_for(settled.wait(), timeout=2)
    [record] = observer.payload()["records"]
    assert record["attempt"] == 1
    assert journal.events[-1] == ("settle_known", record["call_id"])


@pytest.mark.parametrize("structured", [False, True], ids=["text", "structured"])
@pytest.mark.parametrize("fallback", [False, True], ids=["direct", "fallback"])
async def test_gemini_records_the_dispatched_prompt(monkeypatch, structured, fallback):
    observer = GenerationObserver()
    task = _task(
        **{MODEL_INVOCATION_CONTEXT_KEY: ModelInvocationContext(observer=observer)}
    )
    sdk = Mock()
    sdk.ainvoke = AsyncMock(
        return_value=AIMessage(
            content='{"a":2}', response_metadata={"finish_reason": "STOP"}
        )
    )
    monkeypatch.setattr(GeminiService, "_build_model", lambda *_: sdk)
    worker = _Worker()
    worker.gemini_service = GeminiService(api_key="test", temperature=0.4, top_p=0.8)
    route = (
        _structured_route(_response(success=False), fail_closed=False)
        if fallback
        else None
    )
    monkeypatch.setattr(worker, "_select_generation_route", lambda _: route)
    if structured:
        result = await worker._generate_structured_with_routing("private", _Shape, task)
        assert result.a == 2
    else:
        assert (await worker._generate_with_routing("private", task))[0] == '{"a":2}'
    sdk.ainvoke.assert_awaited_once()
    records = observer.payload()["records"]
    assert len(records) == 1 + int(fallback)
    record = records[-1]
    assert (
        record["prompt_sha256"]
        == hashlib.sha256(sdk.ainvoke.await_args.args[0].encode()).hexdigest()
    )
    assert record["model_requested"] == worker.gemini_service.model_name
    assert record["finish_reason"] == "STOP"
    assert (record["temperature"], record["top_p"], record["seed"]) == (0.4, 0.8, None)


async def test_governed_structured_gemini_refuses_parseable_truncation(monkeypatch):
    observer = GenerationObserver()
    sdk = Mock()
    sdk.ainvoke = AsyncMock(
        return_value=AIMessage(
            content='{"a":2}', response_metadata={"finish_reason": "MAX_TOKENS"}
        )
    )
    monkeypatch.setattr(GeminiService, "_build_model", lambda *_: sdk)
    service = GeminiService(api_key="test")
    ctx = ModelInvocationContext(observer=observer, guard=lambda: None)
    with pytest.raises(ValueError, match="truncated"):
        await service.generate_structured_content("p", _Shape, invocation_context=ctx)
    sdk.ainvoke.assert_awaited_once()
    [record] = observer.payload()["records"]
    assert record["finish_reason"] == "MAX_TOKENS"
