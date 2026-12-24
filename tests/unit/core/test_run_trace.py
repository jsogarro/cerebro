"""Tests for per-run Langfuse trace ids and governed model-call tracing (N14)."""

from __future__ import annotations

import time
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import httpx
import pytest

from src.agents.models import AgentTask
from src.ai_brain.integration.execution_plan_topology import (
    ExecutionPlanTopologyExecutor,
)
from src.api.services.direct_execution_service import (
    DirectExecutionService,
    ExecutionStatus,
)
from src.core import tracing
from src.core.budget import BUDGET_LEDGER_CONTEXT_KEY, BudgetLedger
from src.core.contracts import ExecutionBudget
from src.services.model_invocation import (
    MODEL_INVOCATION_CONTEXT_KEY,
    CallPrice,
    ModelInvocationContext,
    invoke_model,
)

PRICE = CallPrice(cost_usd=Decimal("0.01"), digest="d" * 64)


class _FakeGeneration:
    def __init__(self, kwargs: dict[str, Any]) -> None:
        self.kwargs = kwargs
        self.updates: list[dict[str, Any]] = []
        self.ended = 0

    def update(self, **kwargs: Any) -> None:
        self.updates.append(kwargs)

    def end(self) -> None:
        self.ended += 1


class _FakeLangfuseClient:
    def __init__(self, *, start_error: Exception | None = None) -> None:
        self.spans: list[_FakeGeneration] = []
        self.start_attempts = 0
        self._start_error = start_error

    def start_observation(self, **kwargs: Any) -> _FakeGeneration:
        self.start_attempts += 1
        if self._start_error is not None:
            raise self._start_error
        span = _FakeGeneration(kwargs)
        self.spans.append(span)
        return span


def _ledger() -> BudgetLedger:
    return BudgetLedger(
        ExecutionBudget(
            max_cost_usd=Decimal("1"),
            max_total_tokens=100_000,
            max_tool_invocations=5,
            max_parallel_tasks=2,
            max_attempts_per_task=1,
            task_timeout_seconds=30,
        )
    )


def _service(*, session_factory: Any) -> DirectExecutionService:
    return DirectExecutionService(
        masr_router=MagicMock(),
        supervisor_bridge=MagicMock(component_registry=None),
        supervisor_factory=MagicMock(component_registry=None),
        outcome_recorder=MagicMock(),
        session_factory=session_factory,
    )


def _leased_status(run_id: str, ledger: BudgetLedger) -> ExecutionStatus:
    org_id = "00000000-0000-0000-0000-000000000001"
    return ExecutionStatus(
        execution_id=f"exec-{run_id}",
        project_id=f"proj-{run_id}",
        status="running",
        organization_id=org_id,
        run_id=run_id,
        _budget_ledger=ledger,
        _run=SimpleNamespace(run_id=run_id, tenant_id=org_id),  # type: ignore[arg-type]
        _attempt=SimpleNamespace(attempt_id=f"att-{run_id}"),  # type: ignore[arg-type]
        _fencing_token=1,
        _lease_confirmed_until=time.monotonic() + 60.0,
    )


def _derive_worker_context(
    entry: dict[str, Any], ledger: BudgetLedger
) -> ModelInvocationContext:
    now = datetime(2026, 12, 24, tzinfo=UTC)
    plan = SimpleNamespace(deadline=now + timedelta(seconds=60))
    task = AgentTask(
        id="root",
        agent_type="execution_plan",
        input_data={},
        context={BUDGET_LEDGER_CONTEXT_KEY: ledger, **entry},
    )
    executor = ExecutionPlanTopologyExecutor(
        worker_executor=MagicMock(),
        capability_checker=lambda _: True,
        clock=lambda: now,
    )
    return executor._invocation_context(plan, task, ledger)  # type: ignore[arg-type]


def _provider_response(content: str = "answer") -> Any:
    return SimpleNamespace(
        success=True,
        content=content,
        finish_reason="completed",
        prompt_tokens=60,
        completion_tokens=40,
        total_tokens=100,
        cost_estimate=0.002,
        provider="openrouter",
        model_name="deepseek/deepseek-chat",
        request_id="req-1",
        error_message=None,
    )


@pytest.fixture(autouse=True)
def _reset_tracing() -> None:
    tracing.reset_langfuse_state()
    yield
    tracing.reset_langfuse_state()


@pytest.mark.asyncio
async def test_leased_run_uses_one_trace_id_for_all_model_calls_and_distinct_per_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.repositories.model_call_reservation_repository import (
        ModelCallReservationRepository,
    )
    from tests.test_provider_invocation_contract import _Journal

    monkeypatch.setattr(tracing, "_tracing_enabled", lambda: True)
    fake_client = _FakeLangfuseClient()
    monkeypatch.setattr(tracing, "get_langfuse_client", lambda: fake_client)

    service = _service(session_factory=object())
    expected_alpha = tracing.run_trace_id("run-alpha")
    expected_beta = tracing.run_trace_id("run-beta")
    assert expected_alpha is not None and expected_beta is not None
    assert expected_beta != expected_alpha

    # Confirm the unpatched service pairs the durable journal with trace_parent.
    unpatched_entry = service._invocation_context_entry(
        _leased_status("run-alpha", _ledger())
    )
    unpatched_ctx = unpatched_entry[MODEL_INVOCATION_CONTEXT_KEY]
    assert isinstance(unpatched_ctx.journal, ModelCallReservationRepository)
    assert unpatched_ctx.trace_parent == expected_alpha

    journals = {"run-alpha": _Journal(), "run-beta": _Journal()}
    monkeypatch.setattr(
        service, "_model_call_journal", lambda status: journals[status.run_id]
    )

    ledger_1 = _ledger()
    entry_1 = service._invocation_context_entry(_leased_status("run-alpha", ledger_1))
    assert MODEL_INVOCATION_CONTEXT_KEY in entry_1
    worker_ctx_1 = _derive_worker_context(entry_1, ledger_1)
    assert worker_ctx_1.journal is journals["run-alpha"]
    assert worker_ctx_1.ledger is ledger_1

    outputs = iter(["answer-alpha-1", "answer-alpha-2", "answer-beta"])

    async def call_model(_remaining: float | None) -> Any:
        return _provider_response(content=next(outputs))

    res_1 = await invoke_model(
        worker_ctx_1, call_model, estimated_tokens=100, price=PRICE
    )
    res_2 = await invoke_model(
        worker_ctx_1, call_model, estimated_tokens=100, price=PRICE
    )

    assert res_1.succeeded and res_1.content == "answer-alpha-1"
    assert res_2.succeeded and res_2.content == "answer-alpha-2"
    assert journals["run-alpha"].names == [
        "reserve",
        "mark",
        "settle_known",
        "reserve",
        "mark",
        "settle_known",
    ]
    assert ledger_1.tokens_used == 200
    assert ledger_1.unknown_usage_calls == 0
    assert len(fake_client.spans) == 2
    assert [s.kwargs["trace_context"]["trace_id"] for s in fake_client.spans] == [
        expected_alpha,
        expected_alpha,
    ]
    assert all(
        s.kwargs["name"] == "model_call"
        and s.kwargs["as_type"] == "generation"
        and s.ended == 1
        for s in fake_client.spans
    )

    ledger_2 = _ledger()
    entry_2 = service._invocation_context_entry(_leased_status("run-beta", ledger_2))
    worker_ctx_2 = _derive_worker_context(entry_2, ledger_2)
    assert worker_ctx_2.journal is journals["run-beta"]
    res_3 = await invoke_model(
        worker_ctx_2, call_model, estimated_tokens=100, price=PRICE
    )

    assert res_3.succeeded and res_3.content == "answer-beta"
    assert journals["run-beta"].names == ["reserve", "mark", "settle_known"]
    assert ledger_2.tokens_used == 100
    assert ledger_2.unknown_usage_calls == 0
    assert len(fake_client.spans) == 3
    assert fake_client.spans[2].kwargs["trace_context"]["trace_id"] == expected_beta
    assert fake_client.spans[2].ended == 1


@pytest.mark.asyncio
async def test_in_memory_mode_is_untraced(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tracing, "_tracing_enabled", lambda: True)
    fake_client = _FakeLangfuseClient()
    monkeypatch.setattr(tracing, "get_langfuse_client", lambda: fake_client)

    service = _service(session_factory=None)
    ledger = _ledger()
    entry = service._invocation_context_entry(_leased_status("run-mem", ledger))
    assert entry == {}

    worker_ctx = _derive_worker_context(entry, ledger)
    assert worker_ctx.trace_parent is None

    async def call_model(_remaining: float | None) -> Any:
        return _provider_response()

    await invoke_model(worker_ctx, call_model, estimated_tokens=100, price=PRICE)
    assert fake_client.spans == []


@pytest.mark.asyncio
async def test_disabled_returns_none_and_never_calls_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_settings = SimpleNamespace(LANGFUSE_ENABLED=False)
    monkeypatch.setattr("src.core.config.get_settings", lambda: fake_settings)
    fake_client = _FakeLangfuseClient()
    get_client = MagicMock(return_value=fake_client)
    monkeypatch.setattr(tracing, "get_langfuse_client", get_client)

    trace_id = tracing.run_trace_id("r1")
    assert trace_id is None

    ctx = ModelInvocationContext(ledger=_ledger(), trace_parent=trace_id)

    async def call_model(_remaining: float | None) -> Any:
        return _provider_response()

    await invoke_model(ctx, call_model, estimated_tokens=100, price=PRICE)
    get_client.assert_not_called()
    assert fake_client.start_attempts == 0


def test_run_trace_id_is_process_independent_sha256_prefix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_settings = SimpleNamespace(LANGFUSE_ENABLED=True)
    monkeypatch.setattr("src.core.config.get_settings", lambda: fake_settings)

    r1 = tracing.run_trace_id("r1")
    r2 = tracing.run_trace_id("r2")
    assert r1 == "82f3e9c695dc6b8d1b11818d5701919e"
    assert len(r1) == 32
    assert r2 == "db77fd01af957221a4989b64b3770a83"
    assert r1 != r2


@pytest.mark.asyncio
async def test_model_call_generation_contains_no_prompt_or_response_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(tracing, "_tracing_enabled", lambda: True)
    fake_client = _FakeLangfuseClient()
    monkeypatch.setattr(tracing, "get_langfuse_client", lambda: fake_client)

    prompt_sentinel = "SENSITIVE-PROMPT-TEXT-DO-NOT-SEND"
    response_sentinel = "SENSITIVE-RESPONSE-TEXT-DO-NOT-SEND"

    async def call_model(_remaining: float | None) -> Any:
        assert prompt_sentinel
        return _provider_response(content=response_sentinel)

    ctx = ModelInvocationContext(
        ledger=_ledger(), trace_parent=tracing.run_trace_id("run-privacy")
    )
    result = await invoke_model(ctx, call_model, estimated_tokens=123, price=PRICE)
    assert result.succeeded

    (span,) = fake_client.spans
    assert set(span.kwargs.keys()) == {"trace_context", "name", "as_type", "metadata"}
    assert set(span.kwargs["metadata"].keys()) == {
        "call_id",
        "attempt",
        "estimated_tokens",
    }
    assert span.kwargs["metadata"]["attempt"] == 1
    assert span.kwargs["metadata"]["estimated_tokens"] == 123

    merged = {k: v for upd in span.updates for k, v in upd.items()}
    assert merged["model"] == "deepseek/deepseek-chat"
    assert merged["metadata"]["outcome"] == "complete"
    assert merged["metadata"]["provider"] == "openrouter"
    assert merged["usage_details"] == {"input": 60, "output": 40, "total": 100}
    assert merged["cost_details"] == {"total": 0.002}

    exported = repr((span.kwargs, span.updates))
    assert prompt_sentinel not in exported
    assert response_sentinel not in exported


@pytest.mark.asyncio
async def test_untrusted_openrouter_finish_reason_is_not_exported_to_langfuse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from unittest.mock import AsyncMock

    from src.agents.llm_worker_base import (
        LLMWorkerAgentBase,
        PlanProviderUnavailableError,
    )
    from src.ai_brain.providers.openrouter_provider import OpenRouterProvider
    from src.core.config import settings

    class _Worker(LLMWorkerAgentBase):
        agent_type = "test_worker"

        def _build_prompt(self, query: str, task: AgentTask) -> str:
            return query

    monkeypatch.setattr(tracing, "_tracing_enabled", lambda: True)
    fake_client = _FakeLangfuseClient()
    monkeypatch.setattr(tracing, "get_langfuse_client", lambda: fake_client)
    monkeypatch.setattr(settings, "OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr(OpenRouterProvider, "ensure_configuration_loaded", AsyncMock())
    monkeypatch.setattr(
        OpenRouterProvider,
        "_make_api_request",
        AsyncMock(
            return_value={
                "choices": [
                    {
                        "message": {"content": "answer"},
                        "finish_reason": "upstream failure for sentinel@example.com",
                    }
                ],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 5,
                    "total_tokens": 15,
                },
            }
        ),
    )

    task = AgentTask(
        id="t-finish",
        agent_type="test_worker",
        input_data={
            "provider_model_policy": {
                "primary": {
                    "provider": "openrouter",
                    "model": "deepseek/deepseek-chat",
                }
            }
        },
        context={
            MODEL_INVOCATION_CONTEXT_KEY: ModelInvocationContext(
                ledger=_ledger(), trace_parent=tracing.run_trace_id("run-finish")
            )
        },
    )
    with pytest.raises(PlanProviderUnavailableError):
        await _Worker()._generate_with_routing("private prompt", task)

    (span,) = fake_client.spans
    merged = {k: v for upd in span.updates for k, v in upd.items()}
    assert merged["metadata"]["outcome"] == "failed"
    assert merged["metadata"]["finish_reason"] == "unknown"
    exported = repr((span.kwargs, span.updates))
    assert "sentinel@example.com" not in exported
    assert "upstream failure" not in exported


@pytest.mark.asyncio
async def test_tracing_failure_does_not_fail_model_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(tracing, "_tracing_enabled", lambda: True)
    fake_client = _FakeLangfuseClient(start_error=httpx.ConnectError("langfuse down"))
    monkeypatch.setattr(tracing, "get_langfuse_client", lambda: fake_client)

    async def call_model(_remaining: float | None) -> Any:
        return _provider_response(content="still works")

    ctx = ModelInvocationContext(
        ledger=_ledger(), trace_parent=tracing.run_trace_id("run-failure")
    )
    result = await invoke_model(ctx, call_model, estimated_tokens=100, price=PRICE)
    assert result.succeeded
    assert result.content == "still works"
    assert fake_client.start_attempts == 1


@pytest.mark.asyncio
async def test_openrouter_provider_generate_opens_no_direct_langfuse_span(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import inspect
    from unittest.mock import AsyncMock

    from src.ai_brain.providers import openrouter_provider
    from src.ai_brain.providers.base_provider import ModelRequest
    from src.ai_brain.providers.openrouter_provider import OpenRouterProvider

    assert "src.core.tracing" not in inspect.getsource(openrouter_provider)
    assert not any(
        getattr(obj, "__module__", "") == tracing.__name__
        for obj in vars(openrouter_provider).values()
    )

    monkeypatch.setattr(tracing, "_tracing_enabled", lambda: True)
    get_client = MagicMock(
        side_effect=AssertionError("provider must not touch Langfuse")
    )
    monkeypatch.setattr(tracing, "get_langfuse_client", get_client)

    provider = OpenRouterProvider(config={"api_key": "test-key"})
    monkeypatch.setattr(provider, "ensure_configuration_loaded", AsyncMock())
    monkeypatch.setattr(
        provider,
        "_make_api_request",
        AsyncMock(
            return_value={
                "choices": [{"message": {"content": "hello"}, "finish_reason": "stop"}],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 5,
                    "total_tokens": 15,
                },
            }
        ),
    )

    parent_spy = MagicMock(name="ParentObservation")

    class _TrackingMetadata(dict[str, Any]):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.looked_up: list[str] = []

        def get(self, key: str, default: Any = None) -> Any:
            self.looked_up.append(key)
            if "langfuse" in key:
                return parent_spy
            return super().get(key, default)

    meta = _TrackingMetadata(tier="simple")
    response = await provider.generate(
        ModelRequest(prompt="hi", max_tokens=20, metadata=meta)
    )
    assert response.success is True
    assert response.content == "hello"
    assert not any("langfuse" in key for key in meta.looked_up)
    parent_spy.start_observation.assert_not_called()
    get_client.assert_not_called()
