import asyncio
import json
from unittest.mock import AsyncMock, MagicMock, Mock

import pytest
from structlog.testing import capture_logs
from tenacity import wait_none

from src.agents.llm_worker_base import PlanProviderUnavailableError
from src.agents.models import AgentTask
from src.ai_brain.providers.base_provider import ModelRequest
from src.api.services.direct_execution_service import DirectExecutionService
from src.core.budget import BudgetDimension, BudgetExceededError
from src.core.generation_record import GenerationObserver
from src.evals.trials import (
    TrialsNotIndependentError,
    derive_trial_seed,
    trial_record_from_payload,
)
from src.services.model_invocation import MODEL_INVOCATION_CONTEXT_KEY
from tests.test_budget_enforcement import _Worker
from tests.test_direct_execution_no_retry_loop import (
    _make_project,
    _make_service,
    _minimal_execution_plan,
)
from tests.test_execution_authority_adapters import _lifespan_binding
from tests.test_provider_invocation_contract import (
    _Journal,
    _response,
    _structured_route,
)
from tests.unit.core.test_run_trace import (
    _derive_worker_context,
    _leased_status,
    _ledger,
    _service,
)


@pytest.mark.parametrize("fault", ["dropped-hit", "stale-attempt"])
async def test_observer_fault_preserves_success_but_refuses_trial(monkeypatch, fault):
    service = _make_service()
    project = _make_project()
    plan = _minimal_execution_plan()
    decision = service.masr_router.route.return_value
    decision.stateful_routing_disabled = True
    monkeypatch.setattr(service.execution_plan_compiler, "compile", lambda *_: plan)
    admitted = await service.admit_trusted_execution(
        project, _lifespan_binding(), decision, dispatch=False
    )
    status = admitted._execution_status
    observer = status._generation_observer
    record = observer.record

    def observe(call):
        if fault == "dropped-hit" and call.upstream_cache_hit:
            raise ValueError("observer unavailable")
        record(call)

    def start(attempt):
        if attempt == 2:
            raise ValueError("observer unavailable")

    monkeypatch.setattr(observer, "record", observe)
    monkeypatch.setattr(observer, "start_attempt", start)
    seed = derive_trial_seed("run", 1)
    route = _structured_route(
        _response(
            seed_sent=seed, metadata={"upstream_cache_hit": fault == "dropped-hit"}
        ),
        _response(
            seed_sent=None if fault == "stale-attempt" else seed,
            metadata={"upstream_cache_hit": False},
        ),
    )
    bridge = service.supervisor_bridge.execute_execution_plan
    request = ModelRequest(
        prompt="query", max_tokens=1, cache_bypass=True, generation_strict=True
    )

    async def execute(_plan, task):
        await _Worker()._route_call(route, request, task, route.routing_decision)
        if bridge.await_count == 1:
            if fault == "stale-attempt":
                raise RuntimeError("retry")
            await _Worker()._route_call(route, request, task, route.routing_decision)
        return bridge.return_value

    monkeypatch.setattr(bridge, "side_effect", execute)
    persist = AsyncMock(wraps=service._persist_transition)
    monkeypatch.setattr(service, "_persist_transition", persist)
    run = DirectExecutionService._execute_research_workflow.retry_with(wait=wait_none())
    await run(service, project, status, routing_decision=decision, execution_plan=plan)
    assert status.status == "completed"
    assert route.router.route_and_generate.await_count == 2
    terminal = persist.await_args.kwargs
    assert terminal["event_type"] == "run.succeeded"
    assert terminal["payload"]["workflow_attempt"] == (
        2 if fault == "stale-attempt" else 1
    )
    assert terminal["payload"]["attempt_call_count"] == (
        1 if fault == "stale-attempt" else 2
    )
    with pytest.raises(
        TrialsNotIndependentError,
        match="attempt" if fault == "stale-attempt" else "count",
    ):
        trial_record_from_payload(
            terminal["payload"],
            run_key="run",
            trial_index=1,
            pins_sha256="a" * 64,
            output_sha256="b" * 64,
        )


def test_leased_model_calls_share_the_execution_observer():
    status = _leased_status("run-observed", _ledger())
    status._generation_observer = GenerationObserver()
    service = _service(session_factory=MagicMock())
    ctx = service._invocation_context_entry(status)[MODEL_INVOCATION_CONTEXT_KEY]
    assert ctx.observer is status._generation_observer
    assert ctx.journal is not None


@pytest.mark.parametrize("leased", [False, True], ids=["memory", "leased"])
async def test_queued_worker_keeps_its_workflow_attempt(monkeypatch, leased):
    ledger = _ledger()
    status = _leased_status("queued", ledger)
    observer = GenerationObserver()
    status._generation_observer = observer
    service = _service(session_factory=MagicMock() if leased else None)
    if leased:
        monkeypatch.setattr(service, "_model_call_journal", lambda _: _Journal())
    release = asyncio.Event()
    route = _structured_route(_response(), _response())

    async def invoke(ctx):
        await release.wait()
        task = AgentTask(
            id="queued",
            agent_type="test",
            input_data={},
            context={MODEL_INVOCATION_CONTEXT_KEY: ctx},
        )
        return await _Worker()._route_call(
            route,
            ModelRequest(prompt="p"),
            task,
            route.routing_decision,
        )

    def worker_context():
        return _derive_worker_context(service._invocation_context_entry(status), ledger)

    first = asyncio.create_task(invoke(worker_context()))
    status.retry_count += 1
    observer.start_attempt(2)
    second = worker_context()
    release.set()
    assert (await first).succeeded
    assert (await invoke(second)).succeeded
    assert [record["attempt"] for record in observer.payload()["records"]] == [1, 2]


@pytest.mark.parametrize("observed", [True, False])
@pytest.mark.parametrize(
    "event", ["run.succeeded", "run.failed", "run.budget_exceeded"]
)
async def test_terminal_event_carries_generation(monkeypatch, observed, event):
    service = _make_service()
    project = _make_project()
    plan = _minimal_execution_plan()
    decision = service.masr_router.route.return_value
    monkeypatch.setattr(service.execution_plan_compiler, "compile", lambda *_: plan)
    admitted = await service.admit_trusted_execution(
        project, _lifespan_binding(), decision, dispatch=False
    )
    status = admitted._execution_status
    if not observed:
        status._generation_observer = None
    persist = AsyncMock(wraps=service._persist_transition)
    monkeypatch.setattr(service, "_persist_transition", persist)
    bridge = service.supervisor_bridge.execute_execution_plan
    route = _structured_route(
        _response(finish_reason="private prompt sentinel"), _response()
    )

    async def execute(_plan, task):
        request = ModelRequest(prompt="private prompt sentinel", max_tokens=1)
        await _Worker()._route_call(route, request, task, route.routing_decision)
        if event == "run.failed":
            raise PlanProviderUnavailableError("unavailable")
        if event == "run.budget_exceeded":
            raise BudgetExceededError(BudgetDimension.TOKENS, limit=10, used=10)
        if bridge.await_count == 1:
            raise RuntimeError("retry this workflow")
        return bridge.return_value

    bridge.side_effect = execute
    run = DirectExecutionService._execute_research_workflow.retry_with(wait=wait_none())
    workflow = run(
        service, project, status, routing_decision=decision, execution_plan=plan
    )
    if event == "run.succeeded":
        await workflow
    else:
        with pytest.raises((PlanProviderUnavailableError, BudgetExceededError)):
            await workflow
    terminal = persist.await_args.kwargs
    assert terminal["event_type"] == event
    payload = terminal["payload"]
    assert "usage" in payload
    if observed:
        assert "private prompt sentinel" not in json.dumps(payload)
        assert payload["generation"]["records"][0]["finish_reason"] is None
        attempts = [1, 2] if event == "run.succeeded" else [1]
        assert payload["generation"]["attempt"] == attempts[-1]
        assert [r["attempt"] for r in payload["generation"]["records"]] == attempts
    else:
        assert "generation" not in payload


@pytest.mark.parametrize("method", ["start_attempt", "payload"])
@pytest.mark.parametrize("fails", [False, True], ids=["succeeds", "fails"])
async def test_observer_exception_preserves_terminal_outcome(
    monkeypatch, method, fails
):
    service = _make_service()
    project = _make_project()
    plan = _minimal_execution_plan()
    decision = service.masr_router.route.return_value
    monkeypatch.setattr(service.execution_plan_compiler, "compile", lambda *_: plan)
    admitted = await service.admit_trusted_execution(
        project, _lifespan_binding(), decision, dispatch=False
    )
    status = admitted._execution_status
    broken = Mock(side_effect=ValueError("private prompt sentinel"))
    monkeypatch.setattr(status._generation_observer, method, broken)
    persist = AsyncMock(wraps=service._persist_transition)
    monkeypatch.setattr(service, "_persist_transition", persist)
    bridge = service.supervisor_bridge.execute_execution_plan
    route = _structured_route(_response())
    output = bridge.return_value

    async def execute(_plan, task):
        await _Worker()._route_call(
            route, ModelRequest(prompt="p", max_tokens=1), task, route.routing_decision
        )
        if fails:
            raise PlanProviderUnavailableError("offline")
        return output

    bridge.side_effect = execute
    run = DirectExecutionService._execute_research_workflow.retry_with(wait=wait_none())
    with capture_logs() as logs:
        workflow = run(
            service, project, status, routing_decision=decision, execution_plan=plan
        )
        if fails:
            with pytest.raises(PlanProviderUnavailableError, match="offline"):
                await workflow
        else:
            await workflow
    route.router.route_and_generate.assert_awaited_once()
    broken.assert_called_once()
    assert persist.await_args.kwargs["event_type"] == (
        "run.failed" if fails else "run.succeeded"
    )
    warning = next(entry for entry in logs if entry.get("error_type") == "ValueError")
    assert "private prompt sentinel" not in str(warning)
    assert not warning.get("exc_info") and warning["log_level"] != "exception"
