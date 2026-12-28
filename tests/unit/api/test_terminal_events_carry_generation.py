from unittest.mock import AsyncMock, MagicMock

import pytest
from tenacity import wait_none

from src.agents.llm_worker_base import PlanProviderUnavailableError
from src.ai_brain.providers.base_provider import ModelRequest
from src.api.services.direct_execution_service import DirectExecutionService
from src.core.budget import BudgetDimension, BudgetExceededError
from src.core.generation_record import GenerationObserver
from src.services.model_invocation import MODEL_INVOCATION_CONTEXT_KEY
from tests.test_budget_enforcement import _Worker
from tests.test_direct_execution_no_retry_loop import (
    _make_project,
    _make_service,
    _minimal_execution_plan,
)
from tests.test_execution_authority_adapters import _lifespan_binding
from tests.test_provider_invocation_contract import _response, _structured_route
from tests.unit.core.test_run_trace import _leased_status, _ledger, _service


def test_leased_model_calls_share_the_execution_observer():
    status = _leased_status("run-observed", _ledger())
    status._generation_observer = GenerationObserver()
    service = _service(session_factory=MagicMock())
    ctx = service._invocation_context_entry(status)[MODEL_INVOCATION_CONTEXT_KEY]
    assert ctx.observer is status._generation_observer
    assert ctx.journal is not None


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
    route = _structured_route(_response(), _response())

    async def execute(_plan, task):
        request = ModelRequest(prompt="private", max_tokens=1)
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
        attempts = [1, 2] if event == "run.succeeded" else [1]
        assert payload["generation"]["attempt"] == attempts[-1]
        assert [r["attempt"] for r in payload["generation"]["records"]] == attempts
    else:
        assert "generation" not in payload
