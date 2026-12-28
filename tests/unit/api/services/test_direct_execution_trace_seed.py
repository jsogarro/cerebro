"""Observe both sides of the run trace join through the admission callers."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from src.ai_brain.router.masr import MASRouter
from src.ai_brain.router.routing_types import RoutingExecutionPolicy
from src.core import tracing
from src.services.model_invocation import MODEL_INVOCATION_CONTEXT_KEY, invoke_model
from tests.test_direct_execution_no_retry_loop import _make_project
from tests.test_execution_authority_adapters import _lifespan_binding
from tests.test_provider_invocation_contract import _Journal
from tests.unit.core.test_run_trace import (
    PRICE,
    _leased_status,
    _ledger,
    _provider_response,
    _service,
)


@pytest.mark.parametrize("fixture", [False, True])
@pytest.mark.parametrize("prepare", [False, True])
async def test_routing_and_generation_export_the_run_trace_id(
    monkeypatch, fixture, prepare
):
    client = MagicMock()
    client.create_trace_id.return_value = "f" * 32
    monkeypatch.setattr(tracing, "_tracing_enabled", lambda: True)
    monkeypatch.setattr(tracing, "get_langfuse_client", lambda: client)
    service = _service(session_factory=None)
    router = MASRouter()
    service.masr_router = router
    monkeypatch.setattr(router, "_ensure_catalog_loaded", AsyncMock())
    monkeypatch.setattr(router, "_through_routing_breaker", AsyncMock())
    binding = _lifespan_binding()
    policy = RoutingExecutionPolicy.fixture() if fixture else None
    project = _make_project()
    monkeypatch.setattr(service, "admit_trusted_execution", AsyncMock())
    if prepare:
        monkeypatch.setattr(
            service, "_resolve_authority_binding", AsyncMock(return_value=binding)
        )
        await service.prepare_research_execution(project, execution_policy=policy)
    else:
        await service._admit_new_execution(
            project, binding, context=None, execution_policy=policy, fixture_result=None
        )

    status = _leased_status(binding.run.run_id, _ledger())
    monkeypatch.setattr(service, "_model_call_journal", lambda _: _Journal())
    ctx = service._invocation_context_entry(status)[MODEL_INVOCATION_CONTEXT_KEY]
    result = await invoke_model(
        ctx,
        AsyncMock(return_value=_provider_response()),
        estimated_tokens=100,
        price=PRICE,
    )
    assert result.succeeded
    expected = "4e65d3fbe8ad6535681b021b30785b12"  # SHA-256("run-1")[:32]
    assert [
        (c.kwargs["name"], c.kwargs["as_type"], c.kwargs["trace_context"]["trace_id"])
        for c in client.start_observation.call_args_list
    ] == [("masr_routing", "span", expected), ("model_call", "generation", expected)]
