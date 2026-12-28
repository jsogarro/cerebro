from unittest.mock import AsyncMock

import pytest

from src.ai_brain.router.masr import MASRouter
from src.ai_brain.router.routing_types import RoutingExecutionPolicy
from tests.test_direct_execution_no_retry_loop import _make_project, _make_service
from tests.test_execution_authority_adapters import _lifespan_binding


@pytest.mark.parametrize(
    ("policy", "forwarded"),
    [
        (RoutingExecutionPolicy(adaptive_routing_allowed=False), True),
        (RoutingExecutionPolicy(memory_routing_allowed=False), True),
        (RoutingExecutionPolicy(fixture_mode=True), True),
        (RoutingExecutionPolicy(), False),
    ],
)
async def test_restrictions_reach_masr(policy, forwarded):
    service = _make_service()
    await service._propose_routing(
        _make_project(),
        binding=_lifespan_binding(),
        context=None,
        execution_policy=policy,
    )
    kwargs = service.masr_router.route.await_args.kwargs
    if forwarded:
        assert kwargs["execution_policy"] is policy
    else:
        assert "execution_policy" not in kwargs


@pytest.mark.parametrize(
    ("adaptive", "memory"), [(False, False), (True, False), (False, True)]
)
async def test_decision_attests_to_the_routing_controls_used(
    monkeypatch, adaptive, memory
):
    router = MASRouter()
    prior = AsyncMock(return_value=None)
    adjustment = AsyncMock(return_value=None)
    monkeypatch.setattr(router, "_get_episodic_routing_prior", prior)
    monkeypatch.setattr(router, "_get_adaptive_allocation_adjustment", adjustment)
    decision = await router.route(
        "Compare two research methods",
        execution_policy=RoutingExecutionPolicy(
            adaptive_routing_allowed=adaptive, memory_routing_allowed=memory
        ),
    )
    assert prior.await_count == int(memory)
    assert adjustment.await_count == int(adaptive)
    assert getattr(decision, "stateful_routing_disabled", None) is (
        not adaptive and not memory
    )
