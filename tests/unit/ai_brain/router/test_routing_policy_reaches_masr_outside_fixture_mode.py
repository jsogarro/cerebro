from unittest.mock import AsyncMock, Mock

import pytest

from src.ai_brain.router.masr import MASRouter
from src.ai_brain.router.routing_types import RoutingExecutionPolicy, RoutingStrategy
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


@pytest.mark.parametrize("adaptive", [False, True])
async def test_history_strategy_obeys_policy(monkeypatch, adaptive):
    router = MASRouter()
    history = router.metrics_collector
    monkeypatch.setattr(history, "get_history_size", lambda: 101)
    select = Mock(return_value=RoutingStrategy.BALANCED)
    monkeypatch.setattr(history, "get_adaptive_strategy", select)
    await router.route(
        "Compare two research methods",
        execution_policy=RoutingExecutionPolicy(
            adaptive_routing_allowed=adaptive, memory_routing_allowed=False
        ),
    )
    assert select.call_count == int(adaptive)


@pytest.mark.parametrize("restricted_first", [True, False])
@pytest.mark.parametrize(
    "policy",
    [
        RoutingExecutionPolicy(
            adaptive_routing_allowed=False, memory_routing_allowed=False
        ),
        RoutingExecutionPolicy(adaptive_routing_allowed=False),
        RoutingExecutionPolicy(memory_routing_allowed=False),
    ],
)
async def test_restricted_and_permissive_decisions_do_not_share_cache(
    restricted_first, policy
):
    router = MASRouter()
    query = "Compare two research methods"
    decisions = []
    for restricted in (restricted_first, not restricted_first):
        effective_policy = policy if restricted else RoutingExecutionPolicy()
        decision = await router.route(
            query,
            execution_policy=effective_policy,
        )
        assert (
            decision.stateful_routing_disabled
            is effective_policy.stateful_routing_disabled
        )
        decisions.append(decision)
    assert decisions[0].query_id != decisions[1].query_id
