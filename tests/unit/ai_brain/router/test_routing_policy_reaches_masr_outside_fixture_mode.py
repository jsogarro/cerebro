import pytest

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
