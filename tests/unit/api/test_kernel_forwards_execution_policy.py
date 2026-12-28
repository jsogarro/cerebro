from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from src.ai_brain.router.routing_types import RoutingExecutionPolicy
from src.api.services import component_catalog
from src.api.services.component_catalog import build_application_component_registry
from src.api.services.research_kernel import compose_application_research_kernel
from src.core.kernel import TypedRegistry
from src.models.execution_authority import ExecutionAuthorityReference
from tests.test_direct_execution_no_retry_loop import _make_project


@pytest.mark.parametrize("registered", [True, False], ids=["catalog", "fallback"])
@pytest.mark.parametrize("with_authority", [True, False])
@pytest.mark.parametrize(
    "policy", [RoutingExecutionPolicy(memory_routing_allowed=False), None]
)
async def test_kernel_forwards_only_supplied_policy(
    registered, with_authority, policy, monkeypatch
):
    workflow = AsyncMock(wraps=component_catalog.execute_routed_research)
    monkeypatch.setattr(component_catalog, "execute_routed_research", workflow)
    backend = SimpleNamespace(
        component_registry=build_application_component_registry()
        if registered
        else TypedRegistry(),
        start_research_execution=AsyncMock(return_value="run"),
    )
    kernel = compose_application_research_kernel(backend)
    project = _make_project()
    authority = (
        {
            "authority_reference": ExecutionAuthorityReference(
                authority_id="a", authority_version="1"
            ),
            "organization_id": "org",
        }
        if with_authority
        else {}
    )
    assert (
        await kernel.execute(project, {}, execution_policy=policy, **authority) == "run"
    )
    expected = {"execution_policy": policy} if policy is not None else {}
    if registered:
        workflow.assert_awaited_once_with(
            backend,
            project,
            {},
            authority.get("authority_reference"),
            authority.get("organization_id"),
            **expected,
        )
    else:
        workflow.assert_not_awaited()
    backend.start_research_execution.assert_awaited_once_with(
        project, {}, **authority, **expected
    )


async def test_kernel_refuses_fixture_policy_before_starting_execution():
    backend = SimpleNamespace(
        component_registry=build_application_component_registry(),
        start_research_execution=AsyncMock(return_value="run"),
    )
    kernel = compose_application_research_kernel(backend)
    with pytest.raises(ValueError, match="fixture"):
        await kernel.execute(
            _make_project(), execution_policy=RoutingExecutionPolicy.fixture()
        )
    backend.start_research_execution.assert_not_awaited()
