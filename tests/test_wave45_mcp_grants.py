from datetime import UTC, datetime, timedelta
from typing import Any, cast
from unittest.mock import AsyncMock, Mock

import pytest

import src.ai_brain.integration.masr_supervisor_bridge as bridge_module
from src.agents.integrations.mcp_integration import MCPIntegration
from src.agents.integrations.mcp_tool_specs import (
    MCP_TOOL_OUTBOUND_HOSTS,
    MCP_TOOL_SENSITIVITIES,
    TOOL_ACADEMIC_SEARCH,
    TOOL_FORMAT_CITATIONS,
    TOOL_VERSION,
)
from src.agents.models import AgentResult, AgentTask
from src.agents.tools.mediation import ToolCallIdentity
from src.ai_brain.integration.masr_supervisor_bridge import MASRSupervisorBridge
from src.core.capabilities import CAPABILITY_GRANTS_CONTEXT_KEY
from src.core.contracts import (
    CapabilityGrant,
    SensitivityClass,
    TrustClassification,
    WorkerAssignment,
)

NOW = datetime(2026, 9, 1, 12, 0, tzinfo=UTC)


def grant(tool_name: str, scope: str, *, task_id: str = "task-1") -> CapabilityGrant:
    return CapabilityGrant(
        grant_id=f"grant-{tool_name}",
        run_id="run-1",
        task_id=task_id,
        capability_scope=scope,
        tool_name=tool_name,
        tool_versions=(TOOL_VERSION,),
        sensitivity=MCP_TOOL_SENSITIVITIES.get(tool_name, SensitivityClass.READ_ONLY),
        max_input_trust=TrustClassification.EXTERNAL_UNTRUSTED,
        requires_approval=False,
        allowed_hosts=MCP_TOOL_OUTBOUND_HOSTS.get(tool_name, ()),
        issued_at=NOW - timedelta(minutes=1),
        expires_at=NOW + timedelta(minutes=5),
    )


def identity() -> ToolCallIdentity:
    return ToolCallIdentity("run-1", "task-1", "attempt-1", "org-1")


def client() -> AsyncMock:
    value = AsyncMock()
    value.health_check.return_value = {"client": "healthy"}
    value.search_academic.return_value = {"success": True, "results": []}
    return value


@pytest.mark.asyncio
async def test_plan_worker_forwards_persisted_grants(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    grants = (grant(TOOL_ACADEMIC_SEARCH, "scope-search"),)
    audit_store = object()
    constructor = Mock(
        side_effect=lambda **kwargs: MCPIntegration(mcp_client=client(), **kwargs)
    )
    monkeypatch.setattr(bridge_module, "MCPIntegration", constructor)
    monkeypatch.setattr(bridge_module, "settings", Mock(MCP_TOOL_PATH_ENABLED=True))

    seen: dict[str, Any] = {}

    class Worker:
        def __init__(self, **kwargs: Any) -> None:
            seen["integration"] = kwargs["config"]["mcp_integration"]

        async def execute(self, task: AgentTask) -> AgentResult:
            return AgentResult(task.id, "success", {}, 1.0, 0.0)

    bridge = object.__new__(MASRSupervisorBridge)
    bridge.component_registry = Mock()
    bridge.component_registry.resolve.return_value = Worker
    bridge.gemini_service = None
    bridge.session_factory = None
    bridge.audit_store = audit_store
    worker = WorkerAssignment(
        worker_id="w",
        worker_type="comparative_analysis",
        objective="objective",
        output_schema={},
        permission_scopes=(),
        tool_allowlist=(TOOL_ACADEMIC_SEARCH,),
        allowed_outbound_hosts=MCP_TOOL_OUTBOUND_HOSTS[TOOL_ACADEMIC_SEARCH],
    )
    task = AgentTask(
        "task-1",
        "worker",
        {},
        {
            "run_id": "run-1",
            "task_id": "task-1",
            "attempt_id": "attempt-1",
            "organization_id": "org-1",
            CAPABILITY_GRANTS_CONTEXT_KEY: grants,
        },
    )

    await bridge._execute_plan_worker(worker, task)

    constructor.assert_called_once_with(
        audit_store=audit_store,
        evidence_recorder=None,
        source_recorder=None,
        enable_fallback=False,
        identity=ToolCallIdentity.from_agent_task(task),
        grants=grants,
        budget=None,
        pinned_versions=None,
    )


@pytest.mark.asyncio
async def test_plan_worker_hands_the_run_budget_to_the_mcp_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.core.budget import BUDGET_LEDGER_CONTEXT_KEY, BudgetLedger
    from src.core.contracts import ExecutionBudget

    ledger = BudgetLedger(
        ExecutionBudget(
            max_cost_usd=1,
            max_total_tokens=1000,
            max_tool_invocations=1,
            max_parallel_tasks=1,
            max_attempts_per_task=1,
            task_timeout_seconds=1,
        )
    )
    constructor = Mock(side_effect=lambda **kwargs: kwargs)
    monkeypatch.setattr(bridge_module, "MCPIntegration", constructor)
    monkeypatch.setattr(bridge_module, "settings", Mock(MCP_TOOL_PATH_ENABLED=True))

    class Worker:
        def __init__(self, **kwargs: Any) -> None:
            pass

        async def execute(self, task: AgentTask) -> AgentResult:
            return AgentResult(task.id, "success", {}, 1.0, 0.0)

    bridge = object.__new__(MASRSupervisorBridge)
    bridge.component_registry = Mock()
    bridge.component_registry.resolve.return_value = Worker
    bridge.gemini_service = None
    bridge.session_factory = None
    bridge.audit_store = object()
    worker = WorkerAssignment(
        worker_id="w",
        worker_type="comparative_analysis",
        objective="objective",
        output_schema={},
        permission_scopes=(),
        tool_allowlist=(TOOL_ACADEMIC_SEARCH,),
        allowed_outbound_hosts=MCP_TOOL_OUTBOUND_HOSTS[TOOL_ACADEMIC_SEARCH],
    )
    task = AgentTask(
        "task-1",
        "worker",
        {},
        {
            "run_id": "run-1",
            "task_id": "task-1",
            "attempt_id": "attempt-1",
            "organization_id": "org-1",
            BUDGET_LEDGER_CONTEXT_KEY: ledger,
        },
    )

    await bridge._execute_plan_worker(worker, task)

    assert constructor.call_args.kwargs["budget"] is ledger


@pytest.mark.asyncio
async def test_plan_worker_filters_task_grants_by_worker_allowlist(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    search_grant = grant(TOOL_ACADEMIC_SEARCH, "scope-search")
    citation_grant = grant(TOOL_FORMAT_CITATIONS, "scope-citations")
    grants = (search_grant, citation_grant)
    constructor = Mock(side_effect=lambda **kwargs: kwargs)
    monkeypatch.setattr(bridge_module, "MCPIntegration", constructor)
    monkeypatch.setattr(bridge_module, "settings", Mock(MCP_TOOL_PATH_ENABLED=True))

    bridge = object.__new__(MASRSupervisorBridge)
    bridge.component_registry = Mock()

    class Worker:
        def __init__(self, **kwargs: Any) -> None:
            self.config = kwargs["config"]

        async def execute(self, task: AgentTask) -> AgentResult:
            return AgentResult(task.id, "success", {}, 1.0, 0.0)

    bridge.component_registry.resolve.return_value = Worker
    bridge.gemini_service = None
    bridge.session_factory = None
    bridge.audit_store = object()
    task = AgentTask(
        "task-1",
        "worker",
        {},
        {
            "run_id": "run-1",
            "task_id": "task-1",
            "attempt_id": "attempt-1",
            "organization_id": "org-1",
            CAPABILITY_GRANTS_CONTEXT_KEY: grants,
        },
    )

    worker_without_tool = WorkerAssignment(
        worker_id="worker-without-search",
        worker_type="comparative_analysis",
        objective="Must not receive search authority",
        output_schema={},
        permission_scopes=(),
        tool_allowlist=("some.other.tool",),
    )
    worker_with_tool = WorkerAssignment(
        worker_id="worker-with-search",
        worker_type="comparative_analysis",
        objective="May receive search authority",
        output_schema={},
        permission_scopes=(),
        tool_allowlist=(TOOL_ACADEMIC_SEARCH,),
        allowed_outbound_hosts=MCP_TOOL_OUTBOUND_HOSTS[TOOL_ACADEMIC_SEARCH],
    )

    await bridge._execute_plan_worker(worker_without_tool, task)
    await bridge._execute_plan_worker(worker_with_tool, task)

    assert constructor.call_args_list[0].kwargs["grants"] == ()
    assert constructor.call_args_list[1].kwargs["grants"] == (search_grant,)
    assert task.context[CAPABILITY_GRANTS_CONTEXT_KEY] == grants


@pytest.mark.asyncio
async def test_invoke_selects_matching_tool_scope_and_passes_all_grants() -> None:
    first = grant(TOOL_ACADEMIC_SEARCH, "scope-search")
    second = grant(TOOL_FORMAT_CITATIONS, "scope-citations")
    integration = MCPIntegration(
        mcp_client=client(),
        enable_fallback=False,
        identity=identity(),
        grants=(first, second),
    )
    boundary = cast(Any, integration.boundary)
    boundary.invoke = AsyncMock(wraps=boundary.invoke)

    await integration.search_academic_sources("query")

    assert boundary.invoke.await_args is not None
    kwargs = boundary.invoke.await_args.kwargs
    assert kwargs["capability_scope"] == "scope-search"
    assert kwargs["grants"] == [first, second]


@pytest.mark.asyncio
async def test_wrong_tool_grant_denies_without_self_issuing() -> None:
    integration = MCPIntegration(
        mcp_client=client(),
        enable_fallback=False,
        identity=identity(),
        grants=(grant(TOOL_FORMAT_CITATIONS, "scope-citations"),),
    )
    boundary = cast(Any, integration.boundary)
    boundary.invoke = AsyncMock(wraps=boundary.invoke)

    result = await integration.search_academic_sources("query")

    assert result["success"] is False
    assert boundary.invoke.await_args is not None
    kwargs = boundary.invoke.await_args.kwargs
    assert kwargs["capability_scope"] == TOOL_ACADEMIC_SEARCH
    assert not kwargs["grants"][0].capability_scope.startswith("self-issued:")
