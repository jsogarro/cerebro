"""J15: Streamable HTTP MCP auth, origin guard, PAT scoping, replay, and tenant isolation."""

from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

import asyncpg
import httpx
import pytest
from fastmcp import Client
from fastmcp.client.transports import StreamableHttpTransport
from fastmcp.exceptions import ToolError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from src.api.services.execution_authority_resolver import validate_template_binding
from src.api.services.workflow_catalog import default_workflow_entries
from src.core.contracts import (
    ExecutionBudget,
    FallbackMode,
    ProviderModelPolicy,
    ProviderModelRoute,
    Run,
    RunStatus,
    WorkerAssignment,
)
from src.middleware.tenant_context import set_postgres_tenant_context
from src.models.execution_authority import ExecutionAuthorityBinding
from src.repositories.execution_authority_repository import ExecutionAuthorityRepository
from tests.e2e.journeys.harness import (
    BASE_URL,
    DATABASE_DSN,
    Account,
    record_secret,
)

pytestmark = pytest.mark.e2e

_REQUIRED_TOOLS = frozenset(
    {
        "start_research",
        "get_research_status",
        "get_research_results",
        "get_research_evidence",
    }
)
_EXECUTION_POLL_TIMEOUT_S = 90.0
_EXECUTION_POLL_INTERVAL_S = 0.5


def _async_sqlalchemy_url(dsn: str) -> str:
    if dsn.startswith("postgresql+asyncpg://"):
        return dsn
    if dsn.startswith("postgresql://"):
        return "postgresql+asyncpg://" + dsn.removeprefix("postgresql://")
    if dsn.startswith("postgres://"):
        return "postgresql+asyncpg://" + dsn.removeprefix("postgres://")
    return dsn


async def _pat(client: httpx.AsyncClient, account: Account, scopes: list[str]) -> str:
    label = "-".join(scope.replace(":", "-") for scope in scopes)
    response = await client.post(
        "/api/v1/auth/tokens",
        headers=account.headers,
        json={
            "name": f"j15-{label}",
            "expires_in_days": 1,
            "scopes": scopes,
        },
    )
    assert response.status_code == 201, response.text
    plaintext = str(response.json()["token"])
    assert plaintext
    record_secret(plaintext)
    return plaintext


async def _template(org_id: str) -> tuple[str, str]:
    """Register a reusable single-worker deepseek authority template for ``org_id``."""
    entry = default_workflow_entries()[0]
    now = datetime.now(UTC)
    authority_id = f"j15-tpl-{uuid.uuid4().hex[:12]}"
    authority_version = "1"
    workflow = entry.workflow
    policy = entry.routing_policy.model_copy(
        update={
            "provider_allowlist": ("deepseek",),
            "model_allowlist": ("deepseek-v3",),
        }
    )
    run = Run(
        run_id=f"j15-tpl-seed-{uuid.uuid4().hex[:12]}",
        tenant_id=org_id,
        workflow_definition_id=workflow.workflow_definition_id,
        workflow_definition_version=workflow.workflow_version,
        routing_policy_id=policy.routing_policy_id,
        routing_policy_version=policy.routing_policy_version,
        idempotency_key=f"j15-tpl-idem-{authority_id}-{authority_version}",
        requested_by="j15-operator",
        status=RunStatus.CREATED,
        created_at=now,
        updated_at=now,
    )
    workers = (
        WorkerAssignment(
            worker_id="worker-1",
            worker_type=policy.worker_types[0],
            objective="Summarize recent literature on sleep and memory",
            output_schema=workflow.model_dump(mode="json")["output_schema"],
            permission_scopes=entry.permission_scopes,
            tool_allowlist=entry.tool_allowlist,
            allowed_outbound_hosts=entry.allowed_outbound_hosts,
        ),
    )
    provider_model_policy = ProviderModelPolicy(
        primary=ProviderModelRoute(provider="deepseek", model="deepseek-v3"),
        fallback_mode=FallbackMode.FAIL_CLOSED,
        fallbacks=(),
        provider_allowlist=("deepseek",),
        model_allowlist=("deepseek-v3",),
    )
    binding = ExecutionAuthorityBinding(
        authority_id=authority_id,
        authority_version=authority_version,
        run=run,
        workflow_definition=workflow,
        routing_policy=policy,
        domains=tuple(entry.domains),
        supervisor_id=None,
        supervisor_type=None,
        workers=workers,
        edges=tuple(entry.edges),
        provider_model_policy=provider_model_policy,
        budget=ExecutionBudget(
            max_cost_usd=Decimal("1.00"),
            max_total_tokens=40_000,
            max_tool_invocations=10,
            max_parallel_tasks=1,
            max_attempts_per_task=1,
            task_timeout_seconds=120,
        ),
        stop_conditions=("complete",),
        evaluator_requirements=tuple(entry.evaluator_requirements),
        deadline=now + timedelta(minutes=30),
        plan_id_factory=lambda: str(uuid.uuid4()),
        clock=lambda: datetime.now(UTC),
    )
    validate_template_binding(binding)

    engine = create_async_engine(_async_sqlalchemy_url(DATABASE_DSN))
    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    try:
        async with factory() as session:
            await set_postgres_tenant_context(session, org_id)
            await ExecutionAuthorityRepository(session).create(
                binding, organization_id=org_id, is_template=True
            )
            await session.commit()
    finally:
        await engine.dispose()

    return authority_id, authority_version


def _mcp(pat: str) -> Client[Any]:
    transport = StreamableHttpTransport(
        url=f"{BASE_URL.rstrip('/')}/mcp",
        headers={"Authorization": f"Bearer {pat}"},
    )
    return Client(transport)


async def _wait_for_execution_completion(
    mcp_client: Client[Any], execution_id: str
) -> dict[str, Any]:
    deadline = time.monotonic() + _EXECUTION_POLL_TIMEOUT_S
    last_payload: dict[str, Any] = {}
    while time.monotonic() < deadline:
        result = await mcp_client.call_tool(
            "get_research_status", {"execution_id": execution_id}
        )
        last_payload = dict(result.data)
        status = str(last_payload.get("status", ""))
        if status == "completed":
            return last_payload
        if status in {"failed", "cancelled"}:
            raise AssertionError(
                f"execution {execution_id} ended with status {status!r}: {last_payload}"
            )
        await asyncio.sleep(_EXECUTION_POLL_INTERVAL_S)
    raise TimeoutError(
        f"execution {execution_id} did not complete within {_EXECUTION_POLL_TIMEOUT_S}s; "
        f"last={last_payload}"
    )


async def test_mcp_requires_authentication(client: httpx.AsyncClient) -> None:
    response = await client.post(
        "/mcp",
        json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
    )
    assert response.status_code == 401, response.text


async def test_a_foreign_origin_is_refused(
    client: httpx.AsyncClient,
    new_account: Callable[[str], Awaitable[Account]],
) -> None:
    alice = await new_account("j15origin")
    pat = await _pat(client, alice, ["mcp:read"])
    response = await client.post(
        "/mcp",
        headers={
            "Authorization": f"Bearer {pat}",
            "Origin": "https://evil.example",
            "Accept": "application/json, text/event-stream",
        },
        json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
    )
    assert response.status_code == 403, response.text


async def test_a_pat_is_refused_outside_mcp(
    client: httpx.AsyncClient,
    new_account: Callable[[str], Awaitable[Account]],
) -> None:
    alice = await new_account("j15pat")
    pat = await _pat(client, alice, ["mcp:read"])
    response = await client.get(
        "/api/v1/research/projects",
        headers={"Authorization": f"Bearer {pat}"},
    )
    assert response.status_code == 401, response.text
    body = response.json()
    message = (body.get("error") or {}).get("message") or body.get("detail")
    assert message == "Personal access tokens are only accepted on /mcp", body


async def test_an_initialized_client_lists_the_four_tools(
    client: httpx.AsyncClient,
    new_account: Callable[[str], Awaitable[Account]],
) -> None:
    alice = await new_account("j15list")
    pat = await _pat(client, alice, ["mcp:read"])
    async with _mcp(pat) as mcp_client:
        tools = await mcp_client.list_tools()
    names = {tool.name for tool in tools}
    assert names >= _REQUIRED_TOOLS, f"missing tools: {_REQUIRED_TOOLS - names}"


async def test_scope_decides_whether_start_research_is_admitted(
    client: httpx.AsyncClient,
    db: asyncpg.Connection,
    new_account: Callable[[str], Awaitable[Account]],
) -> None:
    alice = await new_account("j15scope")
    read_pat = await _pat(client, alice, ["mcp:read"])
    start_pat = await _pat(client, alice, ["mcp:read", "mcp:start"])
    template_id, template_version = await _template(alice.org_id)

    args = {
        "template_authority_id": template_id,
        "template_authority_version": template_version,
        "request_id": f"j15-scope-{uuid.uuid4().hex[:12]}",
        "query": "Summarize recent literature on sleep and memory",
    }

    before_count = await db.fetchval(
        "SELECT COUNT(*) FROM agent_runs WHERE organization_id = $1::uuid",
        alice.org_id,
    )

    async with _mcp(read_pat) as read_client:
        with pytest.raises(ToolError) as exc_info:
            await read_client.call_tool("start_research", args)
    assert "Personal access token missing required scope: mcp:start" in str(
        exc_info.value
    )

    after_denied_count = await db.fetchval(
        "SELECT COUNT(*) FROM agent_runs WHERE organization_id = $1::uuid",
        alice.org_id,
    )
    assert after_denied_count == before_count

    async with _mcp(start_pat) as start_client:
        started = await start_client.call_tool("start_research", args)
    assert started.data["replayed"] is False, started.data
    assert started.data["execution_id"], started.data


async def test_start_research_replays_and_rejects_changed_parameters(
    client: httpx.AsyncClient,
    new_account: Callable[[str], Awaitable[Account]],
) -> None:
    alice = await new_account("j15replay")
    start_pat = await _pat(client, alice, ["mcp:read", "mcp:start"])
    template_id, template_version = await _template(alice.org_id)
    request_id = f"j15-replay-{uuid.uuid4().hex[:12]}"
    base_args = {
        "template_authority_id": template_id,
        "template_authority_version": template_version,
        "request_id": request_id,
        "query": "Summarize recent literature on sleep and memory",
    }

    async with _mcp(start_pat) as mcp_client:
        first = await mcp_client.call_tool("start_research", base_args)
        assert first.data["replayed"] is False, first.data
        execution_id = first.data["execution_id"]
        assert execution_id

        replay = await mcp_client.call_tool("start_research", base_args)
        assert replay.data["replayed"] is True, replay.data
        assert replay.data["execution_id"] == execution_id

        with pytest.raises(ToolError) as conflict_err:
            await mcp_client.call_tool(
                "start_research",
                {
                    **base_args,
                    "query": "A completely different research question for conflict check",
                },
            )
        assert "RUN_PARAMS_CONFLICT" in str(conflict_err.value)


async def test_status_results_and_evidence_enforce_tenant_isolation(
    client: httpx.AsyncClient,
    new_account: Callable[[str], Awaitable[Account]],
) -> None:
    alice = await new_account("j15alice")
    bob = await new_account("j15bob")
    assert alice.org_id != bob.org_id
    alice_pat = await _pat(client, alice, ["mcp:read", "mcp:start"])
    bob_pat = await _pat(client, bob, ["mcp:read"])
    template_id, template_version = await _template(alice.org_id)

    async with _mcp(alice_pat) as alice_mcp:
        started = await alice_mcp.call_tool(
            "start_research",
            {
                "template_authority_id": template_id,
                "template_authority_version": template_version,
                "request_id": f"j15-tenant-{uuid.uuid4().hex[:12]}",
                "query": "Summarize recent literature on sleep and memory",
            },
        )
        execution_id = str(started.data["execution_id"])
        run_id = str(started.data["run_id"])
        assert execution_id
        assert run_id

        status_data = await _wait_for_execution_completion(alice_mcp, execution_id)
        assert status_data["execution_id"] == execution_id
        assert status_data["run_id"] == run_id

        results = await alice_mcp.call_tool(
            "get_research_results", {"execution_id": execution_id}
        )
        assert results.data["run_id"] == run_id
        assert results.data.get("results") is not None

        evidence = await alice_mcp.call_tool(
            "get_research_evidence", {"run_id": run_id}
        )
        assert evidence.data["run_id"] == run_id
        assert evidence.data["items"], evidence.data

    async with _mcp(bob_pat) as bob_mcp:
        with pytest.raises(ToolError) as status_err:
            await bob_mcp.call_tool(
                "get_research_status", {"execution_id": execution_id}
            )
        assert "not found" in str(status_err.value).lower()

        with pytest.raises(ToolError) as results_err:
            await bob_mcp.call_tool(
                "get_research_results", {"execution_id": execution_id}
            )
        assert "not found" in str(results_err.value).lower()

        with pytest.raises(ToolError) as evidence_err:
            await bob_mcp.call_tool("get_research_evidence", {"run_id": run_id})
        assert "not found" in str(evidence_err.value).lower()
