from contextlib import contextmanager
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import Select, event
from sqlalchemy.ext.asyncio import async_sessionmaker
from sqlalchemy.sql import operators, visitors
from sqlalchemy.sql.elements import BinaryExpression, BindParameter

from src.agents.integrations.mcp_integration import MCPIntegration
from src.agents.tools.durable_audit import SessionToolAuditStore
from src.agents.tools.mediation import ToolCallIdentity
from src.core.contracts import (
    CapabilityDecision,
    CapabilityDecisionEffect,
    CapabilityGrant,
    ToolInvocationStatus,
)
from src.core.tools import EVENT_COMPLETED, EVENT_REQUESTED
from src.repositories.capability_repository import CapabilityRepository
from src.repositories.run_config_snapshot_repository import RunConfigSnapshotRepository
from src.repositories.run_event_repository import RunEventRepository
from src.repositories.run_lifecycle_repository import RunLifecycleRepository
from src.repositories.tenant_scope import MissingOrganizationContextError
from src.repositories.trajectory_repository import TrajectoryRepository
from tests.integration.test_run_config_snapshot_repository import PINNED_VERSIONS
from tests.integration.test_run_lifecycle_repository import (
    ORG_ID,
    OTHER_ORG_ID,
    _make_attempt,
    _make_run,
    _make_task,
)
from tests.integration.test_session_tool_audit_store import (
    NOW,
    _event,
    _requested_invocation,
)

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]


async def seed(session, *, org=ORG_ID, suffix="a"):
    lifecycle = RunLifecycleRepository(session)
    run = _make_run(
        run_id=f"run-{suffix}", tenant_id=str(org), idempotency_key=f"submit-{suffix}"
    )
    task = _make_task(run_id=run.run_id, task_id=f"task-{suffix}")
    await lifecycle.create_run(run, organization_id=org)
    await lifecycle.create_task(task, organization_id=org)
    for ordinal in [1, 2]:
        key = f"attempt-{suffix}-{ordinal}"
        await lifecycle.create_attempt(
            _make_attempt(
                attempt_id=key,
                ordinal=ordinal,
                idempotency_key=key,
                task_id=task.task_id,
            ),
            run_id=run.run_id,
            organization_id=org,
        )
    now = datetime.now(UTC)
    grant = CapabilityGrant(
        grant_id=f"grant-{suffix}",
        run_id=run.run_id,
        task_id=task.task_id,
        capability_scope="statistics",
        tool_name="mcp.analyze_statistics",
        tool_versions=("1.0.0",),
        sensitivity="read_only",
        max_input_trust="external_untrusted",
        requires_approval=False,
        issued_at=now - timedelta(hours=1),
        expires_at=now + timedelta(hours=1),
    )
    await CapabilityRepository(session).create_grant(grant, organization_id=org)
    await session.commit()
    return run, grant


@pytest.fixture
def store(test_engine):
    return SessionToolAuditStore(
        async_sessionmaker(test_engine, expire_on_commit=False), clock=lambda: NOW
    )


async def persist(
    store,
    grant,
    key,
    scope="p:A",
    *,
    attempt_id="attempt-a-1",
    org=ORG_ID,
    status=ToolInvocationStatus.SUCCEEDED,
):
    pending = status == ToolInvocationStatus.REQUESTED
    invocation = _requested_invocation(
        invocation_id=key, idempotency_key=key, status=status
    ).model_copy(
        update={
            "run_id": grant.run_id,
            "task_id": grant.task_id,
            "attempt_id": attempt_id,
            "tool_name": grant.tool_name,
            "tool_version": grant.tool_versions[0],
            "capability_scope": grant.capability_scope,
            "lease_owner_id": "holder" if pending else None,
            "lease_expires_at": NOW + timedelta(minutes=1) if pending else None,
        }
    )
    kind = EVENT_REQUESTED if pending else EVENT_COMPLETED
    audit_event = _event(
        event_id=f"{key}-{kind}",
        invocation=invocation,
        event_type=kind,
        payload={} if scope is None else {"worker_scope": scope},
    )
    decision = CapabilityDecision(
        effect=CapabilityDecisionEffect.ALLOW,
        grant_id=grant.grant_id,
        request_fingerprint="a" * 64,
        decided_at=NOW,
    )
    await store.persist(
        invocation=invocation,
        events=[audit_event],
        organization_id=str(org),
        capability_decision=decision,
    )


@contextmanager
def selects(engine):
    statements = []

    def capture(conn, statement, multiparams, params, options):
        if isinstance(statement, Select):
            statements.append(statement)

    event.listen(engine.sync_engine, "before_execute", capture)
    try:
        yield statements
    finally:
        event.remove(engine.sync_engine, "before_execute", capture)


async def test_owned_empty_and_foreign_attempts(db_session, test_engine, store):
    repo = TrajectoryRepository(db_session)
    for org, suffix in [(ORG_ID, "a"), (OTHER_ORG_ID, "b")]:
        _, grant = await seed(db_session, org=org, suffix=suffix)
        await persist(
            store, grant, f"call-{suffix}", attempt_id=f"attempt-{suffix}-1", org=org
        )
    for attempt in ("attempt-b-1", "attempt-b-2", "missing"):
        assert await repo.for_attempt(attempt, organization_id=ORG_ID) is None
    assert await repo.for_run("run-b", organization_id=ORG_ID) == []
    assert await repo.for_run("missing", organization_id=ORG_ID) == []
    for org, suffix in [(ORG_ID, "a"), (OTHER_ORG_ID, "b")]:
        for durable in [False, True]:
            views = await repo.for_run(
                f"run-{suffix}", organization_id=org, audit_is_durable=durable
            )
            assert {v.attempt_id for v in views} == {
                f"attempt-{suffix}-1",
                f"attempt-{suffix}-2",
            }
            for v in views:
                assert v == await repo.for_attempt(
                    v.attempt_id, organization_id=org, audit_is_durable=durable
                )
                assert v.run_id == f"run-{suffix}" and v.recorded is durable
                assert [s.tool_invocation_id for s in v.calls] == (
                    [f"call-{suffix}"] if v.attempt_id.endswith("-1") else []
                )
    with selects(test_engine) as reads:
        for reader, key in [(repo.for_attempt, "attempt-a-1"), (repo.for_run, "run-a")]:
            with pytest.raises(MissingOrganizationContextError):
                await reader(key, organization_id=None)
    assert reads == []


def graph():
    return {
        "workers": [
            {
                "worker_id": key,
                "worker_type": "stats",
                "objective": "analyze",
                "output_schema": {},
                "permission_scopes": [],
                "tool_allowlist": [],
            }
            for key in ("A", "B", "C")
        ],
        "edges": [
            {"source_node_id": "A", "target_node_id": key, "relation": "depends_on"}
            for key in ("B", "C")
        ],
    }


@pytest.mark.parametrize("snapshot", ["valid", "missing", "incomplete", "invalid"])
async def test_durable_trajectory_uses_earliest_event_and_final_state(
    db_session, store, snapshot
):
    run, grant = await seed(db_session)
    if snapshot != "missing":
        config = graph()
        if snapshot == "incomplete":
            del config["edges"]
        if snapshot == "invalid":
            config["edges"] = [{"source_node_id": "A"}]
        await RunConfigSnapshotRepository(db_session).create_snapshot(
            run=run,
            organization_id=ORG_ID,
            config_snapshot_id="snap",
            authority_id="auth",
            authority_version="1",
            pinned_versions=PINNED_VERSIONS,
            configuration=config,
        )
        await db_session.commit()

    await persist(store, grant, "expired", status=ToolInvocationStatus.REQUESTED)
    await persist(store, grant, "overlap", status=ToolInvocationStatus.REQUESTED)
    mcp = MCPIntegration(audit_store=store, grants=[grant], enable_fallback=False)

    def identity(worker):
        return ToolCallIdentity(
            run.run_id,
            grant.task_id,
            "attempt-a-1",
            str(ORG_ID),
            worker_scope=f"p:{worker}",
        )

    succeeded = await mcp.analyze_statistics(
        "descriptive", data=[1, 2, 3], identity=identity("B")
    )
    assert succeeded["tool_outcome"] == "succeeded"
    denied = await MCPIntegration(audit_store=store).analyze_statistics(
        "descriptive", data=[1], identity=identity("C")
    )
    assert denied["tool_outcome"] == "denied"
    await store.reconcile_pending_invocation(
        run_id=run.run_id,
        attempt_id="attempt-a-1",
        organization_id=str(ORG_ID),
        idempotency_key="expired",
        now=NOW + timedelta(minutes=2),
    )
    await persist(store, grant, "overlap")
    await persist(store, grant, "legacy", scope=None)
    retried = await mcp.analyze_statistics(
        "descriptive", data=[2, 4], identity=identity("C")
    )
    assert retried["tool_outcome"] == "succeeded"
    view = await TrajectoryRepository(db_session).for_attempt(
        "attempt-a-1", organization_id=ORG_ID
    )
    assert [
        (s.sequence_ordinal, s.worker_scope, s.status.value, s.denied)
        for s in view.calls
    ] == [
        (0, "p:A", "failed", False),
        (1, "p:A", "succeeded", False),
        (2, "p:B", "succeeded", False),
        (3, "p:C", "denied", True),
        (4, None, "succeeded", False),
        (5, "p:C", "succeeded", False),
    ]
    recovered, overlapping, stats, refused, legacy, retry = view.calls
    assert recovered.error_code == "unknown_after_lease_expired"
    assert (recovered.retry_index, overlapping.retry_index) == (0, 0)
    assert recovered.retry_group != overlapping.retry_group
    assert stats.tool_name == "mcp.analyze_statistics" and stats.output is not None
    assert refused.output is None and legacy.worker_id is None
    assert (refused.retry_index, retry.retry_index) == (0, 1)
    assert refused.retry_group == retry.retry_group
    assert [s.depends_on_worker_ids for s in view.calls] == (
        [set(), set(), {"A"}, {"A"}, None, {"A"}] if snapshot == "valid" else [None] * 6
    )


async def test_ordinals_restart_in_each_attempt(db_session, store):
    run, grant = await seed(db_session)

    async def unrelated(n):
        await RunEventRepository(db_session).append_event(
            run_id=run.run_id,
            organization_id=ORG_ID,
            event_id=f"noise-{n}",
            aggregate_type="run",
            aggregate_id=run.run_id,
            event_type="run.progress",
            event_type_version="1",
            occurred_at=NOW,
            producer="test",
            deduplication_key=f"noise-{n}",
            payload={},
        )
        await db_session.commit()

    await unrelated(1)
    await unrelated(2)
    await persist(store, grant, "first")
    await persist(store, grant, "sibling", attempt_id="attempt-a-2")
    await unrelated(5)
    await unrelated(6)
    await persist(store, grant, "last")
    views = await TrajectoryRepository(db_session).for_run(
        run.run_id, organization_id=ORG_ID
    )
    assert {
        v.attempt_id: [(s.tool_invocation_id, s.sequence_ordinal) for s in v.calls]
        for v in views
    } == {"attempt-a-1": [("first", 0), ("last", 1)], "attempt-a-2": [("sibling", 0)]}


@pytest.mark.parametrize("entry", ["for_attempt", "for_run"])
async def test_executed_trajectory_reads_bind_owner_and_run(
    db_session, test_engine, store, entry
):
    run, grant = await seed(db_session)
    await persist(store, grant, "bound")
    repo = TrajectoryRepository(db_session)
    with selects(test_engine) as reads:
        await getattr(repo, entry)(
            "attempt-a-1" if entry == "for_attempt" else run.run_id,
            organization_id=ORG_ID.hex,
        )
    predicates = {}
    for statement in reads:
        for node in visitors.iterate(statement.whereclause):
            if (
                isinstance(node, BinaryExpression)
                and node.operator == operators.eq
                and isinstance(node.right, BindParameter)
            ):
                column = node.left
                for base in column.base_columns:
                    predicates[(base.table.name, base.key)] = node.right.value
    for table in [
        "agent_task_attempts",
        "agent_tool_invocations",
        "agent_run_events",
        "agent_run_config_snapshots",
    ]:
        assert predicates.get((table, "organization_id")) == ORG_ID
    assert predicates.get(("agent_run_events", "run_id")) == run.run_id


@pytest.mark.parametrize("count", [1, 200])
@pytest.mark.parametrize("entry", ["for_attempt", "for_run"])
async def test_trajectory_selects_are_bounded(
    db_session, test_engine, store, count, entry
):
    run, grant = await seed(db_session)
    for i in range(count):
        attempt = i % 2 + 1 if entry == "for_run" else 1
        await persist(store, grant, f"call-{i}", attempt_id=f"attempt-a-{attempt}")
    repo = TrajectoryRepository(db_session)
    with selects(test_engine) as reads:
        if entry == "for_attempt":
            views = [await repo.for_attempt("attempt-a-1", organization_id=ORG_ID)]
        else:
            views = await repo.for_run(run.run_id, organization_id=ORG_ID)
    assert sum(len(v.calls) for v in views) == count
    assert len(reads) <= 4
