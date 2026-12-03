"""Integration coverage for the session-backed tool audit store.

These tests deliberately exercise a real ``ToolBoundary`` and the real
PostgreSQL repositories.  The boundary writes an allowed invocation twice
(``REQUESTED`` and terminal), while a refusal writes it once; the adapter has
to map both cases onto one invocation row without weakening the transaction or
tenant boundaries.

Tool audit events use ``EVENT_TYPE_VERSION`` (currently ``"1.0"``) as their
canonical event-type version.  The direct execution service's existing
``"1"`` values describe its legacy run-lifecycle events, not this tool-event
family, and remain outside this packet.
"""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
import pytest_asyncio
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from src.agents.tools.durable_audit import SessionToolAuditStore
from src.agents.tools.mediation import (
    InMemoryToolAuditStore,
    ToolCallIdentity,
    build_tool_boundary,
)
from src.core.contracts import (
    CapabilityDecision,
    CapabilityDecisionEffect,
    CapabilityGrant,
    SensitivityClass,
    ToolInvocation,
    ToolInvocationStatus,
    TrustClassification,
)
from src.core.tools import (
    EVENT_COMPLETED,
    EVENT_REQUESTED,
    EVENT_TYPE_VERSION,
    MappingSecretProvider,
    NullEventPublisher,
    ToolAuditEvent,
    ToolBoundary,
    ToolCallContext,
    ToolOutcomeStatus,
    ToolSpec,
)
from src.models.db.run_event import AgentRunEvent
from src.models.db.tool_invocation import AgentToolInvocation
from src.repositories.capability_repository import CapabilityRepository
from src.repositories.run_event_repository import RunEventRepository
from src.repositories.tenant_scope import MissingOrganizationContextError
from tests.integration.wave4_helpers import seed_run_task_attempt

pytestmark = [pytest.mark.integration]

NOW = datetime(2026, 8, 6, tzinfo=UTC)
ORG_ID = uuid.UUID("00000000-0000-0000-0000-0000000000aa")
OTHER_ORG_ID = uuid.UUID("00000000-0000-0000-0000-0000000000bb")
RUN_ID = "run-1"
TASK_ID = "task-1"
ATTEMPT_ID = "attempt-1"
TOOL = "academic_search"
VERSION = "1.0"
SCOPE = "search"
GRANT_ID = "grant-1"


class SearchInput(BaseModel):
    query: str


class SearchOutput(BaseModel):
    hits: int


async def search(args: SearchInput, context: ToolCallContext) -> dict[str, Any]:
    return {"hits": 1}


@dataclass(slots=True)
class DatabaseObservingPublisher:
    """A publisher that can only observe rows visible after a commit."""

    session_factory: async_sessionmaker[AsyncSession]
    observed: list[tuple[str, str | None]] = field(default_factory=list)

    async def publish(self, events: Sequence[ToolAuditEvent]) -> None:
        for event in events:
            async with self.session_factory() as session:
                result = await session.execute(
                    select(AgentToolInvocation.status).where(
                        AgentToolInvocation.tool_invocation_id == event.aggregate_id
                    )
                )
                self.observed.append((event.event_type, result.scalar_one_or_none()))


@dataclass(slots=True)
class CrashBeforeTerminalPersistStore:
    """Commit REQUESTED, then simulate a process crash before terminal write."""

    inner: SessionToolAuditStore

    async def find_invocation(self, **kwargs: Any) -> ToolInvocation | None:
        return await self.inner.find_invocation(**kwargs)

    async def find_pending_invocation(self, **kwargs: Any) -> ToolInvocation | None:
        return await self.inner.find_pending_invocation(**kwargs)

    async def persist(
        self,
        *,
        invocation: ToolInvocation,
        events: Sequence[ToolAuditEvent],
        organization_id: str | None,
        capability_decision: CapabilityDecision | None,
    ) -> None:
        if invocation.status is ToolInvocationStatus.SUCCEEDED:
            raise RuntimeError("simulated crash before terminal persist")
        await self.inner.persist(
            invocation=invocation,
            events=events,
            organization_id=organization_id,
            capability_decision=capability_decision,
        )


@dataclass(slots=True)
class CoordinatedLookupStore:
    """Hold two callers at lookup points so their first writes race."""

    inner: SessionToolAuditStore
    terminal_barrier: asyncio.Barrier
    pending_barrier: asyncio.Barrier

    async def find_invocation(self, **kwargs: Any) -> ToolInvocation | None:
        found = await self.inner.find_invocation(**kwargs)
        await self.terminal_barrier.wait()
        return found

    async def find_pending_invocation(self, **kwargs: Any) -> ToolInvocation | None:
        found = await self.inner.find_pending_invocation(**kwargs)
        await self.pending_barrier.wait()
        return found

    async def persist(
        self,
        *,
        invocation: ToolInvocation,
        events: Sequence[ToolAuditEvent],
        organization_id: str | None,
        capability_decision: CapabilityDecision | None,
    ) -> None:
        await self.inner.persist(
            invocation=invocation,
            events=events,
            organization_id=organization_id,
            capability_decision=capability_decision,
        )


@pytest_asyncio.fixture(name="session_factory")
async def session_factory_fixture(
    test_engine: AsyncEngine,
) -> async_sessionmaker[AsyncSession]:
    return async_sessionmaker(test_engine, class_=AsyncSession, expire_on_commit=False)


def _grant() -> CapabilityGrant:
    return CapabilityGrant(
        grant_id=GRANT_ID,
        run_id=RUN_ID,
        task_id=TASK_ID,
        capability_scope=SCOPE,
        tool_name=TOOL,
        tool_versions=(VERSION,),
        sensitivity=SensitivityClass.READ_ONLY,
        max_input_trust=TrustClassification.EXTERNAL_UNTRUSTED,
        requires_approval=False,
        issued_at=NOW - timedelta(hours=1),
        expires_at=NOW + timedelta(days=365),
    )


@pytest_asyncio.fixture(name="seeded", autouse=True)
async def seeded_fixture(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    async with session_factory() as session:
        await seed_run_task_attempt(session, organization_id=ORG_ID)
        await CapabilityRepository(session).create_grant(
            _grant(), organization_id=ORG_ID
        )
        await session.commit()


@pytest_asyncio.fixture(name="store")
async def store_fixture(
    session_factory: async_sessionmaker[AsyncSession],
) -> SessionToolAuditStore:
    return SessionToolAuditStore(session_factory, clock=lambda: NOW)


def _boundary(
    store: Any,
    publisher: Any | None = None,
    handler: Any = search,
) -> ToolBoundary:
    boundary = ToolBoundary(
        secret_provider=MappingSecretProvider({}),
        audit_store=store,
        event_publisher=publisher or NullEventPublisher(),
        clock=lambda: NOW,
    )
    boundary.register(
        ToolSpec(
            name=TOOL,
            version=VERSION,
            sensitivity=SensitivityClass.READ_ONLY,
            input_model=SearchInput,
            output_model=SearchOutput,
            timeout_seconds=5.0,
            handler=handler,  # type: ignore[arg-type]
        )
    )
    return boundary


@pytest.fixture(name="boundary")
def boundary_fixture(store: SessionToolAuditStore) -> ToolBoundary:
    return _boundary(store)


def _call_kwargs(**overrides: Any) -> dict[str, Any]:
    values: dict[str, Any] = {
        "tool_name": TOOL,
        "run_id": RUN_ID,
        "task_id": TASK_ID,
        "attempt_id": ATTEMPT_ID,
        "organization_id": str(ORG_ID),
        "capability_scope": SCOPE,
        "arguments": {"query": "graph neural networks"},
        "input_trust": TrustClassification.USER_SUPPLIED,
        "grants": [],
    }
    values.update(overrides)
    return values


def _grants() -> list[CapabilityGrant]:
    return [_grant()]


def _allow_decision() -> CapabilityDecision:
    return CapabilityDecision(
        effect=CapabilityDecisionEffect.ALLOW,
        request_fingerprint="a" * 64,
        grant_id=GRANT_ID,
        decided_at=NOW,
    )


def _requested_invocation(
    *,
    invocation_id: str = "manual-invocation-1",
    idempotency_key: str = "manual-key-1",
    status: ToolInvocationStatus = ToolInvocationStatus.REQUESTED,
) -> ToolInvocation:
    return ToolInvocation(
        tool_invocation_id=invocation_id,
        run_id=RUN_ID,
        task_id=TASK_ID,
        attempt_id=ATTEMPT_ID,
        tool_name=TOOL,
        tool_version=VERSION,
        status=status,
        capability_scope=SCOPE,
        idempotency_key=idempotency_key,
        input={"query": "atomic"},
        input_trust=TrustClassification.USER_SUPPLIED,
        output=({"hits": 1} if status is ToolInvocationStatus.SUCCEEDED else None),
        output_trust=(
            TrustClassification.EXTERNAL_UNTRUSTED
            if status is ToolInvocationStatus.SUCCEEDED
            else None
        ),
        requested_at=NOW,
        completed_at=NOW if status is ToolInvocationStatus.SUCCEEDED else None,
    )


def _event(
    *,
    event_id: str,
    invocation: ToolInvocation,
    event_type: str,
    payload: dict[str, Any],
) -> ToolAuditEvent:
    return ToolAuditEvent(
        event_id=event_id,
        run_id=invocation.run_id,
        task_id=invocation.task_id,
        attempt_id=invocation.attempt_id,
        aggregate_id=invocation.tool_invocation_id,
        event_type=event_type,
        occurred_at=invocation.completed_at or invocation.requested_at,
        producer="integration-test",
        deduplication_key=f"{event_id}:dedup",
        payload=payload,
    )


@pytest.mark.parametrize(
    ("field_name", "wrong_value"),
    [
        ("run_id", "other-run"),
        ("task_id", "other-task"),
        ("attempt_id", "other-attempt"),
        ("aggregate_id", "other-invocation"),
    ],
)
@pytest.mark.asyncio
async def test_tool_event_association_must_match_invocation(
    store: SessionToolAuditStore,
    session_factory: async_sessionmaker[AsyncSession],
    field_name: str,
    wrong_value: str,
) -> None:
    invocation = _requested_invocation(
        invocation_id=f"association-{field_name}",
        idempotency_key=f"association-key-{field_name}",
    )
    event = replace(
        _event(
            event_id=f"association-event-{field_name}",
            invocation=invocation,
            event_type=EVENT_REQUESTED,
            payload={"phase": "requested"},
        ),
        **{field_name: wrong_value},
    )

    with pytest.raises(
        ValueError,
        match=f"event {field_name} does not match invocation",
    ):
        await store.persist(
            invocation=invocation,
            events=(event,),
            organization_id=ORG_ID,
            capability_decision=_allow_decision(),
        )

    async with session_factory() as session:
        assert list((await session.scalars(select(AgentToolInvocation))).all()) == []
        assert list((await session.scalars(select(AgentRunEvent))).all()) == []


@pytest.mark.asyncio
async def test_an_allowed_call_writes_one_row_and_two_events(
    boundary: ToolBoundary,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    outcome = await boundary.invoke(**_call_kwargs(grants=_grants()))

    assert outcome.succeeded
    async with session_factory() as session:
        invocations = list(
            (
                await session.scalars(
                    select(AgentToolInvocation).where(
                        AgentToolInvocation.run_id == RUN_ID
                    )
                )
            ).all()
        )
        events = list(
            (
                await session.scalars(
                    select(AgentRunEvent)
                    .where(
                        AgentRunEvent.aggregate_id
                        == outcome.invocation.tool_invocation_id
                    )
                    .order_by(AgentRunEvent.sequence)
                )
            ).all()
        )

    assert len(invocations) == 1
    assert invocations[0].status == ToolInvocationStatus.SUCCEEDED.value
    assert [event.event_type for event in events] == [
        EVENT_REQUESTED,
        EVENT_COMPLETED,
    ]
    assert all(event.event_type_version == EVENT_TYPE_VERSION for event in events)


@pytest.mark.asyncio
async def test_two_workers_sharing_a_root_attempt_each_get_their_own_invocation(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    handler_calls: list[str] = []

    async def counting_search(
        args: SearchInput, context: ToolCallContext
    ) -> dict[str, Any]:
        handler_calls.append(args.query)
        return {"hits": 1}

    boundary = _boundary(
        SessionToolAuditStore(session_factory, clock=lambda: NOW),
        handler=counting_search,
    )
    kwargs = _call_kwargs(grants=_grants())

    outcomes = await asyncio.gather(
        boundary.invoke(**kwargs, worker_scope="plan-1:worker-a"),
        boundary.invoke(**kwargs, worker_scope="plan-1:worker-b"),
    )
    retry = await boundary.invoke(**kwargs, worker_scope="plan-1:worker-a")

    assert [o.status for o in outcomes] == [ToolOutcomeStatus.SUCCEEDED] * 2
    assert retry.status is ToolOutcomeStatus.SUCCEEDED
    assert len(handler_calls) == 2
    async with session_factory() as session:
        invocations = list((await session.scalars(select(AgentToolInvocation))).all())
    assert len({row.idempotency_key for row in invocations}) == 2


@pytest.mark.asyncio
async def test_a_refused_call_writes_one_row_and_one_event(
    boundary: ToolBoundary,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    outcome = await boundary.invoke(**_call_kwargs())

    assert outcome.status.value == ToolInvocationStatus.DENIED.value
    async with session_factory() as session:
        invocations = list((await session.scalars(select(AgentToolInvocation))).all())
        events = list((await session.scalars(select(AgentRunEvent))).all())

    assert len(invocations) == 1
    assert invocations[0].status == ToolInvocationStatus.DENIED.value
    assert [event.event_type for event in events] == [EVENT_COMPLETED]


@pytest.mark.asyncio
async def test_the_invocation_and_its_events_land_or_neither_does(
    store: SessionToolAuditStore,
    session_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    invocation = _requested_invocation()
    events = (
        _event(
            event_id="atomic-event-1",
            invocation=invocation,
            event_type=EVENT_REQUESTED,
            payload={"phase": "requested"},
        ),
        _event(
            event_id="atomic-event-2",
            invocation=invocation,
            event_type=EVENT_COMPLETED,
            payload={"phase": "completed"},
        ),
    )
    original_append_event = RunEventRepository.append_event
    append_count = 0

    async def append_then_fail(repository: RunEventRepository, **kwargs: Any) -> Any:
        nonlocal append_count
        append_count += 1
        row = await original_append_event(repository, **kwargs)
        if append_count == 2:
            raise RuntimeError("event append failed after flush")
        return row

    monkeypatch.setattr(RunEventRepository, "append_event", append_then_fail)

    with pytest.raises(RuntimeError, match="event append failed"):
        await store.persist(
            invocation=invocation,
            events=events,
            organization_id=str(ORG_ID),
            capability_decision=_allow_decision(),
        )

    async with session_factory() as session:
        invocations = list((await session.scalars(select(AgentToolInvocation))).all())
        stored_events = list((await session.scalars(select(AgentRunEvent))).all())

    assert invocations == []
    assert stored_events == []


@pytest.mark.asyncio
async def test_nothing_is_published_when_the_write_fails(
    store: SessionToolAuditStore,
    session_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    publisher = DatabaseObservingPublisher(session_factory)
    boundary = _boundary(store, publisher)
    original_append_event = RunEventRepository.append_event

    async def fail_append(repository: RunEventRepository, **kwargs: Any) -> Any:
        await original_append_event(repository, **kwargs)
        raise RuntimeError("event append failed")

    monkeypatch.setattr(RunEventRepository, "append_event", fail_append)

    with pytest.raises(RuntimeError, match="event append failed"):
        await boundary.invoke(**_call_kwargs(grants=_grants()))

    assert publisher.observed == []


@pytest.mark.asyncio
async def test_a_tool_event_is_replayable_from_the_run_event_stream(
    boundary: ToolBoundary,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    outcome = await boundary.invoke(**_call_kwargs(grants=_grants()))

    async with session_factory() as session:
        events = list(
            (
                await session.scalars(
                    select(AgentRunEvent)
                    .where(
                        AgentRunEvent.aggregate_id
                        == outcome.invocation.tool_invocation_id
                    )
                    .order_by(AgentRunEvent.sequence)
                )
            ).all()
        )

    assert len(events) == 2
    assert all(event.payload["task_id"] == TASK_ID for event in events)
    assert all(event.payload["attempt_id"] == ATTEMPT_ID for event in events)
    assert events[0].payload["tool_name"] == TOOL
    assert events[1].payload["outcome"] == "succeeded"


@pytest.mark.asyncio
async def test_a_terminal_invocation_is_replayable_and_tenant_scoped(
    store: SessionToolAuditStore,
) -> None:
    requested = _requested_invocation()
    await store.persist(
        invocation=requested,
        events=(
            _event(
                event_id="replay-event-requested",
                invocation=requested,
                event_type=EVENT_REQUESTED,
                payload={"phase": "requested"},
            ),
        ),
        organization_id=ORG_ID,
        capability_decision=_allow_decision(),
    )
    assert (
        await store.find_invocation(
            run_id=RUN_ID,
            attempt_id=ATTEMPT_ID,
            organization_id=ORG_ID,
            idempotency_key=requested.idempotency_key,
        )
        is None
    )


@pytest.mark.asyncio
async def test_a_denial_cannot_shadow_an_existing_terminal_invocation(
    store: SessionToolAuditStore,
) -> None:
    handler_calls: list[str] = []

    async def counting_search(
        args: SearchInput, context: ToolCallContext
    ) -> dict[str, Any]:
        handler_calls.append("called")
        return {"hits": 1}

    boundary = _boundary(store, handler=counting_search)
    key = "terminal-before-denial"
    first = await boundary.invoke(**_call_kwargs(grants=_grants(), idempotency_key=key))
    denied = await boundary.invoke(**_call_kwargs(idempotency_key=key))
    replayed = await boundary.invoke(
        **_call_kwargs(grants=_grants(), idempotency_key=key)
    )

    assert first.status is ToolOutcomeStatus.SUCCEEDED
    assert denied.status is ToolOutcomeStatus.DENIED
    assert replayed.status is ToolOutcomeStatus.SUCCEEDED
    assert replayed.invocation.tool_invocation_id == first.invocation.tool_invocation_id
    assert handler_calls == ["called"]


@pytest.mark.asyncio
async def test_concurrent_first_writers_resolve_to_one_invocation_and_one_execution(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    inner = SessionToolAuditStore(session_factory, clock=lambda: NOW)
    store = CoordinatedLookupStore(
        inner=inner,
        terminal_barrier=asyncio.Barrier(2),
        pending_barrier=asyncio.Barrier(2),
    )
    handler_started = asyncio.Event()
    release_handler = asyncio.Event()
    handler_calls: list[str] = []

    async def blocking_search(
        args: SearchInput, context: ToolCallContext
    ) -> dict[str, Any]:
        handler_calls.append("called")
        handler_started.set()
        await release_handler.wait()
        return {"hits": 1}

    first_boundary = _boundary(store, handler=blocking_search)
    second_boundary = _boundary(store, handler=blocking_search)
    kwargs = _call_kwargs(grants=_grants(), idempotency_key="concurrent-key")
    calls = [
        asyncio.create_task(first_boundary.invoke(**kwargs)),
        asyncio.create_task(second_boundary.invoke(**kwargs)),
    ]

    await handler_started.wait()
    done, waiting = await asyncio.wait(
        calls, return_when=asyncio.FIRST_COMPLETED, timeout=5.0
    )
    assert len(done) == 1
    early = next(iter(done)).result()
    assert early.status is ToolOutcomeStatus.IN_PROGRESS
    assert len(waiting) == 1

    release_handler.set()
    late = await next(iter(waiting))
    assert late.status is ToolOutcomeStatus.SUCCEEDED
    assert handler_calls == ["called"]

    async with session_factory() as session:
        invocations = list((await session.scalars(select(AgentToolInvocation))).all())
        events = list((await session.scalars(select(AgentRunEvent))).all())
    assert len(invocations) == 1
    assert len(events) == 2


@pytest.mark.asyncio
async def test_a_committed_requested_row_makes_retry_in_progress_without_duplicate_work(
    store: SessionToolAuditStore,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    handler_calls: list[str] = []

    async def counting_search(
        args: SearchInput, context: ToolCallContext
    ) -> dict[str, Any]:
        handler_calls.append("called")
        return {"hits": 1}

    crashing_store = CrashBeforeTerminalPersistStore(store)
    boundary = _boundary(crashing_store, handler=counting_search)
    kwargs = _call_kwargs(grants=_grants(), idempotency_key="crash-retry-key")

    with pytest.raises(RuntimeError, match="simulated crash"):
        await boundary.invoke(**kwargs)

    retry = await boundary.invoke(**kwargs)

    assert retry.status is ToolOutcomeStatus.IN_PROGRESS
    assert retry.retry.value == "retriable"
    assert retry.invocation.output is None
    assert handler_calls == ["called"]

    async with session_factory() as session:
        invocations = list((await session.scalars(select(AgentToolInvocation))).all())
        events = list((await session.scalars(select(AgentRunEvent))).all())

    assert len(invocations) == 1
    assert retry.invocation.tool_invocation_id == invocations[0].tool_invocation_id
    assert invocations[0].status == ToolInvocationStatus.REQUESTED.value
    assert [event.event_type for event in events] == [EVENT_REQUESTED]
    assert len({event.deduplication_key for event in events}) == 1

    terminal = _requested_invocation(status=ToolInvocationStatus.SUCCEEDED)
    await store.persist(
        invocation=terminal,
        events=(
            _event(
                event_id="replay-event-completed",
                invocation=terminal,
                event_type=EVENT_COMPLETED,
                payload={"phase": "completed"},
            ),
        ),
        organization_id=ORG_ID,
        capability_decision=_allow_decision(),
    )

    found = await store.find_invocation(
        run_id=RUN_ID,
        attempt_id=ATTEMPT_ID,
        organization_id=ORG_ID,
        idempotency_key=terminal.idempotency_key,
    )
    assert found == terminal
    assert (
        await store.find_invocation(
            run_id=RUN_ID,
            attempt_id=ATTEMPT_ID,
            organization_id=OTHER_ORG_ID,
            idempotency_key=terminal.idempotency_key,
        )
        is None
    )


@pytest.mark.asyncio
async def test_find_invocation_requires_organization_context(
    store: SessionToolAuditStore,
) -> None:
    with pytest.raises(MissingOrganizationContextError, match="organization"):
        await store.find_invocation(
            run_id=RUN_ID,
            attempt_id=ATTEMPT_ID,
            organization_id=None,
            idempotency_key="missing-org-key",
        )


@pytest.mark.asyncio
async def test_the_store_is_not_installed_by_default() -> None:
    boundary = build_tool_boundary()

    assert isinstance(boundary._audit_store, InMemoryToolAuditStore)


@pytest.mark.asyncio
async def test_a_non_durable_identity_is_refused_by_the_durable_store(
    boundary: ToolBoundary,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    identity = ToolCallIdentity.unbound(label="integration")
    assert identity.durable is False

    with pytest.raises(MissingOrganizationContextError, match="organization"):
        await boundary.invoke(
            **_call_kwargs(
                run_id=identity.run_id,
                task_id=identity.task_id,
                attempt_id=identity.attempt_id,
                organization_id=identity.organization_id,
            )
        )

    async with session_factory() as session:
        assert list((await session.scalars(select(AgentToolInvocation))).all()) == []
        assert list((await session.scalars(select(AgentRunEvent))).all()) == []


@pytest.mark.asyncio
async def test_replay_scope_tag_enforces_worker_scope_digest_agreement_and_legacy_fail_closed(
    store: SessionToolAuditStore,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    """Real PostgreSQL coverage of replay_scope_tag, input_sha256 agreement, worker_scope binding, legacy redacted fail-closed, and verbatim historical $boundary_replay."""
    from src.core.contracts.capabilities import CapabilityRequest, decide_capability
    from src.core.contracts.redaction import boundary_digest
    from src.core.tools.errors import IdempotencyConflictError
    from src.repositories.tool_invocation_repository import ToolInvocationRepository

    runs: list[str] = []

    async def counting_search(
        args: SearchInput, context: ToolCallContext
    ) -> dict[str, Any]:
        runs.append(args.query)
        return {"hits": 1}

    boundary = _boundary(store, handler=counting_search)

    # 1. Redacted & plain calls: row.input_sha256, request event input_sha256, and request_fingerprint agree.
    for key, raw_query, expected_query in (
        ("pg-redacted", "doi:sk-abcdefgh1", "doi:[REDACTED]"),
        ("pg-plain", "plain-pg", "plain-pg"),
        ("pg-literal", "doi:[REDACTED]", "doi:[REDACTED]"),
    ):
        outcome = await boundary.invoke(
            **_call_kwargs(
                grants=_grants(),
                idempotency_key=key,
                worker_scope="plan-pg:worker-a",
                arguments={"query": raw_query},
            )
        )
        assert outcome.succeeded
        expected_input = {"query": expected_query}
        expected_sha = boundary_digest(expected_input)
        expected_fp = CapabilityRequest(
            run_id=RUN_ID,
            task_id=TASK_ID,
            attempt_id=ATTEMPT_ID,
            tool_name=TOOL,
            tool_version=VERSION,
            capability_scope=SCOPE,
            sensitivity=SensitivityClass.READ_ONLY,
            input_trust=TrustClassification.USER_SUPPLIED,
            input_sha256=expected_sha,
            requested_at=NOW,
        ).fingerprint()

        async with session_factory() as session:
            row = (
                await session.execute(
                    select(AgentToolInvocation).where(
                        AgentToolInvocation.tool_invocation_id
                        == outcome.invocation.tool_invocation_id
                    )
                )
            ).scalar_one()
            req_event = (
                await session.execute(
                    select(AgentRunEvent).where(
                        AgentRunEvent.aggregate_id
                        == outcome.invocation.tool_invocation_id,
                        AgentRunEvent.event_type == EVENT_REQUESTED,
                    )
                )
            ).scalar_one()

        assert row.input == expected_input
        assert row.input_sha256 == expected_sha
        assert row.request_fingerprint == expected_fp
        assert req_event.payload["input_sha256"] == row.input_sha256
        assert row.replay_scope_tag is not None
        assert row.replay_scope_tag.startswith("v1:")

        # Another worker_scope cannot replay plain, literal, or redacted keys.
        with pytest.raises(IdempotencyConflictError):
            await boundary.invoke(
                **_call_kwargs(
                    grants=_grants(),
                    idempotency_key=key,
                    worker_scope="plan-pg:worker-b",
                    arguments={"query": raw_query},
                )
            )

    # 2. Legacy origin/main derived-key redacted completed and REQUESTED rows fail closed with zero dispatch.
    legacy_input = {"query": "doi:[REDACTED]"}
    for inv_id, status, ws in (
        ("pg-legacy-done", ToolInvocationStatus.SUCCEEDED, "w-legacy-done"),
        ("pg-legacy-req", ToolInvocationStatus.REQUESTED, "w-legacy-req"),
    ):
        legacy_key = boundary_digest(
            {
                "worker_scope": ws,
                "tool_name": TOOL,
                "tool_version": VERSION,
                "run_id": RUN_ID,
                "task_id": TASK_ID,
                "attempt_id": ATTEMPT_ID,
                "capability_scope": SCOPE,
                "input_sha256": boundary_digest(legacy_input),
            }
        )
        legacy_dec = decide_capability(
            request=CapabilityRequest(
                run_id=RUN_ID,
                task_id=TASK_ID,
                attempt_id=ATTEMPT_ID,
                tool_name=TOOL,
                tool_version=VERSION,
                capability_scope=SCOPE,
                sensitivity=SensitivityClass.READ_ONLY,
                input_trust=TrustClassification.USER_SUPPLIED,
                input_sha256=boundary_digest(legacy_input),
                requested_at=NOW,
            ),
            grants=_grants(),
            now=NOW,
        )
        inv = ToolInvocation(
            tool_invocation_id=inv_id,
            run_id=RUN_ID,
            task_id=TASK_ID,
            attempt_id=ATTEMPT_ID,
            tool_name=TOOL,
            tool_version=VERSION,
            status=status,
            capability_scope=SCOPE,
            idempotency_key=legacy_key,
            input=legacy_input,
            input_trust=TrustClassification.USER_SUPPLIED,
            output={"hits": 1} if status is ToolInvocationStatus.SUCCEEDED else None,
            output_trust=(
                TrustClassification.USER_SUPPLIED
                if status is ToolInvocationStatus.SUCCEEDED
                else None
            ),
            requested_at=NOW,
            completed_at=NOW if status is ToolInvocationStatus.SUCCEEDED else None,
            lease_owner_id="legacy-owner"
            if status is ToolInvocationStatus.REQUESTED
            else None,
            lease_expires_at=(
                NOW + timedelta(seconds=60)
                if status is ToolInvocationStatus.REQUESTED
                else None
            ),
        )
        async with session_factory() as session:
            await ToolInvocationRepository(session).create_tool_invocation(
                inv, organization_id=ORG_ID, capability_decision=legacy_dec
            )
            await session.commit()

        with pytest.raises(IdempotencyConflictError):
            await boundary.invoke(
                **_call_kwargs(
                    grants=_grants(),
                    worker_scope=ws,
                    arguments={"query": "doi:sk-abcdefgh1"},
                )
            )

    # 3. Historical caller field '$boundary_replay' replays verbatim as INVALID_INPUT when derived key proves scope.
    hist_br_payload: dict[str, Any] = {"$boundary_replay": "legacy-caller-val"}
    hist_br_key = boundary_digest(
        {
            "tool_name": TOOL,
            "tool_version": VERSION,
            "run_id": RUN_ID,
            "task_id": TASK_ID,
            "attempt_id": ATTEMPT_ID,
            "capability_scope": SCOPE,
            "input_sha256": boundary_digest(hist_br_payload),
        }
    )
    hist_br_dec = decide_capability(
        request=CapabilityRequest(
            run_id=RUN_ID,
            task_id=TASK_ID,
            attempt_id=ATTEMPT_ID,
            tool_name=TOOL,
            tool_version=VERSION,
            capability_scope=SCOPE,
            sensitivity=SensitivityClass.READ_ONLY,
            input_trust=TrustClassification.USER_SUPPLIED,
            input_sha256=boundary_digest(hist_br_payload),
            requested_at=NOW,
        ),
        grants=_grants(),
        now=NOW,
    )
    async with session_factory() as session:
        await ToolInvocationRepository(session).create_tool_invocation(
            ToolInvocation(
                tool_invocation_id="pg-hist-br-inv",
                run_id=RUN_ID,
                task_id=TASK_ID,
                attempt_id=ATTEMPT_ID,
                tool_name=TOOL,
                tool_version=VERSION,
                status=ToolInvocationStatus.FAILED,
                capability_scope=SCOPE,
                idempotency_key=hist_br_key,
                input=hist_br_payload,
                input_trust=TrustClassification.USER_SUPPLIED,
                error_code="invalid_input",
                status_reason="validation failed",
                requested_at=NOW,
                completed_at=NOW,
            ),
            organization_id=ORG_ID,
            capability_decision=hist_br_dec,
        )
        await session.commit()

    hist_replay = await boundary.invoke(
        **_call_kwargs(
            grants=_grants(),
            idempotency_key=hist_br_key,
            arguments=hist_br_payload,
        )
    )
    assert hist_replay.status is ToolOutcomeStatus.INVALID_INPUT
    assert hist_replay.invocation.tool_invocation_id == "pg-hist-br-inv"
    assert runs == ["doi:sk-abcdefgh1", "plain-pg", "doi:[REDACTED]"]


def _alembic_subprocess_env(
    sync_db_url: str, *, base_env: Mapping[str, str] | None = None
) -> dict[str, str]:
    """Pin both DATABASE_URL and MIGRATION_DATABASE_URL to the disposable fixture database."""
    import os

    env = dict(os.environ if base_env is None else base_env)
    env["DATABASE_URL"] = sync_db_url
    env["MIGRATION_DATABASE_URL"] = sync_db_url
    return env


@pytest.mark.asyncio
async def test_replay_scope_tag_alembic_upgrade_and_downgrade_postgres(
    postgres_container: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real PostgreSQL Alembic upgrade/downgrade for b2c3d4e5f6a7 adds and drops nullable replay_scope_tag cleanly even when a conflicting MIGRATION_DATABASE_URL is inherited."""
    import subprocess
    import sys
    from pathlib import Path

    from sqlalchemy import text
    from sqlalchemy.ext.asyncio import create_async_engine

    monkeypatch.setenv(
        "MIGRATION_DATABASE_URL",
        "postgresql://wrong:wrong@127.0.0.1:1/should_not_be_targeted",
    )

    repo_root = Path(__file__).resolve().parents[2]
    alembic_bin = Path(sys.executable).parent / "alembic"
    host = postgres_container.get_container_host_ip()
    port = postgres_container.get_exposed_port(5432)
    user = postgres_container.username
    password = postgres_container.password
    admin_url = f"postgresql+asyncpg://{user}:{password}@{host}:{port}/postgres"
    db_name = f"replay_mig_{uuid.uuid4().hex[:10]}"
    sync_db_url = f"postgresql://{user}:{password}@{host}:{port}/{db_name}"
    async_db_url = f"postgresql+asyncpg://{user}:{password}@{host}:{port}/{db_name}"

    admin_engine = create_async_engine(admin_url, isolation_level="AUTOCOMMIT")
    try:
        async with admin_engine.connect() as conn:
            await conn.execute(text(f'CREATE DATABASE "{db_name}"'))

        env = _alembic_subprocess_env(sync_db_url)
        assert env["DATABASE_URL"] == sync_db_url
        assert env["MIGRATION_DATABASE_URL"] == sync_db_url
        up_parent = subprocess.run(
            [str(alembic_bin), "upgrade", "a1f4c8e2d9b7"],
            cwd=repo_root,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert up_parent.returncode == 0, up_parent.stderr

        up_head = subprocess.run(
            [str(alembic_bin), "upgrade", "b2c3d4e5f6a7"],
            cwd=repo_root,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert up_head.returncode == 0, up_head.stderr

        engine = create_async_engine(async_db_url)
        try:
            async with engine.connect() as conn:
                col_row = (
                    await conn.execute(
                        text(
                            "SELECT is_nullable, character_maximum_length "
                            "FROM information_schema.columns "
                            "WHERE table_name = 'agent_tool_invocations' "
                            "AND column_name = 'replay_scope_tag'"
                        )
                    )
                ).one()
                assert col_row == ("YES", 128)
                version_after_up = (
                    await conn.execute(text("SELECT version_num FROM alembic_version"))
                ).scalar_one()
                assert version_after_up == "b2c3d4e5f6a7"
        finally:
            await engine.dispose()

        down_parent = subprocess.run(
            [str(alembic_bin), "downgrade", "a1f4c8e2d9b7"],
            cwd=repo_root,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert down_parent.returncode == 0, down_parent.stderr

        engine2 = create_async_engine(async_db_url)
        try:
            async with engine2.connect() as conn:
                remaining = (
                    await conn.execute(
                        text(
                            "SELECT column_name FROM information_schema.columns "
                            "WHERE table_name = 'agent_tool_invocations' "
                            "AND column_name = 'replay_scope_tag'"
                        )
                    )
                ).all()
                assert remaining == []
                version_after_down = (
                    await conn.execute(text("SELECT version_num FROM alembic_version"))
                ).scalar_one()
                assert version_after_down == "a1f4c8e2d9b7"
        finally:
            await engine2.dispose()
    finally:
        async with admin_engine.connect() as conn:
            await conn.execute(
                text(f'DROP DATABASE IF EXISTS "{db_name}" WITH (FORCE)')
            )
        await admin_engine.dispose()


@pytest.mark.asyncio
async def test_replay_safety_atomic_legacy_empty_key_null_tag_and_pinned_hmac_postgres(
    store: SessionToolAuditStore,
    session_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real PostgreSQL coverage of atomic legacy lookup without lease mutation, empty-string key normalization, historical plain NULL-tag worker isolation, and pinned replay HMAC across SECRET_KEY rotation."""
    from src.core.contracts.capabilities import CapabilityRequest, decide_capability
    from src.core.contracts.redaction import boundary_digest
    from src.core.tools.audit import AtomicInvocationLookupStore
    from src.core.tools.errors import IdempotencyConflictError, ToolBoundaryError
    from src.repositories.tool_invocation_repository import ToolInvocationRepository

    assert isinstance(store, AtomicInvocationLookupStore)

    runs: list[str] = []

    async def counting_search(
        args: SearchInput, context: ToolCallContext
    ) -> dict[str, Any]:
        runs.append(args.query)
        return {"hits": 1}

    secret_v1 = "a" * 31 + " "
    secret_v2 = "b" * 32
    monkeypatch.delenv("TOOL_BOUNDARY_REPLAY_HMAC_KEY", raising=False)
    monkeypatch.delenv("TOOL_BOUNDARY_REPLAY_HMAC_PREVIOUS_KEYS", raising=False)
    monkeypatch.setenv("SECRET_KEY", secret_v1)

    boundary = _boundary(store, handler=counting_search)

    def _allow_for(payload: dict[str, Any]) -> Any:
        return decide_capability(
            request=CapabilityRequest(
                run_id=RUN_ID,
                task_id=TASK_ID,
                attempt_id=ATTEMPT_ID,
                tool_name=TOOL,
                tool_version=VERSION,
                capability_scope=SCOPE,
                sensitivity=SensitivityClass.READ_ONLY,
                input_trust=TrustClassification.USER_SUPPLIED,
                input_sha256=boundary_digest(payload),
                requested_at=NOW,
            ),
            grants=_grants(),
            now=NOW,
        )

    # 1. Seed expired legacy redacted pending row + historical plain NULL-tag explicit & derived rows.
    redacted_payload: dict[str, Any] = {"query": "doi:[REDACTED]"}
    legacy_expired_key = boundary_digest(
        {
            "worker_scope": "w-pg-empty",
            "tool_name": TOOL,
            "tool_version": VERSION,
            "run_id": RUN_ID,
            "task_id": TASK_ID,
            "attempt_id": ATTEMPT_ID,
            "capability_scope": SCOPE,
            "input_sha256": boundary_digest(redacted_payload),
        }
    )
    plain_payload: dict[str, Any] = {"query": "pg-hist-plain"}
    plain_derived_a = boundary_digest(
        {
            "worker_scope": "pg-worker-a",
            "tool_name": TOOL,
            "tool_version": VERSION,
            "run_id": RUN_ID,
            "task_id": TASK_ID,
            "attempt_id": ATTEMPT_ID,
            "capability_scope": SCOPE,
            "input_sha256": boundary_digest(plain_payload),
        }
    )
    async with session_factory() as session:
        repo = ToolInvocationRepository(session)
        await repo.create_tool_invocation(
            ToolInvocation(
                tool_invocation_id="pg-legacy-expired-req",
                run_id=RUN_ID,
                task_id=TASK_ID,
                attempt_id=ATTEMPT_ID,
                tool_name=TOOL,
                tool_version=VERSION,
                status=ToolInvocationStatus.REQUESTED,
                capability_scope=SCOPE,
                idempotency_key=legacy_expired_key,
                input=redacted_payload,
                input_trust=TrustClassification.USER_SUPPLIED,
                requested_at=NOW - timedelta(minutes=10),
                lease_owner_id="pg-legacy-owner",
                lease_expires_at=NOW - timedelta(minutes=5),
            ),
            organization_id=ORG_ID,
            capability_decision=_allow_for(redacted_payload),
        )
        await repo.create_tool_invocation(
            ToolInvocation(
                tool_invocation_id="pg-hist-plain-explicit",
                run_id=RUN_ID,
                task_id=TASK_ID,
                attempt_id=ATTEMPT_ID,
                tool_name=TOOL,
                tool_version=VERSION,
                status=ToolInvocationStatus.SUCCEEDED,
                capability_scope=SCOPE,
                idempotency_key="pg-hist-explicit-key",
                input=plain_payload,
                input_trust=TrustClassification.USER_SUPPLIED,
                output={"hits": 7},
                output_trust=TrustClassification.USER_SUPPLIED,
                requested_at=NOW,
                completed_at=NOW,
                replay_scope_tag=None,
            ),
            organization_id=ORG_ID,
            capability_decision=_allow_for(plain_payload),
        )
        await repo.create_tool_invocation(
            ToolInvocation(
                tool_invocation_id="pg-hist-plain-derived",
                run_id=RUN_ID,
                task_id=TASK_ID,
                attempt_id=ATTEMPT_ID,
                tool_name=TOOL,
                tool_version=VERSION,
                status=ToolInvocationStatus.SUCCEEDED,
                capability_scope=SCOPE,
                idempotency_key=plain_derived_a,
                input=plain_payload,
                input_trust=TrustClassification.USER_SUPPLIED,
                output={"hits": 9},
                output_trust=TrustClassification.USER_SUPPLIED,
                requested_at=NOW,
                completed_at=NOW,
                replay_scope_tag=None,
            ),
            organization_id=ORG_ID,
            capability_decision=_allow_for(plain_payload),
        )
        await session.commit()

    # Empty key must detect legacy expired pending redacted row without mutating its lease.
    with pytest.raises(IdempotencyConflictError):
        await boundary.invoke(
            **_call_kwargs(
                grants=_grants(),
                idempotency_key="",
                worker_scope="w-pg-empty",
                arguments={"query": "doi:sk-doiA11111"},
            )
        )
    async with session_factory() as session:
        legacy_row = (
            await session.execute(
                select(AgentToolInvocation).where(
                    AgentToolInvocation.tool_invocation_id == "pg-legacy-expired-req"
                )
            )
        ).scalar_one()
    assert legacy_row.status == ToolInvocationStatus.REQUESTED.value
    assert legacy_row.lease_owner_id == "pg-legacy-owner"

    # Historical plain NULL-tag explicit replay fails closed across workers AND worker_scope=None,
    # while proven derived keys (both named worker and worker_scope=None) replay cleanly.
    plain_unscoped_payload: dict[str, Any] = {"query": "pg-hist-plain-unscoped"}
    plain_derived_unscoped = boundary_digest(
        {
            "tool_name": TOOL,
            "tool_version": VERSION,
            "run_id": RUN_ID,
            "task_id": TASK_ID,
            "attempt_id": ATTEMPT_ID,
            "capability_scope": SCOPE,
            "input_sha256": boundary_digest(plain_unscoped_payload),
        }
    )
    async with session_factory() as session:
        await ToolInvocationRepository(session).create_tool_invocation(
            ToolInvocation(
                tool_invocation_id="pg-hist-plain-unscoped",
                run_id=RUN_ID,
                task_id=TASK_ID,
                attempt_id=ATTEMPT_ID,
                tool_name=TOOL,
                tool_version=VERSION,
                status=ToolInvocationStatus.SUCCEEDED,
                capability_scope=SCOPE,
                idempotency_key=plain_derived_unscoped,
                input=plain_unscoped_payload,
                input_trust=TrustClassification.USER_SUPPLIED,
                output={"hits": 11},
                output_trust=TrustClassification.USER_SUPPLIED,
                requested_at=NOW,
                completed_at=NOW,
                replay_scope_tag=None,
            ),
            organization_id=ORG_ID,
            capability_decision=_allow_for(plain_unscoped_payload),
        )
        await session.commit()

    for ws in ("pg-worker-b", None):
        with pytest.raises(IdempotencyConflictError):
            await boundary.invoke(
                **_call_kwargs(
                    grants=_grants(),
                    idempotency_key="pg-hist-explicit-key",
                    worker_scope=ws,
                    arguments=plain_payload,
                )
            )
        with pytest.raises(IdempotencyConflictError):
            await boundary.invoke(
                **_call_kwargs(
                    grants=_grants(),
                    idempotency_key=plain_derived_a,
                    worker_scope=ws,
                    arguments=plain_payload,
                )
            )
    replayed_plain = await boundary.invoke(
        **_call_kwargs(
            grants=_grants(),
            worker_scope="pg-worker-a",
            arguments=plain_payload,
        )
    )
    assert replayed_plain.succeeded
    assert replayed_plain.invocation.tool_invocation_id == "pg-hist-plain-derived"

    replayed_unscoped = await boundary.invoke(
        **_call_kwargs(
            grants=_grants(),
            worker_scope=None,
            arguments=plain_unscoped_payload,
        )
    )
    assert replayed_unscoped.succeeded
    assert replayed_unscoped.invocation.tool_invocation_id == "pg-hist-plain-unscoped"
    with pytest.raises(IdempotencyConflictError):
        await boundary.invoke(
            **_call_kwargs(
                grants=_grants(),
                idempotency_key=plain_derived_unscoped,
                worker_scope="pg-worker-a",
                arguments=plain_unscoped_payload,
            )
        )

    # Pinned replay HMAC secret survives SECRET_KEY rotation without conflating distinct redacted DOIs.
    doi_a = {"query": "doi:sk-doiA11111"}
    doi_b = {"query": "doi:sk-doiB22222"}

    first_a = await boundary.invoke(
        **_call_kwargs(grants=_grants(), worker_scope="w-pg-rot", arguments=doi_a)
    )
    assert first_a.succeeded

    monkeypatch.setenv("TOOL_BOUNDARY_REPLAY_HMAC_KEY", secret_v1)
    monkeypatch.setenv("SECRET_KEY", secret_v2)

    first_b = await boundary.invoke(
        **_call_kwargs(grants=_grants(), worker_scope="w-pg-rot", arguments=doi_b)
    )
    assert first_b.succeeded
    assert (
        first_b.invocation.tool_invocation_id != first_a.invocation.tool_invocation_id
    )

    replay_a = await boundary.invoke(
        **_call_kwargs(grants=_grants(), worker_scope="w-pg-rot", arguments=doi_a)
    )
    assert replay_a.succeeded
    assert (
        replay_a.invocation.tool_invocation_id == first_a.invocation.tool_invocation_id
    )
    assert runs == ["doi:sk-doiA11111", "doi:sk-doiB22222"]

    # Mixed replay HMAC deployment on PostgreSQL: B-with-previous-A and A-only converge in both orders,
    # and all-generation lookup replays B-only rows too.
    import json

    replay_v2 = "c" * 32
    doi_b_first = {"query": "doi:sk-pgMixB1"}
    doi_a_first = {"query": "doi:sk-pgMixA2"}
    doi_b_only = {"query": "doi:sk-pgMixBO3"}

    # B-first -> A-only
    monkeypatch.setenv("TOOL_BOUNDARY_REPLAY_HMAC_KEY", replay_v2)
    monkeypatch.setenv(
        "TOOL_BOUNDARY_REPLAY_HMAC_PREVIOUS_KEYS", json.dumps([secret_v1])
    )
    pg_b1 = await boundary.invoke(
        **_call_kwargs(grants=_grants(), worker_scope="w-pg-mix", arguments=doi_b_first)
    )
    assert pg_b1.succeeded

    monkeypatch.setenv("TOOL_BOUNDARY_REPLAY_HMAC_KEY", secret_v1)
    monkeypatch.delenv("TOOL_BOUNDARY_REPLAY_HMAC_PREVIOUS_KEYS", raising=False)
    pg_a1 = await boundary.invoke(
        **_call_kwargs(grants=_grants(), worker_scope="w-pg-mix", arguments=doi_b_first)
    )
    assert pg_a1.succeeded
    assert pg_a1.invocation.tool_invocation_id == pg_b1.invocation.tool_invocation_id

    # A-first -> B-with-previous-A
    pg_a2 = await boundary.invoke(
        **_call_kwargs(grants=_grants(), worker_scope="w-pg-mix", arguments=doi_a_first)
    )
    assert pg_a2.succeeded

    monkeypatch.setenv("TOOL_BOUNDARY_REPLAY_HMAC_KEY", replay_v2)
    monkeypatch.setenv(
        "TOOL_BOUNDARY_REPLAY_HMAC_PREVIOUS_KEYS", json.dumps([secret_v1])
    )
    pg_b2 = await boundary.invoke(
        **_call_kwargs(grants=_grants(), worker_scope="w-pg-mix", arguments=doi_a_first)
    )
    assert pg_b2.succeeded
    assert pg_b2.invocation.tool_invocation_id == pg_a2.invocation.tool_invocation_id

    # B-only -> B-with-previous-A
    monkeypatch.setenv("TOOL_BOUNDARY_REPLAY_HMAC_KEY", replay_v2)
    monkeypatch.delenv("TOOL_BOUNDARY_REPLAY_HMAC_PREVIOUS_KEYS", raising=False)
    pg_bonly = await boundary.invoke(
        **_call_kwargs(grants=_grants(), worker_scope="w-pg-mix", arguments=doi_b_only)
    )
    assert pg_bonly.succeeded

    monkeypatch.setenv(
        "TOOL_BOUNDARY_REPLAY_HMAC_PREVIOUS_KEYS", json.dumps([secret_v1])
    )
    pg_bprev = await boundary.invoke(
        **_call_kwargs(grants=_grants(), worker_scope="w-pg-mix", arguments=doi_b_only)
    )
    assert pg_bprev.succeeded
    assert (
        pg_bprev.invocation.tool_invocation_id == pg_bonly.invocation.tool_invocation_id
    )
    assert runs == [
        "doi:sk-doiA11111",
        "doi:sk-doiB22222",
        "doi:sk-pgMixB1",
        "doi:sk-pgMixA2",
        "doi:sk-pgMixBO3",
    ]

    # Durable mode without any valid replay secret fails closed.
    import src.core.config as config_mod

    monkeypatch.delenv("TOOL_BOUNDARY_REPLAY_HMAC_KEY", raising=False)
    monkeypatch.delenv("TOOL_BOUNDARY_REPLAY_HMAC_PREVIOUS_KEYS", raising=False)
    monkeypatch.delenv("SECRET_KEY", raising=False)
    monkeypatch.setattr(config_mod.settings, "SECRET_KEY", "short")
    monkeypatch.setattr(config_mod.settings, "TOOL_BOUNDARY_REPLAY_HMAC_KEY", None)
    with pytest.raises(ToolBoundaryError):
        await boundary.invoke(
            **_call_kwargs(grants=_grants(), worker_scope="w-pg-nodur", arguments=doi_a)
        )
    assert runs == [
        "doi:sk-doiA11111",
        "doi:sk-doiB22222",
        "doi:sk-pgMixB1",
        "doi:sk-pgMixA2",
        "doi:sk-pgMixBO3",
    ]
