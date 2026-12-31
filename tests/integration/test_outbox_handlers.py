"""Outbox handler registration and the evaluation handler, against real Postgres."""

import asyncio
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from src.api.services.evaluation_outbox_handler import EvaluationOutboxHandler
from src.api.services.outbox_relay import OutboxRelay
from src.core.config import settings
from src.core.contracts import RunStatus
from src.core.evaluation.registry import (
    EvaluatorRegistry,
    build_default_registry,
    evaluation_states,
)
from src.models.db.evaluation_result import AgentEvaluationResult
from src.models.db.run_event import (
    AgentRunEvent,
    AgentRunEventOutbox,
    EventDeliveryStatus,
)
from src.models.db.run_lifecycle import AgentRun
from src.repositories.evaluation_result_repository import EvaluationResultRepository
from src.repositories.run_event_repository import RunEventRepository
from tests.integration.wave4_helpers import seed_run_task_attempt

pytestmark = [pytest.mark.integration]

ORG = uuid.UUID("00000000-0000-0000-0000-0000000000aa")
NOW = datetime(2026, 11, 27, tzinfo=UTC)


class _Publisher:
    async def publish_run_event(self, **_: Any) -> bool:
        return True


@pytest.fixture(name="factory")
def factory_fixture(test_engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    return async_sessionmaker(test_engine, expire_on_commit=False)


async def _seed(
    factory: async_sessionmaker[AsyncSession],
    *,
    run_id: str,
    event_type: str = "run.succeeded",
    destinations: tuple[str, ...] = ("evaluation",),
) -> str:
    async with factory() as session:
        await seed_run_task_attempt(
            session,
            organization_id=ORG,
            run_id=run_id,
            task_id=f"task-{run_id}",
            attempt_id=f"attempt-{run_id}",
        )
        event_id = str(uuid.uuid4())
        await RunEventRepository(session).append_event(
            run_id=run_id,
            organization_id=ORG,
            event_id=event_id,
            aggregate_type="run",
            aggregate_id=run_id,
            event_type=event_type,
            event_type_version="1",
            occurred_at=NOW,
            producer="test",
            deduplication_key=event_id,
            payload={},
            destinations=destinations,
        )
        await session.commit()
    return event_id


async def _outbox(
    factory: async_sessionmaker[AsyncSession],
    event_id: str,
    *,
    destination: str = "evaluation",
) -> AgentRunEventOutbox:
    async with factory() as session:
        return (
            await session.execute(
                select(AgentRunEventOutbox).where(
                    AgentRunEventOutbox.event_id == event_id,
                    AgentRunEventOutbox.destination == destination,
                )
            )
        ).scalar_one()


def _relay(
    factory: async_sessionmaker[AsyncSession], handlers: dict[str, Any], **kw: Any
) -> OutboxRelay:
    return OutboxRelay(
        session_factory=factory,
        event_publisher=_Publisher(),  # type: ignore[arg-type]
        handlers=handlers,
        **kw,
    )


@pytest.mark.asyncio
async def test_registered_handler_delivers_its_destination(
    factory: async_sessionmaker[AsyncSession],
) -> None:
    seen: list[str] = []

    async def handler(row: AgentRunEventOutbox) -> bool:
        seen.append(row.run_id)
        return True

    event_id = await _seed(factory, run_id="h-ok")
    assert await _relay(factory, {"evaluation": handler}).run_once() == 1
    assert seen == ["h-ok"]
    assert (await _outbox(factory, event_id)).status == (
        EventDeliveryStatus.DELIVERED.value
    )


@pytest.mark.asyncio
async def test_raising_handler_backs_off_and_names_the_exception_class(
    factory: async_sessionmaker[AsyncSession],
) -> None:
    async def handler(row: AgentRunEventOutbox) -> bool:
        raise ConnectionError("secret-token-123")

    event_id = await _seed(factory, run_id="h-raise")
    assert await _relay(factory, {"evaluation": handler}).run_once() == 0
    row = await _outbox(factory, event_id)
    assert row.status == EventDeliveryStatus.FAILED.value
    assert row.available_at > datetime.now(UTC)
    assert "ConnectionError" in (row.last_error or "")
    assert "secret-token-123" not in (row.last_error or "")


@pytest.mark.asyncio
async def test_a_bug_in_a_handler_is_raised_not_recorded_as_a_failed_delivery(
    factory: async_sessionmaker[AsyncSession],
) -> None:
    async def handler(row: AgentRunEventOutbox) -> bool:
        raise TypeError("handler bug")

    event_id = await _seed(factory, run_id="h-bug")
    with pytest.raises(TypeError):
        await _relay(factory, {"evaluation": handler}).run_once()
    # Left claimed, so the lease expires and the row is retried, then
    # dead-lettered at max_attempts like any other abandoned claim.
    assert (await _outbox(factory, event_id)).status == (
        EventDeliveryStatus.IN_FLIGHT.value
    )


@pytest.mark.asyncio
async def test_raising_handler_dead_letters_and_never_blocks_siblings(
    factory: async_sessionmaker[AsyncSession],
) -> None:
    async def handler(row: AgentRunEventOutbox) -> bool:
        raise ConnectionError("boom")

    bad = await _seed(factory, run_id="h-dead")
    good = await _seed(factory, run_id="h-sibling", destinations=("redis",))
    relay = _relay(factory, {"evaluation": handler}, max_attempts=1)
    assert await relay.run_once() == 1
    dead = await _outbox(factory, bad)
    assert dead.status == EventDeliveryStatus.FAILED.value
    assert "dead-lettered" in (dead.last_error or "")
    assert (await _outbox(factory, good, destination="redis")).status == (
        EventDeliveryStatus.DELIVERED.value
    )


@pytest.mark.parametrize(
    "name", ["", "Evaluation", "a b", "x" * 65, "redis", "websocket"]
)
def test_destination_names_are_validated_and_builtins_not_overridable(
    factory: async_sessionmaker[AsyncSession], name: str
) -> None:
    async def handler(row: AgentRunEventOutbox) -> bool:
        return True

    with pytest.raises(ValueError, match="destination"):
        _relay(factory, {name: handler})


@pytest.mark.asyncio
async def test_evaluation_handler_records_results_without_touching_the_run(
    factory: async_sessionmaker[AsyncSession],
) -> None:
    event_id = await _seed(factory, run_id="e-ok")
    handler = EvaluationOutboxHandler(
        session_factory=factory, registry=build_default_registry()
    )
    relay = _relay(factory, {"evaluation": handler})

    assert await relay.run_once() == 1

    assert (await _outbox(factory, event_id)).status == (
        EventDeliveryStatus.DELIVERED.value
    )
    async with factory() as session:
        rows = await EvaluationResultRepository(session).list_evaluations_for_run(
            "e-ok", organization_id=ORG
        )
        run = (
            await session.execute(select(AgentRun).where(AgentRun.run_id == "e-ok"))
        ).scalar_one()
    assert [(r.evaluator_id, r.status, r.error_code) for r in rows] == [
        ("claims.coverage", "abstained", "no_final_report")
    ]
    assert run.status == RunStatus.CREATED.value  # a terminal status is never rewritten


@pytest.mark.asyncio
async def test_evaluation_handler_ignores_other_event_types(
    factory: async_sessionmaker[AsyncSession],
) -> None:
    event_id = await _seed(factory, run_id="e-other", event_type="run.started")
    handler = EvaluationOutboxHandler(
        session_factory=factory, registry=build_default_registry()
    )
    assert await _relay(factory, {"evaluation": handler}).run_once() == 1
    assert (await _outbox(factory, event_id)).status == (
        EventDeliveryStatus.DELIVERED.value
    )
    async with factory() as session:
        count = len((await session.execute(select(AgentEvaluationResult))).all())
    assert count == 0


@pytest.mark.asyncio
async def test_unavailable_store_fails_the_delivery_not_the_relay(
    factory: async_sessionmaker[AsyncSession],
) -> None:
    event_id = await _seed(factory, run_id="e-down")

    def broken() -> AsyncSession:
        raise ConnectionError("evaluation store down")

    handler = EvaluationOutboxHandler(
        session_factory=broken,  # type: ignore[arg-type]
        registry=build_default_registry(),
    )
    assert await _relay(factory, {"evaluation": handler}).run_once() == 0
    row = await _outbox(factory, event_id)
    assert row.status == EventDeliveryStatus.FAILED.value
    assert "ConnectionError" in (row.last_error or "")


@pytest.mark.asyncio
async def test_missing_row_reads_not_attempted_when_dispatch_is_off(
    factory: async_sessionmaker[AsyncSession], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "EVALUATION_DISPATCH_ENABLED", False)
    await _seed(factory, run_id="e-off", destinations=("redis",))
    await _relay(factory, {}).run_once()
    async with factory() as session:
        rows = await EvaluationResultRepository(session).list_evaluations_for_run(
            "e-off", organization_id=ORG, latest_only=True
        )
    assert set(evaluation_states(build_default_registry(), rows).values()) == {
        "not_attempted"
    }


@pytest.mark.asyncio
async def test_append_event_requests_evaluation_only_when_enabled(
    factory: async_sessionmaker[AsyncSession], monkeypatch: pytest.MonkeyPatch
) -> None:
    async def destinations(run_id: str, enabled: bool) -> list[str]:
        monkeypatch.setattr(settings, "EVALUATION_DISPATCH_ENABLED", enabled)
        event_id = await _seed(factory, run_id=run_id, destinations=("redis",))
        async with factory() as session:
            rows = (
                await session.execute(
                    select(AgentRunEventOutbox.destination).where(
                        AgentRunEventOutbox.event_id == event_id
                    )
                )
            ).all()
        return sorted(r[0] for r in rows)

    assert await destinations("a-off", False) == [
        "adaptive_outcome",
        "library_ingestion",
        "redis",
    ]
    assert await destinations("a-on", True) == [
        "adaptive_outcome",
        "evaluation",
        "library_ingestion",
        "redis",
    ]


class _Flaky:
    evaluator_id = "flaky"
    evaluator_version = "1"
    dimension = "flaky"
    reads_claim_support = False

    def __init__(self, *, fails: int) -> None:
        self.fails = fails

    async def evaluate(self, ctx: Any) -> list[Any]:
        if self.fails:
            self.fails -= 1
            raise RuntimeError("evaluator down")
        from src.core.contracts import EvaluationResult, EvaluationStatus

        return [
            EvaluationResult(
                evaluation_result_id=ctx.result_id(self),
                run_id=ctx.run_id,
                evaluator_id=self.evaluator_id,
                evaluator_version=self.evaluator_version,
                dimension=self.dimension,
                status=EvaluationStatus.PASSED,
                deterministic=True,
                completed_at=ctx.completed_at,
            )
        ]


async def _due_now(factory: async_sessionmaker[AsyncSession], event_id: str) -> None:
    async with factory() as session:
        await session.execute(
            update(AgentRunEventOutbox)
            .where(AgentRunEventOutbox.event_id == event_id)
            .values(available_at=datetime.now(UTC) - timedelta(seconds=1))
        )
        await session.commit()


def _flaky_handler(
    factory: async_sessionmaker[AsyncSession], evaluator: _Flaky
) -> EvaluationOutboxHandler:
    registry = EvaluatorRegistry()
    registry.register(evaluator)  # type: ignore[arg-type]
    return EvaluationOutboxHandler(session_factory=factory, registry=registry)


@pytest.mark.asyncio
async def test_a_failing_evaluator_is_retried_then_dead_lettered(
    factory: async_sessionmaker[AsyncSession],
) -> None:
    event_id = await _seed(factory, run_id="f-dead")
    relay = _relay(
        factory,
        {"evaluation": _flaky_handler(factory, _Flaky(fails=99))},
        max_attempts=2,
    )
    assert await relay.run_once() == 0
    first = await _outbox(factory, event_id)
    assert first.status == EventDeliveryStatus.FAILED.value
    assert first.attempts == 1 and "dead-lettered" not in (first.last_error or "")
    await _due_now(factory, event_id)
    assert await relay.run_once() == 0
    assert "dead-lettered" in ((await _outbox(factory, event_id)).last_error or "")


@pytest.mark.asyncio
async def test_a_recovered_evaluator_completes_the_retried_delivery(
    factory: async_sessionmaker[AsyncSession],
) -> None:
    event_id = await _seed(factory, run_id="f-recover")
    relay = _relay(factory, {"evaluation": _flaky_handler(factory, _Flaky(fails=1))})
    assert await relay.run_once() == 0
    await _due_now(factory, event_id)
    assert await relay.run_once() == 1
    assert (await _outbox(factory, event_id)).status == (
        EventDeliveryStatus.DELIVERED.value
    )


@pytest.mark.asyncio
async def test_a_hanging_handler_times_out_without_holding_other_destinations(
    factory: async_sessionmaker[AsyncSession],
) -> None:
    async def hang(row: AgentRunEventOutbox) -> bool:
        await asyncio.sleep(3600)
        return True

    slow = await _seed(factory, run_id="t-slow")  # lower id: claimed first
    fast = await _seed(factory, run_id="t-fast", destinations=("redis",))
    publisher = _Publisher()
    calls: list[str] = []

    async def publish(**kw: Any) -> bool:
        calls.append(kw["event_id"])
        return True

    publisher.publish_run_event = publish  # type: ignore[method-assign]
    relay = OutboxRelay(
        session_factory=factory,
        event_publisher=publisher,  # type: ignore[arg-type]
        handlers={"evaluation": hang},
        claim_lease_seconds=1.0,
        handler_timeout_seconds=0.2,
    )

    assert await asyncio.wait_for(relay.run_once(), timeout=5) == 1
    await asyncio.sleep(1.1)  # past the lease: a second relay may reclaim
    other = OutboxRelay(
        session_factory=factory,
        event_publisher=publisher,  # type: ignore[arg-type]
        handlers={"evaluation": hang},
        claim_lease_seconds=1.0,
        handler_timeout_seconds=0.2,
    )
    await asyncio.wait_for(other.run_once(), timeout=5)

    assert calls == [fast]
    row = await _outbox(factory, slow)
    assert row.status == EventDeliveryStatus.FAILED.value
    assert "TimeoutError" in (row.last_error or "")


async def test_evaluation_handler_passes_its_hooks_to_the_dispatcher(factory):
    seen = []
    event = await _seed(factory, run_id="hook")
    handler = EvaluationOutboxHandler(
        session_factory=factory,
        registry=build_default_registry(),
        recorded_hooks=[seen.append],
    )
    assert await handler(await _outbox(factory, event))
    assert [item.result.evaluator_id for item in seen] == ["claims.coverage"]


async def _expired(factory, event_id, attempts):
    async with factory.begin() as session:
        await session.execute(
            update(AgentRunEventOutbox)
            .where(AgentRunEventOutbox.event_id == event_id)
            .values(
                status="in_flight",
                attempts=attempts,
                claimed_by="dead-relay",
                claimed_at=datetime.now(UTC) - timedelta(hours=1),
            )
        )


@pytest.mark.parametrize("self_cancel", [False, True], ids=["future", "task"])
async def test_cancelled_hook_allows_next_hook_and_next_poll(factory, self_cancel):
    from structlog.testing import capture_logs

    events = [await _seed(factory, run_id=name) for name in ("first", "next")]
    seen = []

    async def cancel_task():
        asyncio.current_task().cancel()
        await asyncio.sleep(0)

    def cancel_first(item):
        if item.result.run_id != "first":
            return None
        if self_cancel:
            return cancel_task()
        cancelled = asyncio.get_running_loop().create_future()
        cancelled.cancel()
        return cancelled

    def observe(item):
        seen.append(item.result.run_id)
        if item.result.run_id == "next":
            relay._stopped.set()

    handler = EvaluationOutboxHandler(
        session_factory=factory,
        registry=build_default_registry(),
        recorded_hooks=[cancel_first, observe],
    )
    relay = _relay(
        factory,
        {"evaluation": handler},
        batch_size=1,
        destinations=frozenset({"evaluation"}),
    )
    with capture_logs() as logs:
        await asyncio.wait_for(relay._run_forever(), timeout=5)
    assert seen == ["first", "next"]
    assert [(await _outbox(factory, event)).status for event in events] == [
        "delivered"
    ] * 2
    assert [
        e["exception_class"] for e in logs if e["event"] == "evaluation_hook_failed"
    ] == ["CancelledError"]


async def _judge_row(factory, run_id):
    return await _seed(
        factory,
        run_id=run_id,
        event_type="evaluation.requested",
        destinations=("judge",),
    )


async def test_an_excluded_destination_is_never_claimed_or_dead_lettered(factory):
    pending = await _judge_row(factory, "pending")
    ceiling = await _judge_row(factory, "ceiling")
    await _expired(factory, ceiling, 2)
    relay = _relay(
        factory, {}, max_attempts=2, excluded_destinations=frozenset({"judge"})
    )
    for _ in range(3):
        await relay.run_once()
    assert (await _outbox(factory, pending, destination="judge")).attempts == 0
    row = await _outbox(factory, ceiling, destination="judge")
    assert (row.status, row.last_error) == ("in_flight", None)


async def test_a_destination_filtered_relay_claims_only_its_destinations(factory):
    from unittest.mock import AsyncMock

    event = await _judge_row(factory, "included")
    other = await _seed(
        factory, run_id="other", event_type="test.event", destinations=("redis",)
    )
    relay = _relay(
        factory,
        {"judge": AsyncMock(return_value=True)},
        destinations=frozenset({"judge"}),
    )
    assert await relay.run_once() == 1
    assert (await _outbox(factory, event, destination="judge")).status == "delivered"
    assert (await _outbox(factory, other, destination="redis")).attempts == 0


async def test_a_blocked_long_handler_does_not_delay_redis_delivery(factory):
    from src.api.services.outbox_relay import build_outbox_relays

    entered, release, published = asyncio.Event(), asyncio.Event(), asyncio.Event()
    published_ids = []

    async def blocked(_row):
        entered.set()
        await release.wait()
        return True

    class Publisher(_Publisher):
        async def publish_run_event(self, **kwargs):
            published_ids.append(kwargs["event_id"])
            published.set()
            return True

    relays = build_outbox_relays(
        session_factory=factory,
        event_publisher=Publisher(),
        handlers={},
        long_handlers={"judge": blocked},
        handler_timeout_seconds=5,
        poll_interval_seconds=0.05,
        long_claim_lease_seconds=3,
        long_handler_timeout_seconds=2.5,
    )
    for relay in relays:
        relay.start()
    try:
        event = await _judge_row(factory, "blocked")
        await asyncio.wait_for(entered.wait(), 2)
        other = await _seed(
            factory, run_id="fast", event_type="test.event", destinations=("redis",)
        )
        await asyncio.wait_for(published.wait(), 1)
        assert published_ids == [other]
        assert (
            await _outbox(factory, event, destination="judge")
        ).status == "in_flight"
        release.set()
        async with asyncio.timeout(2):
            while (
                await _outbox(factory, event, destination="judge")
            ).status != "delivered":
                await asyncio.sleep(0.01)
    finally:
        release.set()
        for relay in relays:
            await relay.stop()


async def test_the_long_relay_times_out_and_retries_with_backoff(factory):
    from src.api.services.outbox_relay import build_outbox_relays

    async def slow(_row):
        await asyncio.sleep(0.6)
        return True

    event = await _judge_row(factory, "timeout")
    _, long = build_outbox_relays(
        session_factory=factory,
        event_publisher=_Publisher(),
        handlers={},
        long_handlers={"judge": slow},
        handler_timeout_seconds=5,
        long_claim_lease_seconds=1,
        long_handler_timeout_seconds=0.3,
    )
    await long.run_once()
    row = await _outbox(factory, event, destination="judge")
    assert (row.status, row.attempts) == ("failed", 1)
    assert row.available_at.replace(tzinfo=UTC) > datetime.now(UTC)
    assert "TimeoutError" in row.last_error


async def test_the_long_relay_recovers_an_expired_claim_on_its_destination(factory):
    from unittest.mock import AsyncMock

    from src.api.services.outbox_relay import build_outbox_relays

    event = await _judge_row(factory, "expired")
    await _expired(factory, event, 1)
    main, long = build_outbox_relays(
        session_factory=factory,
        event_publisher=_Publisher(),
        handlers={},
        long_handlers={"judge": AsyncMock(return_value=True)},
        handler_timeout_seconds=5,
    )
    assert await main.run_once() == 0
    assert (
        await _outbox(factory, event, destination="judge")
    ).claimed_by == "dead-relay"
    assert await long.run_once() == 1
    row = await _outbox(factory, event, destination="judge")
    assert (row.status, row.attempts, row.claimed_by) == (
        "delivered",
        2,
        long.worker_id,
    )


@pytest.mark.parametrize(("delivered", "limit"), [(True, 2), (False, 2), (False, 1)])
@pytest.mark.parametrize(
    "reassigned", [True, False], ids=["new-owner", "already-final"]
)
async def test_finalize_after_losing_the_claim_changes_nothing(
    factory, delivered, limit, reassigned
):
    from structlog.testing import capture_logs

    from src.core.observability import outbox_dead_lettered_total

    event = await _judge_row(factory, "fenced")
    relay = _relay(factory, {}, max_attempts=limit)
    async with factory.begin() as session:
        (stale,) = await relay._claim_batch(session)
    owner = "other-relay" if reassigned else relay.worker_id
    status = "in_flight" if reassigned else "delivered"
    delivered_at = None if reassigned else datetime.now(UTC) - timedelta(seconds=5)
    async with factory.begin() as session:
        await session.execute(
            update(AgentRunEventOutbox)
            .where(AgentRunEventOutbox.id == stale.id)
            .values(
                claimed_by=owner,
                status=status,
                claimed_at=datetime.now(UTC),
                delivered_at=delivered_at,
            )
        )
    metric = outbox_dead_lettered_total._value.get()
    with capture_logs() as logs:
        async with factory.begin() as session:
            await relay._finalize(session, stale, delivered=delivered)
    row = await _outbox(factory, event, destination="judge")
    assert (row.status, row.claimed_by, row.available_at, row.last_error) == (
        status,
        owner,
        stale.available_at,
        None,
    )
    assert row.delivered_at == delivered_at
    assert [
        (e["event_id"], e["destination"])
        for e in logs
        if e["event"] == "outbox_relay_finalize_lost_claim"
    ] == [(event, "judge")]
    assert not any(e["event"] == "outbox_relay_dead_lettered" for e in logs)
    assert outbox_dead_lettered_total._value.get() == metric


async def test_stale_attempt_cannot_finalize_same_worker_reclaim(factory):
    from unittest.mock import AsyncMock

    from src.api.services.outbox_relay import build_outbox_relays

    event = await _judge_row(factory, "reclaimed")
    _, relay = build_outbox_relays(
        session_factory=factory,
        event_publisher=_Publisher(),
        handlers={},
        long_handlers={"judge": AsyncMock(side_effect=OSError)},
        handler_timeout_seconds=5,
    )
    async with factory.begin() as session:
        (first,) = await relay._claim_batch(session)
        await session.execute(
            update(AgentRunEventOutbox)
            .where(AgentRunEventOutbox.id == first.id)
            .values(claimed_at=datetime.now(UTC) - timedelta(hours=1))
        )
    async with factory.begin() as session:
        (second,) = await relay._claim_batch(session)
    assert first.claimed_by == second.claimed_by == relay.worker_id
    assert (first.attempts, second.attempts) == (1, 2)
    assert not await relay._deliver(second)
    async with factory.begin() as session:
        await relay._finalize(session, first, delivered=True)
    assert (await _outbox(factory, event, destination="judge")).status == "in_flight"
    async with factory.begin() as session:
        await relay._finalize(session, second, delivered=False)
    row = await _outbox(factory, event, destination="judge")
    assert (row.status, row.last_error) == ("failed", "handler raised OSError")


async def _deliver_requested(
    factory, ids, trigger="claim-support:k1", stored_trigger="claim-support:k1"
):
    from src.core.evaluation.dispatcher import request_evaluation

    registry = build_default_registry()
    for name in ("first", "second"):
        evaluator = _Flaky(fails=0)
        evaluator.evaluator_id = name
        registry.register(evaluator)
    async with factory.begin() as session:
        await seed_run_task_attempt(session, organization_id=ORG)
        assert await request_evaluation(
            session,
            run_id="run-1",
            organization_id=ORG,
            trigger=trigger,
            dedup_key="k1",
            destination="evaluation",
            routable_destinations={"evaluation"},
            evaluator_ids=ids,
        )
        event_id = (await session.scalars(select(AgentRunEventOutbox.event_id))).one()
    async with factory() as session:
        event = (await session.scalars(select(AgentRunEvent))).one()
    row = await _outbox(factory, event_id)
    assert (event.payload["trigger"], row.payload["payload"]["trigger"]) == (
        stored_trigger,
        stored_trigger,
    )
    handler = EvaluationOutboxHandler(session_factory=factory, registry=registry)
    await _relay(factory, {"evaluation": handler}).run_once()
    assert (await _outbox(factory, event_id)).status == "delivered"
    async with factory() as session:
        results = (await session.scalars(select(AgentEvaluationResult))).all()
    assert all(row.trigger == stored_trigger for row in results)
    return {row.evaluator_id for row in results}


async def test_a_requested_evaluation_row_is_delivered_under_its_trigger_with_only_the_named_evaluators(
    factory,
):
    assert await _deliver_requested(factory, {"claims.coverage"}) == {"claims.coverage"}


async def test_a_requested_row_with_no_evaluator_ids_runs_all(factory):
    assert await _deliver_requested(factory, None) == {
        "claims.coverage",
        "first",
        "second",
    }


async def test_requested_trigger_is_redacted_before_enqueue_and_delivered(factory):
    assert await _deliver_requested(
        factory, {"claims.coverage"}, "AKIAIOSFODNN7EXAMPLE", "[REDACTED]"
    ) == {"claims.coverage"}


async def test_requested_delivery_bounds_a_trigger_expanded_by_redaction(factory):
    from src.core.contracts import redact

    trigger = redact("x://a:b@h ".ljust(255, "."))
    assert trigger == "[REDACTED]h ".ljust(257, ".")
    async with factory.begin() as session:
        await seed_run_task_attempt(session, organization_id=ORG)
        await RunEventRepository(session).append_event(
            run_id="run-1",
            organization_id=ORG,
            event_id="expanded",
            aggregate_type="run",
            aggregate_id="run-1",
            event_type="evaluation.requested",
            event_type_version="1",
            occurred_at=NOW,
            producer="evaluation",
            deduplication_key="expanded",
            destinations=("evaluation",),
            payload={
                "destination": "evaluation",
                "trigger": trigger,
                "request_id": "a" * 64,
                "evaluator_ids": ["claims.coverage"],
            },
        )
    handler = EvaluationOutboxHandler(
        session_factory=factory, registry=build_default_registry()
    )
    delivery = await _outbox(factory, "expanded")
    assert await handler(delivery)
    assert await handler(delivery)
    async with factory() as session:
        (row,) = (await session.scalars(select(AgentEvaluationResult))).all()
    assert (row.trigger, row.status, row.error_code) == (
        "[REDACTED]h ".ljust(255, "."),
        "abstained",
        "no_final_report",
    )


@pytest.mark.asyncio
async def test_run_read_service_reports_evaluation_delivery_states_across_outbox_lifecycle(
    factory: async_sessionmaker[AsyncSession], monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.api.services.run_read_service import RunReadService

    # 1. Disabled: EVALUATION_DISPATCH_ENABLED=False produces no evaluation outbox row.
    monkeypatch.setattr(settings, "EVALUATION_DISPATCH_ENABLED", False)
    await _seed(factory, run_id="deliv-disabled", destinations=())
    async with factory() as session:
        reader = RunReadService(session, str(ORG))
        assert (
            await reader.get_run("deliv-disabled")
        ).evaluation_delivery_state == "disabled"
        assert (
            await reader.evaluations("deliv-disabled", limit=None)
        ).evaluation_delivery_state == "disabled"

    # 2. Queued -> Completed: dispatch enabled enqueues evaluation row, then relay delivers.
    monkeypatch.setattr(settings, "EVALUATION_DISPATCH_ENABLED", True)
    await _seed(factory, run_id="deliv-ok", destinations=())
    async with factory() as session:
        reader = RunReadService(session, str(ORG))
        assert (await reader.get_run("deliv-ok")).evaluation_delivery_state == "queued"
        assert (
            await reader.evaluations("deliv-ok", limit=None)
        ).evaluation_delivery_state == "queued"

    handler = EvaluationOutboxHandler(
        session_factory=factory, registry=build_default_registry()
    )
    assert await _relay(factory, {"evaluation": handler}).run_once() == 1
    async with factory() as session:
        reader = RunReadService(session, str(ORG))
        assert (
            await reader.get_run("deliv-ok")
        ).evaluation_delivery_state == "completed"
        assert (
            await reader.evaluations("deliv-ok", limit=None)
        ).evaluation_delivery_state == "completed"

    # 3. Failed: handler failure marks outbox row failed and read service reports failed.
    await _seed(factory, run_id="deliv-fail", destinations=())

    async def failing_handler(row: AgentRunEventOutbox) -> bool:
        raise ConnectionError("evaluation backend unreachable")

    assert (
        await _relay(
            factory, {"evaluation": failing_handler}, max_attempts=1
        ).run_once()
        == 0
    )
    async with factory() as session:
        reader = RunReadService(session, str(ORG))
        assert (
            await reader.get_run("deliv-fail")
        ).evaluation_delivery_state == "failed"
        assert (
            await reader.evaluations("deliv-fail", limit=None)
        ).evaluation_delivery_state == "failed"
