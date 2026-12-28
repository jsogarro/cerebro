"""``EvaluationDispatcher.evaluate_run`` against real Postgres."""

import asyncio
import json
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

import pytest
import pytest_asyncio
from sqlalchemy.exc import OperationalError
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from src.core.contracts import (
    AbsentEvidenceReason,
    ClaimSupport,
    ClaimSupportStatus,
    EvaluationResult,
    EvaluationStatus,
    ProducerKind,
)
from src.core.evaluation.dispatcher import EvaluationDispatcher
from src.core.evaluation.events import (
    EVALUATOR_CONTRACT_VIOLATION_CODE,
    EVALUATOR_EXCEPTION_CODE,
)
from src.core.evaluation.registry import (
    EvaluationContext,
    EvaluatorRegistry,
    build_default_registry,
)
from src.repositories.claim_support_repository import ClaimSupportRepository
from src.repositories.evaluation_result_repository import EvaluationResultRepository
from src.repositories.tenant_scope import TenantMismatchError
from tests.integration.wave4_helpers import seed_artifact, seed_run_task_attempt

pytestmark = [pytest.mark.integration]

NOW = datetime(2026, 11, 27, tzinfo=UTC)
ORG = uuid.UUID("00000000-0000-0000-0000-0000000000aa")
OTHER_ORG = uuid.UUID("00000000-0000-0000-0000-0000000000bb")
REDACTABLE_TRIGGERS = ("AKIA" + "A" * 16, "AKIA" + "B" * 16)


class _Probe:
    """An evaluator that counts its calls and returns what it is told to."""

    dimension = "probe"
    reads_claim_support = False

    def __init__(self, evaluator_id: str = "probe", *, behaviour: Any = None) -> None:
        self.evaluator_id = evaluator_id
        self.evaluator_version = "1"
        self.calls = 0
        self.behaviour = behaviour

    async def evaluate(self, ctx: EvaluationContext) -> Sequence[EvaluationResult]:
        self.calls += 1
        if self.behaviour is not None:
            return self.behaviour(self, ctx)
        return [self.result(ctx)]

    def result(self, ctx: EvaluationContext, **fields: Any) -> EvaluationResult:
        values: dict[str, Any] = {
            "evaluation_result_id": ctx.result_id(self),
            "run_id": ctx.run_id,
            "evaluator_id": self.evaluator_id,
            "evaluator_version": self.evaluator_version,
            "dimension": self.dimension,
            "status": EvaluationStatus.PASSED,
            "deterministic": True,
            "completed_at": ctx.completed_at,
        }
        values.update(fields)
        return EvaluationResult(**values)


@pytest_asyncio.fixture(name="factory")
async def factory_fixture(
    test_engine: AsyncEngine, db_session: AsyncSession
) -> async_sessionmaker[AsyncSession]:
    await seed_run_task_attempt(db_session, organization_id=ORG)
    await seed_artifact(db_session, organization_id=ORG)
    await db_session.commit()
    return async_sessionmaker(test_engine, expire_on_commit=False)


def _dispatcher(
    factory: async_sessionmaker[AsyncSession], *evaluators: _Probe, **kwargs: Any
) -> EvaluationDispatcher:
    registry = EvaluatorRegistry()
    for evaluator in evaluators:
        registry.register(evaluator)
    return EvaluationDispatcher(
        session_factory=factory, registry=registry, clock=lambda: NOW, **kwargs
    )


async def _rows(factory: async_sessionmaker[AsyncSession], **kwargs: Any) -> list[Any]:
    async with factory() as session:
        return await EvaluationResultRepository(session).list_evaluations_for_run(
            "run-1", organization_id=ORG, **kwargs
        )


async def _run(
    dispatcher: EvaluationDispatcher, trigger: str = "t-1", **kwargs: Any
) -> int:
    return await dispatcher.evaluate_run(
        run_id="run-1", organization_id=ORG, trigger=trigger, **kwargs
    )


async def test_each_registered_evaluator_records_one_row_stamped_with_the_trigger(
    factory: async_sessionmaker[AsyncSession],
) -> None:
    a, b = _Probe("a"), _Probe("b")

    assert await _run(_dispatcher(factory, a, b)) == 2

    rows = await _rows(factory)
    assert sorted((r.evaluator_id, r.trigger) for r in rows) == [
        ("a", "t-1"),
        ("b", "t-1"),
    ]


async def test_a_raising_evaluator_becomes_an_error_row_and_siblings_still_record(
    factory: async_sessionmaker[AsyncSession],
) -> None:
    def boom(_: _Probe, __: EvaluationContext) -> list[EvaluationResult]:
        raise RuntimeError("secret message")

    bad, good = _Probe("bad", behaviour=boom), _Probe("good")
    await _run(_dispatcher(factory, bad, good))

    by_id = {r.evaluator_id: r for r in await _rows(factory)}
    assert by_id["bad"].status == "error"
    assert by_id["bad"].error_code == EVALUATOR_EXCEPTION_CODE
    # The class name only: an exception message can carry content or secrets.
    assert by_id["bad"].details == {"exception_class": "RuntimeError"}
    assert by_id["good"].status == "passed"


@pytest.mark.parametrize(
    "bad_fields",
    [
        {"run_id": "other-run"},
        {"evaluator_version": "9"},
        {"trigger": "someone-else"},
        {"dimension": "someone-elses-dimension"},
        {"artifact_id": "artifact-9"},
        # No judge path exists yet, so a model-judged result is refused.
        {
            "deterministic": False,
            "judge_model_id": "judge-1",
            "rubric_sha256": "a" * 64,
        },
    ],
)
async def test_a_result_for_another_run_version_or_trigger_is_a_contract_violation(
    factory: async_sessionmaker[AsyncSession], bad_fields: dict[str, Any]
) -> None:
    probe = _Probe(behaviour=lambda p, ctx: [p.result(ctx, **bad_fields)])

    await _run(_dispatcher(factory, probe))

    (row,) = await _rows(factory)
    assert (row.status, row.error_code) == ("error", EVALUATOR_CONTRACT_VIOLATION_CODE)


@pytest.mark.parametrize("repeat", ["id", "subject"])
async def test_a_repeated_id_or_subject_in_one_batch_is_one_contract_violation(
    factory: async_sessionmaker[AsyncSession], repeat: str
) -> None:
    def batch(p: _Probe, ctx: EvaluationContext) -> list[EvaluationResult]:
        first = p.result(ctx, subject_id="c1")
        if repeat == "id":
            return [first, first]
        return [first, p.result(ctx, evaluation_result_id="other", subject_id="c1")]

    await _run(_dispatcher(factory, _Probe(behaviour=batch)))

    (row,) = await _rows(factory)
    assert row.error_code == EVALUATOR_CONTRACT_VIOLATION_CODE


async def test_redelivery_for_the_same_trigger_does_not_re_run_or_re_record(
    factory: async_sessionmaker[AsyncSession],
) -> None:
    probe = _Probe()
    dispatcher = _dispatcher(factory, probe)

    assert await _run(dispatcher) == 1
    assert await _run(dispatcher) == 0

    assert probe.calls == 1
    assert len(await _rows(factory)) == 1


async def test_an_errored_evaluator_is_retried_and_the_success_supersedes_the_error(
    factory: async_sessionmaker[AsyncSession],
) -> None:
    def flaky(p: _Probe, ctx: EvaluationContext) -> list[EvaluationResult]:
        if p.calls == 1:
            raise RuntimeError
        return [p.result(ctx)]

    dispatcher = _dispatcher(factory, _Probe(behaviour=flaky))
    await _run(dispatcher)
    await _run(dispatcher)

    history = await _rows(factory)
    latest = await _rows(factory, latest_only=True)
    assert sorted(r.status for r in history) == ["error", "passed"]
    assert [r.status for r in latest] == ["passed"]


async def test_an_evaluator_that_errors_again_adds_no_second_error_row(
    factory: async_sessionmaker[AsyncSession],
) -> None:
    def always(_: _Probe, __: EvaluationContext) -> list[EvaluationResult]:
        raise RuntimeError

    probe = _Probe(behaviour=always)
    dispatcher = _dispatcher(factory, probe)
    assert await _run(dispatcher) == 1
    # The repeated error resolves to the stored row, so nothing new is recorded.
    assert await _run(dispatcher) == 0

    assert probe.calls == 2
    assert len(await _rows(factory)) == 1


async def test_a_filter_runs_only_the_named_evaluators_and_a_new_trigger_appends(
    factory: async_sessionmaker[AsyncSession],
) -> None:
    a, b = _Probe("a"), _Probe("b")
    dispatcher = _dispatcher(factory, a, b)

    await _run(dispatcher, evaluator_ids={"a"})
    await _run(dispatcher, trigger="t-2", evaluator_ids={"a"})

    assert (a.calls, b.calls) == (2, 0)
    assert sorted(r.trigger for r in await _rows(factory)) == ["t-1", "t-2"]


async def test_another_tenant_cannot_evaluate_a_run_and_no_evaluator_is_called(
    factory: async_sessionmaker[AsyncSession],
) -> None:
    probe = _Probe()

    with pytest.raises(TenantMismatchError):
        await _dispatcher(factory, probe).evaluate_run(
            run_id="run-1", organization_id=OTHER_ORG, trigger="t-1"
        )

    assert probe.calls == 0
    assert await _rows(factory) == []


async def test_a_missing_run_is_a_no_op(
    factory: async_sessionmaker[AsyncSession],
) -> None:
    probe = _Probe()

    count = await _dispatcher(factory, probe).evaluate_run(
        run_id="no-such-run", organization_id=ORG, trigger="t-1"
    )

    assert (count, probe.calls) == (0, 0)


async def test_coverage_reads_the_runs_claim_supports_for_the_given_artifact(
    factory: async_sessionmaker[AsyncSession],
) -> None:
    async with factory() as session:
        await ClaimSupportRepository(session).record_claim_support(
            ClaimSupport(
                claim_support_id="s-1",
                run_id="run-1",
                artifact_id="artifact-1",
                claim_id="claim-1",
                claim_text="A claim.",
                status=ClaimSupportStatus.UNSUPPORTED,
                absent_evidence_reason=AbsentEvidenceReason.NOT_ATTEMPTED,
                evaluator_id="claims.resolver",
                evaluator_version="1",
                producer_kind=ProducerKind.SYSTEM,
                explanation="No retrieval was run.",
                evaluated_at=NOW,
            ),
            organization_id=ORG,
        )
        await session.commit()
    dispatcher = EvaluationDispatcher(
        session_factory=factory, registry=build_default_registry(), clock=lambda: NOW
    )

    await _run(dispatcher, artifact_id="artifact-1")
    await _run(dispatcher, trigger="t-2")

    rows = {r.trigger: r for r in await _rows(factory)}
    assert rows["t-1"].error_code == "claim_support_not_attempted"
    assert rows["t-1"].status == "abstained"
    assert rows["t-2"].error_code == "no_final_report"


async def test_claims_of_another_artifact_are_not_counted(
    factory: async_sessionmaker[AsyncSession],
) -> None:
    async with factory() as session:
        await seed_artifact(
            session,
            organization_id=ORG,
            artifact_id="artifact-2",
            content_sha256="b" * 64,
        )
        claims = ClaimSupportRepository(session)
        for artifact, claim, reason in (
            ("artifact-1", "c1", AbsentEvidenceReason.NO_SOURCE_FOUND),
            ("artifact-2", "c2", AbsentEvidenceReason.NOT_ATTEMPTED),
        ):
            await claims.record_claim_support(
                ClaimSupport(
                    claim_support_id=f"s-{claim}",
                    run_id="run-1",
                    artifact_id=artifact,
                    claim_id=claim,
                    claim_text="A claim.",
                    status=ClaimSupportStatus.UNSUPPORTED,
                    absent_evidence_reason=reason,
                    evaluator_id="claims.resolver",
                    evaluator_version="1",
                    producer_kind=ProducerKind.SYSTEM,
                    explanation="x",
                    evaluated_at=NOW,
                ),
                organization_id=ORG,
            )
        await session.commit()
    dispatcher = EvaluationDispatcher(
        session_factory=factory, registry=build_default_registry(), clock=lambda: NOW
    )

    await _run(dispatcher, artifact_id="artifact-1")

    (row,) = await _rows(factory)
    assert (row.status, row.details["material_claims"]) == ("passed", 1)


async def test_a_failed_write_is_raised_not_reported_as_nothing_to_record(
    factory: async_sessionmaker[AsyncSession], monkeypatch: pytest.MonkeyPatch
) -> None:
    async def fail(*_: Any, **__: Any) -> Any:
        raise OperationalError("INSERT", None, Exception("connection lost"))

    monkeypatch.setattr(EvaluationResultRepository, "append_evaluation", fail)

    with pytest.raises(OperationalError):
        await _run(_dispatcher(factory, _Probe("a")))


async def test_hooks_run_after_commit_for_new_rows_only(factory):
    observations = []

    async def observe(kind, item):
        visible = {r.evaluation_result_id for r in await _rows(factory)}
        result = item.result
        observations.append(
            (kind, result.evaluator_id, result.evaluation_result_id in visible)
        )

    def sync_hook(item):
        return observe("sync", item)

    async def async_hook(item):
        await observe("async", item)

    dispatcher = _dispatcher(
        factory, _Probe("a"), _Probe("b"), recorded_hooks=[sync_hook, async_hook]
    )
    assert await _run(dispatcher) == 2
    assert await _run(dispatcher) == 0
    assert observations == [
        (kind, name, True) for name in ("a", "b") for kind in ("sync", "async")
    ]


async def test_a_hook_returning_a_future_is_awaited(factory):
    completed = []

    def hook(item):
        loop = asyncio.get_running_loop()

        class Deferred(asyncio.Future):
            def __await__(self):
                loop.call_soon(self.finish)
                return super().__await__()

            def finish(self):
                completed.append(item.result.evaluator_id)
                self.set_result(None)

        return Deferred()

    await _run(_dispatcher(factory, _Probe(), recorded_hooks=[hook]))
    assert completed == ["probe"]


async def test_a_failing_hook_neither_fails_delivery_nor_stops_later_hooks(factory):
    from structlog.testing import capture_logs

    def broken(_item):
        raise RuntimeError

    seen = []
    with capture_logs() as logs:
        assert (
            await _run(
                _dispatcher(factory, _Probe(), recorded_hooks=[broken, seen.append])
            )
            == 1
        )
    assert len(seen) == 1
    failures = [e for e in logs if e["event"] == "evaluation_hook_failed"]
    assert [(e["hook"], e["exception_class"]) for e in failures] == [
        (broken.__qualname__, "RuntimeError")
    ]


async def test_hooks_are_not_called_when_the_commit_fails(factory, monkeypatch):
    from unittest.mock import AsyncMock

    seen = []
    dispatcher = _dispatcher(factory, _Probe(), recorded_hooks=[seen.append])
    monkeypatch.setattr(
        AsyncSession, "commit", AsyncMock(side_effect=RuntimeError("commit failed"))
    )
    with pytest.raises(RuntimeError, match="commit failed"):
        await _run(dispatcher)
    assert seen == []


def _raise_error(*_args):
    raise RuntimeError


async def test_an_evaluator_that_errors_again_notifies_once(factory):
    seen = []
    dispatcher = _dispatcher(
        factory, _Probe(behaviour=_raise_error), recorded_hooks=[seen.append]
    )
    assert await _run(dispatcher) == 1
    second = await _run(dispatcher)
    assert len(seen) == 1
    assert second == 0


async def test_hook_payload_carries_organization_and_persisted_recorded_at(factory):
    seen = []
    await _run(_dispatcher(factory, _Probe(), recorded_hooks=[seen.append]))
    (row,) = await _rows(factory)
    (item,) = seen
    assert item.organization_id == ORG
    assert item.result.evaluation_result_id == row.evaluation_result_id
    assert item.recorded_at.utcoffset() == UTC.utcoffset(None)
    assert item.recorded_at == row.recorded_at.replace(tzinfo=UTC)


async def test_recorded_hook_receives_the_redacted_persisted_result(factory):
    secret = "AKIAIOSFODNN7EXAMPLE"
    probe = _Probe(
        behaviour=lambda evaluator, ctx: [
            evaluator.result(
                ctx,
                details={"password": "example", "nested": [secret]},
                rationale=secret,
                dataset_version=secret,
                score=0.75,
            )
        ]
    )
    seen = []

    async def observe(item):
        (row,) = await _rows(factory)
        seen.append((item.result, row))

    assert (
        await _run(_dispatcher(factory, probe, recorded_hooks=[observe]), secret) == 1
    )
    ((result, row),) = seen
    assert row.trigger == row.rationale == row.dataset_version == "[REDACTED]"
    assert row.details == {"password": "[REDACTED]", "nested": ["[REDACTED]"]}
    persisted = EvaluationResult.model_validate(row, from_attributes=True)
    assert result.model_dump() == persisted.model_dump()


async def test_expanding_redaction_fits_the_stored_and_hook_contract(factory):
    def bounded(limit):
        return "x://a:b@h ".ljust(limit, ".")

    probe = _Probe(
        behaviour=lambda evaluator, ctx: [
            evaluator.result(ctx, rationale=bounded(8000), dataset_version=bounded(160))
        ]
    )
    seen = []
    writer = async_sessionmaker(factory.kw["bind"], expire_on_commit=True)
    assert (
        await _run(
            _dispatcher(writer, probe, recorded_hooks=[seen.append]), bounded(255)
        )
        == 1
    )
    (row,) = await _rows(factory)
    (item,) = seen
    for name, limit in (
        ("rationale", 8000),
        ("dataset_version", 160),
        ("trigger", 255),
    ):
        value = getattr(row, name)
        assert value == getattr(item.result, name)
        assert value == "[REDACTED]h ".ljust(limit, ".")


@pytest.mark.parametrize("with_hook", [False, True])
async def test_hook_payload_failure_is_isolated_after_commit(
    factory, monkeypatch, with_hook
):
    from src.core.evaluation.dispatcher import RecordedEvaluation

    commits = []
    builds = []
    seen = []
    commit = AsyncSession.commit

    async def track_commit(session):
        await commit(session)
        commits.append(True)

    def broken_payload(row, _organization):
        builds.append((row.evaluator_id, len(commits)))
        raise ValueError("unreadable payload")

    monkeypatch.setattr(AsyncSession, "commit", track_commit)
    monkeypatch.setattr(RecordedEvaluation, "from_row", broken_payload)
    hooks = [seen.append] if with_hook else []
    assert (
        await _run(_dispatcher(factory, _Probe("a"), _Probe("b"), recorded_hooks=hooks))
        == 2
    )
    assert builds == ([("a", 1), ("b", 2)] if with_hook else [])
    assert len(await _rows(factory)) == 2
    assert seen == []


async def test_cancelling_dispatcher_during_hook_propagates(factory):
    started = asyncio.Event()
    seen = []

    async def block(_item):
        started.set()
        await asyncio.Future()

    dispatcher = _dispatcher(factory, _Probe(), recorded_hooks=[block, seen.append])
    async with asyncio.timeout(5):
        task = asyncio.create_task(_run(dispatcher))
        try:
            await started.wait()
        finally:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
    assert not seen


async def test_error_and_abstained_rows_reach_hooks(factory):
    seen = []
    abstain = _Probe(
        "abstain",
        behaviour=lambda p, ctx: [
            p.result(ctx, status=EvaluationStatus.ABSTAINED, error_code="missing")
        ],
    )
    await _run(
        _dispatcher(
            factory,
            _Probe(behaviour=_raise_error),
            abstain,
            recorded_hooks=[seen.append],
        )
    )
    assert {item.result.status.value for item in seen} == {"error", "abstained"}


async def _enqueue(session, **overrides):
    from src.core.evaluation.dispatcher import request_evaluation

    arguments = {
        "run_id": "run-1",
        "organization_id": ORG,
        "trigger": "claim-support:k1",
        "dedup_key": "k1",
        "destination": "evaluation",
        "routable_destinations": {"evaluation"},
    }
    return await request_evaluation(session, **(arguments | overrides))


async def _requests(session):
    from sqlalchemy import select

    from src.models.db.run_event import AgentRunEvent, AgentRunEventOutbox

    events = (
        await session.scalars(
            select(AgentRunEvent).where(
                AgentRunEvent.event_type == "evaluation.requested"
            )
        )
    ).all()
    deliveries = (await session.scalars(select(AgentRunEventOutbox))).all()
    return events, deliveries


@pytest.fixture
def statements(test_engine):
    from sqlalchemy import event

    seen = []

    def record(_conn, _cursor, statement, *_rest):
        seen.append(statement)

    event.listen(test_engine.sync_engine, "before_cursor_execute", record)
    try:
        yield seen
    finally:
        event.remove(test_engine.sync_engine, "before_cursor_execute", record)


async def test_request_evaluation_writes_one_event_with_one_row_for_its_destination(
    factory,
):
    async with factory.begin() as session:
        assert await _enqueue(session, evaluator_ids={"b", "a"})
    async with factory() as session:
        (event,), (row,) = await _requests(session)
    assert event.deduplication_key == row.event_id == event.event_id
    assert row.destination == "evaluation"
    assert len(event.payload["request_id"]) == 64
    assert event.payload == {
        "request_id": row.payload["payload"]["request_id"],
        "trigger": "claim-support:k1",
        "evaluator_ids": ["a", "b"],
        "destination": "evaluation",
    }


async def test_a_repeated_dedup_key_returns_false_and_inserts_nothing(
    factory, statements
):
    async with factory.begin() as session:
        assert await _enqueue(session)
    statements.clear()
    async with factory.begin() as session:
        assert await _enqueue(session) is False
    assert not any(sql.lstrip().upper().startswith("INSERT") for sql in statements)


async def test_delimiters_in_distinct_requests_do_not_collide(factory):
    requests = [("a", "judge", "b|evaluation|c"), ("a|judge|b", "evaluation", "c")]
    for run, destination, key in requests:
        async with factory.begin() as session:
            await seed_run_task_attempt(
                session,
                organization_id=ORG,
                run_id=run,
                task_id=f"task-{run}",
                attempt_id=f"attempt-{run}",
            )
            assert await _enqueue(
                session,
                run_id=run,
                destination=destination,
                routable_destinations={destination},
                dedup_key=key,
            )
    async with factory() as session:
        events, deliveries = await _requests(session)
    assert len({event.event_id for event in events}) == 2
    assert {(row.run_id, row.destination) for row in deliveries} == {
        (run, dest) for run, dest, _ in requests
    }


@pytest.mark.parametrize("tuple_encoding", [False, True])
async def test_retry_recognizes_an_event_with_the_original_request_id(
    factory, tuple_encoding
):
    from src.core.evaluation.events import _NAMESPACE
    from src.repositories.run_event_repository import RunEventRepository

    parts = (str(ORG), "run-1", "evaluation", "k1")
    encoded = (
        json.dumps(parts, separators=(",", ":")) if tuple_encoding else "|".join(parts)
    )
    legacy_id = str(uuid.uuid5(_NAMESPACE, encoded))
    async with factory.begin() as session:
        await RunEventRepository(session).append_event(
            run_id="run-1",
            organization_id=ORG,
            event_id=legacy_id,
            aggregate_type="run",
            aggregate_id="run-1",
            event_type="evaluation.requested",
            event_type_version="1",
            occurred_at=NOW,
            producer="evaluation",
            deduplication_key=legacy_id,
            destinations=("evaluation",),
            payload={
                "destination": "evaluation",
                "trigger": "claim-support:k1",
                "evaluator_ids": None,
            },
        )
    async with factory.begin() as session:
        assert await _enqueue(session) is False
    async with factory() as session:
        (event,), (row,) = await _requests(session)
    assert event.event_id == row.event_id == legacy_id


@pytest.mark.parametrize("key", ["k1", "g07|rerun"])
async def test_rollback_writer_recognizes_the_committed_request(factory, key):
    from sqlalchemy import select

    from src.core.evaluation.events import _NAMESPACE
    from src.models.db.run_event import AgentRunEvent

    async with factory.begin() as session:
        assert await _enqueue(session, dedup_key=key)
    legacy_id = str(uuid.uuid5(_NAMESPACE, f"{ORG}|run-1|evaluation|{key}"))
    async with factory() as session:
        # The parent writer returns False only if this exact lookup finds a row.
        found = await session.scalar(
            select(AgentRunEvent.event_id).where(
                AgentRunEvent.organization_id == ORG,
                AgentRunEvent.run_id == "run-1",
                AgentRunEvent.event_id == legacy_id,
            )
        )
        assert found == legacy_id
        (event,), (delivery,) = await _requests(session)
        assert event.event_id == delivery.event_id == found


@pytest.mark.parametrize("legacy", [False, True])
async def test_colliding_redactions_require_each_pass_to_succeed(factory, legacy):
    from src.api.services.evaluation_outbox_handler import EvaluationOutboxHandler
    from src.repositories.run_event_repository import RunEventRepository

    triggers = REDACTABLE_TRIGGERS
    async with factory.begin() as session:
        for key, trigger in enumerate(triggers):
            if legacy:
                await RunEventRepository(session).append_event(
                    run_id="run-1",
                    organization_id=ORG,
                    event_id=f"old-{key}",
                    aggregate_type="run",
                    aggregate_id="run-1",
                    event_type="evaluation.requested",
                    event_type_version="1",
                    occurred_at=NOW,
                    producer="evaluation",
                    deduplication_key=str(key),
                    destinations=("evaluation",),
                    payload={"destination": "evaluation", "trigger": "[REDACTED]"},
                )
            else:
                assert await _enqueue(session, dedup_key=str(key), trigger=trigger)
    async with factory() as session:
        events, deliveries = await _requests(session)
    assert len(events) == len(deliveries) == 2
    assert all(
        raw not in str(row.payload)
        for raw in triggers
        for row in [*events, *deliveries]
    )
    probe = _Probe()
    registry = EvaluatorRegistry()
    registry.register(probe)
    handler = EvaluationOutboxHandler(session_factory=factory, registry=registry)
    first, second = deliveries
    assert await handler(first)
    probe.behaviour = _raise_error
    assert await handler(second) is False
    probe.behaviour = None
    assert await handler(second)
    assert await handler(first)
    assert await handler(second)
    assert probe.calls == 3
    rows = await _rows(factory)
    assert sorted(row.status for row in rows) == ["error", "passed", "passed"]
    assert {row.trigger for row in rows} == {"[REDACTED]"}


async def test_request_identity_depends_on_the_raw_trigger(factory):
    payloads = []
    first, second = REDACTABLE_TRIGGERS
    for raw in (first, second, first):
        async with factory() as session:
            assert await _enqueue(session, trigger=raw)
            (event,), (delivery,) = await _requests(session)
            assert event.payload == delivery.payload["payload"]
            assert event.payload["trigger"] == "[REDACTED]"
            assert raw not in str(delivery.payload)
            payloads.append(event.payload)
            await session.rollback()
    assert payloads[0] != payloads[1]
    assert payloads[0] == payloads[2]


async def test_request_evaluation_is_enqueued_only_by_the_callers_commit(factory):
    async with factory() as writer:
        assert await _enqueue(writer)
        async with factory() as reader:
            assert await _requests(reader) == ([], [])
        await writer.commit()
    async with factory() as reader:
        events, deliveries = await _requests(reader)
    assert len(events) == len(deliveries) == 1


async def test_request_evaluation_rolled_back_leaves_no_row(factory):
    async with factory() as session:
        assert await _enqueue(session)
        await session.rollback()
    async with factory() as session:
        assert await _requests(session) == ([], [])


@pytest.mark.parametrize("destination", ["redis", "websocket", "judge"])
async def test_request_evaluation_refuses_builtin_and_unrouted_destinations(
    factory, statements, destination
):
    statements.clear()
    async with factory() as session:
        with pytest.raises(ValueError, match="destination"):
            await _enqueue(
                session,
                destination=destination,
                routable_destinations={"redis", "websocket", "evaluation"},
            )
    assert statements == []


async def test_a_judge_rerun_request_writes_one_judge_row(factory):
    async with factory.begin() as session:
        assert await _enqueue(
            session,
            destination="judge",
            routable_destinations={"evaluation", "judge"},
            trigger="judge:x:rerun",
        )
    async with factory() as session:
        (event,), (row,) = await _requests(session)
    assert (row.event_id, row.destination, event.payload["trigger"]) == (
        event.event_id,
        "judge",
        "judge:x:rerun",
    )
