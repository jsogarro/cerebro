"""Evaluation enqueue on a migrated PostgreSQL database with tenant roles."""

import asyncio
import uuid
from datetime import UTC, datetime

import pytest
from sqlalchemy import select, text

from src.core.contracts import EvaluationResult, EvaluationStatus
from src.models.db.evaluation_result import AgentEvaluationResult
from src.models.db.run_event import AgentRunEvent, AgentRunEventOutbox
from src.models.db.session import tenant_session
from src.repositories.evaluation_result_repository import EvaluationResultRepository
from tests.integration.rls_fixtures import (  # noqa: F401
    admin_fixture,
    app_fixture,
    engines_fixture,
    server_fixture,
)
from tests.integration.wave4_helpers import seed_run_task_attempt

pytestmark = [pytest.mark.integration, pytest.mark.asyncio(loop_scope="module")]


async def _seed(admin, org, run):
    async with admin() as session:
        await seed_run_task_attempt(
            session,
            organization_id=org,
            run_id=run,
            task_id=f"task-{run}",
            attempt_id=f"attempt-{run}",
        )
        await session.commit()


async def _request(session, org, run):
    from src.core.evaluation.dispatcher import request_evaluation

    return await request_evaluation(
        session,
        run_id=run,
        organization_id=org,
        destination="evaluation",
        routable_destinations={"evaluation"},
        trigger="rerun",
        dedup_key="key",
    )


async def test_request_evaluation_hides_missing_and_foreign_runs(app, admin):
    org, other = uuid.uuid4(), uuid.uuid4()
    await _seed(admin, org, "owned")
    await _seed(admin, other, "foreign")
    async with tenant_session(app, org) as session:
        for run in ("missing", "foreign"):
            with pytest.raises(ValueError, match=r"^run unavailable$"):
                await _request(session, org, run)
        await session.commit()
    async with admin() as session:
        for model in (AgentRunEvent, AgentRunEventOutbox):
            assert not (
                await session.scalars(
                    select(model).where(model.run_id.in_(["missing", "foreign"]))
                )
            ).all()
    async with tenant_session(app, org) as session:
        assert await _request(session, org, "owned")
        await session.commit()


async def test_concurrent_requests_with_one_key_enqueue_once_and_keep_the_losers_writes(
    app, admin
):
    org, run = uuid.uuid4(), "concurrent"
    await _seed(admin, org, run)
    ready = asyncio.Barrier(2)
    winner = asyncio.get_running_loop().create_future()
    release = asyncio.Event()
    pids = set()
    result_ids = {"result-a", "result-b"}

    async def enqueue(result_id):
        async with tenant_session(app, org) as session:
            assert (
                await session.scalar(text("SHOW transaction_isolation"))
                == "read committed"
            )
            pid = await session.scalar(text("SELECT pg_backend_pid()"))
            pids.add(pid)
            result = EvaluationResult(
                evaluation_result_id=result_id,
                run_id=run,
                evaluator_id="probe",
                evaluator_version="1",
                dimension="probe",
                status=EvaluationStatus.PASSED,
                trigger=result_id,
                deterministic=True,
                completed_at=datetime.now(UTC),
            )
            await EvaluationResultRepository(session).append_evaluation(
                result, organization_id=org
            )
            await ready.wait()
            inserted = await _request(session, org, run)
            if inserted:
                winner.set_result(pid)
                await release.wait()
            await session.commit()
            return inserted

    async with asyncio.timeout(15), asyncio.TaskGroup() as group:
        tasks = [group.create_task(enqueue(result_id)) for result_id in result_ids]
        try:
            owner = await winner
            assert len(pids) == 2
            (waiter,) = pids - {owner}
            async with admin() as observer:
                while owner not in await observer.scalar(
                    text("SELECT pg_blocking_pids(:pid)"), {"pid": waiter}
                ):
                    pass
        finally:
            release.set()
    assert sorted(task.result() for task in tasks) == [False, True]
    async with admin() as session:
        ids = await session.scalars(
            select(AgentEvaluationResult.evaluation_result_id).where(
                AgentEvaluationResult.run_id == run
            )
        )
        assert set(ids) == result_ids
        event_id = (
            await session.scalars(
                select(AgentRunEvent.event_id).where(
                    AgentRunEvent.run_id == run,
                    AgentRunEvent.organization_id == org,
                    AgentRunEvent.event_type == "evaluation.requested",
                )
            )
        ).one()
        deliveries = (
            await session.execute(
                select(
                    AgentRunEventOutbox.event_id, AgentRunEventOutbox.destination
                ).where(AgentRunEventOutbox.run_id == run)
            )
        ).all()
        assert deliveries == [(event_id, "evaluation")]


async def test_concurrent_requests_with_delimiters_keep_both_deliveries(app, admin):
    from src.core.evaluation.dispatcher import request_evaluation

    org = uuid.uuid4()
    requests = [
        ("collision", "judge", "a|evaluation|b"),
        ("collision|judge|a", "evaluation", "b"),
    ]
    for run, _, _ in requests:
        await _seed(admin, org, run)

    async def enqueue(run, destination, key):
        async with tenant_session(app, org) as session:
            inserted = await request_evaluation(
                session,
                organization_id=org,
                run_id=run,
                destination=destination,
                routable_destinations={destination},
                trigger="rerun",
                dedup_key=key,
            )
            await session.commit()
            return inserted

    for expected in (True, False):
        assert await asyncio.gather(*(enqueue(*args) for args in requests)) == [
            expected,
            expected,
        ]
    async with admin() as session:
        deliveries = await session.execute(
            select(AgentRunEventOutbox.run_id, AgentRunEventOutbox.destination).where(
                AgentRunEventOutbox.organization_id == org
            )
        )
        assert set(deliveries) == {(run, dest) for run, dest, _ in requests}
