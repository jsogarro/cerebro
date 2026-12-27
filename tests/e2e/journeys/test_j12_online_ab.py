"""J12: online A/B sticky assignment and idempotent outbox outcome recording."""

from __future__ import annotations

import asyncio
import json
import uuid
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from typing import Any

import asyncpg
import httpx
import pytest
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from src.api.services.workflow_catalog import (
    DEFAULT_RESEARCH_WORKFLOW_ID,
    DEFAULT_RESEARCH_WORKFLOW_VERSION,
)
from src.core.evaluation.events import EXPERIMENT_OUTCOME_DESTINATION
from src.models.db.experiment import ExperimentStatus, ExperimentType
from src.models.db.run_event import EventDeliveryStatus
from src.models.db.session import tenant_session
from src.repositories.experiment_repository import (
    ExperimentRepository,
    ExperimentVariantSpec,
)
from tests.e2e.journeys.harness import (
    DATABASE_DSN,
    Account,
    launch_run,
    wait_for_run,
)

NewAccount = Callable[[str], Awaitable[Account]]

pytestmark = pytest.mark.e2e

_POLL_TIMEOUT_S = 45.0
_POLL_INTERVAL_S = 0.25


def _superuser_engine() -> AsyncEngine:
    return create_async_engine(
        make_url(DATABASE_DSN).set(drivername="postgresql+asyncpg")
    )


async def _experiment(org_id: str, *, traffic: float = 100.0) -> uuid.UUID:
    """Create a running 50/50 experiment for ``org_id`` via ``ExperimentRepository``."""
    engine = _superuser_engine()
    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    try:
        async with tenant_session(factory, org_id) as session:
            # Anchor start_date slightly in the past so host/container clock skew
            # cannot hide the experiment from _is_within_schedule.
            start_date = datetime.now(UTC).replace(tzinfo=None) - timedelta(minutes=1)
            experiment = await ExperimentRepository(session).create_experiment(
                organization_id=org_id,
                name=f"j12-ab-{uuid.uuid4().hex[:10]}",
                experiment_type=ExperimentType.ROUTING,
                status=ExperimentStatus.RUNNING,
                traffic_percentage=traffic,
                target_workflow_id=DEFAULT_RESEARCH_WORKFLOW_ID,
                target_workflow_version=DEFAULT_RESEARCH_WORKFLOW_VERSION,
                start_date=start_date,
                variants=(
                    ExperimentVariantSpec(
                        name="control",
                        workflow_id=DEFAULT_RESEARCH_WORKFLOW_ID,
                        workflow_version=DEFAULT_RESEARCH_WORKFLOW_VERSION,
                        allocation_percentage=50.0,
                        is_control=True,
                    ),
                    ExperimentVariantSpec(
                        name="treatment",
                        workflow_id=DEFAULT_RESEARCH_WORKFLOW_ID,
                        workflow_version=DEFAULT_RESEARCH_WORKFLOW_VERSION,
                        allocation_percentage=50.0,
                        is_control=False,
                    ),
                ),
            )
            experiment_id = experiment.id
            await session.commit()
    finally:
        await engine.dispose()
    return experiment_id


async def _find_active_experiment_bypassing_rls(org_id: str) -> uuid.UUID | None:
    engine = _superuser_engine()
    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    try:
        async with factory() as session:
            experiment = await ExperimentRepository(session).find_active_experiment(
                organization_id=org_id,
                workflow_id=DEFAULT_RESEARCH_WORKFLOW_ID,
                workflow_version=DEFAULT_RESEARCH_WORKFLOW_VERSION,
            )
            return experiment.id if experiment is not None else None
    finally:
        await engine.dispose()


async def _snapshot_config(db: asyncpg.Connection, run_id: str) -> dict[str, Any]:
    raw = await db.fetchval(
        "SELECT configuration FROM agent_run_config_snapshots WHERE run_id = $1",
        run_id,
    )
    assert raw is not None, f"missing config snapshot for run {run_id}"
    parsed = json.loads(raw) if isinstance(raw, str) else raw
    assert isinstance(parsed, dict), (
        f"unexpected snapshot config for {run_id}: {parsed!r}"
    )
    return parsed


async def _fetch_run_results(
    db: asyncpg.Connection, run_id: str, org_id: str
) -> list[asyncpg.Record]:
    return list(
        await db.fetch(
            """SELECT id::text, experiment_id::text, variant_id::text, metric_name
               FROM experiment_results
               WHERE run_id = $1
                 AND organization_id = $2::uuid
                 AND deleted_at IS NULL
               ORDER BY recorded_at, id""",
            run_id,
            org_id,
        )
    )


async def _wait_for_run_outcome(
    db: asyncpg.Connection, run_id: str, org_id: str
) -> asyncpg.Record:
    try:
        async with asyncio.timeout(_POLL_TIMEOUT_S):
            while True:
                rows = await _fetch_run_results(db, run_id, org_id)
                if rows:
                    assert len(rows) == 1, (
                        f"expected one outcome row for {run_id}, got {rows!r}"
                    )
                    row = rows[0]
                    assert row["metric_name"] == "run_outcome", dict(row)
                    return row
                await asyncio.sleep(_POLL_INTERVAL_S)
    except TimeoutError as exc:
        raise TimeoutError(
            f"no experiment_results row recorded for run {run_id} within {_POLL_TIMEOUT_S}s"
        ) from exc


async def _wait_for_initial_outbox_delivery(
    db: asyncpg.Connection, run_id: str, org_id: str
) -> asyncpg.Record:
    last_rows: list[asyncpg.Record] = []
    try:
        async with asyncio.timeout(_POLL_TIMEOUT_S):
            while True:
                last_rows = list(
                    await db.fetch(
                        """SELECT id, status, attempts, delivered_at
                           FROM agent_run_event_outbox
                           WHERE run_id = $1
                             AND organization_id = $2::uuid
                             AND destination = $3
                           ORDER BY id""",
                        run_id,
                        org_id,
                        EXPERIMENT_OUTCOME_DESTINATION,
                    )
                )
                assert len(last_rows) <= 1, (
                    f"expected one outcome outbox row, got {last_rows!r}"
                )
                if (
                    len(last_rows) == 1
                    and last_rows[0]["status"] == EventDeliveryStatus.DELIVERED.value
                    and last_rows[0]["delivered_at"] is not None
                ):
                    return last_rows[0]
                await asyncio.sleep(_POLL_INTERVAL_S)
    except TimeoutError as exc:
        raise TimeoutError(
            f"outbox row for run {run_id} did not reach delivered within {_POLL_TIMEOUT_S}s; "
            f"last={[dict(r) for r in last_rows]!r}"
        ) from exc


async def _wait_for_redelivery_ack(
    db: asyncpg.Connection, outbox_id: int, previous_delivered_at: datetime
) -> asyncpg.Record:
    last_row: asyncpg.Record | None = None
    try:
        async with asyncio.timeout(_POLL_TIMEOUT_S):
            while True:
                last_row = await db.fetchrow(
                    """SELECT id, status, attempts, delivered_at
                       FROM agent_run_event_outbox
                       WHERE id = $1""",
                    outbox_id,
                )
                assert last_row is not None, f"outbox row {outbox_id} disappeared"
                # Wait on delivered_at advancing rather than attempts: the relay increments
                # attempts on claim before the handler runs, whereas delivered_at moves
                # only when the second delivery is acknowledged.
                if (
                    last_row["status"] == EventDeliveryStatus.DELIVERED.value
                    and last_row["delivered_at"] is not None
                    and last_row["delivered_at"] > previous_delivered_at
                ):
                    return last_row
                await asyncio.sleep(_POLL_INTERVAL_S)
    except TimeoutError as exc:
        raise TimeoutError(
            f"outbox row {outbox_id} was not redelivered and acknowledged within "
            f"{_POLL_TIMEOUT_S}s; last={dict(last_row) if last_row is not None else None!r}"
        ) from exc


async def test_assignment_is_sticky_for_a_subject(
    client: httpx.AsyncClient, db: asyncpg.Connection, new_account: NewAccount
) -> None:
    alice = await new_account("alice")
    experiment_id = await _experiment(alice.org_id)

    run_ids = [await launch_run(client, alice) for _ in range(3)]
    await asyncio.gather(*(wait_for_run(client, alice, run_id) for run_id in run_ids))

    assignment_rows = await db.fetch(
        """SELECT id::text, experiment_id::text, variant_id::text, user_id
           FROM experiment_assignments
           WHERE organization_id = $1::uuid
             AND experiment_id = $2::uuid
             AND deleted_at IS NULL""",
        alice.org_id,
        str(experiment_id),
    )
    assert len(assignment_rows) == 1, [dict(r) for r in assignment_rows]
    assignment_row = assignment_rows[0]
    assert assignment_row["user_id"] == alice.user_id

    snapshot_variant_ids: list[str] = []
    for run_id in run_ids:
        config = await _snapshot_config(db, run_id)
        assignment = config.get("experiment_assignment")
        assert isinstance(assignment, dict), (
            f"missing assignment on {run_id}: {config!r}"
        )
        assert assignment["experiment_id"] == str(experiment_id)
        assert assignment["assignment_id"] == assignment_row["id"]
        snapshot_variant_ids.append(str(assignment["variant_id"]))

    assert snapshot_variant_ids == [assignment_row["variant_id"]] * 3


# wait_for_run (90s) + three 45s poll budgets = 225s, plus setup/HTTP margin.
@pytest.mark.timeout(300)
async def test_outcome_is_recorded_once_and_survives_redelivery(
    client: httpx.AsyncClient, db: asyncpg.Connection, new_account: NewAccount
) -> None:
    alice = await new_account("alice")
    experiment_id = await _experiment(alice.org_id)

    run_id = await launch_run(client, alice)
    await wait_for_run(client, alice, run_id)

    config = await _snapshot_config(db, run_id)
    assignment = config.get("experiment_assignment")
    assert isinstance(assignment, dict), f"missing assignment on {run_id}: {config!r}"
    assert assignment["experiment_id"] == str(experiment_id)
    assigned_variant_id = str(assignment["variant_id"])

    outcome_row = await _wait_for_run_outcome(db, run_id, alice.org_id)
    assert outcome_row["experiment_id"] == str(experiment_id)
    assert outcome_row["variant_id"] == assigned_variant_id
    result_id = outcome_row["id"]
    result_variant_id = outcome_row["variant_id"]

    outbox_row = await _wait_for_initial_outbox_delivery(db, run_id, alice.org_id)
    outbox_id = int(outbox_row["id"])
    d0: datetime = outbox_row["delivered_at"]
    a0 = int(outbox_row["attempts"])
    assert a0 >= 1

    # Leave delivered_at as d0 so _wait_for_redelivery_ack detects the second ack.
    updated = await db.execute(
        """UPDATE agent_run_event_outbox
           SET status = 'pending',
               available_at = now(),
               claimed_at = NULL,
               claimed_by = NULL
           WHERE id = $1""",
        outbox_id,
    )
    assert updated == "UPDATE 1", updated

    redelivered = await _wait_for_redelivery_ack(db, outbox_id, d0)
    assert int(redelivered["attempts"]) > a0

    after_rows = await _fetch_run_results(db, run_id, alice.org_id)
    assert len(after_rows) == 1, [dict(r) for r in after_rows]
    assert after_rows[0]["id"] == result_id
    assert after_rows[0]["variant_id"] == result_variant_id
    assert after_rows[0]["metric_name"] == "run_outcome"


async def test_an_organization_without_an_experiment_gets_no_assignment(
    client: httpx.AsyncClient, db: asyncpg.Connection, new_account: NewAccount
) -> None:
    alice = await new_account("alice")
    bob = await new_account("bob")
    alice_experiment_id = await _experiment(alice.org_id)

    alice_run_id = await launch_run(client, alice)
    bob_run_id = await launch_run(client, bob)
    await asyncio.gather(
        wait_for_run(client, alice, alice_run_id),
        wait_for_run(client, bob, bob_run_id),
    )

    alice_config = await _snapshot_config(db, alice_run_id)
    alice_assignment = alice_config.get("experiment_assignment")
    assert isinstance(alice_assignment, dict), alice_config
    assert alice_assignment["experiment_id"] == str(alice_experiment_id)
    assert alice_assignment["variant_id"]

    bob_config = await _snapshot_config(db, bob_run_id)
    assert "experiment_assignment" not in bob_config

    bob_assignments = await db.fetchval(
        """SELECT COUNT(*) FROM experiment_assignments
           WHERE organization_id = $1::uuid AND deleted_at IS NULL""",
        bob.org_id,
    )
    assert bob_assignments == 0

    bob_results = await db.fetchval(
        """SELECT COUNT(*) FROM experiment_results
           WHERE organization_id = $1::uuid AND deleted_at IS NULL""",
        bob.org_id,
    )
    assert bob_results == 0

    bob_run_results = await db.fetchval(
        """SELECT COUNT(*) FROM experiment_results
           WHERE run_id = $1 AND deleted_at IS NULL""",
        bob_run_id,
    )
    assert bob_run_results == 0

    # Compose API runs as cerebro_app under FORCE RLS, which hides a dropped org
    # predicate from HTTP; query the repository on the superuser DSN to isolate it.
    assert (
        await _find_active_experiment_bypassing_rls(alice.org_id) == alice_experiment_id
    )
    bob_active = await _find_active_experiment_bypassing_rls(bob.org_id)
    assert bob_active is None, (
        f"find_active_experiment leaked experiment {bob_active} to org {bob.org_id}"
    )


async def test_zero_traffic_experiment_assigns_no_one(
    client: httpx.AsyncClient, db: asyncpg.Connection, new_account: NewAccount
) -> None:
    alice = await new_account("alice")
    experiment_id = await _experiment(alice.org_id, traffic=0.0)

    run_id = await launch_run(client, alice)
    run_body = await wait_for_run(client, alice, run_id)
    assert run_body["status"] == "succeeded"

    config = await _snapshot_config(db, run_id)
    assert "experiment_assignment" not in config

    assignments = await db.fetchval(
        """SELECT COUNT(*) FROM experiment_assignments
           WHERE organization_id = $1::uuid
             AND experiment_id = $2::uuid
             AND deleted_at IS NULL""",
        alice.org_id,
        str(experiment_id),
    )
    assert assignments == 0

    results = await db.fetchval(
        """SELECT COUNT(*) FROM experiment_results
           WHERE run_id = $1 AND deleted_at IS NULL""",
        run_id,
    )
    assert results == 0
