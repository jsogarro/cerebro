"""The model-call journal is durable, tenant-scoped, fenced and settles once.

Runs against real Postgres: row locks, CHECKs and the migration are the point.
A "crash" is a fresh engine and repository over the same database after the
first holder simply stopped, so only committed facts can survive.
"""

import asyncio
import os
import subprocess
import sys
import uuid
from collections.abc import AsyncIterator, Callable, Iterator
from decimal import Decimal
from pathlib import Path

import pytest
import pytest_asyncio
from sqlalchemy import CheckConstraint, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from testcontainers.postgres import PostgresContainer

from src.ai_brain.providers.base_provider import ModelRequest, ModelResponse
from src.core.budget import BudgetDimension, BudgetExceededError
from src.core.generation_record import GenerationObserver
from src.models.db.base import Base
from src.models.db.model_call_reservation import ModelCallReservation
from src.repositories.model_call_reservation_repository import (
    DuplicateCallError,
    ModelCallReservationRepository,
    OwnerBudget,
    OwnerLostError,
)
from src.services.model_invocation import (
    CallPrice,
    ModelInvocationContext,
    invoke_model,
)
from tests.integration.container_lifecycle import managed_postgres_container

pytestmark = [pytest.mark.integration, pytest.mark.slow]

REPO_ROOT = Path(__file__).resolve().parents[2]
ALEMBIC = Path(sys.executable).parent / "alembic"
ORG_A, ORG_B = uuid.uuid4(), uuid.uuid4()
DIGEST = "d" * 64


def _alembic(url: str, *args: str) -> str:
    result = subprocess.run(
        [str(ALEMBIC), *args],
        cwd=REPO_ROOT,
        env={**os.environ, "DATABASE_URL": url},
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"
    return result.stdout


@pytest.fixture(name="server", scope="module")
def server_fixture() -> Iterator[PostgresContainer]:
    with managed_postgres_container(image="pgvector/pgvector:pg16") as container:
        yield container


@pytest.fixture(name="url", scope="module")
def url_fixture(server: PostgresContainer) -> str:
    host, port = server.get_container_host_ip(), server.get_exposed_port(5432)
    return f"postgresql://{server.username}:{server.password}@{host}:{port}/{server.dbname}"


@pytest.fixture(name="migrated", scope="module")
def migrated_fixture(url: str) -> str:
    _alembic(url, "upgrade", "head")
    return url


@pytest_asyncio.fixture(name="engine")
async def engine_fixture(migrated: str) -> AsyncIterator[AsyncEngine]:
    engine = create_async_engine(
        migrated.replace("postgresql://", "postgresql+asyncpg://")
    )
    async with engine.begin() as conn:
        await conn.execute(
            text(
                "CREATE TABLE IF NOT EXISTS journal_test_owners ("
                "id text NOT NULL, organization_id uuid NOT NULL, "
                "max_tokens int NOT NULL, max_cost numeric NOT NULL, "
                "fence bigint, live boolean NOT NULL, PRIMARY KEY (id, organization_id))"
            )
        )
        await conn.execute(text("DELETE FROM model_call_reservations"))
        await conn.execute(text("DELETE FROM journal_test_owners"))
    yield engine
    await engine.dispose()


@pytest.fixture(name="factory")
def factory_fixture(engine: AsyncEngine) -> Callable[[], AsyncSession]:
    return async_sessionmaker(engine, expire_on_commit=False)


class _Owner:
    """Adapter over a real row, locked FOR UPDATE like a production owner row."""

    kind = "research_run"

    def __init__(self, owner_id: str) -> None:
        self.owner_id = owner_id

    async def lock(self, session: AsyncSession, organization_id: uuid.UUID):  # type: ignore[no-untyped-def]
        row = (
            await session.execute(
                text(
                    "SELECT max_tokens, max_cost, fence, live FROM journal_test_owners "
                    "WHERE id = :id AND organization_id = :org FOR UPDATE"
                ),
                {"id": self.owner_id, "org": organization_id},
            )
        ).first()
        if row is None:
            raise OwnerLostError("no such owner in this organization")
        return OwnerBudget(
            max_tokens=row[0],
            max_cost_usd=Decimal(row[1]),
            fencing_token=row[2],
            live=row[3],
        )


async def _owner(
    engine: AsyncEngine,
    *,
    org: uuid.UUID = ORG_A,
    tokens: int = 1000,
    cost: str = "1",
    fence: int | None = 7,
    live: bool = True,
) -> _Owner:
    owner_id = f"run-{uuid.uuid4()}"
    async with engine.begin() as conn:
        await conn.execute(
            text("INSERT INTO journal_test_owners VALUES (:id, :org, :t, :c, :f, :l)"),
            {
                "id": owner_id,
                "org": org,
                "t": tokens,
                "c": Decimal(cost),
                "f": fence,
                "l": live,
            },
        )
    return _Owner(owner_id)


def _repo(
    factory: Callable[[], AsyncSession], owner: _Owner, org: uuid.UUID = ORG_A
) -> ModelCallReservationRepository:
    return ModelCallReservationRepository(factory, organization_id=org, owner=owner)


async def _reserve(
    repo: ModelCallReservationRepository, call: str, tokens: int = 400, fence: int = 7
) -> None:
    await repo.reserve(
        call,
        tokens=tokens,
        cost_usd=Decimal("0.1"),
        price_digest=DIGEST,
        fencing_token=fence,
    )


def test_one_head_chained_on_the_evaluation_results_revision() -> None:
    heads = [
        line for line in _alembic("postgresql://x/y", "heads").splitlines() if line
    ]
    assert len(heads) == 1
    migration = next(
        (REPO_ROOT / "alembic" / "versions").glob("*add_model_call_reservations.py")
    )
    assert (
        'down_revision: str | Sequence[str] | None = "c5a9e2f7d1b4"'
        in migration.read_text()
    )


async def test_every_orm_check_index_and_policy_exists_after_migration(
    engine: AsyncEngine,
) -> None:
    table = Base.metadata.tables["model_call_reservations"]
    declared = {c.name for c in table.constraints if isinstance(c, CheckConstraint)}
    async with engine.connect() as conn:
        checks = {
            r[0]
            for r in await conn.execute(
                text(
                    "SELECT conname FROM pg_constraint WHERE contype='c' AND "
                    "conrelid = 'model_call_reservations'::regclass"
                )
            )
        }
        indexes = {
            r[0]
            for r in await conn.execute(
                text(
                    "SELECT indexname FROM pg_indexes "
                    "WHERE tablename='model_call_reservations'"
                )
            )
        }
        policies = {
            r[0]
            for r in await conn.execute(
                text(
                    "SELECT policyname FROM pg_policies "
                    "WHERE tablename='model_call_reservations'"
                )
            )
        }
    assert declared and declared <= checks
    assert {i.name for i in table.indexes} <= indexes
    assert "tenant_isolation_model_call_reservations" in policies


@pytest.mark.parametrize(
    "values",
    [
        # known with no recorded usage would be NULL under a lazy CHECK, not FALSE
        "settlement_state='settled_known', settled_at=now()",
        "settlement_state='settled_unknown', settled_at=now(), actual_tokens=1, "
        "actual_cost_usd=1",
        "settlement_state='released_unsent', dispatch_state='may_have_sent', "
        "settled_at=now()",
        "settlement_state='open', settled_at=now()",
        "settlement_state='settled_unknown'",
        "reserved_tokens=-1",
    ],
)
async def test_database_rejects_inconsistent_rows(
    engine: AsyncEngine, factory: Callable[[], AsyncSession], values: str
) -> None:
    owner = await _owner(engine)
    repo = _repo(factory, owner)
    call = f"c-{uuid.uuid4()}"
    await _reserve(repo, call)
    async with engine.begin() as conn:
        with pytest.raises(IntegrityError):
            await conn.execute(
                text(f"UPDATE model_call_reservations SET {values} WHERE call_id=:c"),
                {"c": call},
            )


async def test_reserve_records_an_open_unsent_row_and_rejects_a_duplicate(
    engine: AsyncEngine, factory: Callable[[], AsyncSession]
) -> None:
    repo = _repo(factory, await _owner(engine))
    await _reserve(repo, "c1")
    entry = await repo.entry("c1")
    assert entry is not None
    assert (entry.dispatch_state, entry.settlement_state) == ("reserved", "open")
    with pytest.raises(DuplicateCallError):
        await _reserve(repo, "c1")


async def test_concurrent_reservations_cannot_spend_the_same_remainder(
    engine: AsyncEngine, factory: Callable[[], AsyncSession]
) -> None:
    owner = await _owner(engine, tokens=1000)
    results = await asyncio.gather(
        *(_reserve(_repo(factory, owner), f"c{i}", tokens=400) for i in range(5)),
        return_exceptions=True,
    )
    admitted = [r for r in results if r is None]
    refused = [r for r in results if isinstance(r, BudgetExceededError)]
    assert len(admitted) == 2 and len(refused) == 3
    totals = await _repo(factory, owner).totals()
    assert totals.open_tokens == 800


async def test_generation_record_matches_durable_settlement(
    engine: AsyncEngine, factory: Callable[[], AsyncSession]
) -> None:
    observer = GenerationObserver()
    ctx = ModelInvocationContext(
        journal=_repo(factory, await _owner(engine)), observer=observer, fencing_token=7
    )
    observer.start_attempt(2)

    async def provider(_remaining: float | None) -> ModelResponse:
        observer.start_attempt(3)
        return ModelResponse(
            request_id="r",
            content="answer",
            total_tokens=12,
            cost_estimate=0.01,
            metadata={"model_observed": []},
        )

    await invoke_model(
        ctx,
        provider,
        request=ModelRequest(prompt="p"),
        estimated_tokens=20,
        price=CallPrice(Decimal("0.1"), DIGEST),
    )
    [record] = observer.payload()["records"]
    assert record["attempt"] == 2 and record["model_observed"] is None
    async with engine.connect() as conn:
        row = (
            await conn.execute(
                text(
                    "SELECT settlement_state, actual_tokens FROM "
                    "model_call_reservations WHERE call_id=:id"
                ),
                {"id": record["call_id"]},
            )
        ).one()
        assert tuple(row) == ("settled_known", 12)


async def test_a_call_settles_exactly_once(
    engine: AsyncEngine, factory: Callable[[], AsyncSession]
) -> None:
    repo = _repo(factory, await _owner(engine))
    await _reserve(repo, "c1")
    await repo.mark_may_have_sent("c1", fencing_token=7)
    assert await repo.settle_known(
        "c1", tokens=120, cost_usd=Decimal("0.02"), fencing_token=7
    )
    assert not await repo.settle_known(
        "c1", tokens=999, cost_usd=Decimal("9"), fencing_token=7
    )
    assert not await repo.settle_unknown("c1", fencing_token=7)
    totals = await repo.totals()
    assert (totals.known_tokens, totals.known_cost_usd) == (120, Decimal("0.02"))
    assert totals.open_tokens == 0 and totals.uncertain_tokens == 0


async def test_unknown_usage_keeps_its_reservation_and_stops_later_calls(
    engine: AsyncEngine, factory: Callable[[], AsyncSession]
) -> None:
    repo = _repo(factory, await _owner(engine))
    await _reserve(repo, "c1")
    await repo.mark_may_have_sent("c1", fencing_token=7)
    assert await repo.settle_unknown("c1", fencing_token=7)
    totals = await repo.totals()
    assert totals.uncertain_tokens == 400 and totals.known_tokens == 0
    with pytest.raises(BudgetExceededError) as caught:
        await _reserve(repo, "c2", tokens=1)
    assert caught.value.dimension is BudgetDimension.COST


async def test_an_unmarked_call_releases_but_a_marked_one_cannot(
    engine: AsyncEngine, factory: Callable[[], AsyncSession]
) -> None:
    repo = _repo(factory, await _owner(engine))
    await _reserve(repo, "unmarked")
    assert await repo.release_unsent("unmarked", fencing_token=7)
    assert (await repo.totals()).open_tokens == 0
    await _reserve(repo, "marked")
    await repo.mark_may_have_sent("marked", fencing_token=7)
    assert not await repo.release_unsent("marked", fencing_token=7)
    assert (await repo.totals()).open_tokens == 400


@pytest.mark.parametrize("barrier", ["before_marker", "after_marker"])
async def test_a_replacement_reconciles_a_crashed_owner_once(
    engine: AsyncEngine,
    factory: Callable[[], AsyncSession],
    migrated: str,
    barrier: str,
) -> None:
    owner = await _owner(engine)
    first = _repo(factory, owner)
    await _reserve(first, "c1")
    if barrier == "after_marker":
        await first.mark_may_have_sent("c1", fencing_token=7)
    # The holder stops here. The replacement has its own engine and connections.
    replacement_engine = create_async_engine(
        migrated.replace("postgresql://", "postgresql+asyncpg://")
    )
    try:
        second = _repo(
            async_sessionmaker(replacement_engine, expire_on_commit=False), owner
        )
        first_pass = await second.reconcile_owner()
        again = await second.reconcile_owner()
        totals = await second.totals()
    finally:
        await replacement_engine.dispose()
    if barrier == "before_marker":
        assert (first_pass.released_unsent, first_pass.settled_unknown) == (1, 0)
        assert totals.uncertain_tokens == 0 and totals.open_tokens == 0
    else:
        assert (first_pass.released_unsent, first_pass.settled_unknown) == (0, 1)
        assert totals.uncertain_tokens == 400
    assert (again.released_unsent, again.settled_unknown) == (0, 0)


async def test_a_stale_owner_cannot_overwrite_a_reconciled_call(
    engine: AsyncEngine, factory: Callable[[], AsyncSession]
) -> None:
    repo = _repo(factory, await _owner(engine))
    await _reserve(repo, "c1")
    await repo.mark_may_have_sent("c1", fencing_token=7)
    await repo.reconcile_owner()
    assert not await repo.settle_known(
        "c1", tokens=1, cost_usd=Decimal(0), fencing_token=7
    )
    entry = await repo.entry("c1")
    assert entry is not None and entry.settlement_state == "settled_unknown"
    assert entry.actual_tokens is None


async def test_a_moved_fence_or_dead_owner_sends_nothing(
    engine: AsyncEngine, factory: Callable[[], AsyncSession]
) -> None:
    repo = _repo(factory, await _owner(engine))
    await _reserve(repo, "c1")
    with pytest.raises(OwnerLostError):
        await repo.mark_may_have_sent("c1", fencing_token=6)
    entry = await repo.entry("c1")
    assert entry is not None and entry.dispatch_state == "reserved"
    dead = _repo(factory, await _owner(engine, live=False))
    with pytest.raises(OwnerLostError):
        await _reserve(dead, "c2")
    assert await dead.entry("c2") is None


async def test_fenced_settlement_rejects_another_holders_fence(
    engine: AsyncEngine, factory: Callable[[], AsyncSession]
) -> None:
    repo = _repo(factory, await _owner(engine))
    await _reserve(repo, "c1")
    await repo.mark_may_have_sent("c1", fencing_token=7)
    assert not await repo.settle_known(
        "c1", tokens=1, cost_usd=Decimal(0), fencing_token=8
    )
    entry = await repo.entry("c1")
    assert entry is not None and entry.settlement_state == "open"


async def test_another_tenant_cannot_see_settle_or_reconcile_a_call(
    engine: AsyncEngine, factory: Callable[[], AsyncSession]
) -> None:
    owner_a = await _owner(engine, org=ORG_A)
    repo_a = _repo(factory, owner_a)
    await _reserve(repo_a, "c1")
    await repo_a.mark_may_have_sent("c1", fencing_token=7)
    # Owner ids are only unique within an organization, so B can hold the same id.
    with pytest.raises(OwnerLostError):
        await _reserve(_repo(factory, owner_a, ORG_B), "c9")
    async with engine.begin() as conn:
        await conn.execute(
            text(
                "INSERT INTO journal_test_owners VALUES (:id, :org, 1000, 1, 7, true)"
            ),
            {"id": owner_a.owner_id, "org": ORG_B},
        )
    repo_b = _repo(factory, owner_a, ORG_B)
    assert await repo_b.entry("c1") is None
    assert (await repo_b.totals()).open_tokens == 0
    assert (await repo_b.reconcile_owner()).settled_unknown == 0
    assert not await repo_b.settle_known(
        "c1", tokens=1, cost_usd=Decimal(0), fencing_token=7
    )
    entry = await repo_a.entry("c1")
    assert entry is not None and entry.settlement_state == "open"
    assert (await repo_a.totals()).open_tokens == 400


async def test_reconciling_an_owner_that_is_not_the_organizations_is_refused(
    engine: AsyncEngine, factory: Callable[[], AsyncSession]
) -> None:
    """Reconcile takes the owner lock, so the owner must exist in this tenant."""
    owner = await _owner(engine, org=ORG_A)
    repo = _repo(factory, owner)
    await _reserve(repo, "c1")
    await repo.mark_may_have_sent("c1", fencing_token=7)

    with pytest.raises(OwnerLostError):
        await _repo(factory, owner, ORG_B).reconcile_owner()

    entry = await repo.entry("c1")
    assert entry is not None and entry.settlement_state == "open"


async def test_every_row_carries_its_organization(
    engine: AsyncEngine, factory: Callable[[], AsyncSession]
) -> None:
    repo = _repo(factory, await _owner(engine))
    await _reserve(repo, "c1")
    async with engine.connect() as conn:
        orgs = {
            r[0]
            for r in await conn.execute(
                text("SELECT organization_id FROM model_call_reservations")
            )
        }
    assert orgs == {ORG_A}
    assert ModelCallReservation.organization_id.nullable is False


async def test_lifetime_run_cost_journal_summary_states_tenant_scope_and_utc_boundary(
    engine: AsyncEngine, factory: Callable[[], AsyncSession]
) -> None:
    from datetime import UTC, datetime, timedelta

    from src.repositories.model_call_reservation_repository import (
        get_run_cost_journal_summary,
    )

    owner_known = await _owner(engine, org=ORG_A)
    owner_zero = await _owner(engine, org=ORG_A)
    owner_pending = await _owner(engine, org=ORG_A)
    owner_unknown = await _owner(engine, org=ORG_A)
    owner_absent = await _owner(engine, org=ORG_A)

    # Seed same owner_id under ORG_B to prove strict tenant isolation.
    async with engine.begin() as conn:
        await conn.execute(
            text(
                "INSERT INTO journal_test_owners VALUES (:id, :org, 5000, 10, 7, true)"
            ),
            {"id": owner_known.owner_id, "org": ORG_B},
        )

    repo_known = _repo(factory, owner_known, ORG_A)
    await _reserve(repo_known, "k-day1")
    await repo_known.mark_may_have_sent("k-day1", fencing_token=7)
    assert await repo_known.settle_known(
        "k-day1", tokens=150, cost_usd=Decimal("0.00125000"), fencing_token=7
    )
    await _reserve(repo_known, "k-day2")
    await repo_known.mark_may_have_sent("k-day2", fencing_token=7)
    assert await repo_known.settle_known(
        "k-day2", tokens=250, cost_usd=Decimal("0.00275000"), fencing_token=7
    )
    # Backdate k-day1 across a UTC day boundary (2 days ago).
    two_days_ago = datetime.now(UTC) - timedelta(days=2)
    async with engine.begin() as conn:
        await conn.execute(
            text(
                "UPDATE model_call_reservations SET created_at = :ts "
                "WHERE call_id = 'k-day1' AND organization_id = :org"
            ),
            {"ts": two_days_ago, "org": ORG_A},
        )

    # ORG_B's call on the same owner_id must never appear in ORG_A's summary.
    repo_foreign = _repo(factory, owner_known, ORG_B)
    await _reserve(repo_foreign, "foreign-call")
    await repo_foreign.mark_may_have_sent("foreign-call", fencing_token=7)
    assert await repo_foreign.settle_known(
        "foreign-call", tokens=900, cost_usd=Decimal("0.99000000"), fencing_token=7
    )

    repo_zero = _repo(factory, owner_zero, ORG_A)
    await _reserve(repo_zero, "z-1")
    await repo_zero.mark_may_have_sent("z-1", fencing_token=7)
    assert await repo_zero.settle_known(
        "z-1", tokens=50, cost_usd=Decimal("0"), fencing_token=7
    )

    repo_pending = _repo(factory, owner_pending, ORG_A)
    await _reserve(repo_pending, "p-1")
    await repo_pending.mark_may_have_sent("p-1", fencing_token=7)

    repo_unknown = _repo(factory, owner_unknown, ORG_A)
    await _reserve(repo_unknown, "u-1")
    await repo_unknown.mark_may_have_sent("u-1", fencing_token=7)
    assert await repo_unknown.settle_unknown("u-1", fencing_token=7)

    async with factory() as session:
        known = await get_run_cost_journal_summary(session, ORG_A, owner_known.owner_id)
        zero = await get_run_cost_journal_summary(session, ORG_A, owner_zero.owner_id)
        pending = await get_run_cost_journal_summary(
            session, ORG_A, owner_pending.owner_id
        )
        unknown = await get_run_cost_journal_summary(
            session, ORG_A, owner_unknown.owner_id
        )
        absent = await get_run_cost_journal_summary(
            session, ORG_A, owner_absent.owner_id
        )

    assert known.status == "known"
    assert known.total_cost_usd == Decimal("0.00400000")
    assert known.settled_known_tokens == 400
    assert known.known_calls == 2

    assert zero.status == "known"
    assert zero.total_cost_usd == Decimal("0")

    assert pending.status == "pending"
    assert pending.total_cost_usd is None
    assert pending.open_calls == 1

    assert unknown.status == "unknown"
    assert unknown.total_cost_usd is None
    assert unknown.unknown_calls == 1

    assert absent.status == "absent"
    assert absent.total_cost_usd is None
    assert absent.total_calls == 0


async def test_provider_adapter_retries_capture_counter_evidence_in_journal_summary(
    engine: AsyncEngine,
    factory: Callable[[], AsyncSession],
    migrated: str,
) -> None:
    from datetime import UTC, datetime, timedelta

    from src.api.services.run_read_service import RunReadService
    from src.core.contracts import Run, RunStatus
    from src.repositories.model_call_reservation_repository import (
        get_run_cost_journal_summary,
    )
    from src.repositories.run_lifecycle_repository import RunLifecycleRepository
    from src.services.model_invocation import UnbilledTransportError

    owner = await _owner(engine, org=ORG_A, tokens=5000, cost="5")
    now = datetime.now(UTC)
    async with factory() as session, session.begin():
        await RunLifecycleRepository(session).create_run(
            Run(
                run_id=owner.owner_id,
                tenant_id=str(ORG_A),
                workflow_definition_id="research",
                workflow_definition_version="1",
                routing_policy_id="default",
                routing_policy_version="1",
                idempotency_key=f"submit-{owner.owner_id}",
                requested_by="user-1",
                status=RunStatus.SUCCEEDED,
                created_at=now - timedelta(days=2),
                updated_at=now,
                started_at=now - timedelta(days=2),
                completed_at=now,
            ),
            organization_id=ORG_A,
        )

    try:
        repo = _repo(factory, owner, ORG_A)
        observer = GenerationObserver()
        ctx = ModelInvocationContext(
            journal=repo, observer=observer, fencing_token=7, max_attempts=3
        )

        adapter_calls = 0
        adapter_receipts: list[tuple[int, Decimal]] = []

        async def flaky_adapter(_remaining: float | None) -> ModelResponse:
            nonlocal adapter_calls
            adapter_calls += 1
            if adapter_calls == 1:
                adapter_receipts.append((0, Decimal("0")))
                raise UnbilledTransportError("connection reset before send")
            adapter_receipts.append((120, Decimal("0.00150000")))
            return ModelResponse(
                request_id=f"req-{adapter_calls}",
                content="grounded answer",
                total_tokens=120,
                cost_estimate=0.0015,
                metadata={"model_observed": []},
            )

        await invoke_model(
            ctx,
            flaky_adapter,
            request=ModelRequest(prompt="q1"),
            estimated_tokens=200,
            price=CallPrice(Decimal("0.05"), DIGEST),
        )
        await invoke_model(
            ctx,
            flaky_adapter,
            request=ModelRequest(prompt="q2"),
            estimated_tokens=200,
            price=CallPrice(Decimal("0.05"), DIGEST),
        )

        assert adapter_calls == 3
        assert len(observer.payload()["records"]) == 2

        async with engine.connect() as conn:
            initial_rows = (
                await conn.execute(
                    text(
                        "SELECT call_id FROM model_call_reservations "
                        "WHERE organization_id = :org AND owner_id = :owner_id "
                        "ORDER BY created_at ASC, call_id ASC"
                    ),
                    {"org": ORG_A, "owner_id": owner.owner_id},
                )
            ).all()
        assert len(initial_rows) == 3

        # Spread all three attempts (including the failed retry) across UTC day boundaries.
        backdate_offsets = (timedelta(days=2), timedelta(days=1), timedelta(days=0))
        async with engine.begin() as conn:
            for (call_id,), offset in zip(initial_rows, backdate_offsets, strict=True):
                if offset:
                    await conn.execute(
                        text(
                            "UPDATE model_call_reservations SET created_at = :ts "
                            "WHERE call_id = :call_id AND organization_id = :org"
                        ),
                        {"ts": now - offset, "call_id": call_id, "org": ORG_A},
                    )

        async with engine.connect() as conn:
            settled_rows = (
                await conn.execute(
                    text(
                        "SELECT call_id, settlement_state, actual_tokens, "
                        "actual_cost_usd, created_at, settled_at "
                        "FROM model_call_reservations "
                        "WHERE organization_id = :org AND owner_id = :owner_id "
                        "ORDER BY created_at ASC, call_id ASC"
                    ),
                    {"org": ORG_A, "owner_id": owner.owner_id},
                )
            ).all()

        assert len(settled_rows) == len(adapter_receipts) == 3
        assert len({row[4].astimezone(UTC).date() for row in settled_rows}) == 3
        assert all(
            row[1] == "settled_known" and row[5] is not None for row in settled_rows
        )
        stored_receipts = [(row[2], Decimal(row[3])) for row in settled_rows]
        assert stored_receipts == adapter_receipts
        expected_tokens = sum(tokens for tokens, _ in adapter_receipts)
        expected_cost = sum((cost for _, cost in adapter_receipts), Decimal("0"))
        assert expected_tokens == 240
        assert expected_cost == Decimal("0.00300000")

        async with factory() as session:
            summary = await get_run_cost_journal_summary(session, ORG_A, owner.owner_id)

        assert summary.status == "known"
        assert summary.total_cost_usd == expected_cost
        assert summary.settled_known_tokens == expected_tokens
        # UnbilledTransportError after mark_may_have_sent settles as known-zero.
        assert summary.known_calls == 3
        assert summary.released_unsent_calls == 0
        assert summary.open_calls == 0
        assert summary.unknown_calls == 0
        assert summary.total_calls == 3

        async with factory() as before_session:
            before_detail = await RunReadService(before_session, str(ORG_A)).get_run(
                owner.owner_id
            )

        reopened_engine = create_async_engine(
            migrated.replace("postgresql://", "postgresql+asyncpg://")
        )
        try:
            reopened_factory = async_sessionmaker(
                reopened_engine, expire_on_commit=False
            )
            async with reopened_factory() as after_session:
                after_detail = await RunReadService(after_session, str(ORG_A)).get_run(
                    owner.owner_id
                )
        finally:
            await reopened_engine.dispose()

        for detail in (before_detail, after_detail):
            assert detail.cost_summary.status == "known"
            assert detail.cost_summary.total_cost_usd is not None
            assert Decimal(detail.cost_summary.total_cost_usd) == expected_cost
            assert Decimal(detail.cost_summary.settled_known_cost_usd) == expected_cost
            assert detail.cost_summary.settled_known_tokens == expected_tokens
            assert detail.cost_summary.known_calls == len(adapter_receipts)
            assert detail.cost_summary.total_calls == len(adapter_receipts)
            assert detail.cost_summary.open_calls == 0
            assert detail.cost_summary.unknown_calls == 0
            assert detail.cost_summary.released_unsent_calls == 0
        assert after_detail.cost_summary == before_detail.cost_summary
        assert adapter_calls == 3
        assert len(adapter_receipts) == 3
    finally:
        async with engine.begin() as conn:
            await conn.execute(
                text("DELETE FROM agent_runs WHERE run_id = :run_id"),
                {"run_id": owner.owner_id},
            )
