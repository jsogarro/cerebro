"""Tenant-scoped, fenced, settle-once journal of external model calls.

The repository owns the durable half of model-call accounting. Each primitive is
its own committed transaction unless the caller passes a ``session``, in which
case the caller owns the commit (used to reconcile an interrupted owner in the
same transaction as its state change).

``BudgetLedger`` keeps the arithmetic policy; this module only makes its facts
durable and serializes concurrent callers on the owner's row, so two calls cannot
spend the same remainder.

Rows are keyed by organization on every read and write; the owner adapter is
what proves the owner belongs to that organization.
"""

import uuid
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any, Literal, Protocol, cast

from sqlalchemy import ColumnElement, CursorResult, case, func, select, text, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.budget import (
    BudgetDimension,
    BudgetExceededError,
    DailyBudgetAlertTracker,
    DailySpendSnapshot,
    check_daily_spend_cap,
    get_daily_budget_alert_tracker,
    require_utc,
)
from src.core.config import settings
from src.models.db.model_call_reservation import OWNER_KINDS, ModelCallReservation
from src.models.db.session import tenant_session
from src.repositories.tenant_scope import normalize_organization_id

_OPEN = "open"
_RESERVED = "reserved"
_MAY_HAVE_SENT = "may_have_sent"


def _rowcount(result: object) -> int:
    return cast(CursorResult[Any], result).rowcount


class OwnerLostError(RuntimeError):
    """The owner is gone, not live, or its fence moved: nothing may be sent."""


class DuplicateCallError(RuntimeError):
    """A call id was reserved twice for one organization."""


@dataclass(frozen=True)
class OwnerBudget:
    """The owner's pinned ceilings and live ownership, read under its row lock."""

    max_tokens: int
    max_cost_usd: Decimal
    fencing_token: int | None
    live: bool


class JournalOwner(Protocol):
    """The concrete research run, evaluation job or document job a journal serves.

    ``lock`` must ``SELECT ... FOR UPDATE`` the owner's row scoped to
    ``organization_id`` and raise :class:`OwnerLostError` when no such row exists
    in that organization, so a caller-supplied owner id is never trusted on its own.
    """

    kind: str
    owner_id: str

    async def lock(
        self, session: AsyncSession, organization_id: uuid.UUID
    ) -> OwnerBudget: ...


@dataclass(frozen=True)
class JournalTotals:
    known_tokens: int
    known_cost_usd: Decimal
    uncertain_tokens: int
    uncertain_cost_usd: Decimal
    open_tokens: int
    open_cost_usd: Decimal


@dataclass(frozen=True)
class JournalEntry:
    call_id: str
    dispatch_state: str
    settlement_state: str
    reserved_tokens: int
    reserved_cost_usd: Decimal
    actual_tokens: int | None
    actual_cost_usd: Decimal | None


@dataclass(frozen=True)
class Reconciliation:
    released_unsent: int
    settled_unknown: int


@dataclass(frozen=True)
class DailySpendSummary:
    """Organization daily spend aggregated from the durable call journal."""

    organization_id: uuid.UUID
    window_start: datetime
    window_end: datetime
    settled_known_cost_usd: Decimal
    settled_known_tokens: int
    settled_unknown_cost_usd: Decimal
    settled_unknown_tokens: int
    open_reserved_cost_usd: Decimal
    open_reserved_tokens: int
    known_calls: int
    unknown_calls: int
    open_calls: int
    released_unsent_calls: int

    @property
    def unsettled_and_unknown_cost_usd(self) -> Decimal:
        return self.settled_unknown_cost_usd + self.open_reserved_cost_usd

    @property
    def total_counted_cost_usd(self) -> Decimal:
        return (
            self.settled_known_cost_usd
            + self.settled_unknown_cost_usd
            + self.open_reserved_cost_usd
        )

    @property
    def total_counted_tokens(self) -> int:
        return (
            self.settled_known_tokens
            + self.settled_unknown_tokens
            + self.open_reserved_tokens
        )

    def as_snapshot(self) -> DailySpendSnapshot:
        return DailySpendSnapshot(
            known_cost_usd=self.settled_known_cost_usd,
            unknown_cost_usd=self.settled_unknown_cost_usd,
            open_cost_usd=self.open_reserved_cost_usd,
        )


@dataclass(frozen=True)
class RunSpendSummary:
    """Per-owner spend summary within a tenant's journal window."""

    owner_kind: str
    owner_id: str
    settled_known_cost_usd: Decimal
    settled_unknown_cost_usd: Decimal
    open_reserved_cost_usd: Decimal
    settled_known_tokens: int
    settled_unknown_tokens: int
    open_reserved_tokens: int
    call_count: int
    unknown_call_count: int
    open_call_count: int
    last_call_at: datetime

    @property
    def total_counted_cost_usd(self) -> Decimal:
        return (
            self.settled_known_cost_usd
            + self.settled_unknown_cost_usd
            + self.open_reserved_cost_usd
        )

    @property
    def total_counted_tokens(self) -> int:
        return (
            self.settled_known_tokens
            + self.settled_unknown_tokens
            + self.open_reserved_tokens
        )


def utc_day_bounds(now: datetime | None = None) -> tuple[datetime, datetime]:
    """Return half-open UTC calendar day bounds ``[start, end)`` for ``now``."""
    current = require_utc(now)
    start = current.replace(hour=0, minute=0, second=0, microsecond=0)
    return start, start + timedelta(days=1)


async def get_org_daily_spend(
    session: AsyncSession,
    organization_id: uuid.UUID | str | None,
    *,
    now: datetime | None = None,
) -> DailySpendSummary:
    """Compute an organization's UTC-day spend from ``model_call_reservations``.

    Unknown (``settled_unknown``) and in-flight (``open``) calls contribute
    their reserved upper bound, never zero. ``released_unsent`` calls provably
    never left the process and contribute zero.
    """
    org = normalize_organization_id(organization_id)
    window_start, window_end = utc_day_bounds(now)
    rows = await session.execute(
        select(
            ModelCallReservation.settlement_state,
            func.count(ModelCallReservation.id),
            func.coalesce(func.sum(ModelCallReservation.reserved_tokens), 0),
            func.coalesce(func.sum(ModelCallReservation.reserved_cost_usd), 0),
            func.coalesce(func.sum(ModelCallReservation.actual_tokens), 0),
            func.coalesce(func.sum(ModelCallReservation.actual_cost_usd), 0),
        )
        .where(
            ModelCallReservation.organization_id == org,
            ModelCallReservation.created_at >= window_start,
            ModelCallReservation.created_at < window_end,
        )
        .group_by(ModelCallReservation.settlement_state)
    )
    by_state = {r[0]: r[1:] for r in rows}
    zero = (0, 0, Decimal(0), 0, Decimal(0))
    known = by_state.get("settled_known", zero)
    unknown = by_state.get("settled_unknown", zero)
    open_ = by_state.get(_OPEN, zero)
    released = by_state.get("released_unsent", zero)
    return DailySpendSummary(
        organization_id=org,
        window_start=window_start,
        window_end=window_end,
        settled_known_cost_usd=Decimal(str(known[4] or 0)),
        settled_known_tokens=int(known[3] or 0),
        settled_unknown_cost_usd=Decimal(str(unknown[2] or 0)),
        settled_unknown_tokens=int(unknown[1] or 0),
        open_reserved_cost_usd=Decimal(str(open_[2] or 0)),
        open_reserved_tokens=int(open_[1] or 0),
        known_calls=int(known[0] or 0),
        unknown_calls=int(unknown[0] or 0),
        open_calls=int(open_[0] or 0),
        released_unsent_calls=int(released[0] or 0),
    )


async def list_org_run_spend_breakdown(
    session: AsyncSession,
    organization_id: uuid.UUID | str | None,
    *,
    window_start: datetime | None = None,
    window_end: datetime | None = None,
    limit: int = 50,
) -> list[RunSpendSummary]:
    """Return per-owner cost breakdown for one organization ordered by recency."""
    org = normalize_organization_id(organization_id)
    conditions: list[ColumnElement[bool]] = [
        ModelCallReservation.organization_id == org,
        ModelCallReservation.settlement_state != "released_unsent",
    ]
    if window_start is not None:
        conditions.append(ModelCallReservation.created_at >= window_start)
    if window_end is not None:
        conditions.append(ModelCallReservation.created_at < window_end)

    state = ModelCallReservation.settlement_state
    known_cost = func.coalesce(
        func.sum(
            case(
                (state == "settled_known", ModelCallReservation.actual_cost_usd),
                else_=0,
            )
        ),
        0,
    )
    unknown_cost = func.coalesce(
        func.sum(
            case(
                (state == "settled_unknown", ModelCallReservation.reserved_cost_usd),
                else_=0,
            )
        ),
        0,
    )
    open_cost = func.coalesce(
        func.sum(
            case(
                (state == _OPEN, ModelCallReservation.reserved_cost_usd),
                else_=0,
            )
        ),
        0,
    )
    known_tokens = func.coalesce(
        func.sum(
            case(
                (state == "settled_known", ModelCallReservation.actual_tokens),
                else_=0,
            )
        ),
        0,
    )
    unknown_tokens = func.coalesce(
        func.sum(
            case(
                (state == "settled_unknown", ModelCallReservation.reserved_tokens),
                else_=0,
            )
        ),
        0,
    )
    open_tokens = func.coalesce(
        func.sum(
            case(
                (state == _OPEN, ModelCallReservation.reserved_tokens),
                else_=0,
            )
        ),
        0,
    )
    unknown_calls = func.coalesce(
        func.sum(case((state == "settled_unknown", 1), else_=0)),
        0,
    )
    open_calls = func.coalesce(
        func.sum(case((state == _OPEN, 1), else_=0)),
        0,
    )
    last_call = func.max(ModelCallReservation.created_at).label("last_call_at")

    rows = (
        await session.execute(
            select(
                ModelCallReservation.owner_kind,
                ModelCallReservation.owner_id,
                known_cost,
                unknown_cost,
                open_cost,
                known_tokens,
                unknown_tokens,
                open_tokens,
                func.count(ModelCallReservation.id),
                unknown_calls,
                open_calls,
                last_call,
            )
            .where(*conditions)
            .group_by(ModelCallReservation.owner_kind, ModelCallReservation.owner_id)
            .order_by(last_call.desc())
            .limit(max(limit, 1))
        )
    ).all()

    results: list[RunSpendSummary] = []
    for row in rows:
        raw_ts = row[11]
        ts = (
            raw_ts
            if isinstance(raw_ts, datetime) and raw_ts.tzinfo is not None
            else raw_ts.replace(tzinfo=UTC)
            if isinstance(raw_ts, datetime)
            else datetime.now(UTC)
        )
        results.append(
            RunSpendSummary(
                owner_kind=str(row[0]),
                owner_id=str(row[1]),
                settled_known_cost_usd=Decimal(str(row[2] or 0)),
                settled_unknown_cost_usd=Decimal(str(row[3] or 0)),
                open_reserved_cost_usd=Decimal(str(row[4] or 0)),
                settled_known_tokens=int(row[5] or 0),
                settled_unknown_tokens=int(row[6] or 0),
                open_reserved_tokens=int(row[7] or 0),
                call_count=int(row[8] or 0),
                unknown_call_count=int(row[9] or 0),
                open_call_count=int(row[10] or 0),
                last_call_at=ts,
            )
        )
    return results


RunCostStatus = Literal["known", "pending", "unknown", "absent"]


@dataclass(frozen=True)
class RunCostJournalSummary:
    """Tenant-scoped lifetime cost journal summary for one owner."""

    owner_kind: str
    owner_id: str
    status: RunCostStatus
    settled_known_cost_usd: Decimal
    settled_known_tokens: int
    settled_unknown_reserved_cost_usd: Decimal
    settled_unknown_reserved_tokens: int
    open_reserved_cost_usd: Decimal
    open_reserved_tokens: int
    known_calls: int
    unknown_calls: int
    open_calls: int
    released_unsent_calls: int

    @property
    def total_calls(self) -> int:
        return (
            self.known_calls
            + self.unknown_calls
            + self.open_calls
            + self.released_unsent_calls
        )

    @property
    def total_cost_usd(self) -> Decimal | None:
        """Exact settled USD total only when every billed call settled known."""
        return self.settled_known_cost_usd if self.status == "known" else None


async def get_run_cost_journal_summary(
    session: AsyncSession,
    organization_id: uuid.UUID | str | None,
    owner_id: str,
    *,
    owner_kind: str = "research_run",
) -> RunCostJournalSummary:
    """Compute a tenant-scoped lifetime cost summary for one owner.

    Aggregates across all time (no UTC-day window) so runs spanning midnight
    reconcile identically before and after reopening. Never substitutes daily
    totals or estimated/reserved charges into ``total_cost_usd``.
    """
    if owner_kind not in OWNER_KINDS:
        raise ValueError(f"unsupported journal owner {owner_kind!r}")
    org = normalize_organization_id(organization_id)
    rows = (
        await session.execute(
            select(
                ModelCallReservation.settlement_state,
                func.count(ModelCallReservation.id),
                func.coalesce(func.sum(ModelCallReservation.reserved_tokens), 0),
                func.coalesce(func.sum(ModelCallReservation.reserved_cost_usd), 0),
                func.coalesce(func.sum(ModelCallReservation.actual_tokens), 0),
                func.coalesce(func.sum(ModelCallReservation.actual_cost_usd), 0),
            )
            .where(
                ModelCallReservation.organization_id == org,
                ModelCallReservation.owner_kind == owner_kind,
                ModelCallReservation.owner_id == owner_id,
            )
            .group_by(ModelCallReservation.settlement_state)
        )
    ).all()

    by_state = {str(r[0]): r[1:] for r in rows}
    known_states = {"settled_known", "settled_unknown", _OPEN, "released_unsent"}
    has_unrecognized_state = any(state not in known_states for state in by_state)

    zero = (0, 0, Decimal(0), 0, Decimal(0))
    known = by_state.get("settled_known", zero)
    unknown = by_state.get("settled_unknown", zero)
    open_ = by_state.get(_OPEN, zero)
    released = by_state.get("released_unsent", zero)

    known_calls = int(known[0] or 0)
    unknown_calls = int(unknown[0] or 0)
    open_calls = int(open_[0] or 0)
    released_calls = int(released[0] or 0)

    if has_unrecognized_state or unknown_calls > 0:
        status: RunCostStatus = "unknown"
    elif open_calls > 0:
        status = "pending"
    elif known_calls > 0:
        status = "known"
    else:
        status = "absent"

    return RunCostJournalSummary(
        owner_kind=owner_kind,
        owner_id=owner_id,
        status=status,
        settled_known_cost_usd=Decimal(str(known[4] or 0)),
        settled_known_tokens=int(known[3] or 0),
        settled_unknown_reserved_cost_usd=Decimal(str(unknown[2] or 0)),
        settled_unknown_reserved_tokens=int(unknown[1] or 0),
        open_reserved_cost_usd=Decimal(str(open_[2] or 0)),
        open_reserved_tokens=int(open_[1] or 0),
        known_calls=known_calls,
        unknown_calls=unknown_calls,
        open_calls=open_calls,
        released_unsent_calls=released_calls,
    )


async def reconcile_locked_owners(
    session: AsyncSession,
    *,
    organization_id: uuid.UUID | str | None,
    owner_kind: str,
    owner_ids: Sequence[str],
) -> Reconciliation:
    """Close open reservations for owners already locked ``FOR UPDATE`` in ``session``."""
    if owner_kind not in OWNER_KINDS:
        raise ValueError(f"unsupported journal owner {owner_kind!r}")
    unique_ids = [oid for oid in dict.fromkeys(owner_ids) if oid]
    if not unique_ids:
        return Reconciliation(released_unsent=0, settled_unknown=0)
    org = normalize_organization_id(organization_id)
    counts: list[int] = []
    for dispatch, state in (
        (_RESERVED, "released_unsent"),
        (_MAY_HAVE_SENT, "settled_unknown"),
    ):
        result = await session.execute(
            update(ModelCallReservation)
            .where(
                ModelCallReservation.organization_id == org,
                ModelCallReservation.owner_kind == owner_kind,
                ModelCallReservation.owner_id.in_(unique_ids),
                ModelCallReservation.settlement_state == _OPEN,
                ModelCallReservation.dispatch_state == dispatch,
            )
            .values(settlement_state=state, settled_at=func.now())
        )
        counts.append(_rowcount(result))
    return Reconciliation(released_unsent=counts[0], settled_unknown=counts[1])


class ModelCallReservationRepository:
    def __init__(
        self,
        session_factory: Callable[[], AsyncSession],
        *,
        organization_id: uuid.UUID | str | None,
        owner: JournalOwner,
        daily_limit_usd: Decimal | None = None,
        alert_tracker: DailyBudgetAlertTracker | None = None,
    ) -> None:
        if owner.kind not in OWNER_KINDS or not owner.owner_id:
            raise ValueError(f"unsupported journal owner {owner.kind!r}")
        self._factory = session_factory
        self._org = normalize_organization_id(organization_id)
        self._owner = owner
        self._daily_limit_usd = daily_limit_usd
        self._alert_tracker = alert_tracker

    @asynccontextmanager
    async def _tx(self, session: AsyncSession | None) -> AsyncIterator[AsyncSession]:
        if session is not None:
            yield session
            return
        async with tenant_session(self._factory, self._org) as own, own.begin():
            yield own

    def _scope(self) -> tuple[ColumnElement[bool], ...]:
        return (
            ModelCallReservation.organization_id == self._org,
            ModelCallReservation.owner_kind == self._owner.kind,
            ModelCallReservation.owner_id == self._owner.owner_id,
        )

    async def _lock_live(
        self, session: AsyncSession, fencing_token: int | None
    ) -> OwnerBudget:
        budget = await self._owner.lock(session, self._org)
        if not budget.live or (
            fencing_token is not None and budget.fencing_token != fencing_token
        ):
            raise OwnerLostError("owner is no longer live under this fence")
        return budget

    async def totals(self, *, session: AsyncSession | None = None) -> JournalTotals:
        async with self._tx(session) as tx:
            return await self._totals(tx)

    async def _totals(self, session: AsyncSession) -> JournalTotals:
        rows = await session.execute(
            select(
                ModelCallReservation.settlement_state,
                func.coalesce(func.sum(ModelCallReservation.reserved_tokens), 0),
                func.coalesce(func.sum(ModelCallReservation.reserved_cost_usd), 0),
                func.coalesce(func.sum(ModelCallReservation.actual_tokens), 0),
                func.coalesce(func.sum(ModelCallReservation.actual_cost_usd), 0),
            )
            .where(*self._scope())
            .group_by(ModelCallReservation.settlement_state)
        )
        by_state = {r[0]: r[1:] for r in rows}
        zero = (0, Decimal(0), 0, Decimal(0))
        known = by_state.get("settled_known", zero)
        unknown = by_state.get("settled_unknown", zero)
        open_ = by_state.get(_OPEN, zero)
        return JournalTotals(
            known_tokens=int(known[2] or 0),
            known_cost_usd=Decimal(known[3] or 0),
            uncertain_tokens=int(unknown[0]),
            uncertain_cost_usd=Decimal(unknown[1]),
            open_tokens=int(open_[0]),
            open_cost_usd=Decimal(open_[1]),
        )

    async def reserve(
        self,
        call_id: str,
        *,
        tokens: int,
        cost_usd: Decimal,
        price_digest: str,
        fencing_token: int | None = None,
        attempt_ref: str | None = None,
        session: AsyncSession | None = None,
    ) -> None:
        """Admit one call against the owner's remainder, or raise.

        Locks the owner, adds every durable reservation and settlement it already
        has, and commits the new row before returning, so a concurrent caller sees
        it. An unknown earlier charge stops all later calls: its true size is not
        known, so no remainder is.
        """
        async with self._tx(session) as tx:
            budget = await self._lock_live(tx, fencing_token)
            totals = await self._totals(tx)
            if totals.uncertain_tokens or totals.uncertain_cost_usd:
                raise BudgetExceededError(
                    BudgetDimension.COST,
                    limit=budget.max_cost_usd,
                    used=totals.known_cost_usd,
                    detail="an earlier call's spend is unknown",
                )
            used_tokens = totals.known_tokens + totals.open_tokens
            if used_tokens + tokens > budget.max_tokens:
                raise BudgetExceededError(
                    BudgetDimension.TOKENS,
                    limit=budget.max_tokens,
                    used=used_tokens,
                    requested=tokens,
                )
            used_cost = totals.known_cost_usd + totals.open_cost_usd
            if used_cost + cost_usd > budget.max_cost_usd:
                raise BudgetExceededError(
                    BudgetDimension.COST,
                    limit=budget.max_cost_usd,
                    used=used_cost,
                    requested=cost_usd,
                )
            if tx.get_bind().dialect.name == "postgresql":
                await tx.execute(
                    text("SELECT pg_advisory_xact_lock(hashtext(:key))"),
                    {"key": f"daily-spend:{self._org}"},
                )
            daily_limit = (
                self._daily_limit_usd
                if self._daily_limit_usd is not None
                else Decimal(str(settings.COST_DAILY_BUDGET_LIMIT))
            )
            daily_summary = await get_org_daily_spend(tx, self._org)
            check_daily_spend_cap(
                daily_summary.as_snapshot(),
                daily_limit_usd=daily_limit,
                requested_cost_usd=cost_usd,
            )
            tx.add(
                ModelCallReservation(
                    organization_id=self._org,
                    call_id=call_id,
                    owner_kind=self._owner.kind,
                    owner_id=self._owner.owner_id,
                    attempt_ref=attempt_ref,
                    fencing_token=fencing_token,
                    price_digest=price_digest,
                    reserved_tokens=tokens,
                    reserved_cost_usd=cost_usd,
                    dispatch_state=_RESERVED,
                    settlement_state=_OPEN,
                )
            )
            try:
                await tx.flush()
            except IntegrityError as error:
                raise DuplicateCallError(call_id) from error
            post_reserve_spend = daily_summary.total_counted_cost_usd + cost_usd
        tracker = self._alert_tracker or get_daily_budget_alert_tracker()
        tracker.maybe_emit(
            organization_id=str(self._org),
            counted_cost_usd=post_reserve_spend,
            daily_limit_usd=daily_limit,
            enabled=settings.COST_ENABLE_BUDGET_ALERTS,
        )

    async def mark_may_have_sent(
        self,
        call_id: str,
        *,
        fencing_token: int | None = None,
        session: AsyncSession | None = None,
    ) -> None:
        """Commit that the request may leave the process; raise if it must not."""
        async with self._tx(session) as tx:
            await self._lock_live(tx, fencing_token)
            moved = await tx.execute(
                update(ModelCallReservation)
                .where(
                    *self._scope(),
                    ModelCallReservation.call_id == call_id,
                    ModelCallReservation.settlement_state == _OPEN,
                    ModelCallReservation.dispatch_state == _RESERVED,
                )
                .values(dispatch_state=_MAY_HAVE_SENT)
            )
            if _rowcount(moved) != 1:
                raise OwnerLostError(f"call {call_id} is not open for dispatch")

    async def _settle(
        self,
        call_id: str,
        *,
        state: str,
        fencing_token: int | None,
        only_dispatch: str | None = None,
        actual: tuple[int, Decimal] | None = None,
        session: AsyncSession | None,
    ) -> bool:
        conditions: list[ColumnElement[bool]] = [
            *self._scope(),
            ModelCallReservation.call_id == call_id,
            ModelCallReservation.settlement_state == _OPEN,
            ModelCallReservation.fencing_token.is_not_distinct_from(fencing_token),
        ]
        if only_dispatch is not None:
            conditions.append(ModelCallReservation.dispatch_state == only_dispatch)
        values: dict[str, object] = {
            "settlement_state": state,
            "settled_at": func.now(),
        }
        if actual is not None:
            values["actual_tokens"], values["actual_cost_usd"] = actual
        async with self._tx(session) as tx:
            result = await tx.execute(
                update(ModelCallReservation).where(*conditions).values(**values)
            )
            return _rowcount(result) == 1

    async def settle_known(
        self,
        call_id: str,
        *,
        tokens: int,
        cost_usd: Decimal,
        fencing_token: int | None = None,
        session: AsyncSession | None = None,
    ) -> bool:
        """Settle once with usage the provider reported; ``False`` if not open."""
        return await self._settle(
            call_id,
            state="settled_known",
            fencing_token=fencing_token,
            actual=(tokens, cost_usd),
            session=session,
        )

    async def settle_unknown(
        self,
        call_id: str,
        *,
        fencing_token: int | None = None,
        session: AsyncSession | None = None,
    ) -> bool:
        """Settle once keeping the reserved amounts as an uncertain bound."""
        return await self._settle(
            call_id,
            state="settled_unknown",
            fencing_token=fencing_token,
            session=session,
        )

    async def release_unsent(
        self,
        call_id: str,
        *,
        fencing_token: int | None = None,
        session: AsyncSession | None = None,
    ) -> bool:
        """Release a reservation that provably never left the process."""
        return await self._settle(
            call_id,
            state="released_unsent",
            fencing_token=fencing_token,
            only_dispatch=_RESERVED,
            session=session,
        )

    async def reconcile_owner(
        self, *, session: AsyncSession | None = None
    ) -> Reconciliation:
        """Close every still-open call of an interrupted owner. Idempotent.

        Unmarked rows never left, so they release unbilled; marked rows with no
        confirmed response keep their reservation as an uncertain bound. A stale
        owner's later settlement finds the row no longer open and changes nothing.
        """
        async with self._tx(session) as tx:
            await self._owner.lock(tx, self._org)
            return await reconcile_locked_owners(
                tx,
                organization_id=self._org,
                owner_kind=self._owner.kind,
                owner_ids=(self._owner.owner_id,),
            )

    async def entry(self, call_id: str) -> JournalEntry | None:
        async with self._tx(None) as tx:
            row = (
                await tx.execute(
                    select(ModelCallReservation).where(
                        *self._scope(), ModelCallReservation.call_id == call_id
                    )
                )
            ).scalar_one_or_none()
            if row is None:
                return None
            return JournalEntry(
                call_id=row.call_id,
                dispatch_state=row.dispatch_state,
                settlement_state=row.settlement_state,
                reserved_tokens=row.reserved_tokens,
                reserved_cost_usd=row.reserved_cost_usd,
                actual_tokens=row.actual_tokens,
                actual_cost_usd=row.actual_cost_usd,
            )
