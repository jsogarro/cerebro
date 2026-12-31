"""Drains the durable run-event outbox and delivers events at least once.

``agent_run_event_outbox`` rows are written in the same transaction as the
``agent_run_events`` row they describe (``RunEventRepository.append_event``),
so an outbox row is never visible for an event that didn't durably land
first. This module is purely a *delivery* mechanism on top of that already-
durable fact — Redis pub/sub, and whatever eventually subscribes to it, is
delivery, not the source of truth. The source of truth stays
``agent_run_events``.

Delivery is at-least-once, never exactly-once: a row that fails to deliver
is retried on a later poll once its backoff window elapses, and a row whose
claim was abandoned — the relay process died between committing the claim
and finalizing the row — is reclaimed once its claim lease expires. Both
paths can hand a consumer the same event twice; that is the expected cost of
at-least-once. Consumers must dedupe on ``idempotency_key`` (derived once,
at event-append time, from the event's ``deduplication_key`` and the
destination — see ``src.core.contracts.delivery_idempotency_key``), which
stays the same across every redelivery attempt of the same event to the same
destination.
"""

import asyncio
import contextlib
import re
import uuid
from collections.abc import Awaitable, Callable, Mapping
from datetime import UTC, datetime, timedelta

from sqlalchemy import and_, func, or_, select, update
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlalchemy.sql.elements import ColumnElement
from structlog import get_logger

from src.api.services.event_publisher import EventPublisher
from src.api.websocket.run_stream import RunStreamHub, run_stream_hub
from src.core.evaluation.events import (
    ADAPTIVE_OUTCOME_DESTINATION,
    BUILTIN_OUTBOX_DESTINATIONS,
    EXPERIMENT_OUTCOME_DESTINATION,
)
from src.core.observability import outbox_dead_lettered_total, outbox_rows
from src.models.db.run_event import AgentRunEventOutbox, EventDeliveryStatus

logger = get_logger()

# The failures a handler's dependencies produce: a store or network being
# down, or the handler timeout. Anything else is a bug in the handler; it
# propagates, and the claimed row is retried once its lease expires.
_HANDLER_FAILURES = (TimeoutError, SQLAlchemyError, OSError)

_MAX_BACKOFF_SECONDS = 300
# Destination names are stored in a 100-char column and echoed into logs and
# idempotency keys, so a registered name is held to a short, lowercase token.
_DESTINATION_NAME = re.compile(r"[a-z][a-z0-9_.-]{0,63}")

OutboxHandler = Callable[[AgentRunEventOutbox], Awaitable[bool]]
DEAD_LETTER_ERROR_PREFIX = "dead-lettered after "
_DEFAULT_CLAIM_LEASE_SECONDS = 60.0
# Well under the lease: a handler still running when the lease lapses would be
# reclaimed by another relay and run twice.
_DEFAULT_HANDLER_TIMEOUT_SECONDS = 20.0


def is_outbox_row_dead_lettered(row: AgentRunEventOutbox) -> bool:
    """Return True only when a FAILED outbox row carries the persisted
    dead-letter marker.

    ``OutboxRelay`` writes ``status='failed'`` both for retryable attempts
    waiting on backoff and for permanently dead-lettered rows, and readers do
    not know the relay's configured ``max_attempts``. Both terminal paths
    (``_finalize`` and ``_dead_letter_abandoned_claims``) prefix ``last_error``
    with ``DEAD_LETTER_ERROR_PREFIX``, so that persisted marker is the sole
    authority for dead-lettered state.
    """
    return row.status == EventDeliveryStatus.FAILED.value and (
        row.last_error or ""
    ).startswith(DEAD_LETTER_ERROR_PREFIX)


def valid_destination_name(name: str) -> bool:
    return (
        name not in BUILTIN_OUTBOX_DESTINATIONS
        and _DESTINATION_NAME.fullmatch(name) is not None
    )


class OutboxRelay:
    """Polls ``agent_run_event_outbox`` and delivers claimable rows.

    The main and long-handler relays have disjoint destinations. Each claim
    rechecks eligibility in the UPDATE and each finalization checks ownership.

    A claim is a *lease*, not a permanent assignment: a row left ``in_flight``
    by a relay that died mid-batch becomes claimable again once
    ``claim_lease_seconds`` have passed since ``claimed_at``, by this instance
    or by any other one sharing the database. Without that, an abandoned claim
    would never be delivered by anything, silently — the one failure mode a
    transactional outbox exists to rule out. The lease must be longer than a
    healthy delivery attempt takes, or a live relay's own rows get reclaimed
    underneath it; that costs a duplicate delivery, not correctness, since
    consumers dedupe on ``idempotency_key``.

    ``max_attempts`` bounds a row's total claims (ordinary failures and
    lease-expiry reclaims both count): once a row's ``attempts`` reaches it,
    ``_claim_batch`` never claims it again and ``_finalize`` marks it
    dead-lettered. A dead-lettered row is still ``status=failed`` — there is
    no separate dead-letter status or table — distinguished only by
    ``last_error`` naming it permanently dropped and by never again matching
    the claim query. Without this bound, a permanently undeliverable row
    (e.g. a destination that never comes back) retried forever at the
    ``_MAX_BACKOFF_SECONDS`` ceiling, silently, with nothing to page an
    operator or say the event was given up on.
    """

    def __init__(
        self,
        *,
        session_factory: async_sessionmaker[AsyncSession],
        event_publisher: EventPublisher,
        worker_id: str | None = None,
        poll_interval_seconds: float = 1.0,
        batch_size: int = 50,
        max_attempts: int = 10,
        claim_lease_seconds: float = _DEFAULT_CLAIM_LEASE_SECONDS,
        stream_hub: RunStreamHub | None = None,
        handlers: Mapping[str, OutboxHandler] | None = None,
        destinations: frozenset[str] | None = None,
        excluded_destinations: frozenset[str] = frozenset(),
        handler_timeout_seconds: float = _DEFAULT_HANDLER_TIMEOUT_SECONDS,
    ) -> None:
        """``handlers`` maps extra destination names to async delivery callables.

        A handler returns ``True`` once the row is handled; ``False`` or any
        exception counts as a failed attempt and takes the ordinary backoff and
        dead-letter path, so a broken handler can only ever delay its own rows.
        """
        for name in handlers or {}:
            if not valid_destination_name(name):
                raise ValueError(f"invalid outbox destination name {name!r}")
        if destinations and destinations & excluded_destinations:
            raise ValueError("included and excluded destinations overlap")
        if handlers and handler_timeout_seconds >= claim_lease_seconds:
            raise ValueError("handler timeout must be shorter than the claim lease")
        self.handlers = dict(handlers or {})
        self.destinations = destinations
        self.excluded_destinations = excluded_destinations
        self.handler_timeout_seconds = handler_timeout_seconds
        self._handler_errors: dict[tuple[int, int], str] = {}
        self.session_factory = session_factory
        self.event_publisher = event_publisher
        self.stream_hub = stream_hub if stream_hub is not None else run_stream_hub
        self.worker_id = worker_id or f"outbox-relay-{uuid.uuid4().hex[:8]}"
        self.poll_interval_seconds = poll_interval_seconds
        self.batch_size = batch_size
        self.max_attempts = max_attempts
        self.claim_lease_seconds = claim_lease_seconds
        self._task: asyncio.Task[None] | None = None
        self._stopped = asyncio.Event()

    def start(self) -> None:
        """Start the background polling loop. Idempotent."""
        if self._task is not None and not self._task.done():
            return
        self._stopped.clear()
        self._task = asyncio.create_task(self._run_forever())

    async def stop(self) -> None:
        """Stop the polling loop and wait for any in-flight iteration."""
        self._stopped.set()
        task = self._task
        self._task = None
        if task is not None:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

    async def _run_forever(self) -> None:
        while not self._stopped.is_set():
            try:
                delivered = await self.run_once()
                if delivered == 0:
                    await asyncio.sleep(self.poll_interval_seconds)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("outbox_relay_iteration_failed", error=str(exc))
                await asyncio.sleep(self.poll_interval_seconds)

    async def run_once(self) -> int:
        """Claim and attempt delivery of one batch. Returns count delivered."""
        async with self.session_factory() as session:
            rows = await self._claim_batch(session)
            await self._dead_letter_abandoned_claims(session)
            await self._export_backlog(session)
            await session.commit()

        # Built-in destinations go first and serially; custom handlers run
        # concurrently, each bounded by the handler timeout, with adaptive
        # outcome recording placed after sibling handlers (e.g. evaluation) so
        # a succeeded run can read its committed evaluation row in one pass.
        core = [r for r in rows if r.destination not in self.handlers]
        custom = [r for r in rows if r.destination in self.handlers]
        post_destinations = frozenset(
            {ADAPTIVE_OUTCOME_DESTINATION, EXPERIMENT_OUTCOME_DESTINATION}
        )
        primary_custom = [r for r in custom if r.destination not in post_destinations]
        post_custom = [r for r in custom if r.destination in post_destinations]
        delivered = 0
        for row in core:
            delivered += await self._deliver_and_finalize(row)
        if primary_custom:
            delivered += sum(
                await asyncio.gather(
                    *(self._deliver_and_finalize(r) for r in primary_custom)
                )
            )
        if post_custom:
            delivered += sum(
                await asyncio.gather(
                    *(self._deliver_and_finalize(r) for r in post_custom)
                )
            )
        self._notify_stream_subscribers(rows)
        return delivered

    async def _deliver_and_finalize(self, row: AgentRunEventOutbox) -> int:
        ok = await self._deliver(row)
        async with self.session_factory() as session:
            await self._finalize(session, row, delivered=ok)
            await session.commit()
        return int(ok)

    async def _export_backlog(self, session: AsyncSession) -> None:
        """Publish row counts by delivery status; pending and failed are the backlog."""
        counts = dict(
            (
                await session.execute(
                    select(AgentRunEventOutbox.status, func.count()).group_by(
                        AgentRunEventOutbox.status
                    )
                )
            ).all()
        )
        for status in EventDeliveryStatus:
            outbox_rows.labels(status=status.value).set(counts.get(status.value, 0))

    def _notify_stream_subscribers(self, rows: list[AgentRunEventOutbox]) -> None:
        """Wake local stream subscribers for every run this batch touched.

        Deliberately independent of whether a row's own delivery succeeded:
        the event is already durable in ``agent_run_events``, and subscribers
        re-read it from there rather than from anything this relay hands them.
        Rows with no organization are skipped — an unattributable row has no
        tenant to notify, and guessing one would be the leak this notification
        scheme exists to avoid.
        """
        notified: set[tuple[str, str]] = set()
        for row in rows:
            if row.organization_id is None:
                continue
            key = (str(row.organization_id), row.run_id)
            if key in notified:
                continue
            notified.add(key)
            self.stream_hub.notify(
                organization_id=row.organization_id, run_id=row.run_id
            )

    def _destination_filters(self) -> list[ColumnElement[bool]]:
        filters: list[ColumnElement[bool]] = []
        if self.destinations is not None:
            filters.append(AgentRunEventOutbox.destination.in_(self.destinations))
        if self.excluded_destinations:
            filters.append(
                AgentRunEventOutbox.destination.not_in(self.excluded_destinations)
            )
        return filters

    async def _claim_batch(self, session: AsyncSession) -> list[AgentRunEventOutbox]:
        """Atomically move claimable rows to ``in_flight`` and return them.

        A row is claimable when it is ``pending`` or previously ``failed``
        and its backoff window (``available_at``) has elapsed, or when it is
        ``in_flight`` under an expired claim lease — an abandoned claim from a
        relay that died before finalizing it — **and**, in either case, it has
        not already exhausted ``max_attempts`` (see ``_finalize``'s
        dead-letter path). ``attempts`` is incremented as part of the same
        claim, so a row's attempt count always reflects delivery attempts
        actually made, not attempts merely scheduled, and a reclaimed row's
        backoff keeps growing rather than restarting.

        An ``in_flight`` row with no ``claimed_at`` is treated as expired:
        this relay always stamps ``claimed_at`` in the same statement that
        sets ``in_flight``, so such a row can only come from outside this
        code path, and leaving it unclaimable would reopen the very hole the
        lease closes.
        """
        now = datetime.now(UTC)
        lease_expires_before = now - timedelta(seconds=self.claim_lease_seconds)
        claimable = and_(
            *self._destination_filters(),
            # A row that has already used up its allotted attempts is
            # dead-lettered by ``_finalize`` (see there) and must never be
            # claimed again, whether it is sitting ``failed`` or was abandoned
            # ``in_flight`` by a dead relay — either way, more attempts than
            # ``max_attempts`` is the one thing this bound exists to prevent.
            AgentRunEventOutbox.attempts < self.max_attempts,
            or_(
                and_(
                    AgentRunEventOutbox.status.in_(
                        (
                            EventDeliveryStatus.PENDING.value,
                            EventDeliveryStatus.FAILED.value,
                        )
                    ),
                    AgentRunEventOutbox.available_at <= now,
                ),
                and_(
                    AgentRunEventOutbox.status == EventDeliveryStatus.IN_FLIGHT.value,
                    or_(
                        AgentRunEventOutbox.claimed_at.is_(None),
                        AgentRunEventOutbox.claimed_at <= lease_expires_before,
                    ),
                ),
            ),
        )
        select_stmt = (
            select(AgentRunEventOutbox.id)
            .where(claimable)
            .order_by(AgentRunEventOutbox.id)
            .limit(self.batch_size)
        )
        ids = [row[0] for row in (await session.execute(select_stmt)).all()]
        if not ids:
            return []
        # Re-check claimability inside the UPDATE so a row another relay
        # claimed between the select and here is not stolen from it: only the
        # rows this statement actually transitions come back from RETURNING.
        claim_stmt = (
            update(AgentRunEventOutbox)
            .where(AgentRunEventOutbox.id.in_(ids), claimable)
            .values(
                status=EventDeliveryStatus.IN_FLIGHT.value,
                claimed_at=now,
                claimed_by=self.worker_id,
                attempts=AgentRunEventOutbox.attempts + 1,
            )
            .returning(AgentRunEventOutbox)
        )
        result = await session.execute(claim_stmt)
        return list(result.scalars().all())

    async def _deliver(self, row: AgentRunEventOutbox) -> bool:
        if row.destination == "redis":
            # ``row.payload`` is the full stored ``RunEvent`` envelope
            # (``RunEventRepository.append_event`` dumps it verbatim), so
            # ``event_id``/``sequence`` are already present here — no join,
            # no recomputation. ``row.idempotency_key`` is the same value a
            # consumer must dedupe redeliveries on; it is a column on this
            # row, not derived again, so it is guaranteed to match what the
            # transactional outbox actually recorded.
            envelope = row.payload or {}
            return await self.event_publisher.publish_run_event(
                run_id=row.run_id,
                event_type=envelope.get("event_type", ""),
                payload=envelope.get("payload", {}),
                occurred_at=envelope.get("occurred_at"),
                event_id=row.event_id,
                sequence=int(envelope.get("sequence", 0)),
                idempotency_key=row.idempotency_key,
            )
        if row.destination == "websocket":
            # Tenant-scoped by construction: the wakeup is keyed by the row's
            # own organization, and carries no payload. Subscribers re-read
            # the event through their own organization-filtered query, so a
            # notification can never deliver another tenant's data. A row with
            # no organization is unattributable and is left to retry.
            if row.organization_id is None:
                return False
            self.stream_hub.notify(
                organization_id=row.organization_id, run_id=row.run_id
            )
            return True
        handler = self.handlers.get(row.destination)
        if handler is not None:
            try:
                return await asyncio.wait_for(
                    handler(row), timeout=self.handler_timeout_seconds
                )
            except _HANDLER_FAILURES as exc:
                # Class name only: the message may carry payload or credentials.
                self._handler_errors[row.id, row.attempts] = type(exc).__name__
                logger.warning(
                    "outbox_relay_handler_failed",
                    destination=row.destination,
                    event_id=row.event_id,
                    exception_class=type(exc).__name__,
                )
                return False
        logger.warning(
            "outbox_relay_unknown_destination",
            destination=row.destination,
            event_id=row.event_id,
        )
        return False

    async def _dead_letter_abandoned_claims(
        self, session: AsyncSession
    ) -> list[AgentRunEventOutbox]:
        """Dead-letter an ``in_flight`` row whose claim was abandoned exactly
        at ``max_attempts``.

        ``_claim_batch``'s ``attempts < max_attempts`` bound (see there)
        exists to stop a dead-lettered row from being claimed again — but it
        has a gap at the boundary: a relay that claims the attempt that
        *reaches* ``max_attempts`` and then dies before ``_finalize`` records
        an outcome leaves a row ``in_flight`` with ``attempts ==
        max_attempts``. That row now matches neither claim branch in
        ``_claim_batch`` — not the pending/failed branch (wrong status), not
        the lease-expiry reclaim branch (``attempts < max_attempts`` excludes
        it) — so without this sweep it is never delivered, never retried, and
        never dead-lettered: exactly the silent-abandonment failure mode the
        lease reclaim exists to rule out, reintroduced at the ceiling.

        This makes no delivery attempt of its own — the row's attempt budget
        is already spent, and claiming it again to retry would exceed
        ``max_attempts`` — it only turns an abandoned, unrecorded outcome
        into the same observable ``status=failed`` dead-letter shape
        ``_finalize`` already produces on the ordinary path, including the
        same ``outbox_relay_dead_lettered`` log signal.
        """
        now = datetime.now(UTC)
        lease_expires_before = now - timedelta(seconds=self.claim_lease_seconds)
        abandoned_at_ceiling = and_(
            *self._destination_filters(),
            AgentRunEventOutbox.status == EventDeliveryStatus.IN_FLIGHT.value,
            AgentRunEventOutbox.attempts >= self.max_attempts,
            or_(
                AgentRunEventOutbox.claimed_at.is_(None),
                AgentRunEventOutbox.claimed_at <= lease_expires_before,
            ),
        )
        rows = list(
            (
                await session.execute(
                    select(AgentRunEventOutbox).where(abandoned_at_ceiling)
                )
            )
            .scalars()
            .all()
        )
        for row in rows:
            last_error = self._dead_letter_message(
                attempts=row.attempts,
                error="claim abandoned by a relay that died before recording an outcome",
            )
            # Re-check claimability in the UPDATE's WHERE, same as
            # ``_claim_batch``: a row another relay already dead-lettered
            # between the SELECT and here is left alone rather than
            # overwritten.
            await session.execute(
                update(AgentRunEventOutbox)
                .where(AgentRunEventOutbox.id == row.id, abandoned_at_ceiling)
                .values(status=EventDeliveryStatus.FAILED.value, last_error=last_error)
            )
            outbox_dead_lettered_total.inc()
            logger.error(
                "outbox_relay_dead_lettered",
                event_id=row.event_id,
                run_id=row.run_id,
                destination=row.destination,
                attempts=row.attempts,
                max_attempts=self.max_attempts,
            )
        return rows

    def _dead_letter_message(self, *, attempts: int, error: str) -> str:
        return (
            f"{DEAD_LETTER_ERROR_PREFIX}{attempts} attempts "
            f"(max_attempts={self.max_attempts}): {error}"
        )

    def _delivery_error(self, row: AgentRunEventOutbox, raised: str | None) -> str:
        if row.destination == "redis":
            return "redis publish unavailable or failed"
        if row.destination == "websocket":
            return "stream row has no organization to notify"
        if row.destination in self.handlers:
            return (
                f"handler raised {raised}"
                if raised
                else f"handler for {row.destination!r} reported failure"
            )
        return f"unknown destination {row.destination!r}"

    async def _finalize(
        self, session: AsyncSession, row: AgentRunEventOutbox, *, delivered: bool
    ) -> None:
        now = datetime.now(UTC)
        raised = self._handler_errors.pop((row.id, row.attempts), None)
        dead_letter = not delivered and row.attempts >= self.max_attempts
        statement = update(AgentRunEventOutbox).where(
            AgentRunEventOutbox.id == row.id,
            AgentRunEventOutbox.claimed_by == self.worker_id,
            AgentRunEventOutbox.attempts == row.attempts,
            AgentRunEventOutbox.status == EventDeliveryStatus.IN_FLIGHT.value,
        )
        if delivered:
            statement = statement.values(
                status=EventDeliveryStatus.DELIVERED.value, delivered_at=now
            )
        else:
            error = self._delivery_error(row, raised)
            if dead_letter:
                error = self._dead_letter_message(attempts=row.attempts, error=error)
            else:
                delay = min(2**row.attempts, _MAX_BACKOFF_SECONDS)
                statement = statement.values(
                    available_at=now + timedelta(seconds=delay)
                )
            statement = statement.values(
                status=EventDeliveryStatus.FAILED.value, last_error=error
            )

        updated = await session.execute(statement.returning(AgentRunEventOutbox.id))
        if updated.scalar_one_or_none() is None:
            logger.warning(
                "outbox_relay_finalize_lost_claim",
                event_id=row.event_id,
                destination=row.destination,
            )
            return
        if dead_letter:
            outbox_dead_lettered_total.inc()
            logger.error(
                "outbox_relay_dead_lettered",
                event_id=row.event_id,
                run_id=row.run_id,
                destination=row.destination,
                attempts=row.attempts,
                max_attempts=self.max_attempts,
            )


def build_outbox_relays(
    *,
    session_factory: async_sessionmaker[AsyncSession],
    event_publisher: EventPublisher,
    handlers: Mapping[str, OutboxHandler],
    long_handlers: Mapping[str, OutboxHandler],
    handler_timeout_seconds: float,
    poll_interval_seconds: float = 1.0,
    long_claim_lease_seconds: float = 300.0,
    long_handler_timeout_seconds: float = 240.0,
) -> tuple[OutboxRelay, ...]:
    if handlers.keys() & long_handlers.keys():
        raise ValueError("main and long handler destinations overlap")
    long_names = frozenset(long_handlers)
    main = OutboxRelay(
        session_factory=session_factory,
        event_publisher=event_publisher,
        handlers=handlers,
        excluded_destinations=long_names,
        handler_timeout_seconds=handler_timeout_seconds,
        poll_interval_seconds=poll_interval_seconds,
    )
    if not long_handlers:
        return (main,)
    long = OutboxRelay(
        session_factory=session_factory,
        event_publisher=event_publisher,
        handlers=long_handlers,
        destinations=long_names,
        batch_size=1,
        claim_lease_seconds=long_claim_lease_seconds,
        handler_timeout_seconds=long_handler_timeout_seconds,
        poll_interval_seconds=poll_interval_seconds,
    )
    return main, long


__all__ = [
    "DEAD_LETTER_ERROR_PREFIX",
    "OutboxRelay",
    "build_outbox_relays",
    "is_outbox_row_dead_lettered",
    "valid_destination_name",
]
