"""Enforcement of an ``ExecutionBudget``'s cost, token and tool ceilings.

One :class:`BudgetLedger` is created per run and travels with every task of
that run (``BUDGET_LEDGER_CONTEXT_KEY``), so retries and workflow re-entries
draw on the same budget rather than starting a fresh one.

Policy, stated once:

* Before a research model call the ledger *reserves* ``UTF-8 prompt bytes + max_tokens``.
  A call that cannot fit is refused; it is never shrunk or moved to a cheaper
  model to make it fit.
* After the call the reservation is replaced by the provider's reported
  usage.
* Unknown usage is never counted as zero. A successful response reporting no
  tokens is charged its reservation, and because its cost cannot be bounded
  the ledger then fails closed on cost: no further call is admitted.
* Cost is only as good as the provider's own ``cost_estimate``. Before a call
  the ledger holds the larger of the provider-priced estimate for that call
  (reservation tokens at the model's rate) and the largest single-call cost
  seen so far, for every call in flight. When the provider cannot price a
  call the estimate is zero, so the first such calls can overshoot
  ``max_cost_usd``; the overshoot is recorded and ends the run.
* A failed provider response is taken to be unbilled; a call that errors or is
  cancelled with no response is unknown and charged its reservation.
"""

from __future__ import annotations

import threading
import uuid
from collections import Counter, OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal
from enum import StrEnum
from typing import Any

from structlog import get_logger

from src.core.contracts import ExecutionBudget

logger = get_logger()

BUDGET_LEDGER_CONTEXT_KEY = "budget_ledger"

# Tool name -> budget class; class -> setting name on Settings.
# Decided by tool name here so no caller can move a tool to another counter.
TOOL_BUDGET_CLASSES: Mapping[str, str] = {
    "source.fetch": "source_fetch",
    "citation.resolve_doi": "doi_lookup",
}
TOOL_CLASS_LIMIT_SETTINGS: Mapping[str, str] = {
    "source_fetch": "SOURCE_FETCH_MAX_PER_RUN",
    "doi_lookup": "DOI_LOOKUPS_PER_RUN",
}

# The smallest generation cap any worker call requests; a plan whose token
# ceiling cannot hold one call per worker cannot complete.
MIN_WORKER_CALL_TOKENS = 2000

_CHARS_PER_TOKEN = 3  # deliberately below the usual ~4 so the estimate runs high
DAILY_BUDGET_ALERT_THRESHOLD_RATIO = Decimal("0.80")


class BudgetDimension(StrEnum):
    COST = "cost"
    DAILY_COST = "daily_cost"
    TOKENS = "tokens"
    TOOL_INVOCATIONS = "tool_invocations"


class BudgetExceededError(RuntimeError):
    """A ceiling would be, or was, exceeded. Terminal: never retried."""

    code = "BUDGET_EXCEEDED"

    def __init__(
        self,
        dimension: BudgetDimension,
        *,
        limit: Decimal | int,
        used: Decimal | int,
        requested: Decimal | int = 0,
        detail: str = "",
    ) -> None:
        self.dimension = dimension
        self.limit = limit
        self.used = used
        self.requested = requested
        message = (
            f"budget exceeded: {dimension.value} limit={limit} used={used} "
            f"requested={requested}"
        )
        super().__init__(f"{message} ({detail})" if detail else message)

    def as_payload(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "dimension": self.dimension.value,
            "limit": str(self.limit),
            "used": str(self.used),
            "requested": str(self.requested),
        }


class DailySpendCapExceededError(BudgetExceededError):
    """An organization's daily spend cap would be, or was, exceeded."""

    code = "DAILY_SPEND_CAP_EXCEEDED"

    def __init__(
        self,
        *,
        limit: Decimal,
        used: Decimal,
        requested: Decimal = Decimal(0),
        detail: str = "",
    ) -> None:
        super().__init__(
            BudgetDimension.DAILY_COST,
            limit=limit,
            used=used,
            requested=requested,
            detail=detail,
        )


@dataclass(frozen=True)
class DailySpendSnapshot:
    """Organization daily spend components; unknown and open spend never count as zero."""

    known_cost_usd: Decimal = Decimal(0)
    unknown_cost_usd: Decimal = Decimal(0)
    open_cost_usd: Decimal = Decimal(0)

    @property
    def unsettled_cost_usd(self) -> Decimal:
        return self.unknown_cost_usd + self.open_cost_usd

    @property
    def counted_cost_usd(self) -> Decimal:
        return self.known_cost_usd + self.unknown_cost_usd + self.open_cost_usd


def check_daily_spend_cap(
    snapshot: DailySpendSnapshot,
    *,
    daily_limit_usd: Decimal,
    requested_cost_usd: Decimal = Decimal(0),
) -> None:
    """Refuse admission or reservation when counted daily spend would exceed the cap."""
    counted = snapshot.counted_cost_usd
    if daily_limit_usd <= 0 or counted >= daily_limit_usd:
        raise DailySpendCapExceededError(
            limit=daily_limit_usd,
            used=counted,
            requested=requested_cost_usd,
            detail="organization daily spend cap reached",
        )
    if requested_cost_usd > 0 and counted + requested_cost_usd > daily_limit_usd:
        raise DailySpendCapExceededError(
            limit=daily_limit_usd,
            used=counted,
            requested=requested_cost_usd,
            detail="reservation would exceed organization daily spend cap",
        )


def require_utc(now: datetime | None = None) -> datetime:
    """Return a UTC-aware datetime; reject naive caller timestamps."""
    if now is None:
        return datetime.now(UTC)
    if now.tzinfo is None or now.utcoffset() is None:
        raise ValueError("now must be timezone-aware")
    return now.astimezone(UTC)


@dataclass(frozen=True)
class DailyBudgetAlert:
    """Structured alert emitted once per organization and UTC day at threshold."""

    organization_id: str
    day: str
    counted_cost_usd: Decimal
    daily_limit_usd: Decimal
    threshold_ratio: Decimal
    emitted_at: datetime


class DailyBudgetAlertTracker:
    """Emit at most one daily budget threshold alert per (organization_id, utc_day)."""

    def __init__(
        self,
        *,
        threshold_ratio: Decimal = DAILY_BUDGET_ALERT_THRESHOLD_RATIO,
        sink: Callable[[DailyBudgetAlert], None] | None = None,
        max_entries: int = 10_000,
    ) -> None:
        self.threshold_ratio = threshold_ratio
        self._sink = sink
        self._max_entries = max(max_entries, 1)
        self._lock = threading.Lock()
        self._emitted_keys: OrderedDict[tuple[str, str], None] = OrderedDict()
        self._last_pruned_day: str | None = None

    def maybe_emit(
        self,
        *,
        organization_id: str,
        counted_cost_usd: Decimal,
        daily_limit_usd: Decimal,
        enabled: bool,
        now: datetime | None = None,
    ) -> DailyBudgetAlert | None:
        if not enabled or daily_limit_usd <= 0:
            return None
        threshold_usd = daily_limit_usd * self.threshold_ratio
        if counted_cost_usd < threshold_usd:
            return None
        timestamp = require_utc(now)
        day_key = timestamp.date().isoformat()
        dedup_key = (str(organization_id), day_key)
        with self._lock:
            if dedup_key in self._emitted_keys:
                return None
            if self._last_pruned_day != day_key:
                for stale_key in [
                    key for key in self._emitted_keys if key[1] != day_key
                ]:
                    self._emitted_keys.pop(stale_key, None)
                self._last_pruned_day = day_key
            while len(self._emitted_keys) >= self._max_entries:
                self._emitted_keys.popitem(last=False)
            self._emitted_keys[dedup_key] = None

        alert = DailyBudgetAlert(
            organization_id=str(organization_id),
            day=day_key,
            counted_cost_usd=counted_cost_usd,
            daily_limit_usd=daily_limit_usd,
            threshold_ratio=self.threshold_ratio,
            emitted_at=timestamp,
        )
        logger.warning(
            "daily_budget_threshold_alert",
            organization_id=alert.organization_id,
            day=alert.day,
            counted_cost_usd=str(alert.counted_cost_usd),
            daily_limit_usd=str(alert.daily_limit_usd),
            threshold_ratio=str(alert.threshold_ratio),
        )
        if self._sink is not None:
            try:
                self._sink(alert)
            except Exception:
                logger.exception(
                    "daily_budget_alert_sink_failed",
                    organization_id=alert.organization_id,
                    day=alert.day,
                )
        return alert

    def was_emitted(self, organization_id: str, day: str) -> bool:
        with self._lock:
            return (str(organization_id), day) in self._emitted_keys

    def reset(self) -> None:
        with self._lock:
            self._emitted_keys.clear()
            self._last_pruned_day = None


_DEFAULT_DAILY_BUDGET_ALERT_TRACKER = DailyBudgetAlertTracker()


def get_daily_budget_alert_tracker() -> DailyBudgetAlertTracker:
    return _DEFAULT_DAILY_BUDGET_ALERT_TRACKER


@dataclass(frozen=True)
class CallReservation:
    tokens: int
    cost: Decimal = Decimal(0)
    call_id: str = field(default_factory=lambda: uuid.uuid4().hex)


@dataclass(frozen=True)
class ReportedUsage:
    """Usage as the provider reported it. Unknown usage is ``None``, not zero."""

    total_tokens: int
    cost_usd: Decimal


def _is_well_formed(usage: ReportedUsage) -> bool:
    return (
        usage.total_tokens >= 0 and usage.cost_usd.is_finite() and usage.cost_usd >= 0
    )


def estimate_prompt_tokens(prompt: str) -> int:
    """Approximate tokens for prompt sizing and reporting. Reservations use UTF-8 bytes."""
    return len(prompt) // _CHARS_PER_TOKEN + 1


class BudgetLedger:
    """Counts spend against one budget. Methods never await, so each is atomic."""

    def __init__(
        self,
        budget: ExecutionBudget,
        *,
        daily_limit_usd: Decimal | None = None,
        initial_daily_spend: DailySpendSnapshot | None = None,
        organization_id: str | None = None,
        alert_tracker: DailyBudgetAlertTracker | None = None,
        tool_class_limits: Mapping[str, int] | None = None,
    ) -> None:
        self._max_cost = budget.max_cost_usd
        self._max_tokens = budget.max_total_tokens
        self._max_tools = budget.max_tool_invocations
        self._daily_limit_usd = daily_limit_usd
        self._initial_daily_spend = initial_daily_spend or DailySpendSnapshot()
        self._organization_id = organization_id
        self._alert_tracker = alert_tracker
        self.tokens_used = 0
        self.cost_used = Decimal(0)
        self.tool_invocations = 0
        self.unknown_usage_calls = 0
        self.model_calls_by_attempt: Counter[int | None] = Counter()
        self.exceeded: BudgetExceededError | None = None
        self._reserved_tokens = 0
        self._reserved_cost = Decimal(0)
        self._unknown_reserved_cost = Decimal(0)
        self._open: set[str] = set()
        self._max_call_cost = Decimal(0)
        self._cost_unverified = False
        if tool_class_limits is None:
            from src.core.config import settings

            self._tool_class_limits: dict[str, int] = {
                class_name: int(getattr(settings, setting_name))
                for class_name, setting_name in TOOL_CLASS_LIMIT_SETTINGS.items()
            }
        else:
            self._tool_class_limits = {
                class_name: int(limit)
                for class_name, limit in tool_class_limits.items()
            }
        self.tool_class_counts: dict[str, int] = dict.fromkeys(
            self._tool_class_limits, 0
        )

    @property
    def unknown_cost_usd(self) -> Decimal:
        return self._unknown_reserved_cost

    @property
    def daily_counted_cost_usd(self) -> Decimal:
        return (
            self._initial_daily_spend.counted_cost_usd
            + self.cost_used
            + self._unknown_reserved_cost
            + self._reserved_cost
        )

    def _current_daily_snapshot(self) -> DailySpendSnapshot:
        return DailySpendSnapshot(
            known_cost_usd=self._initial_daily_spend.known_cost_usd + self.cost_used,
            unknown_cost_usd=(
                self._initial_daily_spend.unknown_cost_usd + self._unknown_reserved_cost
            ),
            open_cost_usd=self._initial_daily_spend.open_cost_usd + self._reserved_cost,
        )

    def _maybe_emit_daily_alert(self) -> None:
        if self._daily_limit_usd is None or not self._organization_id:
            return
        from src.core.config import settings

        tracker = self._alert_tracker or get_daily_budget_alert_tracker()
        tracker.maybe_emit(
            organization_id=self._organization_id,
            counted_cost_usd=self.daily_counted_cost_usd,
            daily_limit_usd=self._daily_limit_usd,
            enabled=settings.COST_ENABLE_BUDGET_ALERTS,
        )

    def usage_payload(self) -> dict[str, Any]:
        return {
            "tokens_used": self.tokens_used,
            "cost_usd": str(self.cost_used),
            "tool_invocations": self.tool_invocations,
            "unknown_usage_calls": self.unknown_usage_calls,
            "tool_classes": dict(self.tool_class_counts),
        }

    @property
    def remaining_tokens(self) -> int:
        """Unspent, unreserved token headroom left in this ledger."""
        return max(0, self._max_tokens - self.tokens_used - self._reserved_tokens)

    @property
    def max_tool_invocations(self) -> int:
        """Configured maximum tool invocations for this ledger."""
        return self._max_tools

    @property
    def remaining_tool_invocations(self) -> int:
        """Unspent tool invocations left before breaching this ledger."""
        return max(0, self._max_tools - self.tool_invocations)

    def ensure_not_exceeded(self) -> None:
        if self.exceeded is not None:
            raise self.exceeded

    def reserve_call(
        self, estimated_tokens: int, estimated_cost: Decimal = Decimal(0)
    ) -> CallReservation:
        """Admit one model call or raise; the reservation must be settled."""
        self.ensure_not_exceeded()
        if self._cost_unverified:
            raise self._exceeded(
                BudgetDimension.COST,
                limit=self._max_cost,
                used=self.cost_used,
                detail="an earlier call reported no usage, so spend is unbounded",
            )
        held = self._reserved_tokens + estimated_tokens
        if self.tokens_used + held > self._max_tokens:
            raise self._exceeded(
                BudgetDimension.TOKENS,
                limit=self._max_tokens,
                used=self.tokens_used,
                requested=held,
            )
        call_cost = max(estimated_cost, self._max_call_cost)
        held_cost = self._reserved_cost + call_cost
        if self.cost_used + held_cost > self._max_cost:
            raise self._exceeded(
                BudgetDimension.COST,
                limit=self._max_cost,
                used=self.cost_used,
                requested=held_cost,
            )
        if self._daily_limit_usd is not None:
            try:
                check_daily_spend_cap(
                    self._current_daily_snapshot(),
                    daily_limit_usd=self._daily_limit_usd,
                    requested_cost_usd=call_cost,
                )
            except DailySpendCapExceededError as error:
                if self.exceeded is None:
                    self.exceeded = error
                raise
        self._reserved_tokens += estimated_tokens
        self._reserved_cost += call_cost
        reservation = CallReservation(tokens=estimated_tokens, cost=call_cost)
        self._open.add(reservation.call_id)
        self._maybe_emit_daily_alert()
        return reservation

    def release(self, reservation: CallReservation) -> None:
        """Give back a reservation whose call provably never left the process."""
        if reservation.call_id not in self._open:
            return
        self._open.discard(reservation.call_id)
        self._reserved_tokens -= reservation.tokens
        self._reserved_cost -= reservation.cost

    def settle(self, reservation: CallReservation, usage: ReportedUsage | None) -> None:
        """Replace a reservation with what the call actually consumed, once.

        A reservation already settled or released is ignored, so a replayed
        settlement can neither subtract the held totals twice nor charge twice.
        """
        if reservation.call_id not in self._open:
            return
        self._open.discard(reservation.call_id)
        self._reserved_tokens -= reservation.tokens
        self._reserved_cost -= reservation.cost
        if usage is not None and not _is_well_formed(usage):
            usage = None
        if usage is None:
            self.tokens_used += reservation.tokens
            self._unknown_reserved_cost += reservation.cost
            self.unknown_usage_calls += 1
            # ponytail: one unknown-usage call (including a timeout or
            # cancellation) stops all later calls; a per-call price bound
            # would let the run continue.
            self._cost_unverified = True
        else:
            self.tokens_used += usage.total_tokens
            self.cost_used += usage.cost_usd
            self._max_call_cost = max(self._max_call_cost, usage.cost_usd)
        if self.tokens_used > self._max_tokens:
            self._exceeded(
                BudgetDimension.TOKENS,
                limit=self._max_tokens,
                used=self.tokens_used,
            )
        elif self.cost_used > self._max_cost:
            self._exceeded(
                BudgetDimension.COST,
                limit=self._max_cost,
                used=self.cost_used,
            )
        elif (
            self._daily_limit_usd is not None
            and self.daily_counted_cost_usd > self._daily_limit_usd
        ):
            error = DailySpendCapExceededError(
                limit=self._daily_limit_usd,
                used=self.daily_counted_cost_usd,
                detail="settled spend exceeded organization daily spend cap",
            )
            if self.exceeded is None:
                self.exceeded = error
        self._maybe_emit_daily_alert()

    def charge_tool_invocation(self) -> None:
        """Count one tool invocation, or raise if it would exceed the ceiling."""
        self.ensure_not_exceeded()
        if self.tool_invocations + 1 > self._max_tools:
            raise self._exceeded(
                BudgetDimension.TOOL_INVOCATIONS,
                limit=self._max_tools,
                used=self.tool_invocations,
                requested=1,
            )
        self.tool_invocations += 1

    def try_charge_tool_class(self, name: str) -> bool:
        """Count one call in tool class ``name``, returning False at its limit.

        Raises ``BudgetExceededError`` if the ledger is already exceeded on
        another dimension, and ``KeyError`` if ``name`` has no limit configured.
        """
        self.ensure_not_exceeded()
        if name not in self._tool_class_limits:
            raise KeyError(name)
        limit = self._tool_class_limits[name]
        used = self.tool_class_counts[name]
        if used >= limit:
            return False
        self.tool_class_counts[name] = used + 1
        return True

    def _exceeded(
        self,
        dimension: BudgetDimension,
        *,
        limit: Decimal | int,
        used: Decimal | int,
        requested: Decimal | int = 0,
        detail: str = "",
    ) -> BudgetExceededError:
        """Record the first ceiling crossed and return it for the caller to raise."""
        error = BudgetExceededError(
            dimension, limit=limit, used=used, requested=requested, detail=detail
        )
        if self.exceeded is None:
            self.exceeded = error
        return error


def check_plan_fits(budget: ExecutionBudget, worker_count: int) -> None:
    """Refuse, before dispatch, a plan whose token ceiling cannot hold its workers."""
    required = worker_count * MIN_WORKER_CALL_TOKENS
    if budget.max_total_tokens < required:
        raise BudgetExceededError(
            BudgetDimension.TOKENS,
            limit=budget.max_total_tokens,
            used=0,
            requested=required,
            detail=f"{worker_count} workers need one call each",
        )
