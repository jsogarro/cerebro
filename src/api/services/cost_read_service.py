"""Tenant-scoped read projections over the durable model-call cost journal."""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal

from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.budget import (
    DAILY_BUDGET_ALERT_THRESHOLD_RATIO,
    get_daily_budget_alert_tracker,
)
from src.core.config import settings
from src.repositories.model_call_reservation_repository import (
    get_org_daily_spend,
    list_org_run_spend_breakdown,
)
from src.repositories.tenant_scope import normalize_organization_id

DEFAULT_COST_RUN_LIMIT = 50
MAX_COST_RUN_LIMIT = 200


def _fmt_usd(value: Decimal) -> str:
    """Format a USD Decimal without scientific notation at Postgres numeric(18,8) scale."""
    return format(value.quantize(Decimal("0.00000001")), "f")


class RunCostBreakdown(BaseModel):
    owner_kind: str
    owner_id: str
    settled_cost_usd: str
    unknown_cost_usd: str
    open_reserved_cost_usd: str
    unsettled_cost_usd: str
    total_counted_cost_usd: str
    settled_tokens: int
    unsettled_tokens: int
    total_counted_tokens: int
    call_count: int
    unknown_call_count: int
    open_call_count: int
    last_call_at: datetime


class CostsOverviewResponse(BaseModel):
    window_start: datetime
    window_end: datetime
    daily_budget_limit_usd: str
    settled_cost_usd: str
    unknown_cost_usd: str
    open_reserved_cost_usd: str
    unsettled_cost_usd: str
    total_counted_cost_usd: str
    remaining_budget_usd: str
    utilization_ratio: float
    cap_exceeded: bool
    settled_tokens: int
    unknown_tokens: int
    open_reserved_tokens: int
    total_counted_tokens: int
    known_calls: int
    unknown_calls: int
    open_calls: int
    released_unsent_calls: int
    alert_enabled: bool
    alert_threshold_ratio: float
    alert_threshold_usd: str
    alert_triggered: bool
    alert_emitted_today: bool
    cost_optimization_enabled: bool
    runs: list[RunCostBreakdown]


class CostReadService:
    """Read-only, organization-scoped view over ``model_call_reservations``."""

    def __init__(self, session: AsyncSession, organization_id: str) -> None:
        self._session = session
        self._org = normalize_organization_id(organization_id)

    async def overview(
        self, *, limit: int = DEFAULT_COST_RUN_LIMIT, now: datetime | None = None
    ) -> CostsOverviewResponse:
        size = min(max(limit, 1), MAX_COST_RUN_LIMIT)
        current = (now or datetime.now(UTC)).astimezone(UTC)
        summary = await get_org_daily_spend(self._session, self._org, now=current)
        runs = await list_org_run_spend_breakdown(
            self._session,
            self._org,
            window_start=summary.window_start,
            window_end=summary.window_end,
            limit=size,
        )

        daily_limit = Decimal(str(settings.COST_DAILY_BUDGET_LIMIT))
        counted = summary.total_counted_cost_usd
        remaining = max(daily_limit - counted, Decimal(0))
        utilization = float(counted / daily_limit) if daily_limit > 0 else 0.0
        cap_exceeded = daily_limit <= 0 or counted >= daily_limit
        alert_enabled = bool(settings.COST_ENABLE_BUDGET_ALERTS)
        alert_threshold_usd = (
            daily_limit * DAILY_BUDGET_ALERT_THRESHOLD_RATIO
            if daily_limit > 0
            else Decimal(0)
        )
        alert_triggered = (
            alert_enabled and daily_limit > 0 and counted >= alert_threshold_usd
        )
        day_key = summary.window_start.date().isoformat()
        alert_emitted_today = get_daily_budget_alert_tracker().was_emitted(
            str(self._org), day_key
        )

        return CostsOverviewResponse(
            window_start=summary.window_start,
            window_end=summary.window_end,
            daily_budget_limit_usd=_fmt_usd(daily_limit),
            settled_cost_usd=_fmt_usd(summary.settled_known_cost_usd),
            unknown_cost_usd=_fmt_usd(summary.settled_unknown_cost_usd),
            open_reserved_cost_usd=_fmt_usd(summary.open_reserved_cost_usd),
            unsettled_cost_usd=_fmt_usd(summary.unsettled_and_unknown_cost_usd),
            total_counted_cost_usd=_fmt_usd(counted),
            remaining_budget_usd=_fmt_usd(remaining),
            utilization_ratio=round(utilization, 6),
            cap_exceeded=cap_exceeded,
            settled_tokens=summary.settled_known_tokens,
            unknown_tokens=summary.settled_unknown_tokens,
            open_reserved_tokens=summary.open_reserved_tokens,
            total_counted_tokens=summary.total_counted_tokens,
            known_calls=summary.known_calls,
            unknown_calls=summary.unknown_calls,
            open_calls=summary.open_calls,
            released_unsent_calls=summary.released_unsent_calls,
            alert_enabled=alert_enabled,
            alert_threshold_ratio=float(DAILY_BUDGET_ALERT_THRESHOLD_RATIO),
            alert_threshold_usd=_fmt_usd(alert_threshold_usd),
            alert_triggered=alert_triggered,
            alert_emitted_today=alert_emitted_today,
            cost_optimization_enabled=bool(settings.COST_OPTIMIZATION_ENABLED),
            runs=[
                RunCostBreakdown(
                    owner_kind=item.owner_kind,
                    owner_id=item.owner_id,
                    settled_cost_usd=_fmt_usd(item.settled_known_cost_usd),
                    unknown_cost_usd=_fmt_usd(item.settled_unknown_cost_usd),
                    open_reserved_cost_usd=_fmt_usd(item.open_reserved_cost_usd),
                    unsettled_cost_usd=_fmt_usd(
                        item.settled_unknown_cost_usd + item.open_reserved_cost_usd
                    ),
                    total_counted_cost_usd=_fmt_usd(item.total_counted_cost_usd),
                    settled_tokens=item.settled_known_tokens,
                    unsettled_tokens=item.settled_unknown_tokens
                    + item.open_reserved_tokens,
                    total_counted_tokens=item.total_counted_tokens,
                    call_count=item.call_count,
                    unknown_call_count=item.unknown_call_count,
                    open_call_count=item.open_call_count,
                    last_call_at=item.last_call_at,
                )
                for item in runs
            ],
        )
