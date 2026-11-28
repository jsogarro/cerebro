"""Unit tests for per-org daily spend cap, budget alerts, and COST_OPTIMIZATION_ENABLED."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta, timezone
from decimal import Decimal
from types import SimpleNamespace

import pytest

from src.ai_brain.router.cost_optimizer import CostOptimizer, OptimizationStrategy
from src.ai_brain.router.factory import settings_to_router_config
from src.ai_brain.router.masr import MASRouter
from src.core.budget import (
    DAILY_BUDGET_ALERT_THRESHOLD_RATIO,
    BudgetDimension,
    BudgetLedger,
    DailyBudgetAlert,
    DailyBudgetAlertTracker,
    DailySpendCapExceededError,
    DailySpendSnapshot,
    ReportedUsage,
    check_daily_spend_cap,
    require_utc,
)
from src.core.config import Settings
from src.core.contracts import ExecutionBudget
from src.repositories.model_call_reservation_repository import utc_day_bounds


def _budget(
    *, cost: str = "50.00", tokens: int = 100_000, tools: int = 10
) -> ExecutionBudget:
    return ExecutionBudget(
        max_cost_usd=Decimal(cost),
        max_total_tokens=tokens,
        max_tool_invocations=tools,
        max_parallel_tasks=2,
        max_attempts_per_task=1,
        task_timeout_seconds=30,
    )


class TestDailySpendCapPolicy:
    def test_unknown_and_open_spend_count_conservatively_against_daily_cap(
        self,
    ) -> None:
        snapshot = DailySpendSnapshot(
            known_cost_usd=Decimal("4.00"),
            unknown_cost_usd=Decimal("3.50"),
            open_cost_usd=Decimal("2.00"),
        )
        assert snapshot.counted_cost_usd == Decimal("9.50")

        # Settled alone (4.00) is well under 10.00, but 9.50 + 0.60 > 10.00 must fail closed.
        with pytest.raises(DailySpendCapExceededError) as caught:
            check_daily_spend_cap(
                snapshot,
                daily_limit_usd=Decimal("10.00"),
                requested_cost_usd=Decimal("0.60"),
            )
        assert caught.value.code == "DAILY_SPEND_CAP_EXCEEDED"
        assert caught.value.dimension is BudgetDimension.DAILY_COST
        assert caught.value.used == Decimal("9.50")
        assert caught.value.limit == Decimal("10.00")

    def test_exact_daily_cap_refuses_new_admission_with_zero_request(self) -> None:
        snapshot = DailySpendSnapshot(
            known_cost_usd=Decimal("6.00"),
            unknown_cost_usd=Decimal("4.00"),
            open_cost_usd=Decimal("0.00"),
        )
        with pytest.raises(DailySpendCapExceededError):
            check_daily_spend_cap(
                snapshot,
                daily_limit_usd=Decimal("10.00"),
                requested_cost_usd=Decimal("0"),
            )

    def test_budget_ledger_enforces_daily_cap_including_prior_unknown_spend(
        self,
    ) -> None:
        prior = DailySpendSnapshot(
            known_cost_usd=Decimal("2.00"),
            unknown_cost_usd=Decimal("7.50"),
            open_cost_usd=Decimal("0.00"),
        )
        ledger = BudgetLedger(
            _budget(cost="50.00"),
            daily_limit_usd=Decimal("10.00"),
            initial_daily_spend=prior,
        )
        # 9.50 + 0.40 <= 10.00 succeeds.
        res = ledger.reserve_call(100, estimated_cost=Decimal("0.40"))
        # 9.50 + 0.40 (open) + 0.20 > 10.00 is refused before dispatch.
        with pytest.raises(DailySpendCapExceededError) as caught:
            ledger.reserve_call(100, estimated_cost=Decimal("0.20"))
        assert caught.value.code == "DAILY_SPEND_CAP_EXCEEDED"
        ledger.settle(res, ReportedUsage(total_tokens=50, cost_usd=Decimal("0.40")))
        assert ledger.daily_counted_cost_usd == Decimal("9.90")

    def test_budget_ledger_unknown_settlement_counts_reserved_cost_toward_daily_spend(
        self,
    ) -> None:
        ledger = BudgetLedger(
            _budget(cost="50.00"),
            daily_limit_usd=Decimal("10.00"),
            initial_daily_spend=DailySpendSnapshot(
                known_cost_usd=Decimal("0"),
                unknown_cost_usd=Decimal("0"),
                open_cost_usd=Decimal("0"),
            ),
        )
        res = ledger.reserve_call(100, estimated_cost=Decimal("4.25"))
        ledger.settle(res, None)
        assert ledger.unknown_cost_usd == Decimal("4.25")
        assert ledger.daily_counted_cost_usd == Decimal("4.25")

    def test_settle_overshooting_daily_cap_records_exceeded_and_blocks_tools(
        self,
    ) -> None:
        ledger = BudgetLedger(
            _budget(cost="50.00"),
            daily_limit_usd=Decimal("10.00"),
            initial_daily_spend=DailySpendSnapshot(known_cost_usd=Decimal("8.00")),
        )
        res = ledger.reserve_call(100, estimated_cost=Decimal("1.00"))
        # Provider actual cost ($3.00) stays under per-run $50 cap, but pushes daily to $11.00 > $10.00.
        ledger.settle(res, ReportedUsage(total_tokens=100, cost_usd=Decimal("3.00")))
        assert isinstance(ledger.exceeded, DailySpendCapExceededError)
        with pytest.raises(DailySpendCapExceededError):
            ledger.ensure_not_exceeded()
        with pytest.raises(DailySpendCapExceededError):
            ledger.charge_tool_invocation()

    def test_raising_alert_sink_never_leaks_reservation_or_skips_overshoot(
        self,
    ) -> None:
        def _broken_sink(_alert: DailyBudgetAlert) -> None:
            raise RuntimeError("alert downstream failed")

        tracker = DailyBudgetAlertTracker(sink=_broken_sink)
        ledger = BudgetLedger(
            _budget(cost="50.00"),
            daily_limit_usd=Decimal("10.00"),
            initial_daily_spend=DailySpendSnapshot(known_cost_usd=Decimal("7.50")),
            organization_id="org-broken-sink",
            alert_tracker=tracker,
        )
        # Crosses 80% threshold during reserve_call; must return reservation cleanly.
        res = ledger.reserve_call(100, estimated_cost=Decimal("1.00"))
        assert res.cost == Decimal("1.00")
        assert tracker.was_emitted(
            "org-broken-sink", datetime.now(UTC).date().isoformat()
        )

        # Overshooting daily cap during settle still records exceeded even with a broken sink.
        ledger.settle(res, ReportedUsage(total_tokens=100, cost_usd=Decimal("3.00")))
        assert isinstance(ledger.exceeded, DailySpendCapExceededError)
        assert ledger.daily_counted_cost_usd == Decimal("10.50")


class TestDailyBudgetAlertTracker:
    def test_emits_once_per_org_per_utc_day_when_threshold_crossed(self) -> None:
        emitted: list[DailyBudgetAlert] = []
        tracker = DailyBudgetAlertTracker(
            threshold_ratio=DAILY_BUDGET_ALERT_THRESHOLD_RATIO,
            sink=emitted.append,
        )
        day_one = datetime(2026, 11, 28, 10, 0, tzinfo=UTC)
        day_two = day_one + timedelta(days=1)

        # Below 80% threshold -> no alert.
        assert (
            tracker.maybe_emit(
                organization_id="org-a",
                counted_cost_usd=Decimal("7.99"),
                daily_limit_usd=Decimal("10.00"),
                enabled=True,
                now=day_one,
            )
            is None
        )
        assert len(emitted) == 0

        # Crosses 80% -> emits once.
        first = tracker.maybe_emit(
            organization_id="org-a",
            counted_cost_usd=Decimal("8.00"),
            daily_limit_usd=Decimal("10.00"),
            enabled=True,
            now=day_one,
        )
        assert first is not None
        assert first.organization_id == "org-a"
        assert first.day == "2026-11-28"
        assert len(emitted) == 1

        # Second call on the same org and UTC day -> deduplicated.
        assert (
            tracker.maybe_emit(
                organization_id="org-a",
                counted_cost_usd=Decimal("9.50"),
                daily_limit_usd=Decimal("10.00"),
                enabled=True,
                now=day_one + timedelta(hours=2),
            )
            is None
        )
        assert len(emitted) == 1

        # Different org on the same day -> emits once for org-b.
        org_b_alert = tracker.maybe_emit(
            organization_id="org-b",
            counted_cost_usd=Decimal("8.50"),
            daily_limit_usd=Decimal("10.00"),
            enabled=True,
            now=day_one,
        )
        assert org_b_alert is not None
        assert org_b_alert.organization_id == "org-b"
        assert len(emitted) == 2

        # Same org on the next UTC day -> emits again.
        next_day_alert = tracker.maybe_emit(
            organization_id="org-a",
            counted_cost_usd=Decimal("8.20"),
            daily_limit_usd=Decimal("10.00"),
            enabled=True,
            now=day_two,
        )
        assert next_day_alert is not None
        assert next_day_alert.day == "2026-11-29"
        assert len(emitted) == 3

    def test_disabled_flag_suppresses_alert_emission(self) -> None:
        emitted: list[DailyBudgetAlert] = []
        tracker = DailyBudgetAlertTracker(sink=emitted.append)
        result = tracker.maybe_emit(
            organization_id="org-a",
            counted_cost_usd=Decimal("10.00"),
            daily_limit_usd=Decimal("10.00"),
            enabled=False,
            now=datetime(2026, 11, 28, 12, 0, tzinfo=UTC),
        )
        assert result is None
        assert emitted == []

    def test_naive_datetime_rejected_and_aware_offset_normalizes_to_utc_day(
        self,
    ) -> None:
        naive = datetime(2026, 11, 28, 22, 0)
        with pytest.raises(ValueError, match="timezone-aware"):
            require_utc(naive)
        with pytest.raises(ValueError, match="timezone-aware"):
            utc_day_bounds(naive)
        tracker = DailyBudgetAlertTracker()
        with pytest.raises(ValueError, match="timezone-aware"):
            tracker.maybe_emit(
                organization_id="org-naive",
                counted_cost_usd=Decimal("9.00"),
                daily_limit_usd=Decimal("10.00"),
                enabled=True,
                now=naive,
            )

        # 2026-11-28 22:00 at UTC-5 is 2026-11-29 03:00 UTC regardless of host timezone.
        est = timezone(timedelta(hours=-5))
        aware_est = datetime(2026, 11, 28, 22, 0, tzinfo=est)
        start, end = utc_day_bounds(aware_est)
        assert start == datetime(2026, 11, 29, 0, 0, tzinfo=UTC)
        assert end == datetime(2026, 11, 30, 0, 0, tzinfo=UTC)

    def test_tracker_bounds_intraday_entries_and_prunes_on_day_rollover(self) -> None:
        tracker = DailyBudgetAlertTracker(max_entries=3)
        day_one = datetime(2026, 11, 28, 10, 0, tzinfo=UTC)
        day_two = datetime(2026, 11, 29, 10, 0, tzinfo=UTC)

        for idx in range(5):
            tracker.maybe_emit(
                organization_id=f"org-{idx}",
                counted_cost_usd=Decimal("9.00"),
                daily_limit_usd=Decimal("10.00"),
                enabled=True,
                now=day_one,
            )
        assert len(tracker._emitted_keys) == 3
        assert not tracker.was_emitted("org-0", "2026-11-28")
        assert tracker.was_emitted("org-4", "2026-11-28")

        # Day rollover prunes prior-day entries once.
        tracker.maybe_emit(
            organization_id="org-new",
            counted_cost_usd=Decimal("9.00"),
            daily_limit_usd=Decimal("10.00"),
            enabled=True,
            now=day_two,
        )
        assert len(tracker._emitted_keys) == 1
        assert tracker.was_emitted("org-new", "2026-11-29")


class TestCostOptimizationEnabledSetting:
    @pytest.mark.asyncio
    async def test_cost_optimization_enabled_changes_model_selection(self) -> None:
        complexity = SimpleNamespace(
            estimated_tokens=1000,
            domains=["research"],
            uncertainty=0.2,
            reasoning_types=["analytical"],
            score=0.5,
        )

        opt_enabled = CostOptimizer({"enabled": True, "max_cost_per_request": 0.10})
        opt_disabled = CostOptimizer({"enabled": False, "max_cost_per_request": 0.10})

        res_enabled = await opt_enabled.optimize(
            complexity, strategy=OptimizationStrategy.COST_MINIMIZED
        )
        res_disabled = await opt_disabled.optimize(
            complexity, strategy=OptimizationStrategy.COST_MINIMIZED
        )

        # With optimization enabled, COST_MINIMIZED picks cheapest model (llama3.3:70b).
        assert res_enabled.primary_model.name == "llama3.3:70b"
        assert res_enabled.strategy_used is OptimizationStrategy.COST_MINIMIZED

        # With optimization disabled, optimizer bypasses cost minimization for quality-first.
        assert res_disabled.primary_model.name == "deepseek-v3"
        assert res_disabled.strategy_used is OptimizationStrategy.PERFORMANCE_OPTIMIZED
        assert "cost optimization disabled" in res_disabled.reasoning.lower()

    def test_settings_to_router_config_forwards_cost_optimization_enabled(self) -> None:
        base = Settings(_env_file=None)
        cfg_off = settings_to_router_config(
            base.model_copy(update={"COST_OPTIMIZATION_ENABLED": False})
        )
        cfg_on = settings_to_router_config(
            base.model_copy(update={"COST_OPTIMIZATION_ENABLED": True})
        )
        assert cfg_off["cost_optimizer"]["enabled"] is False
        assert cfg_on["cost_optimizer"]["enabled"] is True

        router_off = MASRouter(config=cfg_off)
        router_on = MASRouter(config=cfg_on)
        assert router_off.cost_optimizer.cost_optimization_enabled is False
        assert router_on.cost_optimizer.cost_optimization_enabled is True
