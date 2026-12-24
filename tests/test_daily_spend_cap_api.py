"""Mounted-app and durable-journal tests for P20 daily spend cap, alerts, and /api/v1/costs."""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import httpx
import pytest
import pytest_asyncio
from sqlalchemy import select
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from src.ai_brain.router.factory import settings_to_router_config
from src.ai_brain.router.masr import MASRouter
from src.api.services.direct_execution_service import DirectExecutionService
from src.api.services.workflow_catalog import (
    DEFAULT_RESEARCH_WORKFLOW_ID,
    get_workflow_catalog,
)
from src.api.services.workflow_launch_service import WorkflowLaunchService
from src.core.budget import (
    BudgetLedger,
    DailyBudgetAlert,
    DailyBudgetAlertTracker,
    DailySpendCapExceededError,
)
from src.core.config import get_settings, settings
from src.core.contracts import ExecutionBudget
from src.middleware.auth_middleware import get_jwt_service
from src.models.db.artifact import AgentArtifact
from src.models.db.base import Base
from src.models.db.capability import AgentCapabilityGrant
from src.models.db.claim_support import AgentClaimSupport
from src.models.db.evaluation_result import AgentEvaluationResult
from src.models.db.evidence import AgentEvidence
from src.models.db.execution_authority import AgentExecutionAuthority
from src.models.db.model_call_reservation import ModelCallReservation
from src.models.db.research_project import ResearchProject as DBResearchProject
from src.models.db.research_result import ResearchResult
from src.models.db.run_config_snapshot import AgentRunConfigSnapshot
from src.models.db.run_event import AgentRunEvent, AgentRunEventOutbox
from src.models.db.run_lifecycle import AgentRun, AgentRunTask, AgentTaskAttempt
from src.models.db.session import get_session
from src.models.db.workflow_checkpoint import WorkflowCheckpoint
from src.repositories.model_call_reservation_repository import (
    ModelCallReservationRepository,
    OwnerBudget,
    get_org_daily_spend,
)
from src.services.model_invocation import (
    CallPrice,
    ModelInvocationContext,
    invoke_model,
)
from tests.test_runs_launch_and_cancel_api import (
    ORG_A,
    ORG_B,
    USER_A1,
    USER_B1,
    _CountingBridge,
    _ScopedJWT,
)

_TABLES = [
    DBResearchProject.__table__,
    ResearchResult.__table__,
    WorkflowCheckpoint.__table__,
    AgentExecutionAuthority.__table__,
    AgentRun.__table__,
    AgentRunTask.__table__,
    AgentTaskAttempt.__table__,
    AgentRunConfigSnapshot.__table__,
    AgentRunEvent.__table__,
    AgentRunEventOutbox.__table__,
    AgentCapabilityGrant.__table__,
    AgentArtifact.__table__,
    AgentEvidence.__table__,
    AgentClaimSupport.__table__,
    AgentEvaluationResult.__table__,
    ModelCallReservation.__table__,
]


def _headers(org_id: str, user_id: str, *, idem: str | None = None) -> dict[str, str]:
    headers = {"Authorization": f"Bearer {org_id}|{user_id}"}
    if idem is not None:
        headers["Idempotency-Key"] = idem
    return headers


class _AlwaysLiveOwner:
    kind = "research_run"

    def __init__(
        self, owner_id: str, *, max_cost_usd: Decimal = Decimal("100")
    ) -> None:
        self.owner_id = owner_id
        self._max_cost_usd = max_cost_usd

    async def lock(
        self, _session: AsyncSession, _organization_id: uuid.UUID
    ) -> OwnerBudget:
        return OwnerBudget(
            max_tokens=100_000,
            max_cost_usd=self._max_cost_usd,
            fencing_token=1,
            live=True,
        )


@pytest_asyncio.fixture
async def db_env(
    tmp_path: Path,
) -> AsyncIterator[tuple[AsyncEngine, async_sessionmaker[AsyncSession]]]:
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'p20.db'}")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all, tables=_TABLES)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    try:
        yield engine, factory
    finally:
        await engine.dispose()


@pytest_asyncio.fixture
async def mounted_app(
    db_env: tuple[AsyncEngine, async_sessionmaker[AsyncSession]],
    monkeypatch: pytest.MonkeyPatch,
) -> AsyncIterator[dict[str, Any]]:
    from src.api.main import app

    _engine, factory = db_env
    masr_router = MASRouter(
        config=settings_to_router_config(get_settings(), fixture_mode=True)
    )
    bridge = _CountingBridge()
    des = DirectExecutionService(
        masr_router=masr_router,
        session_factory=factory,
        supervisor_bridge=bridge,
    )
    catalog = get_workflow_catalog()
    launch_service = WorkflowLaunchService(
        catalog,
        execution_service=des,
        session_factory=factory,
    )

    async def _override_session() -> AsyncIterator[AsyncSession]:
        async with factory() as session:
            yield session

    monkeypatch.setattr(
        "src.middleware.auth_middleware.get_jwt_service", lambda: _ScopedJWT()
    )
    app.dependency_overrides[get_jwt_service] = lambda: _ScopedJWT()
    app.dependency_overrides[get_session] = _override_session
    app.state.workflow_catalog = catalog
    app.state.direct_execution_service = des
    app.state.workflow_launch_service = launch_service

    transport = httpx.ASGITransport(app=app)
    try:
        async with httpx.AsyncClient(
            transport=transport, base_url="http://testserver"
        ) as client:
            yield {
                "client": client,
                "factory": factory,
                "des": des,
                "bridge": bridge,
            }
    finally:
        await des.close()
        app.dependency_overrides.clear()


async def _seed_reservation(
    factory: async_sessionmaker[AsyncSession],
    *,
    org_id: str,
    owner_id: str,
    settlement_state: str,
    reserved_cost: str,
    actual_cost: str | None = None,
    reserved_tokens: int = 500,
    actual_tokens: int | None = None,
    created_at: datetime | None = None,
) -> None:
    now = created_at or datetime.now(UTC)
    dispatch_state = (
        "reserved" if settlement_state == "released_unsent" else "may_have_sent"
    )
    settled_at = None if settlement_state == "open" else now
    async with factory() as session, session.begin():
        session.add(
            ModelCallReservation(
                organization_id=uuid.UUID(org_id),
                call_id=f"call-{uuid.uuid4().hex[:12]}",
                owner_kind="research_run",
                owner_id=owner_id,
                price_digest="a" * 64,
                reserved_tokens=reserved_tokens,
                reserved_cost_usd=Decimal(reserved_cost),
                dispatch_state=dispatch_state,
                settlement_state=settlement_state,
                actual_tokens=actual_tokens,
                actual_cost_usd=Decimal(actual_cost)
                if actual_cost is not None
                else None,
                created_at=now,
                settled_at=settled_at,
            )
        )


@pytest.mark.asyncio
async def test_journal_daily_spend_counts_unknown_and_open_and_ignores_released_and_yesterday(
    db_env: tuple[AsyncEngine, async_sessionmaker[AsyncSession]],
) -> None:
    _engine, factory = db_env
    now = datetime.now(UTC)
    yesterday = now - timedelta(days=1, hours=1)

    await _seed_reservation(
        factory,
        org_id=ORG_A,
        owner_id="run-1",
        settlement_state="settled_known",
        reserved_cost="2.00",
        actual_cost="1.50",
        reserved_tokens=1000,
        actual_tokens=750,
        created_at=now,
    )
    await _seed_reservation(
        factory,
        org_id=ORG_A,
        owner_id="run-1",
        settlement_state="settled_unknown",
        reserved_cost="3.25",
        reserved_tokens=1200,
        created_at=now,
    )
    await _seed_reservation(
        factory,
        org_id=ORG_A,
        owner_id="run-2",
        settlement_state="open",
        reserved_cost="1.75",
        reserved_tokens=600,
        created_at=now,
    )
    await _seed_reservation(
        factory,
        org_id=ORG_A,
        owner_id="run-2",
        settlement_state="released_unsent",
        reserved_cost="50.00",
        reserved_tokens=9000,
        created_at=now,
    )
    # Yesterday's spend must not count toward today.
    await _seed_reservation(
        factory,
        org_id=ORG_A,
        owner_id="run-old",
        settlement_state="settled_known",
        reserved_cost="99.00",
        actual_cost="99.00",
        reserved_tokens=5000,
        actual_tokens=5000,
        created_at=yesterday,
    )
    # Other org's spend must not leak into ORG_A.
    await _seed_reservation(
        factory,
        org_id=ORG_B,
        owner_id="run-b",
        settlement_state="settled_known",
        reserved_cost="40.00",
        actual_cost="40.00",
        reserved_tokens=4000,
        actual_tokens=4000,
        created_at=now,
    )

    async with factory() as session:
        summary = await get_org_daily_spend(session, ORG_A, now=now)

    assert summary.settled_known_cost_usd == Decimal("1.50")
    assert summary.settled_unknown_cost_usd == Decimal("3.25")
    assert summary.open_reserved_cost_usd == Decimal("1.75")
    assert summary.unsettled_and_unknown_cost_usd == Decimal("5.00")
    assert summary.total_counted_cost_usd == Decimal("6.50")
    assert summary.settled_known_tokens == 750
    assert summary.settled_unknown_tokens == 1200
    assert summary.open_reserved_tokens == 600
    assert summary.total_counted_tokens == 2550
    assert summary.known_calls == 1
    assert summary.unknown_calls == 1
    assert summary.open_calls == 1
    assert summary.released_unsent_calls == 1


@pytest.mark.asyncio
async def test_journal_reserve_enforces_per_org_daily_cap_across_owners_and_emits_alert_once(
    db_env: tuple[AsyncEngine, async_sessionmaker[AsyncSession]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _engine, factory = db_env
    monkeypatch.setattr(settings, "COST_DAILY_BUDGET_LIMIT", 10.0)
    monkeypatch.setattr(settings, "COST_ENABLE_BUDGET_ALERTS", True)

    alerts: list[DailyBudgetAlert] = []
    from src.core.budget import DailyBudgetAlertTracker

    tracker = DailyBudgetAlertTracker(sink=alerts.append)

    # Prior owner in ORG_A spent $6.00 unknown + $2.50 settled = $8.50 today.
    await _seed_reservation(
        factory,
        org_id=ORG_A,
        owner_id="run-prev",
        settlement_state="settled_unknown",
        reserved_cost="6.00",
    )
    await _seed_reservation(
        factory,
        org_id=ORG_A,
        owner_id="run-prev",
        settlement_state="settled_known",
        reserved_cost="2.50",
        actual_cost="2.50",
        actual_tokens=500,
    )

    repo_a = ModelCallReservationRepository(
        factory,
        organization_id=ORG_A,
        owner=_AlwaysLiveOwner("run-next"),
        alert_tracker=tracker,
    )
    # $8.50 + $1.00 = $9.50 <= $10.00 -> admitted, crosses 80% alert threshold once.
    await repo_a.reserve(
        "c-ok",
        tokens=200,
        cost_usd=Decimal("1.00"),
        price_digest="b" * 64,
        fencing_token=1,
    )
    assert len(alerts) == 1

    # $9.50 + $0.25 = $9.75 <= $10.00 -> admitted, alert does NOT duplicate.
    await repo_a.reserve(
        "c-ok-2",
        tokens=200,
        cost_usd=Decimal("0.25"),
        price_digest="b" * 64,
        fencing_token=1,
    )
    assert len(alerts) == 1

    # $9.75 + $0.50 = $10.25 > $10.00 -> refused before inserting row!
    with pytest.raises(DailySpendCapExceededError):
        await repo_a.reserve(
            "c-over",
            tokens=200,
            cost_usd=Decimal("0.50"),
            price_digest="b" * 64,
            fencing_token=1,
        )
    assert await repo_a.entry("c-over") is None

    # Tenant B is unaffected by Tenant A's spend.
    repo_b = ModelCallReservationRepository(
        factory,
        organization_id=ORG_B,
        owner=_AlwaysLiveOwner("run-b"),
        alert_tracker=tracker,
    )
    await repo_b.reserve(
        "c-b-ok",
        tokens=200,
        cost_usd=Decimal("5.00"),
        price_digest="b" * 64,
        fencing_token=1,
    )
    assert await repo_b.entry("c-b-ok") is not None


@pytest.mark.asyncio
async def test_launch_refused_at_daily_cap_and_costs_endpoint_is_tenant_isolated(
    mounted_app: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client: httpx.AsyncClient = mounted_app["client"]
    factory: async_sessionmaker[AsyncSession] = mounted_app["factory"]

    monkeypatch.setattr(settings, "COST_DAILY_BUDGET_LIMIT", 10.0)
    monkeypatch.setattr(settings, "COST_ENABLE_BUDGET_ALERTS", True)

    # Empty state before any calls exist.
    empty_resp = await client.get("/api/v1/costs", headers=_headers(ORG_A, USER_A1))
    assert empty_resp.status_code == 200, empty_resp.text
    empty_body = empty_resp.json()
    assert Decimal(empty_body["total_counted_cost_usd"]) == Decimal("0")
    assert Decimal(empty_body["daily_budget_limit_usd"]) == Decimal("10.0")
    assert Decimal(empty_body["remaining_budget_usd"]) == Decimal("10.0")
    assert empty_body["cap_exceeded"] is False
    assert empty_body["alert_triggered"] is False
    assert empty_body["runs"] == []

    # Seed $4.00 settled_known + $6.00 settled_unknown for ORG_A (total $10.00 == daily cap).
    # Settled alone ($4.00) is below $10.00; cap is hit ONLY because unknown spend counts.
    await _seed_reservation(
        factory,
        org_id=ORG_A,
        owner_id="run-known",
        settlement_state="settled_known",
        reserved_cost="4.00",
        actual_cost="4.00",
        reserved_tokens=800,
        actual_tokens=800,
    )
    await _seed_reservation(
        factory,
        org_id=ORG_A,
        owner_id="run-unknown",
        settlement_state="settled_unknown",
        reserved_cost="6.00",
        reserved_tokens=1200,
    )

    # ORG_A /api/v1/costs reflects exact journal totals.
    costs_a = await client.get("/api/v1/costs", headers=_headers(ORG_A, USER_A1))
    assert costs_a.status_code == 200, costs_a.text
    body_a = costs_a.json()
    assert Decimal(body_a["settled_cost_usd"]) == Decimal("4.00")
    assert Decimal(body_a["unknown_cost_usd"]) == Decimal("6.00")
    assert Decimal(body_a["unsettled_cost_usd"]) == Decimal("6.00")
    assert Decimal(body_a["total_counted_cost_usd"]) == Decimal("10.00")
    assert Decimal(body_a["remaining_budget_usd"]) == Decimal("0")
    assert body_a["cap_exceeded"] is True
    assert body_a["alert_triggered"] is True
    assert {r["owner_id"] for r in body_a["runs"]} == {"run-known", "run-unknown"}

    # Strict tenant isolation: ORG_B sees zero spend and zero runs.
    costs_b = await client.get("/api/v1/costs", headers=_headers(ORG_B, USER_B1))
    assert costs_b.status_code == 200, costs_b.text
    body_b = costs_b.json()
    assert Decimal(body_b["total_counted_cost_usd"]) == Decimal("0")
    assert body_b["cap_exceeded"] is False
    assert body_b["runs"] == []

    # ORG_A launch is refused fail-closed with 429 DAILY_SPEND_CAP_EXCEEDED and zero run rows.
    idem_a = f"cap-a-{uuid.uuid4().hex[:8]}"
    refused = await client.post(
        "/api/v1/runs",
        headers=_headers(ORG_A, USER_A1, idem=idem_a),
        json={
            "workflow_id": DEFAULT_RESEARCH_WORKFLOW_ID,
            "objective": "Summarize recent developments in causal inference",
            "dry_run": False,
        },
    )
    assert refused.status_code == 429, refused.text
    assert refused.json()["error"]["code"] == "DAILY_SPEND_CAP_EXCEEDED"

    async with factory() as session:
        rows = (
            (
                await session.execute(
                    select(AgentRun).where(AgentRun.idempotency_key == idem_a)
                )
            )
            .scalars()
            .all()
        )
        assert rows == []

    # ORG_B is not at the cap and launches cleanly.
    allowed = await client.post(
        "/api/v1/runs",
        headers=_headers(ORG_B, USER_B1, idem=f"cap-b-{uuid.uuid4().hex[:8]}"),
        json={
            "workflow_id": DEFAULT_RESEARCH_WORKFLOW_ID,
            "objective": "Summarize recent developments in causal inference",
            "dry_run": False,
        },
    )
    assert allowed.status_code == 201, allowed.text


@pytest.mark.asyncio
async def test_invoke_model_refuses_dispatch_before_provider_call_at_daily_cap(
    db_env: tuple[AsyncEngine, async_sessionmaker[AsyncSession]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _engine, factory = db_env
    monkeypatch.setattr(settings, "COST_DAILY_BUDGET_LIMIT", 5.0)
    monkeypatch.setattr(settings, "COST_ENABLE_BUDGET_ALERTS", False)

    alerts: list[DailyBudgetAlert] = []
    tracker = DailyBudgetAlertTracker(sink=alerts.append)

    # Seed $4.50 settled_unknown for ORG_A.
    await _seed_reservation(
        factory,
        org_id=ORG_A,
        owner_id="run-earlier",
        settlement_state="settled_unknown",
        reserved_cost="4.50",
    )

    journal = ModelCallReservationRepository(
        factory,
        organization_id=ORG_A,
        owner=_AlwaysLiveOwner("run-current", max_cost_usd=Decimal("50")),
        alert_tracker=tracker,
    )
    ledger = BudgetLedger(
        ExecutionBudget(
            max_cost_usd=Decimal("50"),
            max_total_tokens=100_000,
            max_tool_invocations=5,
            max_parallel_tasks=2,
            max_attempts_per_task=1,
            task_timeout_seconds=30,
        )
    )
    ctx = ModelInvocationContext(ledger=ledger, journal=journal, fencing_token=1)

    provider_called = False

    async def _provider(_remaining: float | None) -> Any:
        nonlocal provider_called
        provider_called = True
        return None

    # Requesting $0.75 pushes daily spend to $5.25 > $5.00 -> refused BEFORE provider call.
    with pytest.raises(DailySpendCapExceededError):
        await invoke_model(
            ctx,
            _provider,
            estimated_tokens=500,
            price=CallPrice(cost_usd=Decimal("0.75"), digest="d" * 64),
        )
    assert provider_called is False
    # COST_ENABLE_BUDGET_ALERTS=False suppressed alerts even though spend >= 80%.
    assert alerts == []


@pytest.mark.asyncio
async def test_raising_alert_sink_does_not_abort_admission_or_journal_reserve(
    mounted_app: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client: httpx.AsyncClient = mounted_app["client"]
    factory: async_sessionmaker[AsyncSession] = mounted_app["factory"]

    monkeypatch.setattr(settings, "COST_DAILY_BUDGET_LIMIT", 10.0)
    monkeypatch.setattr(settings, "COST_ENABLE_BUDGET_ALERTS", True)

    def _broken_sink(_alert: DailyBudgetAlert) -> None:
        raise RuntimeError("broken alert webhook")

    broken_tracker = DailyBudgetAlertTracker(sink=_broken_sink)
    monkeypatch.setattr(
        "src.api.services.direct_execution_service.get_daily_budget_alert_tracker",
        lambda: broken_tracker,
    )

    # Seed $8.50 (above 80% alert threshold, below $10.00 cap).
    await _seed_reservation(
        factory,
        org_id=ORG_A,
        owner_id="run-pre-alert",
        settlement_state="settled_known",
        reserved_cost="8.50",
        actual_cost="8.50",
        actual_tokens=500,
    )

    # Admission must succeed (201) rather than failing 503 when alert sink raises.
    resp = await client.post(
        "/api/v1/runs",
        headers=_headers(ORG_A, USER_A1, idem=f"sink-admit-{uuid.uuid4().hex[:8]}"),
        json={
            "workflow_id": DEFAULT_RESEARCH_WORKFLOW_ID,
            "objective": "Verify resilient alert sink during run admission",
            "dry_run": False,
        },
    )
    assert resp.status_code == 201, resp.text

    # Journal reserve must also commit cleanly with a raising alert sink.
    repo_tracker = DailyBudgetAlertTracker(sink=_broken_sink)
    repo = ModelCallReservationRepository(
        factory,
        organization_id=ORG_A,
        owner=_AlwaysLiveOwner("run-sink-reserve"),
        alert_tracker=repo_tracker,
    )
    await repo.reserve(
        "c-sink-ok",
        tokens=100,
        cost_usd=Decimal("0.50"),
        price_digest="e" * 64,
        fencing_token=1,
    )
    assert await repo.entry("c-sink-ok") is not None


@pytest.mark.asyncio
async def test_costs_overview_zero_limit_and_excludes_released_unsent_from_run_breakdown(
    mounted_app: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client: httpx.AsyncClient = mounted_app["client"]
    factory: async_sessionmaker[AsyncSession] = mounted_app["factory"]

    monkeypatch.setattr(settings, "COST_DAILY_BUDGET_LIMIT", 0.0)

    # Seed a released-unsent-only run and a settled run.
    await _seed_reservation(
        factory,
        org_id=ORG_A,
        owner_id="run-released-only",
        settlement_state="released_unsent",
        reserved_cost="5.00",
    )
    await _seed_reservation(
        factory,
        org_id=ORG_A,
        owner_id="run-billed",
        settlement_state="settled_known",
        reserved_cost="0.25",
        actual_cost="0.25",
        actual_tokens=100,
    )
    await _seed_reservation(
        factory,
        org_id=ORG_A,
        owner_id="run-billed",
        settlement_state="released_unsent",
        reserved_cost="1.00",
    )

    resp = await client.get("/api/v1/costs", headers=_headers(ORG_A, USER_A1))
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["cap_exceeded"] is True
    assert body["utilization_ratio"] == 1.0
    assert body["released_unsent_calls"] == 2
    assert [r["owner_id"] for r in body["runs"]] == ["run-billed"]
    assert body["runs"][0]["call_count"] == 1
    assert sum(r["call_count"] for r in body["runs"]) == (
        body["known_calls"] + body["unknown_calls"] + body["open_calls"]
    )

    from src.api.services.cost_read_service import CostReadService

    async with factory() as session:
        with pytest.raises(ValueError, match="timezone-aware"):
            await CostReadService(session, ORG_A).overview(
                now=datetime(2026, 11, 28, 12, 0)
            )
