"""Mounted-app tests for neutral run launch/cancel/restart, durable project results (G23),
and default evaluation dispatch (D2/A26).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import uuid
from collections.abc import AsyncIterator, Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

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

from src.ai_brain.integration.execution_plan_topology import (
    ExecutionPlanTopologyExecutor,
    PlanExecutionResult,
    WorkerOutcome,
    WorkerOutcomeStatus,
)
from src.ai_brain.router.execution_plan_compiler import ExecutionPlanCompiler
from src.ai_brain.router.factory import settings_to_router_config
from src.ai_brain.router.masr import MASRouter
from src.api.services.direct_execution_service import DirectExecutionService
from src.api.services.execution_authority_resolver import (
    PersistedExecutionAuthorityResolver,
)
from src.api.services.workflow_catalog import (
    DEFAULT_RESEARCH_WORKFLOW_ID,
    ExecutableWorkflowCatalog,
    default_workflow_entries,
)
from src.api.services.workflow_launch_service import WorkflowLaunchService
from src.auth.models import TokenPayload
from src.core.config import Settings, get_settings, settings
from src.core.evaluation.events import EVALUATION_DESTINATION, EVALUATION_TRIGGER_EVENT
from src.core.evaluation.registry import build_default_registry
from src.core.kernel.component_keys import AGENT_KEYS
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
from src.repositories.run_config_snapshot_repository import RunConfigSnapshotRepository
from src.repositories.run_event_repository import RunEventRepository

ORG_A = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
ORG_B = "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb"
USER_A1 = "11111111-1111-1111-1111-111111111111"
USER_A2 = "11111111-1111-1111-1111-111111111112"
USER_B1 = "22222222-2222-2222-2222-222222222221"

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


class _CountingBridge:
    """Runs real topology admission and optionally holds execution open for cancel tests."""

    def __init__(self, *, hold_event: asyncio.Event | None = None) -> None:
        self.admit_calls = 0
        self.execute_calls = 0
        self.hold_event = hold_event
        self.started_event = asyncio.Event()
        self._topology = ExecutionPlanTopologyExecutor(
            worker_executor=self._never_called,
            capability_checker=lambda worker_type: (
                AGENT_KEYS.get(worker_type) is not None
            ),
        )

    @staticmethod
    async def _never_called(_worker: Any, _task: Any) -> Any:
        raise AssertionError("direct worker executor should not run")

    def admit_execution_plan(self, plan: Any) -> None:
        self.admit_calls += 1
        self._topology.admit(plan)

    async def execute_execution_plan(
        self, plan: Any, _task: Any
    ) -> PlanExecutionResult:
        self.execute_calls += 1
        self.started_event.set()
        if self.hold_event is not None:
            await self.hold_event.wait()
        else:
            await asyncio.sleep(0)
        outcomes = {
            w.worker_id: WorkerOutcome(w.worker_id, WorkerOutcomeStatus.SUCCESS)
            for w in plan.routing_decision.workers
        }
        return PlanExecutionResult(
            worker_results={
                w.worker_id: SimpleNamespace(
                    output={"summary": "durable research findings", "sources": []}
                )
                for w in plan.routing_decision.workers
            },  # type: ignore[dict-item]
            outcomes=outcomes,
        )


class _ScopedJWT:
    """Bearer token formatted as ``<org_id>|<user_id>``."""

    async def validate_token(self, token: str) -> TokenPayload:
        org_id, user_id = token.split("|", 1)
        now = datetime.now(UTC)
        return TokenPayload(
            sub=user_id,
            email=f"{user_id}@example.com",
            organization_id=org_id,
            jti="j",
            iat=now,
            exp=now + timedelta(minutes=5),
        )


def _auth(
    org_id: str,
    user_id: str = USER_A1,
    *,
    idem_key: str | None = None,
    correlation_id: str | None = None,
) -> dict[str, str]:
    headers = {"Authorization": f"Bearer {org_id}|{user_id}"}
    if idem_key is not None:
        headers["Idempotency-Key"] = idem_key
    if correlation_id is not None:
        headers["X-Correlation-ID"] = correlation_id
    return headers


async def _wait_run_terminal(
    factory: async_sessionmaker[AsyncSession], run_id: str
) -> AgentRun:
    for _ in range(200):
        async with factory() as session:
            row = (
                await session.execute(select(AgentRun).where(AgentRun.run_id == run_id))
            ).scalar_one_or_none()
            if row is not None and row.status in ("succeeded", "failed", "cancelled"):
                return row
        await asyncio.sleep(0.01)
    raise AssertionError(f"run {run_id} did not reach a terminal state")


@pytest_asyncio.fixture
async def mounted_stack(
    tmp_path: Path,
) -> AsyncIterator[
    tuple[
        httpx.AsyncClient,
        async_sessionmaker[AsyncSession],
        DirectExecutionService,
        _CountingBridge,
    ]
]:
    from src.api.main import app

    engine: AsyncEngine = create_async_engine(
        f"sqlite+aiosqlite:///{tmp_path / 'runs_api.db'}"
    )
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all, tables=_TABLES)
    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    bridge = _CountingBridge()
    resolver = PersistedExecutionAuthorityResolver(session_factory=factory)
    router = MASRouter(
        config=settings_to_router_config(get_settings(), fixture_mode=True)
    )
    exec_service = DirectExecutionService(
        masr_router=router,
        supervisor_bridge=bridge,
        supervisor_factory=Mock(),
        session_factory=factory,
        execution_authority_resolver=resolver,
        execution_plan_compiler=ExecutionPlanCompiler(),
    )
    catalog = ExecutableWorkflowCatalog(
        default_workflow_entries(), registered_workers=tuple(AGENT_KEYS)
    )
    launch_service = WorkflowLaunchService(
        catalog,
        execution_service=exec_service,
        session_factory=factory,
    )

    async def session_override() -> AsyncIterator[AsyncSession]:
        async with factory() as db:
            yield db

    prev_exec = getattr(app.state, "direct_execution_service", None)
    prev_launch = getattr(app.state, "workflow_launch_service", None)
    app.state.direct_execution_service = exec_service
    app.state.workflow_launch_service = launch_service
    app.dependency_overrides[get_jwt_service] = _ScopedJWT
    app.dependency_overrides[get_session] = session_override

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            yield client, factory, exec_service, bridge
    finally:
        app.dependency_overrides.pop(get_jwt_service, None)
        app.dependency_overrides.pop(get_session, None)
        if prev_exec is None:
            if hasattr(app.state, "direct_execution_service"):
                delattr(app.state, "direct_execution_service")
        else:
            app.state.direct_execution_service = prev_exec
        if prev_launch is None:
            if hasattr(app.state, "workflow_launch_service"):
                delattr(app.state, "workflow_launch_service")
        else:
            app.state.workflow_launch_service = prev_launch
        await exec_service.close()
        await engine.dispose()


@pytest.mark.asyncio
async def test_post_runs_launch_replay_conflict_and_validation(mounted_stack) -> None:
    client, factory, _exec_service, bridge = mounted_stack
    secret_objective = "Summarize secret literature on circadian memory consolidation"
    payload = {
        "workflow_id": DEFAULT_RESEARCH_WORKFLOW_ID,
        "objective": secret_objective,
        "dry_run": True,
        "budget": {"max_cost_usd": "0.50", "max_total_tokens": 12000},
    }

    # Missing / blank Idempotency-Key -> 400
    missing_key = await client.post(
        "/api/v1/runs", headers=_auth(ORG_A, USER_A1), json=payload
    )
    assert missing_key.status_code == 400, missing_key.text
    assert missing_key.json()["error"]["code"] == "IDEMPOTENCY_KEY_REQUIRED"

    blank_key = await client.post(
        "/api/v1/runs", headers=_auth(ORG_A, USER_A1, idem_key="   "), json=payload
    )
    assert blank_key.status_code == 400, blank_key.text

    # Forged identity field in body -> 422
    forged_body = await client.post(
        "/api/v1/runs",
        headers=_auth(ORG_A, USER_A1, idem_key="forged-1"),
        json={**payload, "user_id": USER_B1},
    )
    assert forged_body.status_code == 422, forged_body.text

    # Reserved key nested in inputs -> 422
    forged_inputs = await client.post(
        "/api/v1/runs",
        headers=_auth(ORG_A, USER_A1, idem_key="forged-2"),
        json={**payload, "inputs": {"nested": {"Organization_Id": ORG_B}}},
    )
    assert forged_inputs.status_code == 422, forged_inputs.text

    # Unknown workflow -> 404; unsupported mode -> 422; budget expansion -> 422
    assert (
        await client.post(
            "/api/v1/runs",
            headers=_auth(ORG_A, USER_A1, idem_key="unknown-wf"),
            json={**payload, "workflow_id": "unknown.workflow"},
        )
    ).status_code == 404
    assert (
        await client.post(
            "/api/v1/runs",
            headers=_auth(ORG_A, USER_A1, idem_key="bad-mode"),
            json={**payload, "mode": "debate"},
        )
    ).status_code == 422
    assert (
        await client.post(
            "/api/v1/runs",
            headers=_auth(ORG_A, USER_A1, idem_key="bad-budget"),
            json={**payload, "budget": {"max_cost_usd": "999.00"}},
        )
    ).status_code == 422
    assert bridge.admit_calls == 0

    # Clean launch -> 201 with persisted dry_run projection and correlation_id
    created = await client.post(
        "/api/v1/runs",
        headers=_auth(
            ORG_A, USER_A1, idem_key="run-idem-1", correlation_id="corr-run-1"
        ),
        json=payload,
    )
    assert created.status_code == 201, created.text
    body = created.json()
    run_id = body["run_id"]
    assert body["workflow_id"] == DEFAULT_RESEARCH_WORKFLOW_ID
    assert body["dry_run"] is True
    assert body["parent_run_id"] is None
    assert body["replayed"] is False
    assert body["correlation_id"] == "corr-run-1"
    assert len(body["catalog_hash"]) == 64
    assert bridge.admit_calls == 1

    await _wait_run_terminal(factory, run_id)

    # GET /runs/{run_id} also exposes dry_run explicitly.
    fetched = await client.get(f"/api/v1/runs/{run_id}", headers=_auth(ORG_A, USER_A1))
    assert fetched.status_code == 200
    assert fetched.json()["dry_run"] is True

    # Exact replay returns same run with zero second dispatch.
    replayed = await client.post(
        "/api/v1/runs",
        headers=_auth(ORG_A, USER_A1, idem_key="run-idem-1"),
        json=payload,
    )
    assert replayed.status_code == 201, replayed.text
    assert replayed.json()["run_id"] == run_id
    assert replayed.json()["replayed"] is True
    assert bridge.admit_calls == 1

    # Changed body on same key -> 409 without disclosing original objective.
    changed_body = await client.post(
        "/api/v1/runs",
        headers=_auth(ORG_A, USER_A1, idem_key="run-idem-1"),
        json={**payload, "objective": "Different objective"},
    )
    assert changed_body.status_code == 409, changed_body.text
    assert "circadian" not in changed_body.text.lower()
    assert run_id not in changed_body.text

    # Different user in same org with same key -> 409 without disclosing run.
    other_user = await client.post(
        "/api/v1/runs",
        headers=_auth(ORG_A, USER_A2, idem_key="run-idem-1"),
        json=payload,
    )
    assert other_user.status_code == 409, other_user.text
    assert "circadian" not in other_user.text.lower()
    assert run_id not in other_user.text


@pytest.mark.asyncio
async def test_post_runs_parent_restart_contract(mounted_stack) -> None:
    client, factory, _exec_service, _bridge = mounted_stack
    now = datetime.now(UTC)

    async with factory() as session:
        for run_id, org, user, status_val, reason in (
            ("parent-interrupted", ORG_A, USER_A1, "failed", "PROCESS_INTERRUPTED"),
            ("parent-live", ORG_A, USER_A1, "running", None),
            ("parent-foreign", ORG_B, USER_B1, "failed", "PROCESS_INTERRUPTED"),
        ):
            session.add(
                AgentRun(
                    run_id=run_id,
                    tenant_id=org,
                    organization_id=uuid.UUID(org),
                    workflow_definition_id=DEFAULT_RESEARCH_WORKFLOW_ID,
                    workflow_definition_version="1",
                    routing_policy_id="research.single-worker.policy",
                    routing_policy_version="1",
                    idempotency_key=f"seed-{run_id}",
                    requested_by=user,
                    status=status_val,
                    status_reason=reason,
                    started_at=now,
                    completed_at=now if status_val == "failed" else None,
                    created_at=now,
                    updated_at=now,
                )
            )
        await session.commit()

    base = {
        "workflow_id": DEFAULT_RESEARCH_WORKFLOW_ID,
        "objective": "Summarize recent literature on sleep and memory",
        "dry_run": True,
    }

    # Unknown parent -> 404
    missing = await client.post(
        "/api/v1/runs",
        headers=_auth(ORG_A, USER_A1, idem_key="restart-missing"),
        json={**base, "parent_run_id": "does-not-exist"},
    )
    assert missing.status_code == 404, missing.text

    # Foreign-tenant parent -> identical nondisclosing 404
    foreign = await client.post(
        "/api/v1/runs",
        headers=_auth(ORG_A, USER_A1, idem_key="restart-foreign"),
        json={**base, "parent_run_id": "parent-foreign"},
    )
    assert foreign.status_code == 404, foreign.text
    assert foreign.json() == missing.json()

    # Live parent -> 409
    live = await client.post(
        "/api/v1/runs",
        headers=_auth(ORG_A, USER_A1, idem_key="restart-live"),
        json={**base, "parent_run_id": "parent-live"},
    )
    assert live.status_code == 409, live.text
    assert live.json()["error"]["code"] == "PARENT_RUN_ACTIVE"

    # Interrupted parent -> 201 linked new run
    restarted = await client.post(
        "/api/v1/runs",
        headers=_auth(ORG_A, USER_A1, idem_key="restart-ok"),
        json={**base, "parent_run_id": "parent-interrupted"},
    )
    assert restarted.status_code == 201, restarted.text
    child_id = restarted.json()["run_id"]
    assert child_id != "parent-interrupted"
    assert restarted.json()["parent_run_id"] == "parent-interrupted"
    await _wait_run_terminal(factory, child_id)

    async with factory() as session:
        snap = await RunConfigSnapshotRepository(session).get_by_run(
            child_id, organization_id=ORG_A
        )
        assert snap is not None
        assert snap.configuration["launch"]["parent_run_id"] == "parent-interrupted"

    # GET /runs/{child_id} exposes parent_run_id
    detail = await client.get(f"/api/v1/runs/{child_id}", headers=_auth(ORG_A, USER_A1))
    assert detail.status_code == 200
    assert detail.json()["parent_run_id"] == "parent-interrupted"

    # Same key with different parent -> 409
    conflict = await client.post(
        "/api/v1/runs",
        headers=_auth(ORG_A, USER_A1, idem_key="restart-ok"),
        json={**base, "parent_run_id": None},
    )
    assert conflict.status_code == 409, conflict.text


@pytest.mark.asyncio
async def test_post_runs_cancel_is_tenant_scoped_idempotent_and_reflects_cancelling(
    mounted_stack,
) -> None:
    client, factory, _exec_service, bridge = mounted_stack
    now = datetime.now(UTC)

    # Seed durable-only runs (not in process memory): one running, one queued, one succeeded.
    async with factory() as session:
        for run_id, status_val, started_at, completed_at in (
            ("remote-running", "running", now, None),
            ("remote-queued", "queued", None, None),
            ("remote-done", "succeeded", now, now),
        ):
            session.add(
                AgentRun(
                    run_id=run_id,
                    tenant_id=ORG_A,
                    organization_id=uuid.UUID(ORG_A),
                    workflow_definition_id=DEFAULT_RESEARCH_WORKFLOW_ID,
                    workflow_definition_version="1",
                    routing_policy_id="research.single-worker.policy",
                    routing_policy_version="1",
                    idempotency_key=f"cancel-{run_id}",
                    requested_by=USER_A1,
                    status=status_val,
                    started_at=started_at,
                    completed_at=completed_at,
                    created_at=now,
                    updated_at=now,
                )
            )
        await session.commit()

    # Unknown and cross-tenant cancel -> identical 404.
    missing = await client.post(
        "/api/v1/runs/no-such-run/cancel", headers=_auth(ORG_B, USER_B1)
    )
    foreign = await client.post(
        "/api/v1/runs/remote-running/cancel", headers=_auth(ORG_B, USER_B1)
    )
    assert missing.status_code == 404
    assert foreign.status_code == 404
    assert foreign.json() == missing.json()

    # Cancelling a running durable run moves it to cancelling (not claiming refund/terminal).
    cancelling = await client.post(
        "/api/v1/runs/remote-running/cancel", headers=_auth(ORG_A, USER_A1)
    )
    assert cancelling.status_code == 200, cancelling.text
    assert cancelling.json()["status"] == "cancelling"
    assert cancelling.json()["cancellation_requested_at"] is not None

    # Idempotent repeat cancel on already-cancelling run returns cancelling cleanly.
    cancelling_again = await client.post(
        "/api/v1/runs/remote-running/cancel", headers=_auth(ORG_A, USER_A1)
    )
    assert cancelling_again.status_code == 200, cancelling_again.text
    assert cancelling_again.json()["status"] == "cancelling"

    # Cancelling a queued run moves it directly to cancelled.
    queued_cancel = await client.post(
        "/api/v1/runs/remote-queued/cancel", headers=_auth(ORG_A, USER_A1)
    )
    assert queued_cancel.status_code == 200, queued_cancel.text
    assert queued_cancel.json()["status"] == "cancelled"

    # Cancelling a terminal run is idempotent and leaves status unchanged.
    done_cancel = await client.post(
        "/api/v1/runs/remote-done/cancel", headers=_auth(ORG_A, USER_A1)
    )
    assert done_cancel.status_code == 200, done_cancel.text
    assert done_cancel.json()["status"] == "succeeded"

    # Cancelling an in-process held run cancels the live workflow task too.
    bridge.hold_event = asyncio.Event()
    bridge.started_event.clear()
    launched = await client.post(
        "/api/v1/runs",
        headers=_auth(ORG_A, USER_A1, idem_key="in-proc-cancel"),
        json={
            "workflow_id": DEFAULT_RESEARCH_WORKFLOW_ID,
            "objective": "Summarize recent literature on sleep and memory",
            "dry_run": True,
        },
    )
    assert launched.status_code == 201, launched.text
    live_run_id = launched.json()["run_id"]
    await asyncio.wait_for(bridge.started_event.wait(), timeout=2.0)

    cancelled_live = await client.post(
        f"/api/v1/runs/{live_run_id}/cancel", headers=_auth(ORG_A, USER_A1)
    )
    assert cancelled_live.status_code == 200, cancelled_live.text
    assert cancelled_live.json()["status"] in ("cancelling", "cancelled")

    settled = await _wait_run_terminal(factory, live_run_id)
    assert settled.status == "cancelled"


@pytest.mark.asyncio
async def test_research_results_survive_api_restart_via_persisted_artifact_and_isolate_tenants(
    mounted_stack,
) -> None:
    client, factory, exec_service, _bridge = mounted_stack

    # Create a draft project for ORG_A.
    created_project = await client.post(
        "/api/v1/research/projects",
        headers=_auth(ORG_A, USER_A1),
        json={
            "title": "Sleep Study",
            "query": {
                "text": "Summarize recent literature on sleep and memory",
                "domains": ["research"],
            },
        },
    )
    assert created_project.status_code == 201, created_project.text
    project_id = created_project.json()["id"]

    # Launch a run linked to that project and wait for it to finish and persist its report artifact.
    launched = await client.post(
        "/api/v1/runs",
        headers=_auth(ORG_A, USER_A1, idem_key="proj-results-1"),
        json={
            "workflow_id": DEFAULT_RESEARCH_WORKFLOW_ID,
            "objective": "Summarize recent literature on sleep and memory",
            "dry_run": True,
            "project_id": project_id,
        },
    )
    assert launched.status_code == 201, launched.text
    run_id = launched.json()["run_id"]
    settled = await _wait_run_terminal(factory, run_id)
    assert settled.status == "succeeded"

    # Simulate an API process restart by clearing all in-memory execution state.
    exec_service.active_executions.clear()

    # Results are still served durably from the persisted research_report artifact.
    results = await client.get(
        f"/api/v1/research/projects/{project_id}/results",
        headers=_auth(ORG_A, USER_A1),
    )
    assert results.status_code == 200, results.text
    body = results.json()
    assert body["project_id"] == project_id
    assert body["run_id"] == run_id
    assert body["artifact_id"]
    assert len(body["content_sha256"]) == 64
    assert body["results"]

    # Foreign tenant receives 404.
    foreign = await client.get(
        f"/api/v1/research/projects/{project_id}/results",
        headers=_auth(ORG_B, USER_B1),
    )
    assert foreign.status_code == 404, foreign.text

    # Tampered artifact content failing its digest is never served.
    async with factory() as session:
        artifact = (
            await session.execute(
                select(AgentArtifact).where(
                    AgentArtifact.run_id == run_id,
                    AgentArtifact.kind == "research_report",
                )
            )
        ).scalar_one()
        artifact.metadata_ = {
            **dict(artifact.metadata_ or {}),
            "content": json.dumps({"tampered": True}),
        }
        assert (
            hashlib.sha256(artifact.metadata_["content"].encode()).hexdigest()
            != artifact.content_sha256
        )
        await session.commit()

    tampered = await client.get(
        f"/api/v1/research/projects/{project_id}/results",
        headers=_auth(ORG_A, USER_A1),
    )
    assert tampered.status_code == 404, tampered.text


@pytest.mark.asyncio
async def test_evaluation_dispatch_defaults_enabled_with_deterministic_evaluators_only(
    mounted_stack, monkeypatch: pytest.MonkeyPatch
) -> None:
    _client, factory, _exec_service, _bridge = mounted_stack
    now = datetime.now(UTC)

    assert Settings().EVALUATION_DISPATCH_ENABLED is True
    assert settings.EVALUATION_DISPATCH_ENABLED is True
    assert [e.evaluator_id for e in build_default_registry().evaluators()] == [
        "claims.coverage"
    ]

    async with factory() as session:
        session.add(
            AgentRun(
                run_id="eval-default-run",
                tenant_id=ORG_A,
                organization_id=uuid.UUID(ORG_A),
                workflow_definition_id=DEFAULT_RESEARCH_WORKFLOW_ID,
                workflow_definition_version="1",
                routing_policy_id="research.single-worker.policy",
                routing_policy_version="1",
                idempotency_key="eval-default-1",
                requested_by=USER_A1,
                status="succeeded",
                started_at=now,
                completed_at=now,
                created_at=now,
                updated_at=now,
            )
        )
        await session.flush()
        await RunEventRepository(session).append_event(
            run_id="eval-default-run",
            organization_id=ORG_A,
            event_id="evt-default-on",
            aggregate_type="run",
            aggregate_id="eval-default-run",
            event_type=EVALUATION_TRIGGER_EVENT,
            event_type_version="1",
            occurred_at=now,
            producer="test",
            deduplication_key="evt-default-on",
            payload={},
            destinations=("redis",),
        )
        await session.commit()

    async with factory() as session:
        dests = sorted(
            (
                await session.execute(
                    select(AgentRunEventOutbox.destination).where(
                        AgentRunEventOutbox.event_id == "evt-default-on"
                    )
                )
            )
            .scalars()
            .all()
        )
    assert EVALUATION_DESTINATION in dests

    # Explicit opt-out still disables evaluation outbox rows.
    monkeypatch.setattr(settings, "EVALUATION_DISPATCH_ENABLED", False)
    async with factory() as session:
        await RunEventRepository(session).append_event(
            run_id="eval-default-run",
            organization_id=ORG_A,
            event_id="evt-explicit-off",
            aggregate_type="run",
            aggregate_id="eval-default-run",
            event_type=EVALUATION_TRIGGER_EVENT,
            event_type_version="1",
            occurred_at=now,
            producer="test",
            deduplication_key="evt-explicit-off",
            payload={},
            destinations=("redis",),
        )
        await session.commit()

    async with factory() as session:
        off_dests = sorted(
            (
                await session.execute(
                    select(AgentRunEventOutbox.destination).where(
                        AgentRunEventOutbox.event_id == "evt-explicit-off"
                    )
                )
            )
            .scalars()
            .all()
        )
    assert EVALUATION_DESTINATION not in off_dests


@pytest.mark.asyncio
async def test_post_runs_project_id_validation_and_symmetric_idempotency_conflicts(
    mounted_stack,
) -> None:
    client, factory, _exec_service, bridge = mounted_stack

    async def _create_project(org: str, user: str, title: str) -> str:
        resp = await client.post(
            "/api/v1/research/projects",
            headers=_auth(org, user),
            json={
                "title": title,
                "query": {
                    "text": "Summarize recent literature on sleep and memory",
                    "domains": ["research"],
                },
            },
        )
        assert resp.status_code == 201, resp.text
        return str(resp.json()["id"])

    p1 = await _create_project(ORG_A, USER_A1, "Project One")
    p2 = await _create_project(ORG_A, USER_A1, "Project Two")
    p_foreign = await _create_project(ORG_B, USER_B1, "Foreign Project")

    base = {
        "workflow_id": DEFAULT_RESEARCH_WORKFLOW_ID,
        "objective": "Summarize recent literature on sleep and memory",
        "dry_run": True,
    }

    # Unknown and foreign-org project_id -> identical nondisclosing 404.
    unknown_resp = await client.post(
        "/api/v1/runs",
        headers=_auth(ORG_A, USER_A1, idem_key="proj-unknown"),
        json={**base, "project_id": str(uuid.uuid4())},
    )
    foreign_resp = await client.post(
        "/api/v1/runs",
        headers=_auth(ORG_A, USER_A1, idem_key="proj-foreign"),
        json={**base, "project_id": p_foreign},
    )
    assert unknown_resp.status_code == 404, unknown_resp.text
    assert foreign_resp.status_code == 404, foreign_resp.text
    assert foreign_resp.json() == unknown_resp.json()
    assert bridge.admit_calls == 0

    # Launch bound to P1.
    bound = await client.post(
        "/api/v1/runs",
        headers=_auth(ORG_A, USER_A1, idem_key="proj-sym-p1"),
        json={**base, "project_id": p1},
    )
    assert bound.status_code == 201, bound.text
    run_p1 = bound.json()["run_id"]
    assert bound.json()["replayed"] is False
    await _wait_run_terminal(factory, run_p1)

    # Exact replay with P1 -> 201 replayed=True, zero second dispatch.
    replay_p1 = await client.post(
        "/api/v1/runs",
        headers=_auth(ORG_A, USER_A1, idem_key="proj-sym-p1"),
        json={**base, "project_id": p1},
    )
    assert replay_p1.status_code == 201, replay_p1.text
    assert replay_p1.json()["run_id"] == run_p1
    assert replay_p1.json()["replayed"] is True
    assert bridge.admit_calls == 1

    # P1 -> None must fail closed with 409 IDEMPOTENCY_CONFLICT.
    drop_project = await client.post(
        "/api/v1/runs",
        headers=_auth(ORG_A, USER_A1, idem_key="proj-sym-p1"),
        json=base,
    )
    assert drop_project.status_code == 409, drop_project.text
    assert drop_project.json()["error"]["code"] == "IDEMPOTENCY_CONFLICT"

    # P1 -> P2 must fail closed with 409 IDEMPOTENCY_CONFLICT.
    swap_project = await client.post(
        "/api/v1/runs",
        headers=_auth(ORG_A, USER_A1, idem_key="proj-sym-p1"),
        json={**base, "project_id": p2},
    )
    assert swap_project.status_code == 409, swap_project.text
    assert swap_project.json()["error"]["code"] == "IDEMPOTENCY_CONFLICT"

    # Launch without project_id (None).
    unbound = await client.post(
        "/api/v1/runs",
        headers=_auth(ORG_A, USER_A1, idem_key="proj-sym-none"),
        json=base,
    )
    assert unbound.status_code == 201, unbound.text
    run_none = unbound.json()["run_id"]
    assert unbound.json()["replayed"] is False
    await _wait_run_terminal(factory, run_none)

    # None -> None replays cleanly.
    replay_none = await client.post(
        "/api/v1/runs",
        headers=_auth(ORG_A, USER_A1, idem_key="proj-sym-none"),
        json=base,
    )
    assert replay_none.status_code == 201, replay_none.text
    assert replay_none.json()["run_id"] == run_none
    assert replay_none.json()["replayed"] is True

    # None -> P1 must fail closed with 409 IDEMPOTENCY_CONFLICT.
    add_project = await client.post(
        "/api/v1/runs",
        headers=_auth(ORG_A, USER_A1, idem_key="proj-sym-none"),
        json={**base, "project_id": p1},
    )
    assert add_project.status_code == 409, add_project.text
    assert add_project.json()["error"]["code"] == "IDEMPOTENCY_CONFLICT"


@pytest.mark.asyncio
async def test_post_runs_concurrent_same_key_coalesces_integrity_error_and_conflicts_on_mismatch(
    mounted_stack, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, factory, exec_service, bridge = mounted_stack
    original_route = exec_service.masr_router.route

    async def _run_raced_pair(
        key: str, payload_a: dict[str, Any], payload_b: dict[str, Any]
    ) -> tuple[httpx.Response, httpx.Response]:
        entered = 0
        both_past_precheck = asyncio.Event()

        async def _synchronized_route(*args: Any, **kwargs: Any) -> Any:
            nonlocal entered
            entered += 1
            if entered >= 2:
                both_past_precheck.set()
            await asyncio.wait_for(both_past_precheck.wait(), timeout=2.0)
            return await original_route(*args, **kwargs)

        monkeypatch.setattr(exec_service.masr_router, "route", _synchronized_route)
        try:
            resp_a, resp_b = await asyncio.gather(
                client.post(
                    "/api/v1/runs",
                    headers=_auth(ORG_A, USER_A1, idem_key=key),
                    json=payload_a,
                ),
                client.post(
                    "/api/v1/runs",
                    headers=_auth(ORG_A, USER_A1, idem_key=key),
                    json=payload_b,
                ),
            )
        finally:
            monkeypatch.setattr(exec_service.masr_router, "route", original_route)
        return resp_a, resp_b

    same_payload = {
        "workflow_id": DEFAULT_RESEARCH_WORKFLOW_ID,
        "objective": "Summarize recent literature on sleep and memory",
        "dry_run": True,
    }
    resp_a, resp_b = await _run_raced_pair(
        "concurrent-same-key", same_payload, same_payload
    )
    assert resp_a.status_code == 201, resp_a.text
    assert resp_b.status_code == 201, resp_b.text
    assert resp_a.json()["run_id"] == resp_b.json()["run_id"]
    assert sorted([resp_a.json()["replayed"], resp_b.json()["replayed"]]) == [
        False,
        True,
    ]
    await _wait_run_terminal(factory, resp_a.json()["run_id"])
    assert bridge.execute_calls == 1

    # Mismatched body racing on the same key: one wins (201), loser gets 409.
    mismatch_a, mismatch_b = await _run_raced_pair(
        "concurrent-mismatch-key",
        {
            "workflow_id": DEFAULT_RESEARCH_WORKFLOW_ID,
            "objective": "Summarize literature on topic alpha",
            "dry_run": True,
        },
        {
            "workflow_id": DEFAULT_RESEARCH_WORKFLOW_ID,
            "objective": "Summarize literature on topic beta",
            "dry_run": True,
        },
    )
    statuses = sorted([mismatch_a.status_code, mismatch_b.status_code])
    assert statuses == [201, 409], (mismatch_a.text, mismatch_b.text)
    winner = mismatch_a if mismatch_a.status_code == 201 else mismatch_b
    loser = mismatch_b if mismatch_a.status_code == 201 else mismatch_a
    assert loser.json()["error"]["code"] == "IDEMPOTENCY_CONFLICT"
    assert winner.json()["run_id"] not in loser.text
    await _wait_run_terminal(factory, winner.json()["run_id"])


@pytest.mark.asyncio
async def test_post_runs_cancel_recovers_from_queued_to_running_transition_race(
    mounted_stack, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.api.services.direct_execution_service import ExecutionStatus
    from src.core.contracts import Attempt, Run, Task
    from src.core.contracts.states import AttemptStatus, RunStatus, TaskStatus

    client, factory, exec_service, _bridge = mounted_stack
    now = datetime.now(UTC)

    # 1) In-process QUEUED snapshot racing against a durable row that already moved to RUNNING.
    run_id = "race-inproc-queued-to-running"
    task_id = "task-race-inproc"
    attempt_id = "attempt-race-inproc"
    exec_id = "exec-race-inproc"
    async with factory() as session:
        session.add(
            AgentRun(
                run_id=run_id,
                tenant_id=ORG_A,
                organization_id=uuid.UUID(ORG_A),
                workflow_definition_id=DEFAULT_RESEARCH_WORKFLOW_ID,
                workflow_definition_version="1",
                routing_policy_id="research.single-worker.policy",
                routing_policy_version="1",
                idempotency_key=f"idem-{run_id}",
                requested_by=USER_A1,
                status="running",
                started_at=now,
                created_at=now,
                updated_at=now,
            )
        )
        session.add(
            AgentRunTask(
                task_id=task_id,
                run_id=run_id,
                organization_id=uuid.UUID(ORG_A),
                task_key=exec_id,
                task_type="research",
                objective="Test cancel race",
                idempotency_key=f"idem-{task_id}",
                status="running",
                started_at=now,
                created_at=now,
                updated_at=now,
            )
        )
        session.add(
            AgentTaskAttempt(
                attempt_id=attempt_id,
                task_id=task_id,
                run_id=run_id,
                organization_id=uuid.UUID(ORG_A),
                ordinal=1,
                idempotency_key=f"idem-{attempt_id}",
                status="running",
                started_at=now,
                created_at=now,
                updated_at=now,
            )
        )
        await session.commit()

    stale_run_contract = Run(
        run_id=run_id,
        tenant_id=ORG_A,
        workflow_definition_id=DEFAULT_RESEARCH_WORKFLOW_ID,
        workflow_definition_version="1",
        routing_policy_id="research.single-worker.policy",
        routing_policy_version="1",
        idempotency_key=f"idem-{run_id}",
        requested_by=USER_A1,
        status=RunStatus.QUEUED,
        created_at=now,
        updated_at=now,
    )
    stale_task_contract = Task(
        task_id=task_id,
        run_id=run_id,
        task_key=exec_id,
        task_type="research",
        objective="Test cancel race",
        idempotency_key=f"idem-{task_id}",
        status=TaskStatus.READY,
        created_at=now,
        updated_at=now,
    )
    stale_attempt_contract = Attempt(
        attempt_id=attempt_id,
        task_id=task_id,
        ordinal=1,
        idempotency_key=f"idem-{attempt_id}",
        status=AttemptStatus.CREATED,
        created_at=now,
        updated_at=now,
    )
    live_exec = ExecutionStatus(
        execution_id=exec_id,
        project_id=str(uuid.uuid4()),
        status="pending",
        organization_id=ORG_A,
        run_id=run_id,
    )
    live_exec._run = stale_run_contract
    live_exec._task = stale_task_contract
    live_exec._attempt = stale_attempt_contract
    exec_service.active_executions[exec_id] = live_exec
    exec_service._execution_ids_by_run_id[run_id] = exec_id

    gate = asyncio.Event()
    workflow_task = asyncio.create_task(gate.wait())
    exec_service._workflow_tasks[exec_id] = workflow_task

    try:
        resp = await client.post(
            f"/api/v1/runs/{run_id}/cancel", headers=_auth(ORG_A, USER_A1)
        )
        assert resp.status_code == 200, resp.text
        assert resp.json()["status"] == "cancelling"
        assert resp.json()["cancellation_requested_at"] is not None
        await asyncio.sleep(0)
        assert workflow_task.cancelled()
    finally:
        if not workflow_task.done():
            workflow_task.cancel()
        exec_service._workflow_tasks.pop(exec_id, None)
        exec_service.active_executions.pop(exec_id, None)
        exec_service._execution_ids_by_run_id.pop(run_id, None)

    # 2) Durable-only QUEUED -> RUNNING race between rehydration and persist commit.
    durable_race_id = "race-durable-queued-to-running"
    durable_task_id = "task-race-durable"
    durable_attempt_id = "attempt-race-durable"
    async with factory() as session:
        session.add(
            AgentRun(
                run_id=durable_race_id,
                tenant_id=ORG_A,
                organization_id=uuid.UUID(ORG_A),
                workflow_definition_id=DEFAULT_RESEARCH_WORKFLOW_ID,
                workflow_definition_version="1",
                routing_policy_id="research.single-worker.policy",
                routing_policy_version="1",
                idempotency_key=f"idem-{durable_race_id}",
                requested_by=USER_A1,
                status="queued",
                created_at=now,
                updated_at=now,
            )
        )
        session.add(
            AgentRunTask(
                task_id=durable_task_id,
                run_id=durable_race_id,
                organization_id=uuid.UUID(ORG_A),
                task_key="exec-race-durable",
                task_type="research",
                objective="Test durable cancel race",
                idempotency_key=f"idem-{durable_task_id}",
                status="ready",
                created_at=now,
                updated_at=now,
            )
        )
        session.add(
            AgentTaskAttempt(
                attempt_id=durable_attempt_id,
                task_id=durable_task_id,
                run_id=durable_race_id,
                organization_id=uuid.UUID(ORG_A),
                ordinal=1,
                idempotency_key=f"idem-{durable_attempt_id}",
                status="created",
                created_at=now,
                updated_at=now,
            )
        )
        await session.commit()

    original_persist = exec_service._persist_cancellation
    injected_race = False

    async def _advance_to_running_once(execution_status: ExecutionStatus) -> Any:
        nonlocal injected_race
        if not injected_race and execution_status.run_id == durable_race_id:
            injected_race = True
            async with factory() as db:
                row = (
                    await db.execute(
                        select(AgentRun).where(AgentRun.run_id == durable_race_id)
                    )
                ).scalar_one()
                task_row = (
                    await db.execute(
                        select(AgentRunTask).where(
                            AgentRunTask.task_id == durable_task_id
                        )
                    )
                ).scalar_one()
                attempt_row = (
                    await db.execute(
                        select(AgentTaskAttempt).where(
                            AgentTaskAttempt.attempt_id == durable_attempt_id
                        )
                    )
                ).scalar_one()
                row.status = "running"
                row.started_at = now
                task_row.status = "running"
                task_row.started_at = now
                attempt_row.status = "running"
                attempt_row.started_at = now
                await db.commit()
        return await original_persist(execution_status)

    monkeypatch.setattr(exec_service, "_persist_cancellation", _advance_to_running_once)
    durable_resp = await client.post(
        f"/api/v1/runs/{durable_race_id}/cancel", headers=_auth(ORG_A, USER_A1)
    )
    assert injected_race is True
    assert durable_resp.status_code == 200, durable_resp.text
    assert durable_resp.json()["status"] == "cancelling"
    assert durable_resp.json()["cancellation_requested_at"] is not None


@pytest.mark.asyncio
async def test_post_runs_cancel_durable_only_rehydrated_with_task_and_attempt(
    mounted_stack,
) -> None:
    client, factory, exec_service, _bridge = mounted_stack
    now = datetime.now(UTC)
    run_id = "remote-rehydrated-running"
    task_id = "task-remote-rehydrated"
    attempt_id = "attempt-remote-rehydrated"

    async with factory() as session:
        session.add(
            AgentRun(
                run_id=run_id,
                tenant_id=ORG_A,
                organization_id=uuid.UUID(ORG_A),
                workflow_definition_id=DEFAULT_RESEARCH_WORKFLOW_ID,
                workflow_definition_version="1",
                routing_policy_id="research.single-worker.policy",
                routing_policy_version="1",
                idempotency_key=f"idem-{run_id}",
                requested_by=USER_A1,
                status="running",
                started_at=now,
                created_at=now,
                updated_at=now,
            )
        )
        session.add(
            AgentRunTask(
                task_id=task_id,
                run_id=run_id,
                organization_id=uuid.UUID(ORG_A),
                task_key="exec-remote-rehydrated",
                task_type="research",
                objective="Multi-replica durable cancel",
                idempotency_key=f"idem-{task_id}",
                status="running",
                started_at=now,
                created_at=now,
                updated_at=now,
            )
        )
        session.add(
            AgentTaskAttempt(
                attempt_id=attempt_id,
                task_id=task_id,
                run_id=run_id,
                organization_id=uuid.UUID(ORG_A),
                ordinal=1,
                idempotency_key=f"idem-{attempt_id}",
                status="running",
                started_at=now,
                created_at=now,
                updated_at=now,
            )
        )
        await session.commit()

    assert run_id not in exec_service._execution_ids_by_run_id

    resp = await client.post(
        f"/api/v1/runs/{run_id}/cancel", headers=_auth(ORG_A, USER_A1)
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()["status"] == "cancelling"
    assert resp.json()["cancellation_requested_at"] is not None

    async with factory() as session:
        run_row = (
            await session.execute(select(AgentRun).where(AgentRun.run_id == run_id))
        ).scalar_one()
        task_row = (
            await session.execute(
                select(AgentRunTask).where(AgentRunTask.task_id == task_id)
            )
        ).scalar_one()
        attempt_row = (
            await session.execute(
                select(AgentTaskAttempt).where(
                    AgentTaskAttempt.attempt_id == attempt_id
                )
            )
        ).scalar_one()
        assert run_row.status == "cancelling"
        assert task_row.status == "cancelling"
        assert attempt_row.status == "cancelling"


@pytest.mark.asyncio
async def test_research_results_prefers_latest_linked_run_and_skips_invalidated_artifacts(
    mounted_stack,
) -> None:
    client, factory, exec_service, _bridge = mounted_stack

    created_project = await client.post(
        "/api/v1/research/projects",
        headers=_auth(ORG_A, USER_A1),
        json={
            "title": "Ordering & Invalidation Study",
            "query": {
                "text": "Summarize recent literature on sleep and memory",
                "domains": ["research"],
            },
        },
    )
    assert created_project.status_code == 201, created_project.text
    project_id = created_project.json()["id"]

    # First run R1 linked to the project and pinned in project_metadata["run_id"].
    first = await client.post(
        "/api/v1/runs",
        headers=_auth(ORG_A, USER_A1, idem_key="proj-order-r1"),
        json={
            "workflow_id": DEFAULT_RESEARCH_WORKFLOW_ID,
            "objective": "Summarize recent literature on sleep and memory",
            "dry_run": True,
            "project_id": project_id,
        },
    )
    assert first.status_code == 201, first.text
    r1_id = first.json()["run_id"]
    assert (await _wait_run_terminal(factory, r1_id)).status == "succeeded"

    async with factory() as session:
        from datetime import timedelta

        proj_row = (
            await session.execute(
                select(DBResearchProject).where(
                    DBResearchProject.id == uuid.UUID(project_id)
                )
            )
        ).scalar_one()
        proj_row.project_metadata = {
            **dict(proj_row.project_metadata or {}),
            "run_id": r1_id,
        }
        r1_tasks = (
            (
                await session.execute(
                    select(AgentRunTask).where(AgentRunTask.run_id == r1_id)
                )
            )
            .scalars()
            .all()
        )
        for t in r1_tasks:
            t.created_at = t.created_at - timedelta(seconds=10)
        await session.commit()

    # Second, newer run R2 launched via POST /api/v1/runs with project_id.
    await asyncio.sleep(0.02)
    second = await client.post(
        "/api/v1/runs",
        headers=_auth(ORG_A, USER_A1, idem_key="proj-order-r2"),
        json={
            "workflow_id": DEFAULT_RESEARCH_WORKFLOW_ID,
            "objective": "Summarize recent literature on sleep and memory",
            "dry_run": True,
            "project_id": project_id,
        },
    )
    assert second.status_code == 201, second.text
    r2_id = second.json()["run_id"]
    assert (await _wait_run_terminal(factory, r2_id)).status == "succeeded"

    exec_service.active_executions.clear()

    # Must return R2 (the newer run), not be shadowed by stale project_metadata["run_id"] == R1.
    latest = await client.get(
        f"/api/v1/research/projects/{project_id}/results",
        headers=_auth(ORG_A, USER_A1),
    )
    assert latest.status_code == 200, latest.text
    assert latest.json()["run_id"] == r2_id

    # Mark R2's research_report artifact invalidated -> must be excluded and fall back to R1.
    async with factory() as session:
        r2_artifact = (
            await session.execute(
                select(AgentArtifact).where(
                    AgentArtifact.run_id == r2_id,
                    AgentArtifact.kind == "research_report",
                )
            )
        ).scalar_one()
        r2_artifact.status = "invalidated"
        await session.commit()

    after_invalidation = await client.get(
        f"/api/v1/research/projects/{project_id}/results",
        headers=_auth(ORG_A, USER_A1),
    )
    assert after_invalidation.status_code == 200, after_invalidation.text
    assert after_invalidation.json()["run_id"] == r1_id


def _create_sqlite_pool_engine(
    tmp_path: Path,
    pool_mode: str,
) -> tuple[AsyncEngine, dict[str, int]]:
    from sqlalchemy import event
    from sqlalchemy.pool import NullPool, StaticPool

    if pool_mode == "null_pool":
        engine = create_async_engine(
            f"sqlite+aiosqlite:///{tmp_path / 'runs_project_nullpool.db'}",
            poolclass=NullPool,
        )
    else:
        engine = create_async_engine(
            "sqlite+aiosqlite:///:memory:",
            poolclass=StaticPool,
        )

    pool_tracker: dict[str, int] = {
        "active": 0,
        "checkouts": 0,
        "checkins": 0,
    }

    @event.listens_for(engine.sync_engine, "checkout")
    def _on_checkout(_dbapi_conn: Any, _conn_rec: Any, _conn_proxy: Any) -> None:
        pool_tracker["active"] += 1
        pool_tracker["checkouts"] += 1

    @event.listens_for(engine.sync_engine, "checkin")
    def _on_checkin(_dbapi_conn: Any, _conn_rec: Any) -> None:
        pool_tracker["active"] -= 1
        pool_tracker["checkins"] += 1

    return engine, pool_tracker


def _make_sqlite_pool_session_override(
    factory: async_sessionmaker[AsyncSession],
    pool_mode: str,
) -> Callable[[], AsyncIterator[AsyncSession]]:
    from src.models.db.session import sqlite_static_pool_lock

    async def session_override() -> AsyncIterator[AsyncSession]:
        if pool_mode == "static_pool_scoped":
            session_cm = factory()
            async with sqlite_static_pool_lock(session_cm), session_cm as db:
                try:
                    yield db
                    await db.commit()
                except Exception:
                    await db.rollback()
                    raise
                finally:
                    await db.close()
        else:
            async with factory() as db:
                yield db

    return session_override


def _restore_app_state_attr(state: Any, name: str, prev: Any) -> None:
    if prev is not None:
        setattr(state, name, prev)
    elif hasattr(state, name):
        delattr(state, name)


@pytest_asyncio.fixture
async def sqlite_pool_stack(
    tmp_path: Path,
    request: pytest.FixtureRequest,
) -> AsyncIterator[
    tuple[
        str,
        httpx.AsyncClient,
        AsyncEngine,
        async_sessionmaker[AsyncSession],
        DirectExecutionService,
        _CountingBridge,
        list[dict[str, int]],
        dict[str, int],
    ]
]:
    from src.api.main import app
    from src.models.db.session import sqlite_static_pool_active_checkouts

    pool_mode: str = request.param
    engine, pool_tracker = _create_sqlite_pool_engine(tmp_path, pool_mode)

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all, tables=_TABLES)
    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    bridge = _CountingBridge()
    resolver = PersistedExecutionAuthorityResolver(session_factory=factory)
    router = MASRouter(
        config=settings_to_router_config(get_settings(), fixture_mode=True)
    )
    exec_service = DirectExecutionService(
        masr_router=router,
        supervisor_bridge=bridge,
        supervisor_factory=Mock(),
        session_factory=factory,
        execution_authority_resolver=resolver,
        execution_plan_compiler=ExecutionPlanCompiler(),
    )
    catalog = ExecutableWorkflowCatalog(
        default_workflow_entries(), registered_workers=tuple(AGENT_KEYS)
    )
    launch_service = WorkflowLaunchService(
        catalog,
        execution_service=exec_service,
        session_factory=factory,
    )

    observed_checkouts_at_launch: list[dict[str, int]] = []
    orig_launch = launch_service.launch

    async def _observing_launch(*args: Any, **kwargs: Any) -> Any:
        observed_checkouts_at_launch.append(
            {
                "active": pool_tracker["active"],
                "checkouts": pool_tracker["checkouts"],
                "checkins": pool_tracker["checkins"],
                "static_active": sqlite_static_pool_active_checkouts(engine),
            }
        )
        return await orig_launch(*args, **kwargs)

    launch_service.launch = _observing_launch  # type: ignore[method-assign]

    session_override = _make_sqlite_pool_session_override(factory, pool_mode)

    prev_exec = getattr(app.state, "direct_execution_service", None)
    prev_launch = getattr(app.state, "workflow_launch_service", None)
    app.state.direct_execution_service = exec_service
    app.state.workflow_launch_service = launch_service
    app.dependency_overrides[get_jwt_service] = _ScopedJWT
    app.dependency_overrides[get_session] = session_override

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            yield (
                pool_mode,
                client,
                engine,
                factory,
                exec_service,
                bridge,
                observed_checkouts_at_launch,
                pool_tracker,
            )
    finally:
        app.dependency_overrides.pop(get_jwt_service, None)
        app.dependency_overrides.pop(get_session, None)
        _restore_app_state_attr(app.state, "direct_execution_service", prev_exec)
        _restore_app_state_attr(app.state, "workflow_launch_service", prev_launch)
        await exec_service.close()
        await engine.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "sqlite_pool_stack",
    ["null_pool", "static_pool_raw", "static_pool_scoped"],
    indirect=True,
)
async def test_post_runs_project_bound_launch_replay_and_exclusivity_across_sqlite_pools(
    sqlite_pool_stack: tuple[
        str,
        httpx.AsyncClient,
        AsyncEngine,
        async_sessionmaker[AsyncSession],
        _CountingBridge,
        list[dict[str, int]],
        dict[str, int],
    ],
) -> None:
    from src.models.db.session import (
        sqlite_static_pool_active_checkouts,
        tenant_session,
    )

    (
        pool_mode,
        client,
        engine,
        factory,
        exec_service,
        bridge,
        observed_checkouts_at_launch,
        pool_tracker,
    ) = sqlite_pool_stack

    async def _drain_background_tasks() -> None:
        while exec_service._background_tasks:
            await asyncio.gather(
                *list(exec_service._background_tasks), return_exceptions=True
            )

    async def _create_project(org_id: str, user_id: str, title: str) -> str:
        resp = await client.post(
            "/api/v1/research/projects",
            headers=_auth(org_id, user_id),
            json={
                "title": title,
                "query": {
                    "text": "Summarize recent literature on sleep and memory",
                    "domains": ["research"],
                },
            },
        )
        assert resp.status_code == 201, resp.text
        return str(resp.json()["id"])

    p1 = await _create_project(ORG_A, USER_A1, f"Pool {pool_mode} P1")
    p2 = await _create_project(ORG_A, USER_A1, f"Pool {pool_mode} P2")
    p_foreign = await _create_project(ORG_B, USER_B1, f"Pool {pool_mode} Foreign")

    base = {
        "workflow_id": DEFAULT_RESEARCH_WORKFLOW_ID,
        "objective": "Summarize recent literature on sleep and memory",
        "dry_run": True,
    }

    # Unknown and foreign-org project_id fail closed with 404, actually checking out
    # and returning the validation connection with no active checkout left behind.
    before_404_co = pool_tracker["checkouts"]
    before_404_ci = pool_tracker["checkins"]
    unknown = await client.post(
        "/api/v1/runs",
        headers=_auth(ORG_A, USER_A1, idem_key=f"{pool_mode}-unknown"),
        json={**base, "project_id": str(uuid.uuid4())},
    )
    foreign = await client.post(
        "/api/v1/runs",
        headers=_auth(ORG_A, USER_A1, idem_key=f"{pool_mode}-foreign"),
        json={**base, "project_id": p_foreign},
    )
    assert unknown.status_code == 404, unknown.text
    assert foreign.status_code == 404, foreign.text
    assert pool_tracker["checkouts"] >= before_404_co + 2
    assert pool_tracker["checkins"] >= before_404_ci + 2
    assert pool_tracker["checkins"] == pool_tracker["checkouts"]
    assert pool_tracker["active"] == 0
    assert sqlite_static_pool_active_checkouts(engine) == 0

    # Project-bound launch must check out for validation, return that checkout BEFORE launch,
    # and return 201.
    before_launch_co = pool_tracker["checkouts"]
    before_launch_ci = pool_tracker["checkins"]
    created = await client.post(
        "/api/v1/runs",
        headers=_auth(ORG_A, USER_A1, idem_key=f"{pool_mode}-p1"),
        json={**base, "project_id": p1},
    )
    assert created.status_code == 201, created.text
    run_id = created.json()["run_id"]
    assert created.json()["replayed"] is False
    assert len(observed_checkouts_at_launch) == 1
    first_obs = observed_checkouts_at_launch[0]
    assert first_obs["checkouts"] > before_launch_co
    assert first_obs["checkins"] > before_launch_ci
    assert first_obs["checkins"] == first_obs["checkouts"]
    assert first_obs["active"] == 0
    assert first_obs["static_active"] == 0
    assert (await _wait_run_terminal(factory, run_id)).status == "succeeded"
    await _drain_background_tasks()

    # Exact replay with project_id -> 201 replayed=True, no second admission,
    # and validation checkout again returned before launch.
    before_replay_co = pool_tracker["checkouts"]
    before_replay_ci = pool_tracker["checkins"]
    replay = await client.post(
        "/api/v1/runs",
        headers=_auth(ORG_A, USER_A1, idem_key=f"{pool_mode}-p1"),
        json={**base, "project_id": p1},
    )
    assert replay.status_code == 201, replay.text
    assert replay.json()["run_id"] == run_id
    assert replay.json()["replayed"] is True
    assert bridge.admit_calls == 1
    assert len(observed_checkouts_at_launch) == 2
    replay_obs = observed_checkouts_at_launch[1]
    assert replay_obs["checkouts"] > before_replay_co
    assert replay_obs["checkins"] > before_replay_ci
    assert replay_obs["checkins"] == replay_obs["checkouts"]
    assert replay_obs["active"] == 0
    assert replay_obs["static_active"] == 0

    # Mismatched project_id on same key -> 409 IDEMPOTENCY_CONFLICT.
    swap = await client.post(
        "/api/v1/runs",
        headers=_auth(ORG_A, USER_A1, idem_key=f"{pool_mode}-p1"),
        json={**base, "project_id": p2},
    )
    assert swap.status_code == 409, swap.text
    assert swap.json()["error"]["code"] == "IDEMPOTENCY_CONFLICT"

    drop = await client.post(
        "/api/v1/runs",
        headers=_auth(ORG_A, USER_A1, idem_key=f"{pool_mode}-p1"),
        json=base,
    )
    assert drop.status_code == 409, drop.text
    assert drop.json()["error"]["code"] == "IDEMPOTENCY_CONFLICT"

    # Concurrent project-bound launch on same key coalesces cleanly under both pools.
    resp_a, resp_b = await asyncio.gather(
        client.post(
            "/api/v1/runs",
            headers=_auth(ORG_A, USER_A1, idem_key=f"{pool_mode}-race"),
            json={**base, "project_id": p1},
        ),
        client.post(
            "/api/v1/runs",
            headers=_auth(ORG_A, USER_A1, idem_key=f"{pool_mode}-race"),
            json={**base, "project_id": p1},
        ),
    )
    assert resp_a.status_code == 201, resp_a.text
    assert resp_b.status_code == 201, resp_b.text
    assert resp_a.json()["run_id"] == resp_b.json()["run_id"]
    assert sorted([resp_a.json()["replayed"], resp_b.json()["replayed"]]) == [
        False,
        True,
    ]
    assert (await _wait_run_terminal(factory, resp_a.json()["run_id"])).status == (
        "succeeded"
    )
    await _drain_background_tasks()
    assert bridge.execute_calls == 2
    assert pool_tracker["active"] == 0

    # Prove checkout/checkin instrumentation is non-vacuous under BOTH NullPool and StaticPool,
    # and that StaticPool exclusivity remains enforced when holding an open checkout.
    async with factory() as outer_session:
        await outer_session.execute(select(DBResearchProject.id).limit(1))
        assert pool_tracker["active"] == 1
        if pool_mode != "null_pool":
            assert sqlite_static_pool_active_checkouts(engine) == 1
            with pytest.raises(RuntimeError, match="StaticPool"):
                async with tenant_session(factory, ORG_A) as inner_session:
                    await inner_session.execute(select(DBResearchProject.id).limit(1))
        await outer_session.rollback()
        assert pool_tracker["active"] == 0
    assert sqlite_static_pool_active_checkouts(engine) == 0
