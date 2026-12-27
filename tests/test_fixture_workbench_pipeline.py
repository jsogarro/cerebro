"""End-to-end backend proof for the offline fixture workbench pipeline.

Exercises the real HTTP launch route, WorkflowLaunchService admission,
DirectExecutionService durable persistence, MASRSupervisorBridge,
LiteratureReviewAgent, ToolBoundary, SessionToolAuditStore,
SearchEvidenceRecorder, FilesystemSnapshotStore, EvaluationDispatcher with
fixture.claim_support@1, run read projections, digest-checked evidence
excerpts, restart durability, and held-worker cancellation — with zero paid
provider calls and zero fixture_result shortcuts.
"""

from __future__ import annotations

import asyncio
import hashlib
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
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

from src.agents import llm_worker_base
from src.agents.integrations import mcp_tool_specs
from src.ai_brain.integration.masr_supervisor_bridge import MASRSupervisorBridge
from src.ai_brain.router.execution_plan_compiler import ExecutionPlanCompiler
from src.ai_brain.router.factory import settings_to_router_config
from src.ai_brain.router.masr import MASRouter
from src.api.services import component_catalog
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
from src.core.config import get_settings, settings
from src.core.evaluation.dispatcher import EvaluationDispatcher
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
from src.models.db.tool_invocation import AgentToolInvocation
from src.models.db.workflow_checkpoint import WorkflowCheckpoint
from tests.e2e.fixture_workbench import (
    FIXTURE_EXACT_QUOTE,
    FIXTURE_HOLD_SENTINEL,
    FIXTURE_MANIFEST_PATH,
    FIXTURE_SOURCE_SHA256,
    FIXTURE_SUPPORTED_CLAIM,
    install_fixture_workbench_adapters,
)

ORG_A = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
ORG_B = "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb"
USER_A = "11111111-1111-1111-1111-111111111111"
USER_B = "22222222-2222-2222-2222-222222222221"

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
    AgentToolInvocation.__table__,
    AgentArtifact.__table__,
    AgentEvidence.__table__,
    AgentClaimSupport.__table__,
    AgentEvaluationResult.__table__,
    ModelCallReservation.__table__,
]


class _ScopedJWT:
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


def _auth(org_id: str, user_id: str, *, idem_key: str | None = None) -> dict[str, str]:
    headers = {"Authorization": f"Bearer {org_id}|{user_id}"}
    if idem_key is not None:
        headers["Idempotency-Key"] = idem_key
    return headers


async def _wait_terminal(
    factory: async_sessionmaker[AsyncSession], run_id: str
) -> AgentRun:
    for _ in range(400):
        async with factory() as session:
            row = (
                await session.execute(select(AgentRun).where(AgentRun.run_id == run_id))
            ).scalar_one_or_none()
            if row is not None and row.status in ("succeeded", "failed", "cancelled"):
                return row
        await asyncio.sleep(0.02)
    raise AssertionError(f"run {run_id} did not reach a terminal state")


@pytest_asyncio.fixture
async def fixture_workbench_stack(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[
    tuple[httpx.AsyncClient, async_sessionmaker[AsyncSession], DirectExecutionService]
]:
    from src.api.main import app

    manifest_text = FIXTURE_MANIFEST_PATH.read_text(encoding="utf-8")
    manifest_sha = hashlib.sha256(manifest_text.encode("utf-8")).hexdigest()
    snapshot_dir = tmp_path / "snapshots"
    snapshot_dir.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(settings, "SOURCE_SNAPSHOT_DIR", str(snapshot_dir))
    monkeypatch.setattr(
        settings, "CLAIM_SUPPORT_FIXTURE_MANIFEST", str(FIXTURE_MANIFEST_PATH)
    )
    monkeypatch.setattr(settings, "CLAIM_SUPPORT_FIXTURE_MANIFEST_SHA256", manifest_sha)
    monkeypatch.setattr(settings, "MCP_TOOL_PATH_ENABLED", True)

    orig_deepseek = component_catalog._PROVIDER_COMPONENTS["deepseek"]
    orig_search_prop = mcp_tool_specs.ResearchToolSet.academic_search
    orig_citation_prop = mcp_tool_specs.ResearchToolSet.citation
    install_fixture_workbench_adapters()

    engine: AsyncEngine = create_async_engine(
        f"sqlite+aiosqlite:///{tmp_path / 'fixture_workbench.db'}"
    )
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all, tables=_TABLES)
    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    registry = component_catalog.build_application_component_registry()
    bridge = MASRSupervisorBridge(
        component_registry=registry,
        session_factory=factory,
    )
    resolver = PersistedExecutionAuthorityResolver(session_factory=factory)
    router = MASRouter(
        config=settings_to_router_config(get_settings(), fixture_mode=True)
    )
    exec_service = DirectExecutionService(
        masr_router=router,
        supervisor_bridge=bridge,
        supervisor_factory=Mock(),
        session_factory=factory,
        component_registry=registry,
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
            transport=httpx.ASGITransport(app=app), base_url="http://fixture-test"
        ) as client:
            yield client, factory, exec_service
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
        component_catalog._PROVIDER_COMPONENTS["deepseek"] = orig_deepseek
        component_catalog.get_default_component_registry.cache_clear()
        llm_worker_base._PLAN_ROUTERS.clear()
        mcp_tool_specs.ResearchToolSet.academic_search = orig_search_prop  # type: ignore[method-assign]
        mcp_tool_specs.ResearchToolSet.citation = orig_citation_prop  # type: ignore[method-assign]


@pytest.mark.asyncio
async def test_fixture_workbench_full_pipeline_containment_restart_and_cancel(
    fixture_workbench_stack,
) -> None:
    client, factory, exec_service = fixture_workbench_stack

    # 1. Launch live-mode run against fixture providers through real POST /api/v1/runs.
    launched = await client.post(
        "/api/v1/runs",
        headers=_auth(ORG_A, USER_A, idem_key="fixture_golden_one"),
        json={
            "workflow_id": DEFAULT_RESEARCH_WORKFLOW_ID,
            "objective": "Summarize recent literature on sleep and memory.",
            "dry_run": False,
            "budget": {"max_cost_usd": "0"},
        },
    )
    assert launched.status_code == 201, launched.text
    run_id = launched.json()["run_id"]
    assert launched.json()["dry_run"] is False

    settled = await _wait_terminal(factory, run_id)
    assert settled.status == "succeeded", settled.status_reason

    # 2. Verify real tool invocation, snapshot artifact, evidence, and research_report were persisted.
    async with factory() as session:
        invocations = (
            (
                await session.execute(
                    select(AgentToolInvocation).where(
                        AgentToolInvocation.run_id == run_id
                    )
                )
            )
            .scalars()
            .all()
        )
        report_artifact = (
            await session.execute(
                select(AgentArtifact).where(
                    AgentArtifact.run_id == run_id,
                    AgentArtifact.kind == "research_report",
                )
            )
        ).scalar_one()
    assert invocations, "expected real mediated ToolBoundary invocation"

    # 3. Run the real EvaluationDispatcher with build_default_registry() (fixture.claim_support@1 + claims.coverage).
    dispatcher = EvaluationDispatcher(
        session_factory=factory,
        registry=build_default_registry(),
    )
    written = await dispatcher.evaluate_run(
        run_id=run_id,
        organization_id=ORG_A,
        trigger="run.succeeded",
        artifact_id=report_artifact.artifact_id,
    )
    assert written >= 2

    # 4. Simulate API restart (clear in-memory execution state) and verify durable reads.
    exec_service.active_executions.clear()

    evals = (
        await client.get(
            f"/api/v1/runs/{run_id}/evaluations", headers=_auth(ORG_A, USER_A)
        )
    ).json()
    fixture_eval = next(
        e for e in evals["items"] if e["evaluator_id"] == "fixture.claim_support"
    )
    assert fixture_eval["status"] == "passed"
    assert fixture_eval["method"] == "deterministic"

    supported_claims = [
        c for c in evals["claim_supports"] if c["claim_text"] == FIXTURE_SUPPORTED_CLAIM
    ]
    # Appears in both finding_sources and key_findings in the canonical JSON report.
    assert len(supported_claims) == 2
    for verdict in supported_claims:
        assert verdict["status"] == "supported"
        assert verdict["producer_kind"] == "system"
        assert "method=containment" in verdict["explanation"]
        assert len(verdict["evidence_ids"]) == 1
    assert {v["evidence_ids"][0] for v in supported_claims} == {
        supported_claims[0]["evidence_ids"][0]
    }
    evidence_id = supported_claims[0]["evidence_ids"][0]

    artifacts = (
        await client.get(
            f"/api/v1/runs/{run_id}/artifacts", headers=_auth(ORG_A, USER_A)
        )
    ).json()
    report_view = next(a for a in artifacts["items"] if a["type"] == "research_report")
    assert report_view["content"] is not None
    assert evidence_id in report_view["evidence_ids"]
    assert any(
        c["claim_text"] == FIXTURE_SUPPORTED_CLAIM and c["status"] == "supported"
        for c in report_view["claims"]
    )

    evidence = (
        await client.get(
            f"/api/v1/runs/{run_id}/evidence", headers=_auth(ORG_A, USER_A)
        )
    ).json()
    ev_item = next(e for e in evidence["items"] if e["evidence_id"] == evidence_id)
    assert ev_item["content_sha256"] == FIXTURE_SOURCE_SHA256
    assert ev_item["locator"].startswith("bytes:0-")

    excerpt_resp = await client.get(
        f"/api/v1/runs/{run_id}/evidence/{evidence_id}/excerpt",
        headers=_auth(ORG_A, USER_A),
    )
    assert excerpt_resp.status_code == 200, excerpt_resp.text
    excerpt_body = excerpt_resp.json()
    assert excerpt_body["availability"] == "available"
    assert excerpt_body["content_sha256"] == FIXTURE_SOURCE_SHA256
    assert FIXTURE_EXACT_QUOTE in excerpt_body["excerpt"]

    # Tenant B cannot read ORG_A's run, evaluations, artifacts, or excerpt.
    for suffix in (
        "",
        "/evaluations",
        "/artifacts",
        "/evidence",
        f"/evidence/{evidence_id}/excerpt",
    ):
        denied = await client.get(
            f"/api/v1/runs/{run_id}{suffix}", headers=_auth(ORG_B, USER_B)
        )
        assert denied.status_code == 404, (suffix, denied.status_code)

    # 5. Held-worker cancellation transitions cleanly to cancelling/cancelled.
    held = await client.post(
        "/api/v1/runs",
        headers=_auth(ORG_A, USER_A, idem_key="fixture_cancel_one"),
        json={
            "workflow_id": DEFAULT_RESEARCH_WORKFLOW_ID,
            "objective": f"Summarize recent literature on held cancellation {FIXTURE_HOLD_SENTINEL}",
            "dry_run": False,
            "budget": {"max_cost_usd": "0"},
        },
    )
    assert held.status_code == 201, held.text
    held_run_id = held.json()["run_id"]
    await asyncio.sleep(0.1)

    cancelled = await client.post(
        f"/api/v1/runs/{held_run_id}/cancel", headers=_auth(ORG_A, USER_A)
    )
    assert cancelled.status_code == 200, cancelled.text
    assert cancelled.json()["status"] in ("cancelling", "cancelled")

    settled_held = await _wait_terminal(factory, held_run_id)
    assert settled_held.status == "cancelled"
