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
from typing import TypedDict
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
    FIXTURE_V2_METADATA_SENTINEL,
    FIXTURE_V2_PASSAGE_1_QUOTE,
    FIXTURE_V2_PASSAGE_2_QUOTE,
    FIXTURE_V2_SHARED_QUOTE,
    get_fixture_external_request_count,
    install_fixture_outbound_guard,
    install_fixture_workbench_adapters,
    is_outbound_network_blocked,
    reset_fixture_counters,
    uninstall_fixture_outbound_guard,
    uninstall_fixture_provider_readiness,
    uninstall_fixture_source_fetcher,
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
        uninstall_fixture_provider_readiness()
        uninstall_fixture_source_fetcher()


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
            "budget": {"max_cost_usd": "0.10"},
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
            "budget": {"max_cost_usd": "0.10"},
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


@pytest.mark.asyncio
async def test_fixture_outbound_guard_blocks_external_http_and_counts() -> None:
    reset_fixture_counters()
    install_fixture_outbound_guard()
    try:
        assert is_outbound_network_blocked() is True
        async with httpx.AsyncClient() as external_client:
            with pytest.raises(
                httpx.ConnectError, match="Outbound HTTP blocked in fixture mode"
            ):
                await external_client.get("https://api.pwnedpasswords.com/range/00000")
        assert get_fixture_external_request_count() == 1
    finally:
        uninstall_fixture_outbound_guard()
        reset_fixture_counters()


async def _launch_and_read_v2(
    client: httpx.AsyncClient,
    factory: async_sessionmaker[AsyncSession],
    idem_key: str,
) -> tuple[str, dict[str, object]]:
    launched = await client.post(
        "/api/v1/runs",
        headers=_auth(ORG_A, USER_A, idem_key=idem_key),
        json={
            "workflow_id": DEFAULT_RESEARCH_WORKFLOW_ID,
            "objective": "Summarize recent literature on sleep and memory.",
            "dry_run": False,
            "budget": {"max_cost_usd": "0.10"},
        },
    )
    assert launched.status_code == 201, launched.text
    run_id = launched.json()["run_id"]
    settled = await _wait_terminal(factory, run_id)
    assert settled.status == "succeeded", settled.status_reason
    artifacts = (
        await client.get(
            f"/api/v1/runs/{run_id}/artifacts", headers=_auth(ORG_A, USER_A)
        )
    ).json()
    report = next(a for a in artifacts["items"] if a["type"] == "research_report")
    return run_id, report


_FixtureWorkbenchStack = tuple[
    httpx.AsyncClient, async_sessionmaker[AsyncSession], DirectExecutionService
]


class _CitationRef(TypedDict):
    evidence_id: str
    handle: str


def _finding_citations(
    report: dict[str, object], finding_index: int
) -> list[_CitationRef]:
    report_view = report["report_view"]
    assert isinstance(report_view, dict)
    findings = report_view["findings"]
    assert isinstance(findings, list)
    finding = findings[finding_index]
    assert isinstance(finding, dict)
    citations = finding["citations"]
    assert isinstance(citations, list)
    refs: list[_CitationRef] = []
    for item in citations:
        assert isinstance(item, dict)
        evidence_id = item["evidence_id"]
        handle = item["handle"]
        assert isinstance(evidence_id, str)
        assert isinstance(handle, str)
        refs.append({"evidence_id": evidence_id, "handle": handle})
    return refs


@pytest.mark.asyncio
async def test_fixture_v2_no_manifest_passages_rollback_and_mutations(
    fixture_workbench_stack: _FixtureWorkbenchStack, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, factory, exec_service = fixture_workbench_stack
    monkeypatch.setattr(settings, "CLAIM_SUPPORT_FIXTURE_MANIFEST", None)
    monkeypatch.setattr(settings, "CLAIM_SUPPORT_FIXTURE_MANIFEST_SHA256", None)

    # 1. Create a legacy record while v2 is disabled.
    monkeypatch.setattr(settings, "RESEARCH_REPORT_V2_ENABLED", False)
    legacy_run_id, legacy_report = await _launch_and_read_v2(
        client, factory, "fixture_legacy_compat"
    )
    assert legacy_report.get("report_view") is None

    # 2. Enable v2 with no manifest and verify multi-passage, shared, bare-ref, uncited, zero metadata claims.
    monkeypatch.setattr(settings, "RESEARCH_REPORT_V2_ENABLED", True)
    v2_run_id, v2_report = await _launch_and_read_v2(
        client, factory, "fixture_v2_no_manifest"
    )
    report_view = v2_report["report_view"]
    assert isinstance(report_view, dict)
    findings = report_view["findings"]
    assert len(findings) == 3
    assert FIXTURE_V2_PASSAGE_1_QUOTE in findings[0]["text"]
    assert FIXTURE_V2_PASSAGE_2_QUOTE in findings[1]["text"]
    assert len(findings[0]["citations"]) == 2
    assert len(findings[1]["citations"]) == 2
    assert len(findings[2]["citations"]) == 1
    assert len(findings[2]["unresolved_refs"]) == 1
    assert findings[2]["unresolved_refs"][0]["reason"] == "ambiguous_source_ref"

    # Verify zero metadata claims.
    claims = v2_report["claims"]
    assert isinstance(claims, list)
    assert not any(FIXTURE_V2_METADATA_SENTINEL in c["claim_text"] for c in claims)

    # Verify distinct passages under one source + shared citation resolve cleanly.
    f1_c0, f1_shared = findings[0]["citations"][0], findings[0]["citations"][1]
    f2_c0, f2_shared = findings[1]["citations"][0], findings[1]["citations"][1]
    assert f1_c0["evidence_id"] == f2_c0["evidence_id"]
    assert f1_shared["evidence_id"] == f2_shared["evidence_id"]

    p1 = (
        await client.get(
            f"/api/v1/runs/{v2_run_id}/evidence/{f1_c0['evidence_id']}/excerpt",
            params={"citation_handle": f1_c0["handle"]},
            headers=_auth(ORG_A, USER_A),
        )
    ).json()
    p2 = (
        await client.get(
            f"/api/v1/runs/{v2_run_id}/evidence/{f2_c0['evidence_id']}/excerpt",
            params={"citation_handle": f2_c0["handle"]},
            headers=_auth(ORG_A, USER_A),
        )
    ).json()
    p_shared = (
        await client.get(
            f"/api/v1/runs/{v2_run_id}/evidence/{f1_shared['evidence_id']}/excerpt",
            params={"citation_handle": f1_shared["handle"]},
            headers=_auth(ORG_A, USER_A),
        )
    ).json()
    assert FIXTURE_V2_PASSAGE_1_QUOTE in p1["excerpt"]
    assert FIXTURE_V2_PASSAGE_2_QUOTE in p2["excerpt"]
    assert p1["locator"] != p2["locator"]
    assert FIXTURE_V2_SHARED_QUOTE in p_shared["excerpt"]

    # 3. Rollback compatibility: switch v2 OFF and verify BOTH old and new records remain readable.
    monkeypatch.setattr(settings, "RESEARCH_REPORT_V2_ENABLED", False)
    exec_service.active_executions.clear()
    legacy_reread = (
        await client.get(
            f"/api/v1/runs/{legacy_run_id}/artifacts", headers=_auth(ORG_A, USER_A)
        )
    ).json()
    v2_reread = (
        await client.get(
            f"/api/v1/runs/{v2_run_id}/artifacts", headers=_auth(ORG_A, USER_A)
        )
    ).json()
    assert any(
        a["type"] == "research_report" and a["content"] is not None
        for a in legacy_reread["items"]
    )
    v2_after_rollback = next(
        a for a in v2_reread["items"] if a["type"] == "research_report"
    )
    assert len(v2_after_rollback["report_view"]["findings"]) == 3

    # 4. Negative controls: drop-ref and swap-locator break the expected assertions.
    monkeypatch.setattr(settings, "RESEARCH_REPORT_V2_ENABLED", True)
    monkeypatch.setenv("FIXTURE_MUTATION", "drop-ref")
    _, dropped_report = await _launch_and_read_v2(
        client, factory, "fixture_v2_mut_drop"
    )
    assert len(_finding_citations(dropped_report, 1)) == 1

    monkeypatch.setenv("FIXTURE_MUTATION", "swap-locator")
    swapped_run_id, swapped_report = await _launch_and_read_v2(
        client, factory, "fixture_v2_mut_swap"
    )
    swapped_f1_c0 = _finding_citations(swapped_report, 0)[0]
    swapped_p1 = (
        await client.get(
            f"/api/v1/runs/{swapped_run_id}/evidence/{swapped_f1_c0['evidence_id']}/excerpt",
            params={"citation_handle": swapped_f1_c0["handle"]},
            headers=_auth(ORG_A, USER_A),
        )
    ).json()
    assert FIXTURE_V2_PASSAGE_2_QUOTE in swapped_p1["excerpt"]
    assert FIXTURE_V2_PASSAGE_1_QUOTE not in swapped_p1["excerpt"]


@pytest.mark.asyncio
async def test_fixture_late_assessment_defers_only_sentinel_runs(
    fixture_workbench_stack: _FixtureWorkbenchStack,
) -> None:
    from tests.e2e.fixture_workbench import should_defer_fixture_evaluation

    client, factory, _ = fixture_workbench_stack
    normal_launched = await client.post(
        "/api/v1/runs",
        headers=_auth(ORG_A, USER_A, idem_key="fixture_eval_normal"),
        json={
            "workflow_id": DEFAULT_RESEARCH_WORKFLOW_ID,
            "objective": "Summarize recent literature on sleep and memory.",
            "dry_run": False,
            "budget": {"max_cost_usd": "0.10"},
        },
    )
    assert normal_launched.status_code == 201
    normal_run_id = normal_launched.json()["run_id"]
    assert (await _wait_terminal(factory, normal_run_id)).status == "succeeded"

    late_launched = await client.post(
        "/api/v1/runs",
        headers=_auth(ORG_A, USER_A, idem_key="fixture_eval_late"),
        json={
            "workflow_id": DEFAULT_RESEARCH_WORKFLOW_ID,
            "objective": "Summarize recent literature on sleep and memory [fixture:late-assessment]",
            "dry_run": False,
            "budget": {"max_cost_usd": "0.10"},
        },
    )
    assert late_launched.status_code == 201
    late_run_id = late_launched.json()["run_id"]
    assert (await _wait_terminal(factory, late_run_id)).status == "succeeded"

    dispatcher = EvaluationDispatcher(
        session_factory=factory,
        registry=build_default_registry(),
    )
    bypass: set[str] = set()
    assert (
        await should_defer_fixture_evaluation(dispatcher, normal_run_id, bypass)
        is False
    )
    assert (
        await should_defer_fixture_evaluation(dispatcher, late_run_id, bypass) is True
    )
    bypass.add(late_run_id)
    assert (
        await should_defer_fixture_evaluation(dispatcher, late_run_id, bypass) is False
    )

    # Verify evaluate_run accepts evaluator_ids and request_id (matching EvaluationOutboxHandler).
    written = await dispatcher.evaluate_run(
        run_id=normal_run_id,
        organization_id=ORG_A,
        trigger="run.succeeded",
        evaluator_ids=["fixture.claim_support"],
        request_id="req-outbox-test-1",
    )
    assert written >= 1


def test_remove_snapshot_file_for_uri_handles_file_uri_and_rejects_escape(
    tmp_path: Path,
) -> None:
    from tests.e2e.fixture_workbench import remove_snapshot_file_for_uri

    snap_root = tmp_path / "snapshots"
    snap_file = snap_root / "ab" / "abcdef"
    snap_file.parent.mkdir(parents=True, exist_ok=True)
    snap_file.write_bytes(b"immutable-snapshot")
    snap_file.chmod(0o444)

    outside = tmp_path / "outside.txt"
    outside.write_bytes(b"keep")

    assert remove_snapshot_file_for_uri(outside.as_uri(), str(snap_root)) is False
    assert outside.is_file()

    assert remove_snapshot_file_for_uri(snap_file.as_uri(), str(snap_root)) is True
    assert not snap_file.exists()


@pytest.mark.asyncio
async def test_e2e_purge_evidence_updates_metadata_and_invalidates_snapshot(
    fixture_workbench_stack: _FixtureWorkbenchStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """purge_fixture_evidence invalidates snapshot without fake upload URI, or deletes file only for expiry."""
    from contextlib import asynccontextmanager

    from src.core.acquisition.snapshots import UPLOADED_DOCUMENT_URI_PREFIX
    from tests.e2e.fixture_workbench import (
        PurgeEvidenceRequest,
        purge_fixture_evidence,
    )

    client, factory, _ = fixture_workbench_stack
    monkeypatch.setattr(settings, "CLAIM_SUPPORT_FIXTURE_MANIFEST", None)
    monkeypatch.setattr(settings, "CLAIM_SUPPORT_FIXTURE_MANIFEST_SHA256", None)
    monkeypatch.setattr(settings, "RESEARCH_REPORT_V2_ENABLED", True)

    run_id, report = await _launch_and_read_v2(client, factory, "fixture_purge_meta")
    finding_cites = _finding_citations(report, 0)
    first_cite = finding_cites[0]
    shared_cite = finding_cites[1]
    evidence_id = first_cite["evidence_id"]
    handle = first_cite["handle"]
    shared_evidence_id = shared_cite["evidence_id"]
    shared_handle = shared_cite["handle"]

    # Confirm excerpt and evidence metadata are initially available.
    before = await client.get(
        f"/api/v1/runs/{run_id}/evidence/{evidence_id}/excerpt",
        params={"citation_handle": handle},
        headers=_auth(ORG_A, USER_A),
    )
    assert before.status_code == 200
    assert before.json()["availability"] == "available"

    before_list = await client.get(
        f"/api/v1/runs/{run_id}/evidence",
        headers=_auth(ORG_A, USER_A),
    )
    assert before_list.status_code == 200
    before_by_id = {item["evidence_id"]: item for item in before_list.json()["items"]}
    assert before_by_id[evidence_id]["source_status"] == "available"
    assert before_by_id[shared_evidence_id]["source_status"] == "available"

    # Seed an existing metadata_ key on the snapshot to prove purge preserves existing keys.
    async with factory() as session:
        ev = (
            await session.execute(
                select(AgentEvidence).where(
                    AgentEvidence.run_id == run_id,
                    AgentEvidence.evidence_id == evidence_id,
                )
            )
        ).scalar_one()
        snap = (
            await session.execute(
                select(AgentArtifact).where(
                    AgentArtifact.artifact_id == ev.snapshot_artifact_id
                )
            )
        ).scalar_one()
        existing_meta = dict(snap.metadata_ or {})
        existing_meta["preserved_key"] = "keep-me"
        snap.metadata_ = existing_meta
        await session.commit()
        snapshot_id = snap.artifact_id
        orig_storage_uri = snap.storage_uri

        shared_ev = (
            await session.execute(
                select(AgentEvidence).where(
                    AgentEvidence.run_id == run_id,
                    AgentEvidence.evidence_id == shared_evidence_id,
                )
            )
        ).scalar_one()
        shared_snapshot_id = shared_ev.snapshot_artifact_id

    @asynccontextmanager
    async def _fake_tenant_session(
        _factory: object, _org_id: str
    ) -> AsyncIterator[AsyncSession]:
        async with factory() as sess:
            yield sess

    status_code, body = await purge_fixture_evidence(
        factory,
        PurgeEvidenceRequest(
            run_id=run_id,
            evidence_id=evidence_id,
            organization_id=ORG_A,
            mark_upload_purged=True,
            snapshot_dir=settings.SOURCE_SNAPSHOT_DIR,
        ),
        session_context=_fake_tenant_session,
    )
    assert status_code == 200
    assert body["purged"] is True
    assert body["removed_file"] is True

    async with factory() as session:
        updated = (
            await session.execute(
                select(AgentArtifact).where(AgentArtifact.artifact_id == snapshot_id)
            )
        ).scalar_one()
        assert updated.status == "invalidated"
        assert updated.storage_uri == orig_storage_uri
        assert not updated.storage_uri.startswith(UPLOADED_DOCUMENT_URI_PREFIX)
        assert updated.metadata_.get("preserved_key") == "keep-me"
        assert updated.metadata_.get("source_purged") is True
        assert updated.metadata_.get("invalidation_reason") == "source_purged"

    after_list = await client.get(
        f"/api/v1/runs/{run_id}/evidence",
        headers=_auth(ORG_A, USER_A),
    )
    assert after_list.status_code == 200
    after_by_id = {item["evidence_id"]: item for item in after_list.json()["items"]}
    assert after_by_id[evidence_id]["source_status"] == "source_purged"
    assert after_by_id[shared_evidence_id]["source_status"] == "available"

    after = await client.get(
        f"/api/v1/runs/{run_id}/evidence/{evidence_id}/excerpt",
        params={"citation_handle": handle},
        headers=_auth(ORG_A, USER_A),
    )
    assert after.status_code == 200
    assert after.json()["availability"] == "unavailable"

    # External file deletion only (mark_upload_purged=False) removes the file WITHOUT updating
    # DB status so metadata stays available for the 30s expiry path while reopen fails unavailable.
    shared_status, shared_body = await purge_fixture_evidence(
        factory,
        PurgeEvidenceRequest(
            run_id=run_id,
            evidence_id=shared_evidence_id,
            organization_id=ORG_A,
            mark_upload_purged=False,
            snapshot_dir=settings.SOURCE_SNAPSHOT_DIR,
        ),
        session_context=_fake_tenant_session,
    )
    assert shared_status == 200
    assert shared_body["purged"] is True
    assert shared_body["removed_file"] is True

    async with factory() as session:
        updated_shared = (
            await session.execute(
                select(AgentArtifact).where(
                    AgentArtifact.artifact_id == shared_snapshot_id
                )
            )
        ).scalar_one()
        assert updated_shared.status == "final"

    after_shared_list = await client.get(
        f"/api/v1/runs/{run_id}/evidence",
        headers=_auth(ORG_A, USER_A),
    )
    assert after_shared_list.status_code == 200
    after_shared_by_id = {
        item["evidence_id"]: item for item in after_shared_list.json()["items"]
    }
    assert after_shared_by_id[evidence_id]["source_status"] == "source_purged"
    assert after_shared_by_id[shared_evidence_id]["source_status"] == "available"

    after_shared_excerpt = await client.get(
        f"/api/v1/runs/{run_id}/evidence/{shared_evidence_id}/excerpt",
        params={"citation_handle": shared_handle},
        headers=_auth(ORG_A, USER_A),
    )
    assert after_shared_excerpt.status_code == 200
    assert after_shared_excerpt.json()["availability"] == "unavailable"


@pytest.mark.asyncio
async def test_e2e_trigger_late_evaluation_writes_deferred_verdicts(
    fixture_workbench_stack: _FixtureWorkbenchStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Late-assessment runs stay deferred until trigger_fixture_late_evaluation evaluates them."""
    from contextlib import asynccontextmanager

    from tests.e2e.fixture_workbench import (
        should_defer_fixture_evaluation,
        trigger_fixture_late_evaluation,
    )

    client, factory, _ = fixture_workbench_stack
    monkeypatch.setattr(settings, "RESEARCH_REPORT_V2_ENABLED", False)

    launched = await client.post(
        "/api/v1/runs",
        headers=_auth(ORG_A, USER_A, idem_key="fixture_late_handler_1"),
        json={
            "workflow_id": DEFAULT_RESEARCH_WORKFLOW_ID,
            "objective": "Summarize recent literature on sleep and memory [fixture:late-assessment]",
            "dry_run": False,
            "budget": {"max_cost_usd": "0.10"},
        },
    )
    assert launched.status_code == 201, launched.text
    run_id = launched.json()["run_id"]
    assert (await _wait_terminal(factory, run_id)).status == "succeeded"

    dispatcher = EvaluationDispatcher(
        session_factory=factory,
        registry=build_default_registry(),
    )
    bypass: set[str] = set()
    # Wrong tenant must not match under tenant-scoped deferral check.
    assert (
        await should_defer_fixture_evaluation(
            dispatcher, run_id, bypass, organization_id=ORG_B
        )
        is False
    )
    # Matching tenant scopes the session and detects the late-assessment sentinel.
    assert (
        await should_defer_fixture_evaluation(
            dispatcher, run_id, bypass, organization_id=ORG_A
        )
        is True
    )

    @asynccontextmanager
    async def _fake_tenant_session(
        _factory: object, _org_id: str
    ) -> AsyncIterator[AsyncSession]:
        async with factory() as sess:
            yield sess

    status_code, body = await trigger_fixture_late_evaluation(
        factory,
        run_id=run_id,
        organization_id=ORG_A,
        bypass_run_ids=bypass,
        session_context=_fake_tenant_session,
    )
    assert status_code == 200
    assert body["run_id"] == run_id
    assert body["written"] >= 2
    assert run_id not in bypass

    evals = (
        await client.get(
            f"/api/v1/runs/{run_id}/evaluations", headers=_auth(ORG_A, USER_A)
        )
    ).json()
    fixture_eval = next(
        e for e in evals["items"] if e["evaluator_id"] == "fixture.claim_support"
    )
    assert fixture_eval["status"] == "passed"


@pytest.mark.asyncio
async def test_restart_jwt_key_persistence_and_runner_helper_config(
    tmp_path: Path,
) -> None:
    """Persisted RSA key paths survive API restart and the runner script wires them into restart_api.sh."""
    from src.auth.jwt_service import JWTService

    priv_path = str(tmp_path / "jwt_private.pem")
    pub_path = str(tmp_path / "jwt_public.pem")

    svc_before = JWTService(private_key_path=priv_path, public_key_path=pub_path)
    pair = await svc_before.generate_token_pair(
        user_id=USER_A,
        email="restart@example.com",
        organization_id=ORG_A,
    )

    # Simulate a brand-new API process loading the persisted key files.
    svc_after = JWTService(private_key_path=priv_path, public_key_path=pub_path)
    payload = await svc_after.validate_token(pair.access_token, verify_blacklist=False)
    assert payload.sub == USER_A
    assert payload.organization_id == ORG_A

    # Runner script must configure writable per-profile JWT key paths and persist profile env for restart_helper.
    script_text = (
        Path(__file__).resolve().parent.parent / "scripts" / "run_fixture_workbench.sh"
    ).read_text(encoding="utf-8")
    assert "JWT_PRIVATE_KEY_PATH=" in script_text
    assert "JWT_PUBLIC_KEY_PATH=" in script_text
    assert "api.env" in script_text


def test_n6_real_spec_avoids_post_login_goto_abort_and_preserves_runtime_assertions() -> (
    None
):
    """N6 real spec must land directly on target routes via login redirect without aborting lazy Vite imports."""
    spec_text = (
        Path(__file__).resolve().parent.parent
        / "cerebro"
        / "web"
        / "tests"
        / "e2e"
        / "real"
        / "workflows-runs.real.spec.ts"
    ).read_text(encoding="utf-8")

    # Neither initial login nor cold-reopen login should goto('/login') then immediately goto('/app/...').
    assert "await page.goto('/login');" not in spec_text
    assert "await coldPage.goto('/login');" not in spec_text
    assert "await page.goto('/app/workflows');" in spec_text
    assert "await coldPage.goto('/app/runs');" in spec_text
    assert "await finishRuntime(" in spec_text
    assert "page.route(" not in spec_text
    assert (
        "The cited passage could not be verified or is no longer available."
        in spec_text
    )
    assert "Source was purged or is no longer available." in spec_text
    assert "toContainText(/unavailable/i)" not in spec_text
    assert (
        "No evaluation verdict has been recorded for this dimension yet." in spec_text
    )
    # Observed purge must verify the open drawer clears without reload before any reopen check.
    purge_idx = spec_text.index("mark_upload_purged: true")
    purged_msg_idx = spec_text.index(
        "Source was purged or is no longer available.", purge_idx
    )
    between_purge_and_check = spec_text[purge_idx:purged_msg_idx]
    assert "page.reload()" not in between_purge_and_check
    assert "page.goto(" not in between_purge_and_check
    # Real spec must compare prose_span arrays with valid exact offsets, not undefined f.start/f.end.
    assert "prose_span" in spec_text
    assert "f.start" not in spec_text
    assert "f.end" not in spec_text


@pytest.mark.asyncio
async def test_excerpt_delay_barrier_holds_and_releases_once() -> None:
    """Test-only server barrier deterministically holds one excerpt response until released."""
    from tests.e2e.fixture_workbench import ExcerptDelayBarrier

    barrier = ExcerptDelayBarrier()
    barrier.arm("run-1", "ev-1")

    released_order: list[str] = []

    async def _simulated_request() -> bool:
        held = await barrier.maybe_hold("run-1", "ev-1", timeout_s=5.0)
        released_order.append("request_done")
        return held

    req_task = asyncio.create_task(_simulated_request())
    assert await barrier.wait_arrived("run-1", "ev-1", timeout_s=5.0) is True
    assert not req_task.done()

    released_order.append("invalidated")
    assert barrier.release("run-1", "ev-1") is True
    assert await req_task is True
    assert released_order == ["invalidated", "request_done"]

    # Second request for the same key is not held (one-shot barrier).
    assert await barrier.maybe_hold("run-1", "ev-1", timeout_s=1.0) is False


def test_runner_script_gates_on_tcp_postgres_and_redis_readiness_on_timeout() -> None:
    """Runner must check Postgres over TCP (-h 127.0.0.1) and verify Redis on timeout."""
    script_text = (
        Path(__file__).resolve().parent.parent / "scripts" / "run_fixture_workbench.sh"
    ).read_text(encoding="utf-8")

    pg_isready_lines = [
        line.strip() for line in script_text.splitlines() if "pg_isready" in line
    ]
    assert len(pg_isready_lines) == 2
    assert all("-h 127.0.0.1" in line for line in pg_isready_lines), pg_isready_lines

    redis_ping_lines = [
        line.strip() for line in script_text.splitlines() if "redis-cli ping" in line
    ]
    assert len(redis_ping_lines) == 2, redis_ping_lines
    assert any(
        line.startswith('if ! docker exec "${redis_container}" redis-cli ping')
        for line in redis_ping_lines
    ), redis_ping_lines


@pytest.mark.asyncio
async def test_fixture_workbench_readiness_and_live_admission_without_api_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Installed deterministic fixture provider is ready and admittable without API keys,
    while preserving missing-config rejection and isolation when disabled or uninstalled."""
    from src.api.main import app
    from src.core import provider_readiness
    from tests.e2e.fixture_workbench import (
        get_fixture_model_call_count,
        is_fixture_workbench_installed,
    )

    snapshot_dir = tmp_path / "snapshots"
    snapshot_dir.mkdir(parents=True, exist_ok=True)

    # Explicitly clear all provider API keys and disable llama so no live credentials exist.
    monkeypatch.setattr(settings, "DEEPSEEK_ENABLED", True)
    monkeypatch.setattr(settings, "DEEPSEEK_API_KEY", None)
    monkeypatch.setattr(settings, "GEMINI_ENABLED", True)
    monkeypatch.setattr(settings, "GEMINI_API_KEY", None)
    monkeypatch.setattr(settings, "OPENROUTER_ENABLED", True)
    monkeypatch.setattr(settings, "OPENROUTER_API_KEY", None)
    monkeypatch.setattr(settings, "LLAMA_ENABLED", False)
    monkeypatch.setattr(settings, "SOURCE_SNAPSHOT_DIR", str(snapshot_dir))
    monkeypatch.setattr(settings, "CLAIM_SUPPORT_FIXTURE_MANIFEST", None)
    monkeypatch.setattr(settings, "CLAIM_SUPPORT_FIXTURE_MANIFEST_SHA256", None)
    monkeypatch.setattr(settings, "MCP_TOOL_PATH_ENABLED", True)
    monkeypatch.setattr(settings, "RESEARCH_REPORT_V2_ENABLED", False)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)

    orig_deepseek = component_catalog._PROVIDER_COMPONENTS["deepseek"]
    orig_search_prop = mcp_tool_specs.ResearchToolSet.academic_search
    orig_citation_prop = mcp_tool_specs.ResearchToolSet.citation
    install_fixture_workbench_adapters()

    engine: AsyncEngine = create_async_engine(
        f"sqlite+aiosqlite:///{tmp_path / 'fixture_readiness.db'}"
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
    # Match stack_app.py / src/api/main.py: live MASRouter with fixture_mode=False.
    router = MASRouter(
        config=settings_to_router_config(get_settings(), fixture_mode=False)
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
    prev_catalog = getattr(app.state, "workflow_catalog", None)
    app.state.direct_execution_service = exec_service
    app.state.workflow_launch_service = launch_service
    app.state.workflow_catalog = catalog
    app.dependency_overrides[get_jwt_service] = _ScopedJWT
    app.dependency_overrides[get_session] = session_override

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://fixture-test"
        ) as client:
            # No dummy credentials injected.
            assert settings.DEEPSEEK_API_KEY is None
            assert is_fixture_workbench_installed() is True

            # 1. Workflow summary reports deepseek configured & launchable without API key.
            wf_resp = await client.get(
                "/api/v1/workflows", headers=_auth(ORG_A, USER_A)
            )
            assert wf_resp.status_code == 200, wf_resp.text
            wf_item = next(
                w
                for w in wf_resp.json()["workflows"]
                if w["workflow_id"] == DEFAULT_RESEARCH_WORKFLOW_ID
            )
            assert wf_item["readiness"]["status"] == "configured", wf_item["readiness"]
            assert wf_item["readiness"]["launchable"] is True
            assert wf_item["readiness"]["provider_configured"] is True
            assert wf_item["readiness"]["blocking_reasons"] == []
            assert wf_item["provider_policy"]["configured_provider"] == "deepseek"
            assert wf_item["provider_policy"]["configured_providers"] == ["deepseek"]

            # 2. Live admission succeeds without API keys when deterministic adapter is installed.
            launched = await client.post(
                "/api/v1/runs",
                headers=_auth(ORG_A, USER_A, idem_key="fixture_no_key_admit_1"),
                json={
                    "workflow_id": DEFAULT_RESEARCH_WORKFLOW_ID,
                    "objective": "Summarize recent literature on sleep and memory.",
                    "dry_run": False,
                    "budget": {"max_cost_usd": "0.10"},
                },
            )
            assert launched.status_code == 201, launched.text
            run_id = launched.json()["run_id"]
            settled = await _wait_terminal(factory, run_id)
            assert settled.status == "succeeded", settled.status_reason

            # 3. Unaffordable budget is still refused with 422 BUDGET_EXCEEDED.
            unaffordable = await client.post(
                "/api/v1/runs",
                headers=_auth(ORG_A, USER_A, idem_key="u1"),
                json={
                    "workflow_id": DEFAULT_RESEARCH_WORKFLOW_ID,
                    "objective": "Summarize recent literature on sleep and memory.",
                    "dry_run": False,
                    "budget": {"max_cost_usd": "0"},
                },
            )
            assert unaffordable.status_code == 422, unaffordable.text
            assert unaffordable.json()["error"]["code"] == "BUDGET_EXCEEDED"

            # 4. Disabling DEEPSEEK_ENABLED still fails closed even while fixture adapter is installed.
            calls_before_disabled = get_fixture_model_call_count()
            monkeypatch.setattr(settings, "DEEPSEEK_ENABLED", False)
            wf_disabled = await client.get(
                "/api/v1/workflows", headers=_auth(ORG_A, USER_A)
            )
            assert wf_disabled.status_code == 200
            wf_disabled_item = next(
                w
                for w in wf_disabled.json()["workflows"]
                if w["workflow_id"] == DEFAULT_RESEARCH_WORKFLOW_ID
            )
            assert wf_disabled_item["readiness"]["status"] == "unconfigured"
            assert wf_disabled_item["readiness"]["launchable"] is False
            assert wf_disabled_item["readiness"]["provider_configured"] is False
            assert (
                "PROVIDER_NOT_CONFIGURED"
                in wf_disabled_item["readiness"]["blocking_reasons"]
            )
            assert wf_disabled_item["provider_policy"]["configured_provider"] is None

            refused_disabled = await client.post(
                "/api/v1/runs",
                headers=_auth(ORG_A, USER_A, idem_key="fixture_disabled_1"),
                json={
                    "workflow_id": DEFAULT_RESEARCH_WORKFLOW_ID,
                    "objective": "Summarize recent literature on sleep and memory.",
                    "dry_run": False,
                    "budget": {"max_cost_usd": "0.10"},
                },
            )
            assert refused_disabled.status_code == 503, refused_disabled.text
            assert refused_disabled.json()["error"]["code"] == "PROVIDER_NOT_CONFIGURED"
            assert get_fixture_model_call_count() == calls_before_disabled

            # 5. Restoring production provider restores unconfigured refusal and isolation.
            from src.api.routes import workflows as workflows_route
            from src.api.services import direct_execution_service

            monkeypatch.setattr(settings, "DEEPSEEK_ENABLED", True)
            component_catalog._PROVIDER_COMPONENTS["deepseek"] = orig_deepseek
            component_catalog.get_default_component_registry.cache_clear()
            assert is_fixture_workbench_installed() is False
            assert provider_readiness.configured_providers()["deepseek"] is False
            uninstall_fixture_provider_readiness()
            assert (
                direct_execution_service.configured_providers
                is provider_readiness.configured_providers
            )
            assert (
                workflows_route.configured_providers
                is provider_readiness.configured_providers
            )
            assert provider_readiness.configured_providers()["deepseek"] is False

            wf_prod = await client.get(
                "/api/v1/workflows", headers=_auth(ORG_A, USER_A)
            )
            assert wf_prod.status_code == 200
            wf_prod_item = next(
                w
                for w in wf_prod.json()["workflows"]
                if w["workflow_id"] == DEFAULT_RESEARCH_WORKFLOW_ID
            )
            assert wf_prod_item["readiness"]["status"] == "unconfigured"
            assert wf_prod_item["readiness"]["launchable"] is False
            assert (
                "PROVIDER_NOT_CONFIGURED"
                in wf_prod_item["readiness"]["blocking_reasons"]
            )

            refused_prod = await client.post(
                "/api/v1/runs",
                headers=_auth(ORG_A, USER_A, idem_key="fixture_prod_unconfigured_1"),
                json={
                    "workflow_id": DEFAULT_RESEARCH_WORKFLOW_ID,
                    "objective": "Summarize recent literature on sleep and memory.",
                    "dry_run": False,
                    "budget": {"max_cost_usd": "0.10"},
                },
            )
            assert refused_prod.status_code == 503, refused_prod.text
            assert refused_prod.json()["error"]["code"] == "PROVIDER_NOT_CONFIGURED"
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
        if prev_catalog is None:
            if hasattr(app.state, "workflow_catalog"):
                delattr(app.state, "workflow_catalog")
        else:
            app.state.workflow_catalog = prev_catalog
        await exec_service.close()
        await engine.dispose()
        component_catalog._PROVIDER_COMPONENTS["deepseek"] = orig_deepseek
        component_catalog.get_default_component_registry.cache_clear()
        llm_worker_base._PLAN_ROUTERS.clear()
        mcp_tool_specs.ResearchToolSet.academic_search = orig_search_prop  # type: ignore[method-assign]
        mcp_tool_specs.ResearchToolSet.citation = orig_citation_prop  # type: ignore[method-assign]
        uninstall_fixture_provider_readiness()
        uninstall_fixture_source_fetcher()


def _clean_offline_subprocess_env(
    extra: dict[str, str] | None = None,
) -> dict[str, str]:
    import os

    env = {
        k: v
        for k, v in os.environ.items()
        if k
        not in {
            "DEEPSEEK_ENABLED",
            "DEEPSEEK_API_KEY",
            "GEMINI_ENABLED",
            "GEMINI_API_KEY",
            "GOOGLE_API_KEY",
            "OPENROUTER_ENABLED",
            "OPENROUTER_API_KEY",
            "LLAMA_ENABLED",
            "OPENAI_API_KEY",
            "ANTHROPIC_API_KEY",
        }
    }
    env["CEREBRO_DISABLE_DOTENV"] = "true"
    env.setdefault("SECRET_KEY", "fixture-subprocess-secret-key-32-bytes-min")
    env.setdefault("JWT_SECRET_KEY", "fixture-subprocess-jwt-key-32-bytes-min-1")
    if extra:
        env.update(extra)
    return env


def test_stack_app_startup_defaults_fixture_deepseek_ready_and_respects_explicit_disable() -> (
    None
):
    """Fresh tests.e2e.stack_app startup is ready without API keys and respects explicit DEEPSEEK_ENABLED=false."""
    import json
    import subprocess
    import sys

    probe = (
        "import asyncio, json\n"
        "from datetime import UTC, datetime, timedelta\n"
        "import httpx\n"
        "import tests.e2e.stack_app as stack_app\n"
        "from src.auth.models import TokenPayload\n"
        "from src.core.config import settings\n"
        "from src.core import provider_readiness\n"
        "from src.middleware.auth_middleware import get_jwt_service\n"
        "from tests.e2e.fixture_workbench import is_fixture_workbench_installed\n"
        "class _JWT:\n"
        "  async def validate_token(self, token):\n"
        "    now = datetime.now(UTC)\n"
        "    return TokenPayload(sub='11111111-1111-1111-1111-111111111111', email='t@example.com', "
        "organization_id='aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa', jti='j', iat=now, exp=now+timedelta(minutes=5))\n"
        "stack_app.product_app.dependency_overrides[get_jwt_service] = _JWT\n"
        "async def run():\n"
        "  async with httpx.AsyncClient(transport=httpx.ASGITransport(app=stack_app.app), base_url='http://t') as c:\n"
        "    r = await c.get('/api/v1/workflows', headers={'Authorization': 'Bearer tok'})\n"
        "    wf = r.json()['workflows'][0]\n"
        "    print(json.dumps({\n"
        "      'installed': is_fixture_workbench_installed(),\n"
        "      'deepseek_key': settings.DEEPSEEK_API_KEY,\n"
        "      'configured': provider_readiness.configured_providers(),\n"
        "      'status_code': r.status_code,\n"
        "      'readiness': wf['readiness'],\n"
        "      'provider_policy': wf['provider_policy'],\n"
        "    }))\n"
        "asyncio.run(run())\n"
    )

    default_proc = subprocess.run(
        [sys.executable, "-c", probe],
        check=True,
        capture_output=True,
        text=True,
        env=_clean_offline_subprocess_env(),
    )
    default_data = json.loads(default_proc.stdout.strip().splitlines()[-1])
    assert default_data["installed"] is True
    assert default_data["deepseek_key"] is None
    assert default_data["configured"] == {
        "deepseek": True,
        "gemini": False,
        "llama": False,
        "openrouter": False,
    }
    assert default_data["status_code"] == 200
    assert default_data["readiness"]["status"] == "configured"
    assert default_data["readiness"]["launchable"] is True
    assert default_data["readiness"]["blocking_reasons"] == []
    assert default_data["provider_policy"]["configured_provider"] == "deepseek"

    disabled_proc = subprocess.run(
        [sys.executable, "-c", probe],
        check=True,
        capture_output=True,
        text=True,
        env=_clean_offline_subprocess_env({"DEEPSEEK_ENABLED": "false"}),
    )
    disabled_data = json.loads(disabled_proc.stdout.strip().splitlines()[-1])
    assert disabled_data["installed"] is True
    assert disabled_data["deepseek_key"] is None
    assert disabled_data["configured"]["deepseek"] is False
    assert disabled_data["readiness"]["status"] == "unconfigured"
    assert disabled_data["readiness"]["launchable"] is False
    assert "PROVIDER_NOT_CONFIGURED" in disabled_data["readiness"]["blocking_reasons"]


def test_priced_provider_stack_readiness_launch_journal_and_explicit_disable() -> None:
    """tests.e2e.priced_provider_stack recognizes its FixtureDeepSeekProvider subclass, serves
    read-model/journal/outbox tables without API keys, and respects explicit DEEPSEEK_ENABLED=false."""
    import json
    import subprocess
    import sys

    probe = (
        "import asyncio, json, shutil\n"
        "import httpx\n"
        "import tests.e2e.priced_provider_stack as pps\n"
        "from src.core.config import settings\n"
        "from src.core import provider_readiness\n"
        "from tests.e2e.fixture_workbench import is_fixture_workbench_installed\n"
        "async def run():\n"
        "  engine, exec_service = await pps._configure_stack()\n"
        "  try:\n"
        "    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=pps.app), base_url='http://t') as c:\n"
        "      wf_r = await c.get('/api/v1/workflows', headers={'Authorization': 'Bearer tok'})\n"
        "      wf = wf_r.json()['workflows'][0]\n"
        "      launch_r = await c.post(\n"
        "        '/api/v1/runs',\n"
        "        headers={'Authorization': 'Bearer tok', 'Idempotency-Key': 'priced_probe_1'},\n"
        "        json={\n"
        "          'workflow_id': wf['workflow_id'],\n"
        "          'objective': 'Summarize recent literature on sleep and memory.',\n"
        "          'dry_run': False,\n"
        "          'budget': {'max_cost_usd': '0.124999999999999999'},\n"
        "        },\n"
        "      )\n"
        "      detail = None\n"
        "      subresources = {}\n"
        "      if launch_r.status_code == 201:\n"
        "        run_id = launch_r.json()['run_id']\n"
        "        for _ in range(300):\n"
        "          dr = await c.get(f'/api/v1/runs/{run_id}', headers={'Authorization': 'Bearer tok'})\n"
        "          detail = dr.json()\n"
        "          if detail.get('status') in ('succeeded', 'failed', 'cancelled'):\n"
        "            break\n"
        "          await asyncio.sleep(0.02)\n"
        "        for name in ('artifacts', 'evidence', 'tasks', 'event-history', 'evaluations'):\n"
        "          sr = await c.get(f'/api/v1/runs/{run_id}/{name}', headers={'Authorization': 'Bearer tok'})\n"
        "          subresources[name] = sr.status_code\n"
        "      calls = (await c.get('/_test/recorded-calls')).json()\n"
        "      print(json.dumps({\n"
        "        'installed': is_fixture_workbench_installed(),\n"
        "        'deepseek_key': settings.DEEPSEEK_API_KEY,\n"
        "        'configured': provider_readiness.configured_providers(),\n"
        "        'readiness': wf['readiness'],\n"
        "        'provider_policy': wf['provider_policy'],\n"
        "        'launch_status': launch_r.status_code,\n"
        "        'launch_body': launch_r.json(),\n"
        "        'detail': detail,\n"
        "        'subresources': subresources,\n"
        "        'calls': calls,\n"
        "      }))\n"
        "  finally:\n"
        "    await exec_service.close()\n"
        "    await engine.dispose()\n"
        "    shutil.rmtree(pps._TMP_DIR, ignore_errors=True)\n"
        "asyncio.run(run())\n"
    )

    default_proc = subprocess.run(
        [sys.executable, "-c", probe],
        check=True,
        capture_output=True,
        text=True,
        env=_clean_offline_subprocess_env(),
    )
    data = json.loads(default_proc.stdout.strip().splitlines()[-1])
    assert data["installed"] is True
    assert data["deepseek_key"] is None
    assert data["configured"] == {
        "deepseek": True,
        "gemini": False,
        "llama": False,
        "openrouter": False,
    }
    assert data["readiness"]["status"] == "configured"
    assert data["readiness"]["launchable"] is True
    assert data["provider_policy"]["configured_provider"] == "deepseek"
    assert data["launch_status"] == 201, data["launch_body"]
    assert data["detail"]["status"] == "succeeded", data["detail"]
    assert data["detail"]["evaluation_delivery_state"] == "disabled"
    from decimal import Decimal

    cost = data["detail"]["cost_summary"]
    assert cost["status"] == "known"
    assert cost["known_calls"] == data["calls"]["count"] >= 1
    assert cost["open_calls"] == 0
    assert cost["unknown_calls"] == 0
    assert cost["total_cost_usd"] == cost["settled_known_cost_usd"]
    assert Decimal(cost["total_cost_usd"]) == Decimal("0.005") * data["calls"]["count"]
    assert data["subresources"] == {
        "artifacts": 200,
        "evidence": 200,
        "tasks": 200,
        "event-history": 200,
        "evaluations": 200,
    }

    disabled_proc = subprocess.run(
        [sys.executable, "-c", probe],
        check=True,
        capture_output=True,
        text=True,
        env=_clean_offline_subprocess_env({"DEEPSEEK_ENABLED": "false"}),
    )
    disabled = json.loads(disabled_proc.stdout.strip().splitlines()[-1])
    assert disabled["installed"] is True
    assert disabled["configured"]["deepseek"] is False
    assert disabled["readiness"]["status"] == "unconfigured"
    assert disabled["readiness"]["launchable"] is False
    assert disabled["launch_status"] == 503
    assert disabled["launch_body"]["error"]["code"] == "PROVIDER_NOT_CONFIGURED"
    assert disabled["calls"]["count"] == 0


@pytest.mark.asyncio
async def test_late_assessment_relay_race_reaches_completed_delivery_state(
    fixture_workbench_stack: _FixtureWorkbenchStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reproduces t101b: real OutboxRelay must hold deferred evaluation as queued until
    explicit trigger, then acknowledge delivered so evaluation_delivery_state == 'completed'."""
    from src.api.services.evaluation_outbox_handler import EvaluationOutboxHandler
    from src.api.services.outbox_relay import OutboxRelay
    from src.core.evaluation.events import EVALUATION_DESTINATION
    from src.models.db.run_event import EventDeliveryStatus
    from src.models.db.session import tenant_session
    from tests.e2e.fixture_workbench import (
        LateEvaluationGate,
        run_deferred_fixture_evaluation,
        trigger_fixture_late_evaluation,
    )

    class _NoopPublisher:
        async def publish_run_event(self, **_kwargs: object) -> bool:
            return True

    client, factory, exec_service = fixture_workbench_stack
    monkeypatch.setattr(settings, "RESEARCH_REPORT_V2_ENABLED", False)
    exec_service.routable_destinations = frozenset({EVALUATION_DESTINATION})

    orig_eval = EvaluationDispatcher.evaluate_run
    bypass: set[str] = set()
    gate = LateEvaluationGate()

    async def _patched_eval(
        self: EvaluationDispatcher, *args: object, **kwargs: object
    ) -> int:
        return await run_deferred_fixture_evaluation(
            self,
            orig_eval,
            *args,
            bypass_run_ids=bypass,
            late_eval_gate=gate,
            **kwargs,
        )

    monkeypatch.setattr(EvaluationDispatcher, "evaluate_run", _patched_eval)

    launched = await client.post(
        "/api/v1/runs",
        headers=_auth(ORG_A, USER_A, idem_key="r1"),
        json={
            "workflow_id": DEFAULT_RESEARCH_WORKFLOW_ID,
            "objective": "Summarize recent literature on sleep and memory [fixture:late-assessment]",
            "dry_run": False,
            "budget": {"max_cost_usd": "0.10"},
        },
    )
    assert launched.status_code == 201, launched.text
    run_id = launched.json()["run_id"]
    assert (await _wait_terminal(factory, run_id)).status == "succeeded"

    handler = EvaluationOutboxHandler(
        session_factory=factory,
        registry=build_default_registry(),
    )
    relay = OutboxRelay(
        session_factory=factory,
        event_publisher=_NoopPublisher(),  # type: ignore[arg-type]
        handlers={EVALUATION_DESTINATION: handler},
        destinations=frozenset({EVALUATION_DESTINATION}),
        poll_interval_seconds=0.05,
        handler_timeout_seconds=10.0,
    )
    relay.start()
    try:
        # Wait until the relay has claimed the evaluation outbox row at least once.
        for _ in range(100):
            async with factory() as session:
                row = (
                    await session.execute(
                        select(AgentRunEventOutbox).where(
                            AgentRunEventOutbox.run_id == run_id,
                            AgentRunEventOutbox.destination == EVALUATION_DESTINATION,
                        )
                    )
                ).scalar_one()
                if row.attempts >= 1:
                    break
            await asyncio.sleep(0.05)
        else:
            raise AssertionError("OutboxRelay never claimed evaluation outbox row")

        # Give a brief moment so a fake immediate failure would have finalized to 'failed'.
        await asyncio.sleep(0.15)

        before_evals = (
            await client.get(
                f"/api/v1/runs/{run_id}/evaluations", headers=_auth(ORG_A, USER_A)
            )
        ).json()
        assert not [
            e
            for e in before_evals["items"]
            if e["evaluator_id"] == "fixture.claim_support"
        ]

        before_run = (
            await client.get(f"/api/v1/runs/{run_id}", headers=_auth(ORG_A, USER_A))
        ).json()
        assert before_run["evaluation_delivery_state"] == "queued"

        # Wrong tenant must be rejected with 404 and must not release the deferred run.
        wrong_status, _ = await trigger_fixture_late_evaluation(
            factory,
            run_id=run_id,
            organization_id=ORG_B,
            bypass_run_ids=bypass,
            late_eval_gate=gate,
            session_context=tenant_session,
        )
        assert wrong_status == 404
        assert not gate.is_released(run_id)

        status_code, body = await trigger_fixture_late_evaluation(
            factory,
            run_id=run_id,
            organization_id=ORG_A,
            bypass_run_ids=bypass,
            late_eval_gate=gate,
            session_context=tenant_session,
        )
        assert status_code == 200
        assert body["run_id"] == run_id
        assert body["written"] >= 2
        assert not gate.has_waiter(run_id)

        after_evals = (
            await client.get(
                f"/api/v1/runs/{run_id}/evaluations", headers=_auth(ORG_A, USER_A)
            )
        ).json()
        fixture_eval = next(
            e
            for e in after_evals["items"]
            if e["evaluator_id"] == "fixture.claim_support"
        )
        assert fixture_eval["status"] == "passed"

        after_run = (
            await client.get(f"/api/v1/runs/{run_id}", headers=_auth(ORG_A, USER_A))
        ).json()
        assert after_run["evaluation_delivery_state"] == "completed"

        async with factory() as session:
            final_row = (
                await session.execute(
                    select(AgentRunEventOutbox).where(
                        AgentRunEventOutbox.run_id == run_id,
                        AgentRunEventOutbox.destination == EVALUATION_DESTINATION,
                    )
                )
            ).scalar_one()
            assert final_row.status == EventDeliveryStatus.DELIVERED.value
    finally:
        await relay.stop()


@pytest.mark.asyncio
async def test_late_assessment_trigger_before_relay_poll_prevents_lost_wakeup(
    fixture_workbench_stack: _FixtureWorkbenchStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Triggering before OutboxRelay polls must not lose the wakeup or stall delivery."""
    from src.api.services.evaluation_outbox_handler import EvaluationOutboxHandler
    from src.api.services.outbox_relay import OutboxRelay
    from src.core.evaluation.events import EVALUATION_DESTINATION
    from src.models.db.run_event import EventDeliveryStatus
    from src.models.db.session import tenant_session
    from tests.e2e.fixture_workbench import (
        LateEvaluationGate,
        run_deferred_fixture_evaluation,
        trigger_fixture_late_evaluation,
    )

    class _NoopPublisher:
        async def publish_run_event(self, **_kwargs: object) -> bool:
            return True

    client, factory, exec_service = fixture_workbench_stack
    monkeypatch.setattr(settings, "RESEARCH_REPORT_V2_ENABLED", False)
    exec_service.routable_destinations = frozenset({EVALUATION_DESTINATION})

    orig_eval = EvaluationDispatcher.evaluate_run
    bypass: set[str] = set()
    gate = LateEvaluationGate()

    async def _patched_eval(
        self: EvaluationDispatcher, *args: object, **kwargs: object
    ) -> int:
        return await run_deferred_fixture_evaluation(
            self,
            orig_eval,
            *args,
            bypass_run_ids=bypass,
            late_eval_gate=gate,
            **kwargs,
        )

    monkeypatch.setattr(EvaluationDispatcher, "evaluate_run", _patched_eval)

    launched = await client.post(
        "/api/v1/runs",
        headers=_auth(ORG_A, USER_A, idem_key="x1"),
        json={
            "workflow_id": DEFAULT_RESEARCH_WORKFLOW_ID,
            "objective": "Summarize recent literature on sleep and memory [fixture:late-assessment]",
            "dry_run": False,
            "budget": {"max_cost_usd": "0.10"},
        },
    )
    assert launched.status_code == 201, launched.text
    run_id = launched.json()["run_id"]
    assert (await _wait_terminal(factory, run_id)).status == "succeeded"

    handler = EvaluationOutboxHandler(
        session_factory=factory,
        registry=build_default_registry(),
    )
    relay = OutboxRelay(
        session_factory=factory,
        event_publisher=_NoopPublisher(),  # type: ignore[arg-type]
        handlers={EVALUATION_DESTINATION: handler},
        destinations=frozenset({EVALUATION_DESTINATION}),
        poll_interval_seconds=0.05,
        handler_timeout_seconds=10.0,
    )

    # Start trigger BEFORE the relay has started polling so the release arrives first.
    trigger_task = asyncio.create_task(
        trigger_fixture_late_evaluation(
            factory,
            run_id=run_id,
            organization_id=ORG_A,
            bypass_run_ids=bypass,
            late_eval_gate=gate,
            session_context=tenant_session,
        )
    )
    await asyncio.sleep(0.05)
    assert gate.is_released(run_id)

    relay.start()
    try:
        status_code, body = await trigger_task
        assert status_code == 200
        assert body["run_id"] == run_id
        assert body["written"] >= 2

        after_run = (
            await client.get(f"/api/v1/runs/{run_id}", headers=_auth(ORG_A, USER_A))
        ).json()
        assert after_run["evaluation_delivery_state"] == "completed"

        async with factory() as session:
            final_row = (
                await session.execute(
                    select(AgentRunEventOutbox).where(
                        AgentRunEventOutbox.run_id == run_id,
                        AgentRunEventOutbox.destination == EVALUATION_DESTINATION,
                    )
                )
            ).scalar_one()
            assert final_row.status == EventDeliveryStatus.DELIVERED.value
    finally:
        await relay.stop()


@pytest.mark.asyncio
async def test_late_evaluation_gate_bounds_wait_cleans_up_on_timeout_and_cancellation() -> (
    None
):
    """LateEvaluationGate bounds waits, prevents lost wakeups, and cleans up leaked barriers."""
    from tests.e2e.fixture_workbench import LateEvaluationGate

    gate = LateEvaluationGate(max_released_history=2)

    # 1. Timeout returns False and removes the waiter entry.
    assert await gate.wait_for_release("run-timeout", timeout_s=0.02) is False
    assert gate.has_waiter("run-timeout") is False
    assert gate._waiters == {}

    # 2. Cancellation removes the waiter entry without leaking.
    wait_task = asyncio.create_task(gate.wait_for_release("run-cancel", timeout_s=5.0))
    await asyncio.sleep(0.02)
    assert gate.has_waiter("run-cancel") is True
    wait_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await wait_task
    assert gate.has_waiter("run-cancel") is False
    assert gate._waiters == {}

    # 3. Release before wait succeeds immediately (no lost wakeup) and history is bounded.
    assert gate.release("run-pre-1") is False
    assert await gate.wait_for_release("run-pre-1", timeout_s=0.05) is True
    gate.release("run-pre-2")
    gate.release("run-pre-3")
    assert gate.is_released("run-pre-1") is False
    assert gate.is_released("run-pre-2") is True
    assert gate.is_released("run-pre-3") is True


@pytest.mark.asyncio
async def test_late_assessment_trigger_returns_504_when_outbox_relay_times_out(
    fixture_workbench_stack: _FixtureWorkbenchStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When an evaluation outbox row exists with a gate, timeout returns 504 instead of manual fallback."""
    from src.core.evaluation.events import EVALUATION_DESTINATION
    from src.models.db.session import tenant_session
    from tests.e2e.fixture_workbench import (
        LateEvaluationGate,
        trigger_fixture_late_evaluation,
    )

    client, factory, exec_service = fixture_workbench_stack
    monkeypatch.setattr(settings, "RESEARCH_REPORT_V2_ENABLED", False)
    exec_service.routable_destinations = frozenset({EVALUATION_DESTINATION})

    launched = await client.post(
        "/api/v1/runs",
        headers=_auth(ORG_A, USER_A, idem_key="t1"),
        json={
            "workflow_id": DEFAULT_RESEARCH_WORKFLOW_ID,
            "objective": "Summarize recent literature on sleep and memory [fixture:late-assessment]",
            "dry_run": False,
            "budget": {"max_cost_usd": "0.10"},
        },
    )
    assert launched.status_code == 201, launched.text
    run_id = launched.json()["run_id"]
    assert (await _wait_terminal(factory, run_id)).status == "succeeded"

    gate = LateEvaluationGate()
    status_code, body = await trigger_fixture_late_evaluation(
        factory,
        run_id=run_id,
        organization_id=ORG_A,
        bypass_run_ids=set(),
        late_eval_gate=gate,
        session_context=tenant_session,
        relay_wait_timeout_s=0.1,
    )
    assert status_code == 504
    assert body["run_id"] == run_id
    assert body["outbox_status"] == "pending"

    evals = (
        await client.get(
            f"/api/v1/runs/{run_id}/evaluations", headers=_auth(ORG_A, USER_A)
        )
    ).json()
    assert not [
        e for e in evals["items"] if e["evaluator_id"] == "fixture.claim_support"
    ]
