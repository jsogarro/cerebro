"""Postgres-backed integration tests for Crossref DOI evidence recording and replay."""

from __future__ import annotations

import asyncio
import json
import uuid
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import httpx
import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from src.agents.integrations.mcp_integration import MCPIntegration
from src.agents.integrations.mcp_tool_specs import (
    TOOL_RESOLVE_DOI,
    ResearchToolSet,
)
from src.agents.tools.durable_audit import SessionToolAuditStore
from src.agents.tools.mediation import (
    ToolCallIdentity,
    build_tool_boundary,
)
from src.core.acquisition.search_evidence import SearchEvidenceRecorder
from src.core.acquisition.snapshots import FilesystemSnapshotStore
from src.core.acquisition.sources import SourceType
from src.core.capabilities.issuer import PlanCapabilityIssuer
from src.core.contracts import ExecutionBudget, WorkerAssignment
from src.core.contracts.trust import TrustClassification
from src.core.tools.outbound import CROSSREF_HOST
from src.mcp.tools.citation_tool import CitationTool
from src.models.db.artifact import AgentArtifact
from src.models.db.evidence import AgentEvidence
from src.models.db.tool_invocation import AgentToolInvocation
from src.repositories.capability_repository import CapabilityRepository
from tests.integration.wave4_helpers import seed_run_task_attempt

pytestmark = [pytest.mark.integration]

ORG_ID = uuid.UUID("00000000-0000-0000-0000-0000000000c1")


def _crossref_tool(handler) -> CitationTool:  # type: ignore[no-untyped-def]
    tool = CitationTool()
    tool.client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        follow_redirects=False,
    )
    return tool


def _grants(run_id: str, task_id: str):  # type: ignore[no-untyped-def]
    now = datetime.now(UTC)
    budget = ExecutionBudget(
        max_cost_usd=Decimal("1.00"),
        max_total_tokens=10_000,
        max_tool_invocations=10,
        max_parallel_tasks=1,
        max_attempts_per_task=1,
        task_timeout_seconds=120,
    )
    worker = WorkerAssignment(
        worker_id="citation-worker",
        worker_type="citation",
        objective="Verify citations",
        output_schema={"type": "object"},
        permission_scopes=("research:read",),
        tool_allowlist=(TOOL_RESOLVE_DOI,),
        allowed_outbound_hosts=(CROSSREF_HOST,),
    )
    authority = type(
        "_Authority",
        (),
        {
            "workers": (worker,),
            "budget": budget,
            "deadline": now + timedelta(minutes=10),
        },
    )()
    return PlanCapabilityIssuer.issue(
        authority, run_id=run_id, task_id=task_id, issued_at=now
    )


@pytest.mark.asyncio
async def test_crossref_evidence_persisted_replayed_and_concurrent_safe(
    test_engine: AsyncEngine, tmp_path: Path
) -> None:
    """Test 5 & 5a: durable Crossref lookup writes api_response evidence, replays, and handles concurrency."""
    session_factory = async_sessionmaker(
        test_engine, class_=AsyncSession, expire_on_commit=False
    )
    run_id = "run-crossref-1"
    task_id = "task-crossref-1"
    attempt_id = "attempt-crossref-1"
    grants = _grants(run_id, task_id)
    async with session_factory() as session:
        await seed_run_task_attempt(
            session,
            organization_id=ORG_ID,
            run_id=run_id,
            task_id=task_id,
            attempt_id=attempt_id,
        )
        cap_repo = CapabilityRepository(session)
        for grant in grants:
            await cap_repo.create_grant(grant, organization_id=ORG_ID)
        await session.commit()

    store = FilesystemSnapshotStore(root=tmp_path / "snapshots")
    audit_store = SessionToolAuditStore(session_factory)
    recorder = SearchEvidenceRecorder(session_factory=session_factory, store=store)

    transport_calls: list[httpx.Request] = []
    doi = "10.1234/durable-record"
    message = {
        "DOI": "10.1234/DURABLE-RECORD",
        "title": ["Gödel's Theorem — Résumé Without Abstract"],
        "author": [{"family": "Turing", "given": "Alan"}],
        "issued": {"date-parts": [[1950]]},
    }

    def handler(req: httpx.Request) -> httpx.Response:
        transport_calls.append(req)
        return httpx.Response(200, json={"message": message})

    identity = ToolCallIdentity(
        run_id=run_id,
        task_id=task_id,
        attempt_id=attempt_id,
        organization_id=str(ORG_ID),
    )
    boundary = build_tool_boundary(audit_store=audit_store)
    integration = MCPIntegration(
        mcp_client=ResearchToolSet(citation=_crossref_tool(handler)),
        enable_fallback=False,
        identity=identity,
        boundary=boundary,
        grants=grants,
        evidence_recorder=recorder,
        source_recorder=recorder,
        snapshot_store=store,
    )

    first = await integration.resolve_doi(doi)
    assert first["resolved"] is True
    evidence_id = first["evidence_id"]
    assert evidence_id is not None
    assert len(transport_calls) == 1

    # Verify DB rows and snapshot bytes
    async with session_factory() as session:
        ev_rows = (
            (
                await session.execute(
                    select(AgentEvidence).where(AgentEvidence.run_id == run_id)
                )
            )
            .scalars()
            .all()
        )
        assert len(ev_rows) == 1
        ev = ev_rows[0]
        assert ev.evidence_id == evidence_id
        assert ev.run_id == run_id
        assert ev.source_type == SourceType.API_RESPONSE.value
        assert ev.source_uri == f"https://doi.org/{doi}"
        assert ev.producer_kind == "system"
        assert ev.producer_tool_invocation_id is not None

        inv_rows = (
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
        assert len(inv_rows) == 1
        assert inv_rows[0].tool_invocation_id == ev.producer_tool_invocation_id
        assert inv_rows[0].input_trust == TrustClassification.EXTERNAL_UNTRUSTED.value

        art = (
            await session.execute(
                select(AgentArtifact).where(
                    AgentArtifact.artifact_id == ev.snapshot_artifact_id
                )
            )
        ).scalar_one()
        stored_bytes = store.get(art.storage_uri)
        expected_canonical_bytes = json.dumps(
            first["record"],
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode("utf-8")
        assert stored_bytes == expected_canonical_bytes

    # Test 5a: Replay within the same attempt -> one transport call, one invocation, one evidence row
    second = await integration.resolve_doi(doi)
    assert second["resolved"] is True
    assert second["evidence_id"] == evidence_id
    assert len(transport_calls) == 1

    # Sequential re-recording of the same invocation returns the same id and leaves one row
    async with session_factory() as session:
        inv1_key = (
            await session.execute(
                select(AgentToolInvocation.idempotency_key).where(
                    AgentToolInvocation.run_id == run_id
                )
            )
        ).scalar_one()
    stored_invocation = await audit_store.find_invocation(
        run_id=run_id,
        attempt_id=attempt_id,
        organization_id=str(ORG_ID),
        idempotency_key=inv1_key,
    )
    assert stored_invocation is not None

    again_id = await recorder.record_api_response(
        stored_invocation, str(ORG_ID), source_uri=f"https://doi.org/{doi}"
    )
    assert again_id == evidence_id

    # Two concurrent recordings of the same invocation (fresh DOI invocation on a new attempt)
    attempt2_id = "attempt-crossref-2"
    async with session_factory() as session:
        from src.core.contracts import Attempt, AttemptStatus
        from src.repositories.run_lifecycle_repository import RunLifecycleRepository

        await RunLifecycleRepository(session).create_attempt(
            Attempt(
                attempt_id=attempt2_id,
                task_id=task_id,
                ordinal=2,
                idempotency_key=f"attempt-key-{attempt2_id}",
                status=AttemptStatus.CREATED,
                created_at=datetime.now(UTC),
                updated_at=datetime.now(UTC),
            ),
            run_id=run_id,
            organization_id=ORG_ID,
        )
        await session.commit()

    # Invoke without source_recorder so we can race two record_api_response calls on the invocation
    identity2 = ToolCallIdentity(
        run_id=run_id,
        task_id=task_id,
        attempt_id=attempt2_id,
        organization_id=str(ORG_ID),
    )
    integration_no_rec = MCPIntegration(
        mcp_client=ResearchToolSet(citation=_crossref_tool(handler)),
        enable_fallback=False,
        identity=identity2,
        boundary=build_tool_boundary(audit_store=audit_store),
        grants=grants,
        snapshot_store=store,
    )
    res2 = await integration_no_rec.resolve_doi(doi)
    assert res2["resolved"] is True
    assert res2["evidence_id"] is None

    async with session_factory() as session:
        inv2_key = (
            await session.execute(
                select(AgentToolInvocation.idempotency_key).where(
                    AgentToolInvocation.attempt_id == attempt2_id
                )
            )
        ).scalar_one()
    inv2 = await audit_store.find_invocation(
        run_id=run_id,
        attempt_id=attempt2_id,
        organization_id=str(ORG_ID),
        idempotency_key=inv2_key,
    )
    assert inv2 is not None

    # Hold both concurrent writers past the existence check using a barrier
    barrier_reached = 0
    barrier = asyncio.Event()
    orig_record_retrieved = recorder._service

    def _synced_service(session: AsyncSession):  # type: ignore[no-untyped-def]
        svc = orig_record_retrieved(session)
        orig_get = svc._evidence.get_evidence

        async def _waiting_get(eid: str, *, organization_id=None):  # type: ignore[no-untyped-def]
            nonlocal barrier_reached
            res = await orig_get(eid, organization_id=organization_id)
            barrier_reached += 1
            if barrier_reached == 2:
                barrier.set()
            elif barrier_reached < 2:
                await barrier.wait()
            return res

        svc._evidence.get_evidence = _waiting_get  # type: ignore[method-assign]
        return svc

    recorder._service = _synced_service  # type: ignore[method-assign]
    r_a, r_b = await asyncio.gather(
        recorder.record_api_response(
            inv2, str(ORG_ID), source_uri=f"https://doi.org/{doi}"
        ),
        recorder.record_api_response(
            inv2, str(ORG_ID), source_uri=f"https://doi.org/{doi}"
        ),
    )
    assert r_a == r_b
    assert r_a != evidence_id

    async with session_factory() as session:
        ev_rows = (
            (
                await session.execute(
                    select(AgentEvidence).where(AgentEvidence.run_id == run_id)
                )
            )
            .scalars()
            .all()
        )
        assert len(ev_rows) == 2
