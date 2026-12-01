"""Postgres-backed integration tests for fetched PDF snapshots, evidence, and replay."""

from __future__ import annotations

import asyncio
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from fpdf import FPDF
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from src.agents.integrations.mcp_integration import MCPIntegration
from src.agents.tools.durable_audit import SessionToolAuditStore
from src.agents.tools.mediation import ToolCallIdentity, build_tool_boundary
from src.api.services.workflow_catalog import default_workflow_entries
from src.core.acquisition.fetch_tool import FetchedSource, SourceFetchInput
from src.core.acquisition.resolution import resolve
from src.core.acquisition.search_evidence import SearchEvidenceRecorder
from src.core.acquisition.snapshots import FilesystemSnapshotStore
from src.core.acquisition.sources import SourceType
from src.core.capabilities.issuer import PlanCapabilityIssuer
from src.core.contracts import Attempt, AttemptStatus, WorkerAssignment
from src.core.contracts.trust import TrustClassification
from src.core.tools.spec import ToolCallContext
from src.models.db.artifact import AgentArtifact
from src.models.db.evidence import AgentEvidence
from src.models.db.tool_invocation import AgentToolInvocation
from src.repositories.capability_repository import CapabilityRepository
from src.repositories.run_lifecycle_repository import RunLifecycleRepository
from tests.integration.wave4_helpers import seed_run_task_attempt

pytestmark = [pytest.mark.integration]

ORG_ID = uuid.UUID("00000000-0000-0000-0000-0000000000f1")


def _pdf_with_multibyte(text: str) -> bytes:
    doc = FPDF()
    doc.set_creation_date(datetime(2026, 1, 1, tzinfo=UTC))
    doc.add_page()
    doc.set_font("Helvetica", size=12)
    doc.cell(text=text)
    return bytes(doc.output())


def _grants(run_id: str, task_id: str):  # type: ignore[no-untyped-def]
    now = datetime.now(UTC)
    (entry,) = default_workflow_entries()
    worker = WorkerAssignment(
        worker_id="lit-worker",
        worker_type="literature_review",
        objective="Fetch full text",
        output_schema={"type": "object"},
        permission_scopes=("research:read",),
        tool_allowlist=entry.tool_allowlist,
        allowed_outbound_hosts=entry.allowed_outbound_hosts,
    )
    authority = type(
        "_Authority",
        (),
        {
            "workers": (worker,),
            "budget": entry.budget_ceiling,
            "deadline": now + timedelta(minutes=10),
        },
    )()
    return PlanCapabilityIssuer.issue(
        authority, run_id=run_id, task_id=task_id, issued_at=now
    )


@pytest.mark.asyncio
async def test_fetched_pdf_snapshot_evidence_replay_concurrency_and_atomicity(
    test_engine: AsyncEngine, tmp_path: Path
) -> None:
    """Tests 11 & 12: multi-byte PDF artifacts/evidence, replay, barrier concurrency, tx atomicity."""
    session_factory = async_sessionmaker(
        test_engine, class_=AsyncSession, expire_on_commit=False
    )
    run_id = "run-fetch-1"
    task_id = "task-fetch-1"
    attempt_id = "attempt-fetch-1"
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

    marker = "café résumé MARKER-MULTIBYTE-8899"
    pdf_bytes = _pdf_with_multibyte(marker)
    store = FilesystemSnapshotStore(root=tmp_path / "snaps")
    audit_store = SessionToolAuditStore(session_factory)
    recorder = SearchEvidenceRecorder(session_factory=session_factory, store=store)

    async def stub_fetcher(
        req: SourceFetchInput, _ctx: ToolCallContext
    ) -> FetchedSource:
        return FetchedSource(
            content=pdf_bytes,
            media_type="application/pdf",
            final_uri=req.source_uri,
        )

    bibliography = {
        "provider": "arxiv",
        "provider_id": "2401.00001",
        "title": "Multibyte Paper",
        "authors": ["Ada Lovelace"],
        "year": 2024,
        "url": "https://arxiv.org/abs/2401.00001",
    }
    search_evidence_id = "evidence-search-abstract-1"

    integration = MCPIntegration(
        enable_fallback=False,
        identity=ToolCallIdentity(
            run_id=run_id,
            task_id=task_id,
            attempt_id=attempt_id,
            organization_id=str(ORG_ID),
        ),
        boundary=build_tool_boundary(audit_store=audit_store),
        grants=grants,
        evidence_recorder=recorder,
        source_recorder=recorder,
        snapshot_store=store,
        source_fetcher=stub_fetcher,
    )

    res = await integration.fetch_source(
        "https://arxiv.org/pdf/2401.00001",
        source_type=SourceType.ACADEMIC_PAPER,
        input_trust=TrustClassification.EXTERNAL_UNTRUSTED,
        bibliography=bibliography,
        search_evidence_id=search_evidence_id,
    )
    assert res["success"] is True
    assert res["recording"] == "recorded"
    evidence_id = res["evidence_id"]
    assert evidence_id is not None

    # Test 11 assertions
    async with session_factory() as session:
        artifacts = (
            (
                await session.execute(
                    select(AgentArtifact).where(AgentArtifact.run_id == run_id)
                )
            )
            .scalars()
            .all()
        )
        assert len(artifacts) == 2
        by_kind = {a.kind: a for a in artifacts}
        raw_art = by_kind["source_snapshot"]
        text_art = by_kind["extracted_text"]
        assert raw_art.artifact_id != text_art.artifact_id
        assert raw_art.content_sha256 != text_art.content_sha256
        assert text_art.trust == TrustClassification.DERIVED_UNTRUSTED.value
        assert text_art.metadata_["bibliography"] == bibliography
        assert text_art.metadata_["search_evidence_id"] == search_evidence_id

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
        assert ev.snapshot_artifact_id == text_art.artifact_id
        assert ev.content_sha256 == text_art.content_sha256
        assert ev.trust == TrustClassification.DERIVED_UNTRUSTED.value
        assert ev.source_type == SourceType.ACADEMIC_PAPER.value
        assert ev.producer_kind == "system"
        assert ev.producer_tool_invocation_id is not None

        stored_text_bytes = store.get(text_art.storage_uri)
        decoded_text = stored_text_bytes.decode("utf-8")
        assert marker in decoded_text
        # Multi-byte UTF-8: byte length is strictly greater than char length!
        assert len(stored_text_bytes) > len(decoded_text)
        assert ev.locator == f"bytes:0-{len(stored_text_bytes)}"
        assert resolve(ev.locator, stored_text_bytes) == stored_text_bytes

        inv = (
            await session.execute(
                select(AgentToolInvocation).where(
                    AgentToolInvocation.tool_invocation_id
                    == ev.producer_tool_invocation_id
                )
            )
        ).scalar_one()
        assert inv.input_trust == TrustClassification.EXTERNAL_UNTRUSTED.value
        inv1_key = inv.idempotency_key

    # Test 12a: sequential replay returns the same evidence id and leaves 3 rows total
    stored_inv = await audit_store.find_invocation(
        run_id=run_id,
        attempt_id=attempt_id,
        organization_id=str(ORG_ID),
        idempotency_key=inv1_key,
    )
    assert stored_inv is not None
    replay_res = await recorder.record_fetched(
        stored_inv,
        str(ORG_ID),
        bibliography=bibliography,
        search_evidence_id=search_evidence_id,
    )
    assert replay_res["evidence_id"] == evidence_id
    async with session_factory() as session:
        assert (
            len(
                (
                    await session.execute(
                        select(AgentArtifact).where(AgentArtifact.run_id == run_id)
                    )
                )
                .scalars()
                .all()
            )
            == 2
        )
        assert (
            len(
                (
                    await session.execute(
                        select(AgentEvidence).where(AgentEvidence.run_id == run_id)
                    )
                )
                .scalars()
                .all()
            )
            == 1
        )

    # Test 12b: concurrent barrier race on a fresh attempt -> both return same id, 2 artifacts + 1 evidence
    attempt2_id = "attempt-fetch-2"
    async with session_factory() as session:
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

    int_no_rec = MCPIntegration(
        enable_fallback=False,
        identity=ToolCallIdentity(
            run_id=run_id,
            task_id=task_id,
            attempt_id=attempt2_id,
            organization_id=str(ORG_ID),
        ),
        boundary=build_tool_boundary(audit_store=audit_store),
        grants=grants,
        snapshot_store=store,
        source_fetcher=stub_fetcher,
    )
    res2 = await int_no_rec.fetch_source(
        "https://arxiv.org/pdf/2401.00001",
        source_type=SourceType.ACADEMIC_PAPER,
        input_trust=TrustClassification.EXTERNAL_UNTRUSTED,
    )
    assert res2["success"] is True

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

    barrier_count = 0
    barrier = asyncio.Event()
    orig_service = recorder._service

    def _barrier_service(session: AsyncSession):  # type: ignore[no-untyped-def]
        svc = orig_service(session)
        orig_get = svc._evidence.get_evidence

        async def _waiting_get(eid: str, *, organization_id=None):  # type: ignore[no-untyped-def]
            nonlocal barrier_count
            out = await orig_get(eid, organization_id=organization_id)
            barrier_count += 1
            if barrier_count == 2:
                barrier.set()
            elif barrier_count < 2:
                await barrier.wait()
            return out

        svc._evidence.get_evidence = _waiting_get  # type: ignore[method-assign]
        return svc

    recorder._service = _barrier_service  # type: ignore[method-assign]
    r_a, r_b = await asyncio.gather(
        recorder.record_fetched(
            inv2,
            str(ORG_ID),
            bibliography=bibliography,
            search_evidence_id=search_evidence_id,
        ),
        recorder.record_fetched(
            inv2,
            str(ORG_ID),
            bibliography=bibliography,
            search_evidence_id=search_evidence_id,
        ),
    )
    assert r_a["status"] == "recorded"
    assert r_b["status"] == "recorded"
    assert r_a["evidence_id"] == r_b["evidence_id"]
    assert r_a["evidence_id"] != evidence_id

    async with session_factory() as session:
        assert (
            len(
                (
                    await session.execute(
                        select(AgentArtifact).where(
                            AgentArtifact.attempt_id == attempt2_id
                        )
                    )
                )
                .scalars()
                .all()
            )
            == 2
        )
        assert (
            len(
                (
                    await session.execute(
                        select(AgentEvidence).where(AgentEvidence.run_id == run_id)
                    )
                )
                .scalars()
                .all()
            )
            == 2
        )

    # Test 12c: atomicity — forced failure during evidence write leaves zero artifact rows for attempt 3
    attempt3_id = "attempt-fetch-3"
    async with session_factory() as session:
        await RunLifecycleRepository(session).create_attempt(
            Attempt(
                attempt_id=attempt3_id,
                task_id=task_id,
                ordinal=3,
                idempotency_key=f"attempt-key-{attempt3_id}",
                status=AttemptStatus.CREATED,
                created_at=datetime.now(UTC),
                updated_at=datetime.now(UTC),
            ),
            run_id=run_id,
            organization_id=ORG_ID,
        )
        await session.commit()

    int_no_rec_3 = MCPIntegration(
        enable_fallback=False,
        identity=ToolCallIdentity(
            run_id=run_id,
            task_id=task_id,
            attempt_id=attempt3_id,
            organization_id=str(ORG_ID),
        ),
        boundary=build_tool_boundary(audit_store=audit_store),
        grants=grants,
        snapshot_store=store,
        source_fetcher=stub_fetcher,
    )
    await int_no_rec_3.fetch_source(
        "https://arxiv.org/pdf/2401.00001",
        source_type=SourceType.ACADEMIC_PAPER,
        input_trust=TrustClassification.EXTERNAL_UNTRUSTED,
    )
    async with session_factory() as session:
        inv3_key = (
            await session.execute(
                select(AgentToolInvocation.idempotency_key).where(
                    AgentToolInvocation.attempt_id == attempt3_id
                )
            )
        ).scalar_one()
    inv3 = await audit_store.find_invocation(
        run_id=run_id,
        attempt_id=attempt3_id,
        organization_id=str(ORG_ID),
        idempotency_key=inv3_key,
    )
    assert inv3 is not None

    def _failing_evidence_service(session: AsyncSession):  # type: ignore[no-untyped-def]
        svc = orig_service(session)

        async def _boom(*_a, **_kw):  # type: ignore[no-untyped-def]
            raise RuntimeError("forced evidence write failure")

        svc._evidence.record_evidence = _boom  # type: ignore[method-assign]
        return svc

    recorder._service = _failing_evidence_service  # type: ignore[method-assign]
    failed_res = await recorder.record_fetched(
        inv3,
        str(ORG_ID),
        bibliography=bibliography,
        search_evidence_id=search_evidence_id,
    )
    assert failed_res["status"] == "failed"
    assert failed_res["evidence_id"] is None

    async with session_factory() as session:
        assert (
            await session.execute(
                select(AgentArtifact).where(AgentArtifact.attempt_id == attempt3_id)
            )
        ).scalars().all() == []


@pytest.mark.asyncio
async def test_record_fetched_source_refuses_non_academic_paper_source_type(
    test_engine: AsyncEngine, tmp_path: Path
) -> None:
    """Item 4: record_fetched_source refuses uploaded_document source_type and writes no rows."""
    from src.core.acquisition.service import (
        SourceAcquisitionService,
        UndeclaredSourceTypeError,
    )
    from src.core.tools.secrets import NullSecretProvider
    from src.repositories.artifact_repository import ArtifactRepository
    from src.repositories.evidence_repository import EvidenceRepository

    session_factory = async_sessionmaker(
        test_engine, class_=AsyncSession, expire_on_commit=False
    )
    run_id = "run-fetch-trust-1"
    task_id = "task-fetch-trust-1"
    attempt_id = "attempt-fetch-trust-1"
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

    store = FilesystemSnapshotStore(root=tmp_path / "snaps")
    audit_store = SessionToolAuditStore(session_factory)
    pdf_bytes = _pdf_with_multibyte("Network download pretending to be upload")

    async def stub_fetcher(
        req: SourceFetchInput, _ctx: ToolCallContext
    ) -> FetchedSource:
        return FetchedSource(
            content=pdf_bytes,
            media_type="application/pdf",
            final_uri=req.source_uri,
        )

    integration = MCPIntegration(
        enable_fallback=False,
        identity=ToolCallIdentity(
            run_id=run_id,
            task_id=task_id,
            attempt_id=attempt_id,
            organization_id=str(ORG_ID),
        ),
        boundary=build_tool_boundary(audit_store=audit_store),
        grants=grants,
        snapshot_store=store,
        source_fetcher=stub_fetcher,
    )
    fetch_res = await integration.fetch_source(
        "https://arxiv.org/pdf/2401.99999",
        source_type=SourceType.UPLOADED_DOCUMENT,
        input_trust=TrustClassification.EXTERNAL_UNTRUSTED,
    )
    assert fetch_res["success"] is True

    async with session_factory() as session:
        inv_key = (
            await session.execute(
                select(AgentToolInvocation.idempotency_key).where(
                    AgentToolInvocation.attempt_id == attempt_id
                )
            )
        ).scalar_one()
    forged_inv = await audit_store.find_invocation(
        run_id=run_id,
        attempt_id=attempt_id,
        organization_id=str(ORG_ID),
        idempotency_key=inv_key,
    )
    assert forged_inv is not None

    now = datetime.now(UTC)
    async with session_factory() as session:
        service = SourceAcquisitionService(
            boundary=None,
            store=store,
            artifacts=ArtifactRepository(session),
            evidence=EvidenceRepository(session),
            secret_provider=NullSecretProvider(),
            clock=lambda: now,
        )
        with pytest.raises(UndeclaredSourceTypeError):
            await service.record_fetched_source(
                invocation=forged_inv,
                organization_id=str(ORG_ID),
            )
        await session.rollback()

    async with session_factory() as session:
        assert (
            await session.execute(
                select(AgentArtifact).where(AgentArtifact.run_id == run_id)
            )
        ).scalars().all() == []
        assert (
            await session.execute(
                select(AgentEvidence).where(AgentEvidence.run_id == run_id)
            )
        ).scalars().all() == []


@pytest.mark.asyncio
async def test_html_response_with_real_recorder_writes_zero_artifact_and_evidence_rows(
    test_engine: AsyncEngine, tmp_path: Path
) -> None:
    """Item 7 (part): real HardenedHttpFetcher + SearchEvidenceRecorder on HTML -> no_text and 0 DB rows."""
    import httpx

    from src.core.acquisition.fetch_tool import HardenedHttpFetcher
    from src.core.tools.outbound import SOURCE_FETCH_OUTBOUND_HOSTS

    session_factory = async_sessionmaker(
        test_engine, class_=AsyncSession, expire_on_commit=False
    )
    run_id = "run-fetch-html-1"
    task_id = "task-fetch-html-1"
    attempt_id = "attempt-fetch-html-1"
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

    def handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=b"<html><body>Not a PDF</body></html>",
            headers={"content-type": "text/html"},
        )

    async def static_dns(_host: str, _port: int) -> list[str]:
        return ["93.184.216.34"]

    store = FilesystemSnapshotStore(root=tmp_path / "snaps")
    audit_store = SessionToolAuditStore(session_factory)
    recorder = SearchEvidenceRecorder(session_factory=session_factory, store=store)
    fetcher = HardenedHttpFetcher(
        declared_hosts=SOURCE_FETCH_OUTBOUND_HOSTS,
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        dns_resolver=static_dns,
    )
    integration = MCPIntegration(
        enable_fallback=False,
        identity=ToolCallIdentity(
            run_id=run_id,
            task_id=task_id,
            attempt_id=attempt_id,
            organization_id=str(ORG_ID),
        ),
        boundary=build_tool_boundary(audit_store=audit_store),
        grants=grants,
        evidence_recorder=recorder,
        source_recorder=recorder,
        snapshot_store=store,
        source_fetcher=fetcher,
    )
    res = await integration.fetch_source(
        "https://arxiv.org/pdf/2401.00099",
        source_type=SourceType.ACADEMIC_PAPER,
        input_trust=TrustClassification.EXTERNAL_UNTRUSTED,
    )
    assert res["success"] is True
    assert res["recording"] == "no_text"
    assert res["evidence_id"] is None

    async with session_factory() as session:
        assert (
            await session.execute(
                select(AgentArtifact).where(AgentArtifact.run_id == run_id)
            )
        ).scalars().all() == []
        assert (
            await session.execute(
                select(AgentEvidence).where(AgentEvidence.run_id == run_id)
            )
        ).scalars().all() == []
