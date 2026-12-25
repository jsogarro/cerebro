"""Tests for Crossref-confirmed citation metadata on run-bound reports (C1 Tests 0-8)."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import pytest
from fastapi import BackgroundTasks
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.orm import sessionmaker

from src.agents.integrations.mcp_tool_specs import TOOL_RESOLVE_DOI
from src.api.routes import reports as routes
from src.api.routes.reports import CreateReportRequest, ReportResponse
from src.core.acquisition.snapshots import FilesystemSnapshotStore
from src.core.acquisition.sources import SourceType
from src.core.claims.materiality import build_inventory
from src.core.claims.run_citations import REPORT_KIND, bind_run_citations
from src.core.config import settings as app_settings
from src.core.contracts import (
    AbsentEvidenceReason,
    Artifact,
    ArtifactStatus,
    CapabilityDecision,
    CapabilityDecisionEffect,
    ClaimSupport,
    ClaimSupportStatus,
    Evidence,
    ProducerKind,
    ToolInvocation,
    ToolInvocationStatus,
    TrustClassification,
)
from src.core.contracts.citation import (
    BindingGapReason,
    CitationStatus,
    MetadataProvenance,
)
from src.middleware.tenant_context import TenantContext
from src.models.db.artifact import AgentArtifact
from src.models.db.base import Base
from src.models.db.claim_support import AgentClaimSupport
from src.models.db.evidence import AgentEvidence
from src.models.db.generated_report import GeneratedReport, ReportFormat
from src.models.db.run_lifecycle import AgentRun
from src.models.db.tool_invocation import AgentToolInvocation
from src.repositories.artifact_repository import ArtifactRepository
from src.repositories.claim_support_repository import ClaimSupportRepository
from src.repositories.evidence_repository import EvidenceRepository
from src.repositories.report_repository import ReportRepository
from src.repositories.tool_invocation_repository import ToolInvocationRepository
from src.services.report_config import ReportSettings

NOW = datetime(2026, 12, 20, 12, 0, tzinfo=UTC)
CLAIM_ONE_TEXT = "Surface codes reduce logical error rates exponentially with distance."
CLAIM_TWO_TEXT = "Topological decoders improve threshold stability under biased noise."


@pytest.fixture
async def run_db():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    factory = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    async with engine.begin() as conn:
        await conn.run_sync(
            Base.metadata.create_all,
            tables=[
                AgentRun.__table__,
                AgentArtifact.__table__,
                AgentToolInvocation.__table__,
                AgentEvidence.__table__,
                AgentClaimSupport.__table__,
                GeneratedReport.__table__,
                ReportFormat.__table__,
            ],
        )
    yield factory
    await engine.dispose()


async def _seed_run(
    session: AsyncSession, *, run_id: str, org_id: UUID, report_text: str
) -> tuple[str, list[Any]]:
    session.add(
        AgentRun(
            run_id=run_id,
            tenant_id=str(org_id),
            organization_id=org_id,
            workflow_definition_id="research.single-worker",
            workflow_definition_version="1.0.0",
            routing_policy_id="default",
            routing_policy_version="1.0.0",
            idempotency_key=f"idem-{run_id}",
            requested_by="tester",
            status="succeeded",
        )
    )
    await session.flush()

    report_artifact_id = f"report-{run_id}"
    report_digest = hashlib.sha256(report_text.encode("utf-8")).hexdigest()
    await ArtifactRepository(session).create_artifact(
        Artifact(
            artifact_id=report_artifact_id,
            run_id=run_id,
            task_id="task-1",
            attempt_id="attempt-1",
            kind=REPORT_KIND,
            media_type="text/plain",
            storage_uri=f"memory://artifacts/{report_artifact_id}",
            content_sha256=report_digest,
            status=ArtifactStatus.FINAL,
            trust=TrustClassification.DERIVED_UNTRUSTED,
            producer="report-builder",
            producer_kind=ProducerKind.SYSTEM,
            created_at=NOW,
            metadata={"content": report_text},
        ),
        organization_id=org_id,
    )
    inventory = build_inventory(
        artifact_id=report_artifact_id, artifact_kind=REPORT_KIND, source=report_text
    )
    return report_artifact_id, list(inventory.claims)


async def _seed_search_evidence(
    session: AsyncSession,
    store: FilesystemSnapshotStore,
    *,
    run_id: str,
    org_id: UUID,
    evidence_id: str,
    body: bytes,
    bibliography: dict[str, Any],
    source_uri: str = "https://example.org/paper",
) -> str:
    storage_uri = store.put(body)
    digest = hashlib.sha256(body).hexdigest()
    artifact_id = f"snap-{evidence_id}"
    await ArtifactRepository(session).create_artifact(
        Artifact(
            artifact_id=artifact_id,
            run_id=run_id,
            task_id="task-1",
            attempt_id="attempt-1",
            kind="source_snapshot",
            media_type="text/plain",
            storage_uri=storage_uri,
            content_sha256=digest,
            status=ArtifactStatus.FINAL,
            trust=TrustClassification.EXTERNAL_UNTRUSTED,
            producer="mcp.academic_search",
            producer_kind=ProducerKind.SYSTEM,
            created_at=NOW,
            metadata={"bibliography": bibliography},
        ),
        organization_id=org_id,
    )
    await EvidenceRepository(session).record_evidence(
        Evidence(
            evidence_id=evidence_id,
            run_id=run_id,
            task_id="task-1",
            source_type=SourceType.SEARCH_RESULT.value,
            source_uri=source_uri,
            snapshot_artifact_id=artifact_id,
            content_sha256=digest,
            locator=f"bytes:0-{len(body)}",
            trust=TrustClassification.EXTERNAL_UNTRUSTED,
            producer_kind=ProducerKind.SYSTEM,
            acquired_at=NOW,
        ),
        organization_id=org_id,
    )
    return digest


async def _seed_crossref_evidence(
    session: AsyncSession,
    store: FilesystemSnapshotStore,
    *,
    run_id: str,
    org_id: UUID,
    evidence_id: str,
    record: dict[str, Any],
    tool_name: str = TOOL_RESOLVE_DOI,
    invocation_status: ToolInvocationStatus = ToolInvocationStatus.SUCCEEDED,
    source_type: str = SourceType.API_RESPONSE.value,
) -> str:
    inv_id = f"inv-{evidence_id}"
    decision = CapabilityDecision(
        effect=CapabilityDecisionEffect.ALLOW,
        grant_id=f"grant-{evidence_id}",
        request_fingerprint=hashlib.sha256(inv_id.encode("utf-8")).hexdigest(),
        decided_at=NOW,
    )
    invocation = ToolInvocation(
        tool_invocation_id=inv_id,
        run_id=run_id,
        task_id="task-1",
        attempt_id="attempt-1",
        tool_name=tool_name,
        tool_version="1.0.0",
        status=invocation_status,
        capability_scope=tool_name,
        idempotency_key=f"idem-{inv_id}",
        input={"doi": str(record.get("requested_doi") or record.get("crossref_doi") or "10.1000/x")},
        input_trust=TrustClassification.EXTERNAL_UNTRUSTED,
        output={"resolved": True, "record": record}
        if invocation_status is ToolInvocationStatus.SUCCEEDED
        else None,
        output_trust=TrustClassification.EXTERNAL_UNTRUSTED
        if invocation_status is ToolInvocationStatus.SUCCEEDED
        else None,
        error_code=None
        if invocation_status is ToolInvocationStatus.SUCCEEDED
        else "tool_error",
        producer_kind=ProducerKind.SYSTEM,
        requested_at=NOW,
        completed_at=NOW,
    )
    await ToolInvocationRepository(session).create_tool_invocation(
        invocation, organization_id=org_id, capability_decision=decision
    )

    content = json.dumps(
        record, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    storage_uri = store.put(content)
    digest = hashlib.sha256(content).hexdigest()
    artifact_id = f"snap-{evidence_id}"
    await ArtifactRepository(session).create_artifact(
        Artifact(
            artifact_id=artifact_id,
            run_id=run_id,
            task_id="task-1",
            attempt_id="attempt-1",
            kind="source_snapshot",
            media_type="application/json",
            storage_uri=storage_uri,
            content_sha256=digest,
            status=ArtifactStatus.FINAL,
            trust=TrustClassification.EXTERNAL_UNTRUSTED,
            producer=tool_name,
            producer_kind=ProducerKind.SYSTEM,
            created_at=NOW,
            metadata={"source_type": source_type},
        ),
        organization_id=org_id,
    )
    await EvidenceRepository(session).record_evidence(
        Evidence(
            evidence_id=evidence_id,
            run_id=run_id,
            task_id="task-1",
            source_type=source_type,
            source_uri=f"https://doi.org/{record.get('requested_doi') or '10.1000/x'}",
            snapshot_artifact_id=artifact_id,
            content_sha256=digest,
            locator=f"bytes:0-{len(content)}",
            trust=TrustClassification.EXTERNAL_UNTRUSTED,
            producer_kind=ProducerKind.SYSTEM,
            producer_tool_invocation_id=inv_id,
            acquired_at=NOW,
        ),
        organization_id=org_id,
    )
    return digest


async def _seed_claim_support(
    session: AsyncSession,
    *,
    run_id: str,
    org_id: UUID,
    artifact_id: str,
    claim_id: str,
    claim_text: str,
    status: ClaimSupportStatus,
    evidence_ids: tuple[str, ...],
    absent_reason: AbsentEvidenceReason | None = None,
) -> None:
    await ClaimSupportRepository(session).record_claim_support(
        ClaimSupport(
            claim_support_id=f"cs-{run_id}-{claim_id}",
            run_id=run_id,
            artifact_id=artifact_id,
            claim_id=claim_id,
            claim_text=claim_text,
            status=status,
            evidence_ids=evidence_ids,
            absent_evidence_reason=absent_reason,
            evaluator_id="test.claim_support",
            evaluator_version="1",
            producer_kind=ProducerKind.SYSTEM,
            explanation="seeded verdict",
            evaluated_at=NOW,
        ),
        organization_id=org_id,
    )


async def _post_run_report(
    run_db: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    run_id: str,
    org_id: UUID,
    user_id: UUID,
    snapshot_dir: Path,
    fixture_manifest_path: str | None = None,
    fixture_manifest_sha256: str | None = None,
) -> tuple[ReportResponse, Path]:
    report_settings = ReportSettings(
        report_storage_path=str(tmp_path / "reports"),
        template_path="src/templates/reports",
    )
    monkeypatch.setattr(routes, "create_report_settings", lambda: report_settings)
    monkeypatch.setattr(routes, "get_session_factory", lambda: run_db)
    monkeypatch.setattr(app_settings, "SOURCE_SNAPSHOT_DIR", str(snapshot_dir))
    monkeypatch.setattr(
        app_settings, "CLAIM_SUPPORT_FIXTURE_MANIFEST", fixture_manifest_path
    )
    monkeypatch.setattr(
        app_settings, "CLAIM_SUPPORT_FIXTURE_MANIFEST_SHA256", fixture_manifest_sha256
    )

    request = CreateReportRequest(
        title="Run Bound Report",
        query="surface codes",
        run_id=run_id,
        formats=["html", "markdown"],
    )
    async with run_db() as session:
        tasks = BackgroundTasks()
        pending = await routes.generate_report(
            request, tasks, session, TenantContext(str(user_id), str(org_id))
        )
        await session.commit()
    for task in tasks.tasks:
        await task.func(*task.args, **task.kwargs)
    async with run_db() as session:
        stored = await ReportRepository(session).get_report_with_formats(
            pending.id, organization_id=org_id, user_id=user_id
        )
    assert stored is not None
    return ReportResponse.from_db_report(stored), tmp_path / "reports" / str(pending.id)


@pytest.mark.asyncio
async def test_0_mints_through_route_with_crossref_evidence_provenance(
    run_db: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test 0 (RED before C1): fixture manifest disabled -> MINTED with Crossref evidence_id."""
    org_id, user_id = uuid4(), uuid4()
    run_id = "run-c1-test0"
    snapshot_dir = tmp_path / "snapshots"
    store = FilesystemSnapshotStore(root=snapshot_dir)

    async with run_db() as session:
        artifact_id, claims = await _seed_run(
            session, run_id=run_id, org_id=org_id, report_text=CLAIM_ONE_TEXT
        )
        await _seed_search_evidence(
            session,
            store,
            run_id=run_id,
            org_id=org_id,
            evidence_id="ev-search-1",
            body=b"Surface codes reduce logical error rates exponentially with distance.",
            bibliography={
                "provider": "semantic_scholar",
                "title": "Surface Codes for Fault-Tolerant Quantum Computation",
                "authors": ["WrongProviderAuthor"],
                "year": 1999,
                "doi": "10.1000/surface.2024",
            },
        )
        await _seed_crossref_evidence(
            session,
            store,
            run_id=run_id,
            org_id=org_id,
            evidence_id="ev-crossref-1",
            record={
                "crossref_doi": "10.1000/surface.2024",
                "requested_doi": "10.1000/surface.2024",
                "title": "Surface Codes for Fault-Tolerant Quantum Computation",
                "author_families": ["Fowler", "Kitaev"],
                "authors": ["Fowler, Austin", "Kitaev, Alexei"],
                "year": 2024,
                "journal": "Physical Review A",
            },
        )
        await _seed_claim_support(
            session,
            run_id=run_id,
            org_id=org_id,
            artifact_id=artifact_id,
            claim_id=claims[0].claim_id,
            claim_text=claims[0].text,
            status=ClaimSupportStatus.SUPPORTED,
            evidence_ids=("ev-search-1",),
        )
        await session.commit()

    response, report_dir = await _post_run_report(
        run_db,
        tmp_path,
        monkeypatch,
        run_id=run_id,
        org_id=org_id,
        user_id=user_id,
        snapshot_dir=snapshot_dir,
    )
    assert response.generation_status == "completed"
    assert len(response.citations) == 1
    citation = response.citations[0]
    assert citation["status"] == CitationStatus.MINTED.value
    assert citation["authors"] == ["Fowler", "Kitaev"]
    assert citation["year"] == "2024"
    assert citation["doi"] == "10.1000/surface.2024"
    assert "WrongProviderAuthor" not in (report_dir / "report.html").read_text()
    assert not [
        g
        for g in response.citation_gaps
        if g["reason"] == BindingGapReason.METADATA_MISSING.value
    ]

    # Verify every SourcedValue on the bound CitationRecord cites the Crossref evidence row.
    async with run_db() as session:
        metadata_source = await routes._resolve_citation_metadata_source(
            session, run_id=run_id, organization_id=org_id
        )
        bound = await bind_run_citations(
            session,
            run_id=run_id,
            organization_id=org_id,
            metadata_source=metadata_source,
        )
    assert bound is not None
    (record,) = bound.minted
    assert record.status is CitationStatus.MINTED
    assert [a.value for a in record.metadata.authors] == ["Fowler", "Kitaev"]
    for sourced in (*record.metadata.authors, record.metadata.year, record.metadata.doi):
        assert sourced is not None
        assert sourced.provenance is MetadataProvenance.REGISTRY
        assert sourced.evidence_id == "ev-crossref-1"


@pytest.mark.asyncio
async def test_1_unconfirmed_provider_record_yields_metadata_missing(
    run_db: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test 1: without Crossref evidence, provider authors/year never appear in the report."""
    org_id, user_id = uuid4(), uuid4()
    run_id = "run-c1-test1"
    snapshot_dir = tmp_path / "snapshots"
    store = FilesystemSnapshotStore(root=snapshot_dir)

    async with run_db() as session:
        artifact_id, claims = await _seed_run(
            session, run_id=run_id, org_id=org_id, report_text=CLAIM_ONE_TEXT
        )
        await _seed_search_evidence(
            session,
            store,
            run_id=run_id,
            org_id=org_id,
            evidence_id="ev-search-only",
            body=b"Provider only evidence body.",
            bibliography={
                "provider": "pubmed",
                "title": "Unconfirmed Provider Paper",
                "authors": ["ProviderOnlyAuthor"],
                "year": 1987,
                "doi": "10.1000/unconfirmed",
            },
        )
        await _seed_claim_support(
            session,
            run_id=run_id,
            org_id=org_id,
            artifact_id=artifact_id,
            claim_id=claims[0].claim_id,
            claim_text=claims[0].text,
            status=ClaimSupportStatus.SUPPORTED,
            evidence_ids=("ev-search-only",),
        )
        await session.commit()

    response, report_dir = await _post_run_report(
        run_db,
        tmp_path,
        monkeypatch,
        run_id=run_id,
        org_id=org_id,
        user_id=user_id,
        snapshot_dir=snapshot_dir,
    )
    assert response.citations == []
    assert {g["reason"] for g in response.citation_gaps} >= {
        BindingGapReason.METADATA_MISSING.value
    }
    html = (report_dir / "report.html").read_text()
    md = (report_dir / "report.md").read_text()
    assert "ProviderOnlyAuthor" not in html
    assert "1987" not in html
    assert "ProviderOnlyAuthor" not in md
    assert "1987" not in md


@pytest.mark.asyncio
async def test_2_and_3_doi_mismatch_and_title_mismatch_emit_no_candidates(
    run_db: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tests 2 & 3 (run-bound): differing crossref_doi or title yields METADATA_MISSING."""
    org_id, user_id = uuid4(), uuid4()
    run_id = "run-c1-test23"
    snapshot_dir = tmp_path / "snapshots"
    store = FilesystemSnapshotStore(root=snapshot_dir)

    async with run_db() as session:
        artifact_id, claims = await _seed_run(
            session,
            run_id=run_id,
            org_id=org_id,
            report_text=f"{CLAIM_ONE_TEXT}\n\n{CLAIM_TWO_TEXT}",
        )
        await _seed_search_evidence(
            session,
            store,
            run_id=run_id,
            org_id=org_id,
            evidence_id="ev-doi-mis",
            body=b"Evidence one.",
            bibliography={
                "title": "Surface Codes Study",
                "doi": "10.1000/requested-1",
            },
        )
        await _seed_crossref_evidence(
            session,
            store,
            run_id=run_id,
            org_id=org_id,
            evidence_id="ev-cr-doi-mis",
            record={
                "crossref_doi": "10.1000/other-doi",
                "requested_doi": "10.1000/requested-1",
                "doi": "10.1000/requested-1",
                "title": "Surface Codes Study",
                "author_families": ["WrongDoiAuthor"],
                "year": 2024,
            },
        )
        await _seed_search_evidence(
            session,
            store,
            run_id=run_id,
            org_id=org_id,
            evidence_id="ev-title-mis",
            body=b"Evidence two.",
            bibliography={
                "title": "Topological Decoders Under Biased Noise",
                "doi": "10.1000/requested-2",
            },
        )
        await _seed_crossref_evidence(
            session,
            store,
            run_id=run_id,
            org_id=org_id,
            evidence_id="ev-cr-title-mis",
            record={
                "crossref_doi": "10.1000/requested-2",
                "requested_doi": "10.1000/requested-2",
                "title": "Deep Sea Hydrothermal Vent Microbiology",
                "author_families": ["WrongTitleAuthor"],
                "year": 2024,
            },
        )
        await _seed_claim_support(
            session,
            run_id=run_id,
            org_id=org_id,
            artifact_id=artifact_id,
            claim_id=claims[0].claim_id,
            claim_text=claims[0].text,
            status=ClaimSupportStatus.SUPPORTED,
            evidence_ids=("ev-doi-mis",),
        )
        await _seed_claim_support(
            session,
            run_id=run_id,
            org_id=org_id,
            artifact_id=artifact_id,
            claim_id=claims[1].claim_id,
            claim_text=claims[1].text,
            status=ClaimSupportStatus.SUPPORTED,
            evidence_ids=("ev-title-mis",),
        )
        await session.commit()

    response, _ = await _post_run_report(
        run_db,
        tmp_path,
        monkeypatch,
        run_id=run_id,
        org_id=org_id,
        user_id=user_id,
        snapshot_dir=snapshot_dir,
    )
    assert response.citations == []
    missing_eids = {
        g["evidence_id"]
        for g in response.citation_gaps
        if g["reason"] == BindingGapReason.METADATA_MISSING.value
    }
    assert missing_eids == {"ev-doi-mis", "ev-title-mis"}


@pytest.mark.asyncio
async def test_4_impersonation_by_search_result_or_other_tool_rejected(
    run_db: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test 4: a search_result claiming source='crossref' or non-resolve_doi api_response is ignored."""
    org_id, user_id = uuid4(), uuid4()
    run_id = "run-c1-test4"
    snapshot_dir = tmp_path / "snapshots"
    store = FilesystemSnapshotStore(root=snapshot_dir)

    async with run_db() as session:
        artifact_id, claims = await _seed_run(
            session, run_id=run_id, org_id=org_id, report_text=CLAIM_ONE_TEXT
        )
        await _seed_search_evidence(
            session,
            store,
            run_id=run_id,
            org_id=org_id,
            evidence_id="ev-search-target",
            body=b"Target search evidence.",
            bibliography={
                "provider": "crossref",
                "source": "crossref",
                "title": "Impersonated Paper Title",
                "authors": ["Impersonator"],
                "year": 2024,
                "doi": "10.1000/impersonate",
            },
        )
        # Also a search_result whose snapshot bytes look like a Crossref JSON payload.
        forged_payload = json.dumps(
            {
                "crossref_doi": "10.1000/impersonate",
                "requested_doi": "10.1000/impersonate",
                "title": "Impersonated Paper Title",
                "author_families": ["Impersonator"],
                "year": 2024,
            }
        ).encode("utf-8")
        await _seed_search_evidence(
            session,
            store,
            run_id=run_id,
            org_id=org_id,
            evidence_id="ev-forged-search",
            body=forged_payload,
            bibliography={"source": "crossref", "doi": "10.1000/impersonate"},
        )
        # Also an api_response produced by the wrong tool (not citation.resolve_doi).
        await _seed_crossref_evidence(
            session,
            store,
            run_id=run_id,
            org_id=org_id,
            evidence_id="ev-wrong-tool",
            record={
                "crossref_doi": "10.1000/impersonate",
                "requested_doi": "10.1000/impersonate",
                "title": "Impersonated Paper Title",
                "author_families": ["Impersonator"],
                "year": 2024,
            },
            tool_name="mcp.academic_search",
        )
        await _seed_claim_support(
            session,
            run_id=run_id,
            org_id=org_id,
            artifact_id=artifact_id,
            claim_id=claims[0].claim_id,
            claim_text=claims[0].text,
            status=ClaimSupportStatus.SUPPORTED,
            evidence_ids=("ev-search-target",),
        )
        await session.commit()

    response, _ = await _post_run_report(
        run_db,
        tmp_path,
        monkeypatch,
        run_id=run_id,
        org_id=org_id,
        user_id=user_id,
        snapshot_dir=snapshot_dir,
    )
    assert response.citations == []
    assert any(
        g["reason"] == BindingGapReason.METADATA_MISSING.value
        for g in response.citation_gaps
    )


@pytest.mark.asyncio
async def test_5_other_runs_crossref_lookup_is_not_used(
    run_db: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test 5: a Crossref row for the same DOI in a different run is ignored."""
    org_id, user_id = uuid4(), uuid4()
    run_a, run_b = "run-c1-a", "run-c1-b"
    snapshot_dir = tmp_path / "snapshots"
    store = FilesystemSnapshotStore(root=snapshot_dir)

    async with run_db() as session:
        artifact_a, claims_a = await _seed_run(
            session, run_id=run_a, org_id=org_id, report_text=CLAIM_ONE_TEXT
        )
        await _seed_run(
            session, run_id=run_b, org_id=org_id, report_text=CLAIM_TWO_TEXT
        )
        await _seed_search_evidence(
            session,
            store,
            run_id=run_a,
            org_id=org_id,
            evidence_id="ev-search-a",
            body=b"Run A search evidence.",
            bibliography={
                "title": "Shared DOI Paper Title",
                "doi": "10.1000/other-run",
            },
        )
        # Crossref evidence exists ONLY in run_b.
        await _seed_crossref_evidence(
            session,
            store,
            run_id=run_b,
            org_id=org_id,
            evidence_id="ev-crossref-b",
            record={
                "crossref_doi": "10.1000/other-run",
                "requested_doi": "10.1000/other-run",
                "title": "Shared DOI Paper Title",
                "author_families": ["OtherRunAuthor"],
                "year": 2024,
            },
        )
        await _seed_claim_support(
            session,
            run_id=run_a,
            org_id=org_id,
            artifact_id=artifact_a,
            claim_id=claims_a[0].claim_id,
            claim_text=claims_a[0].text,
            status=ClaimSupportStatus.SUPPORTED,
            evidence_ids=("ev-search-a",),
        )
        await session.commit()

    response, _ = await _post_run_report(
        run_db,
        tmp_path,
        monkeypatch,
        run_id=run_a,
        org_id=org_id,
        user_id=user_id,
        snapshot_dir=snapshot_dir,
    )
    assert response.citations == []
    assert any(
        g["reason"] == BindingGapReason.METADATA_MISSING.value
        for g in response.citation_gaps
    )


@pytest.mark.asyncio
async def test_6_same_bytes_different_papers_each_get_own_candidates(
    run_db: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test 6: two supporting evidence rows with identical digests and different DOIs bind independently."""
    org_id, user_id = uuid4(), uuid4()
    run_id = "run-c1-test6"
    snapshot_dir = tmp_path / "snapshots"
    store = FilesystemSnapshotStore(root=snapshot_dir)
    shared_bytes = b"Identical snapshot bytes shared by two distinct papers."

    async with run_db() as session:
        artifact_id, claims = await _seed_run(
            session,
            run_id=run_id,
            org_id=org_id,
            report_text=f"{CLAIM_ONE_TEXT}\n\n{CLAIM_TWO_TEXT}",
        )
        d1 = await _seed_search_evidence(
            session,
            store,
            run_id=run_id,
            org_id=org_id,
            evidence_id="ev-same-1",
            body=shared_bytes,
            bibliography={"title": "First Distinct Paper", "doi": "10.1000/paper-one"},
            source_uri="https://example.org/p1",
        )
        d2 = await _seed_search_evidence(
            session,
            store,
            run_id=run_id,
            org_id=org_id,
            evidence_id="ev-same-2",
            body=shared_bytes,
            bibliography={"title": "Second Distinct Paper", "doi": "10.1000/paper-two"},
            source_uri="https://example.org/p2",
        )
        assert d1 == d2
        await _seed_crossref_evidence(
            session,
            store,
            run_id=run_id,
            org_id=org_id,
            evidence_id="ev-cr-1",
            record={
                "crossref_doi": "10.1000/paper-one",
                "requested_doi": "10.1000/paper-one",
                "title": "First Distinct Paper",
                "author_families": ["Curie"],
                "year": 2021,
            },
        )
        await _seed_crossref_evidence(
            session,
            store,
            run_id=run_id,
            org_id=org_id,
            evidence_id="ev-cr-2",
            record={
                "crossref_doi": "10.1000/paper-two",
                "requested_doi": "10.1000/paper-two",
                "title": "Second Distinct Paper",
                "author_families": ["Noether"],
                "year": 2022,
            },
        )
        await _seed_claim_support(
            session,
            run_id=run_id,
            org_id=org_id,
            artifact_id=artifact_id,
            claim_id=claims[0].claim_id,
            claim_text=claims[0].text,
            status=ClaimSupportStatus.SUPPORTED,
            evidence_ids=("ev-same-1",),
        )
        await _seed_claim_support(
            session,
            run_id=run_id,
            org_id=org_id,
            artifact_id=artifact_id,
            claim_id=claims[1].claim_id,
            claim_text=claims[1].text,
            status=ClaimSupportStatus.SUPPORTED,
            evidence_ids=("ev-same-2",),
        )
        await session.commit()

    response, _ = await _post_run_report(
        run_db,
        tmp_path,
        monkeypatch,
        run_id=run_id,
        org_id=org_id,
        user_id=user_id,
        snapshot_dir=snapshot_dir,
    )
    assert len(response.citations) == 2
    by_ev = {c["evidence_id"]: c for c in response.citations}
    assert by_ev["ev-same-1"]["authors"] == ["Curie"]
    assert by_ev["ev-same-1"]["year"] == "2021"
    assert by_ev["ev-same-1"]["doi"] == "10.1000/paper-one"
    assert by_ev["ev-same-2"]["authors"] == ["Noether"]
    assert by_ev["ev-same-2"]["year"] == "2022"
    assert by_ev["ev-same-2"]["doi"] == "10.1000/paper-two"


@pytest.mark.asyncio
async def test_7_no_evidence_ids_keeps_no_evidence_slot(
    run_db: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test 7: a claim with not_attempted and no evidence ids yields NO_EVIDENCE_SLOT."""
    org_id, user_id = uuid4(), uuid4()
    run_id = "run-c1-test7"
    snapshot_dir = tmp_path / "snapshots"

    async with run_db() as session:
        artifact_id, claims = await _seed_run(
            session, run_id=run_id, org_id=org_id, report_text=CLAIM_ONE_TEXT
        )
        await _seed_claim_support(
            session,
            run_id=run_id,
            org_id=org_id,
            artifact_id=artifact_id,
            claim_id=claims[0].claim_id,
            claim_text=claims[0].text,
            status=ClaimSupportStatus.UNSUPPORTED,
            evidence_ids=(),
            absent_reason=AbsentEvidenceReason.NOT_ATTEMPTED,
        )
        await session.commit()

    response, _ = await _post_run_report(
        run_db,
        tmp_path,
        monkeypatch,
        run_id=run_id,
        org_id=org_id,
        user_id=user_id,
        snapshot_dir=snapshot_dir,
    )
    assert response.citations == []
    assert [g["reason"] for g in response.citation_gaps] == [
        BindingGapReason.NO_EVIDENCE_SLOT.value
    ]


@pytest.mark.asyncio
async def test_8_fixture_manifest_wins_over_crossref_and_is_byte_identical(
    run_db: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test 8: when the fixture manifest is configured, it wins and output matches main."""
    org_id, user_id = uuid4(), uuid4()
    run_id = "run-c1-test8"
    snapshot_dir = tmp_path / "snapshots"
    store = FilesystemSnapshotStore(root=snapshot_dir)

    async with run_db() as session:
        artifact_id, claims = await _seed_run(
            session, run_id=run_id, org_id=org_id, report_text=CLAIM_ONE_TEXT
        )
        search_digest = await _seed_search_evidence(
            session,
            store,
            run_id=run_id,
            org_id=org_id,
            evidence_id="ev-search-fix",
            body=b"Surface codes reduce logical error rates exponentially with distance.",
            bibliography={
                "title": "Surface Codes Fixture Paper",
                "doi": "10.1000/fixture-vs-crossref",
            },
        )
        await _seed_crossref_evidence(
            session,
            store,
            run_id=run_id,
            org_id=org_id,
            evidence_id="ev-cr-fix",
            record={
                "crossref_doi": "10.1000/fixture-vs-crossref",
                "requested_doi": "10.1000/fixture-vs-crossref",
                "title": "Surface Codes Fixture Paper",
                "author_families": ["CrossrefAuthor"],
                "year": 2025,
            },
        )
        await _seed_claim_support(
            session,
            run_id=run_id,
            org_id=org_id,
            artifact_id=artifact_id,
            claim_id=claims[0].claim_id,
            claim_text=claims[0].text,
            status=ClaimSupportStatus.SUPPORTED,
            evidence_ids=("ev-search-fix",),
        )
        await session.commit()

    manifest_payload = json.dumps(
        {
            "manifest_id": "test-fixture-manifest",
            "entries": [
                {
                    "claim_text": claims[0].text,
                    "status": "supported",
                    "evidence_sha256": search_digest,
                    "quote": "Surface codes reduce logical error rates",
                    "explanation": "fixture",
                    "authors": ["FixtureAuthor"],
                    "year": "2020",
                    "doi": "10.1000/from-fixture",
                }
            ],
        }
    )
    manifest_file = tmp_path / "manifest.json"
    manifest_file.write_text(manifest_payload, encoding="utf-8")
    manifest_sha = hashlib.sha256(manifest_payload.encode("utf-8")).hexdigest()

    response, report_dir = await _post_run_report(
        run_db,
        tmp_path,
        monkeypatch,
        run_id=run_id,
        org_id=org_id,
        user_id=user_id,
        snapshot_dir=snapshot_dir,
        fixture_manifest_path=str(manifest_file),
        fixture_manifest_sha256=manifest_sha,
    )
    assert len(response.citations) == 1
    assert response.citations[0]["authors"] == ["FixtureAuthor"]
    assert response.citations[0]["year"] == "2020"
    assert response.citations[0]["doi"] == "10.1000/from-fixture"
    md_text = (report_dir / "report.md").read_text(encoding="utf-8")
    assert (
        "- (FixtureAuthor, 2020) https://doi.org/10.1000/from-fixture "
        "https://example.org/paper\n" in md_text
    )
    assert "CrossrefAuthor" not in md_text
