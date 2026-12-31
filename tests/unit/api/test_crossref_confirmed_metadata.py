"""Tests for Crossref-confirmed citation metadata on run-bound reports (C1 Tests 0-8)."""

from __future__ import annotations

import hashlib
import io
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import httpx
import markdown as markdown_lib
import pytest
from docx import Document as DocxDocument
from fastapi import BackgroundTasks
from pypdf import PdfReader
from sqlalchemy import select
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
from src.mcp.tools.citation_tool import CitationTool
from src.middleware.tenant_context import TenantContext
from src.models.db.artifact import AgentArtifact
from src.models.db.base import Base
from src.models.db.claim_support import AgentClaimSupport
from src.models.db.evidence import AgentEvidence
from src.models.db.generated_report import GeneratedReport, ReportFormat
from src.models.db.research_project import ProjectStatus, ResearchProject
from src.models.db.research_result import ResearchResult
from src.models.db.run_config_snapshot import AgentRunConfigSnapshot
from src.models.db.run_lifecycle import AgentRun
from src.models.db.tool_invocation import AgentToolInvocation
from src.models.report import (
    Citation,
    Report,
    ReportConfiguration,
    ReportGenerationRequest,
)
from src.models.report import ReportFormat as OutputFormat
from src.repositories.artifact_repository import ArtifactRepository
from src.repositories.claim_support_repository import ClaimSupportRepository
from src.repositories.evidence_repository import EvidenceRepository
from src.repositories.report_repository import ReportRepository
from src.repositories.tool_invocation_repository import ToolInvocationRepository
from src.services.report_config import (
    ReportFormatConfig,
    ReportSettings,
    ReportTemplateConfig,
)
from src.services.report_generator import ReportGenerationError, ReportGenerator
from src.services.report_output_generator import ReportOutputGenerator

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
                Base.metadata.tables[AgentRunConfigSnapshot.__tablename__],
                AgentArtifact.__table__,
                AgentToolInvocation.__table__,
                AgentEvidence.__table__,
                AgentClaimSupport.__table__,
                GeneratedReport.__table__,
                ReportFormat.__table__,
                ResearchProject.__table__,
                ResearchResult.__table__,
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
        input={
            "doi": str(
                record.get("requested_doi") or record.get("crossref_doi") or "10.1000/x"
            )
        },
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
    formats: list[str] | None = None,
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
        formats=formats or ["html", "markdown"],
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
    for sourced in (
        *record.metadata.authors,
        record.metadata.year,
        record.metadata.doi,
    ):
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
            session,
            run_id=run_id,
            org_id=org_id,
            report_text=f"{CLAIM_ONE_TEXT}\n\n{CLAIM_TWO_TEXT}",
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
        await _seed_claim_support(
            session,
            run_id=run_id,
            org_id=org_id,
            artifact_id=artifact_id,
            claim_id=claims[1].claim_id,
            claim_text=claims[1].text,
            status=ClaimSupportStatus.UNSUPPORTED,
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
        formats=["html", "markdown", "json"],
    )
    assert len(response.citations) == 1
    assert response.citations[0]["authors"] == ["FixtureAuthor"]
    assert response.citations[0]["year"] == "2020"
    assert response.citations[0]["doi"] == "10.1000/from-fixture"
    expected_gap = {
        "reason": BindingGapReason.CLAIM_UNSUPPORTED.value,
        "claim_id": claims[1].claim_id,
        "evidence_id": None,
        "field": None,
        "detail": "",
    }
    assert response.citation_gaps == [expected_gap]
    assert "position" not in response.citation_gaps[0]
    report_json = json.loads((report_dir / "report.json").read_text(encoding="utf-8"))
    assert report_json["metadata"]["citation_gaps"] == [expected_gap]
    md_text = (report_dir / "report.md").read_text(encoding="utf-8")
    assert (
        "- (FixtureAuthor, 2020) https://doi.org/10.1000/from-fixture "
        "https://example.org/paper\n" in md_text
    )
    assert "CrossrefAuthor" not in md_text


HOSTILE_AUTHOR = (
    "<script>alert(1)</script>[click](https://evil.example)"
    r"\input{/etc/passwd}%$&#_{}^~"
    "\x00\x07\x1b[31m\r\nEvilTail"
)


def _hostile_citation_report() -> Report:
    return Report(
        id="hostile-report-1",
        title="Hostile Citation Test",
        query="security check",
        citations=[
            Citation(
                id="cit-hostile",
                authors=[HOSTILE_AUTHOR],
                title="Normal Paper Title",
                year=2024,
                journal="Journal of Tests",
                doi="10.1000/hostile",
            )
        ],
    )


def _output_generator(tmp_path: Path) -> ReportOutputGenerator:
    rsettings = ReportSettings(
        report_storage_path=str(tmp_path / "reports"),
        template_path="src/templates/reports",
        enable_pdf_generation=True,
        enable_latex_generation=True,
    )
    return ReportOutputGenerator(
        rsettings, ReportFormatConfig(rsettings), ReportTemplateConfig(rsettings)
    )


@pytest.mark.asyncio
async def test_10_hostile_record_inert_in_html(tmp_path: Path) -> None:
    """Test 10 (HTML): hostile Crossref author has HTML escaped and control chars stripped."""
    gen = _output_generator(tmp_path)
    report = _hostile_citation_report()
    for html in (
        (await gen.generate_html(report)).content,
        gen.generate_basic_html(report),
    ):
        assert isinstance(html, str)
        assert "<script>" not in html
        assert "&lt;script&gt;" in html
        for ctrl in ("\x00", "\x07", "\x1b"):
            assert ctrl not in html


@pytest.mark.asyncio
async def test_10_hostile_record_inert_in_markdown(tmp_path: Path) -> None:
    """Test 10 (Markdown): hostile author cannot inject links, raw HTML, or control chars."""
    gen = _output_generator(tmp_path)
    md = (await gen.generate_markdown(_hostile_citation_report())).content
    assert isinstance(md, str)
    assert "<script>" not in md
    for ctrl in ("\x00", "\x07", "\x1b"):
        assert ctrl not in md
    rendered_html = markdown_lib.markdown(md)
    assert "<script>" not in rendered_html
    assert 'href="https://evil.example"' not in rendered_html
    # Hostile newline must not break out of the single reference bullet.
    refs_section = md.split("## References\n\n", 1)[1]
    bullet_lines = [line for line in refs_section.splitlines() if line.strip()]
    assert len(bullet_lines) == 1
    assert bullet_lines[0].startswith("- ")


@pytest.mark.asyncio
async def test_10_hostile_record_inert_in_docx(tmp_path: Path) -> None:
    """Test 10 (DOCX): hostile control characters never crash python-docx or enter XML."""
    gen = _output_generator(tmp_path)
    output = await gen.generate_docx(_hostile_citation_report())
    assert isinstance(output.content, bytes)
    doc = DocxDocument(io.BytesIO(output.content))
    all_text = "\n".join(p.text for p in doc.paragraphs)
    assert "EvilTail" in all_text
    for ctrl in ("\x00", "\x07", "\x1b"):
        assert ctrl not in all_text


@pytest.mark.asyncio
async def test_10_hostile_record_inert_in_latex(tmp_path: Path) -> None:
    """Test 10 (LaTeX): hostile specials are escaped and control chars stripped."""
    gen = _output_generator(tmp_path)
    tex = (await gen.generate_latex(_hostile_citation_report())).content
    assert isinstance(tex, str)
    assert r"\input{" not in tex
    assert r"\textbackslash{}input" in tex
    for ctrl in ("\x00", "\x07", "\x1b"):
        assert ctrl not in tex


@pytest.mark.asyncio
async def test_10_hostile_record_inert_in_pdf(tmp_path: Path) -> None:
    """Test 10 (PDF): hostile author produces valid PDF with no control chars or raw HTML."""
    gen = _output_generator(tmp_path)
    output = await gen.generate_pdf(_hostile_citation_report())
    assert isinstance(output.content, bytes)
    assert output.content.startswith(b"%PDF")
    reader = PdfReader(io.BytesIO(output.content))
    pdf_text = "\n".join(page.extract_text() or "" for page in reader.pages)
    assert "<script>alert(1)</script>" in pdf_text
    for ctrl in ("\x00", "\x07", "\x1b"):
        assert ctrl not in pdf_text


def _patch_crossref_transport(monkeypatch: pytest.MonkeyPatch, handler: Any) -> None:
    """Stub httpx transport inside CitationTool below the real ToolBoundary."""
    original_init = CitationTool.__init__

    def _patched_init(self: CitationTool, config: dict[str, Any] | None = None) -> None:
        original_init(self, config)
        self.client = httpx.AsyncClient(
            transport=httpx.MockTransport(handler),
            follow_redirects=False,
        )

    monkeypatch.setattr(CitationTool, "__init__", _patched_init)


def _four_unbound_references() -> list[dict[str, Any]]:
    return [
        {
            "id": "supplied-0",
            "title": "Analytical Engine Notes",
            "authors": ["SuppliedWrongAuthor"],
            "year": 1901,
            "journal": "Supplied Wrong Journal",
            "doi": "10.1000/good",
        },
        {
            "id": "supplied-1",
            "title": "Book Without Any DOI",
            "authors": ["BookAuthor"],
            "year": 2015,
        },
        {
            "id": "supplied-2",
            "title": "Quantum Optics Monograph",
            "authors": ["MismatchTitleAuthor"],
            "year": 2020,
            "doi": "10.1000/wrong-title",
        },
        {
            "id": "supplied-3",
            "title": "Matching Title Wrong DOI",
            "authors": ["MismatchDoiAuthor"],
            "year": 2021,
            "doi": "10.1000/wrong-doi",
        },
    ]


def _four_ref_crossref_handler(request: httpx.Request) -> httpx.Response:
    doi = request.url.path.removeprefix("/works/")
    if doi == "10.1000/good":
        return httpx.Response(
            200,
            json={
                "message": {
                    "DOI": "10.1000/good",
                    "title": ["Analytical Engine Notes"],
                    "author": [{"family": "Lovelace", "given": "Ada"}],
                    "published-print": {"date-parts": [[2024]]},
                    "container-title": ["Annals of Computing"],
                }
            },
        )
    if doi == "10.1000/wrong-title":
        return httpx.Response(
            200,
            json={
                "message": {
                    "DOI": "10.1000/wrong-title",
                    "title": ["Medieval Agriculture in Northern Europe"],
                    "author": [{"family": "Other", "given": "O."}],
                    "published-print": {"date-parts": [[2019]]},
                }
            },
        )
    if doi == "10.1000/wrong-doi":
        return httpx.Response(
            200,
            json={
                "message": {
                    "DOI": "10.1000/completely-different",
                    "title": ["Matching Title Wrong DOI"],
                    "author": [{"family": "Other", "given": "O."}],
                    "published-print": {"date-parts": [[2021]]},
                }
            },
        )
    return httpx.Response(404, json={"message": "not found"})


def _assert_four_ref_outputs(
    *,
    html: str,
    md: str,
    gaps: list[dict[str, Any]],
) -> None:
    for rendered in (html, md):
        assert "Lovelace, Ada" in rendered
        assert "2024" in rendered
        assert "Annals of Computing" in rendered
        assert "SuppliedWrongAuthor" not in rendered
        assert "1901" not in rendered
        assert "Supplied Wrong Journal" not in rendered
        assert "Book Without Any DOI" not in rendered
        assert "BookAuthor" not in rendered
        assert "MismatchTitleAuthor" not in rendered
        assert "MismatchDoiAuthor" not in rendered
        assert "3 references not shown" in rendered

    assert [(g["position"], g["reason"]) for g in gaps] == [
        (1, "no_doi"),
        (2, "title_mismatch"),
        (3, "doi_mismatch"),
    ]
    serialized_gaps = json.dumps(gaps)
    for forbidden in (
        "Book Without Any DOI",
        "BookAuthor",
        "Quantum Optics Monograph",
        "MismatchTitleAuthor",
        "Matching Title Wrong DOI",
        "MismatchDoiAuthor",
    ):
        assert forbidden not in serialized_gaps


@pytest.mark.asyncio
async def test_11_no_run_id_confirmed_and_rebuilt_all_entry_points(
    run_db: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test 11 (RED on main): no-run-id reports confirm via Crossref across route, generator, and project."""
    _patch_crossref_transport(monkeypatch, _four_ref_crossref_handler)
    report_settings = ReportSettings(
        report_storage_path=str(tmp_path / "reports"),
        template_path="src/templates/reports",
    )
    monkeypatch.setattr(routes, "create_report_settings", lambda: report_settings)
    monkeypatch.setattr(routes, "get_session_factory", lambda: run_db)

    org_id, user_id = uuid4(), uuid4()

    # (a) Route background job with user-supplied workflow_data
    req = CreateReportRequest(
        title="Unbound Supplied Report",
        query="computing history",
        formats=["html", "markdown"],
        workflow_data={"aggregated_results": {"citations": _four_unbound_references()}},
    )
    async with run_db() as session:
        tasks = BackgroundTasks()
        pending = await routes.generate_report(
            req, tasks, session, TenantContext(str(user_id), str(org_id))
        )
        await session.commit()
    for task in tasks.tasks:
        await task.func(*task.args, **task.kwargs)
    async with run_db() as session:
        stored = await ReportRepository(session).get_report_with_formats(
            pending.id, organization_id=org_id, user_id=user_id
        )
    assert stored is not None
    route_resp = ReportResponse.from_db_report(stored)
    route_dir = tmp_path / "reports" / str(pending.id)
    _assert_four_ref_outputs(
        html=(route_dir / "report.html").read_text(encoding="utf-8"),
        md=(route_dir / "report.md").read_text(encoding="utf-8"),
        gaps=route_resp.citation_gaps,
    )

    # (b) Direct ReportGenerator.generate_report entry point
    gen_settings = ReportSettings(
        report_storage_path=str(tmp_path / "direct_reports"),
        template_path="src/templates/reports",
    )
    generator = ReportGenerator(gen_settings)
    gen_req = ReportGenerationRequest(
        workflow_data={
            "title": "Direct Entry Report",
            "query": "computing history",
            "aggregated_results": {"citations": _four_unbound_references()},
        },
        configuration=ReportConfiguration(),
        formats=[OutputFormat.HTML, OutputFormat.MARKDOWN, OutputFormat.JSON],
        save_to_storage=True,
    )
    gen_resp = await generator.generate_report(gen_req)
    assert gen_resp.status == "completed"
    direct_dir = tmp_path / "direct_reports" / gen_resp.report_id
    report_json = json.loads((direct_dir / "report.json").read_text(encoding="utf-8"))
    _assert_four_ref_outputs(
        html=(direct_dir / "report.html").read_text(encoding="utf-8"),
        md=(direct_dir / "report.md").read_text(encoding="utf-8"),
        gaps=report_json["metadata"]["citation_gaps"],
    )

    # (c) Route background job with references stored on a ResearchProject
    project_id = uuid4()
    async with run_db() as session:
        session.add(
            ResearchProject(
                id=project_id,
                title="Stored Project Report",
                query="computing history",
                user_id=user_id,
                organization_id=org_id,
                status=ProjectStatus.COMPLETED,
                domains=["CS"],
            )
        )
        for idx, ref in enumerate(_four_unbound_references()):
            session.add(
                ResearchResult(
                    project_id=project_id,
                    result_type="citation",
                    content=ref,
                    created_at=NOW + timedelta(seconds=idx),
                )
            )
        await session.commit()

    proj_req = CreateReportRequest(
        title="Stored Project Report",
        query="computing history",
        project_id=project_id,
        formats=["html", "markdown"],
    )
    async with run_db() as session:
        tasks = BackgroundTasks()
        proj_pending = await routes.generate_report(
            proj_req, tasks, session, TenantContext(str(user_id), str(org_id))
        )
        await session.commit()
    for task in tasks.tasks:
        await task.func(*task.args, **task.kwargs)
    async with run_db() as session:
        proj_stored = await ReportRepository(session).get_report_with_formats(
            proj_pending.id, organization_id=org_id, user_id=user_id
        )
    assert proj_stored is not None
    proj_resp = ReportResponse.from_db_report(proj_stored)
    proj_dir = tmp_path / "reports" / str(proj_pending.id)
    _assert_four_ref_outputs(
        html=(proj_dir / "report.html").read_text(encoding="utf-8"),
        md=(proj_dir / "report.md").read_text(encoding="utf-8"),
        gaps=proj_resp.citation_gaps,
    )


@pytest.mark.asyncio
async def test_12_no_run_id_failure_and_cap_below_real_boundary(
    run_db: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test 12: 404 -> not_found, unreachable -> lookup_failed, cap counts failures, no evidence written."""
    monkeypatch.setattr(app_settings, "DOI_LOOKUPS_PER_RUN", 2)
    transport_hosts: list[str] = []
    transport_paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        transport_hosts.append(request.url.host or "")
        transport_paths.append(request.url.path)
        doi = request.url.path.removeprefix("/works/")
        if doi == "10.1000/missing-404":
            return httpx.Response(404, json={"message": "not found"})
        if doi == "10.1000/unreachable":
            raise httpx.ConnectError("connection refused")
        return httpx.Response(
            200,
            json={
                "message": {
                    "DOI": doi,
                    "title": ["Should Not Be Reached"],
                    "author": [{"family": "Never", "given": "N."}],
                    "published-print": {"date-parts": [[2024]]},
                }
            },
        )

    _patch_crossref_transport(monkeypatch, handler)
    report_settings = ReportSettings(
        report_storage_path=str(tmp_path / "reports"),
        template_path="src/templates/reports",
    )
    monkeypatch.setattr(routes, "create_report_settings", lambda: report_settings)
    monkeypatch.setattr(routes, "get_session_factory", lambda: run_db)

    org_id, user_id = uuid4(), uuid4()
    req = CreateReportRequest(
        title="Cap and Failure Report",
        query="resilience",
        formats=["html", "markdown"],
        workflow_data={
            "aggregated_results": {
                "citations": [
                    {"title": "Missing", "doi": "10.1000/missing-404"},
                    {"title": "Unreachable", "doi": "10.1000/unreachable"},
                    {"title": "Capped Three", "doi": "10.1000/capped-3"},
                    {"title": "Capped Four", "doi": "10.1000/capped-4"},
                ]
            }
        },
    )
    async with run_db() as session:
        tasks = BackgroundTasks()
        pending = await routes.generate_report(
            req, tasks, session, TenantContext(str(user_id), str(org_id))
        )
        await session.commit()
    for task in tasks.tasks:
        await task.func(*task.args, **task.kwargs)
    async with run_db() as session:
        stored = await ReportRepository(session).get_report_with_formats(
            pending.id, organization_id=org_id, user_id=user_id
        )
        ev_rows = (await session.execute(select(AgentEvidence))).scalars().all()
    assert stored is not None
    resp = ReportResponse.from_db_report(stored)
    assert resp.generation_status == "completed"
    assert [(g["position"], g["reason"]) for g in resp.citation_gaps] == [
        (0, "not_found"),
        (1, "lookup_failed"),
        (2, "skipped_cap"),
        (3, "skipped_cap"),
    ]
    assert len(transport_paths) == 2
    assert all(host == "api.crossref.org" for host in transport_hosts)
    assert ev_rows == []
    report_dir = tmp_path / "reports" / str(pending.id)
    assert "4 references not shown" in (report_dir / "report.html").read_text()
    assert "4 references not shown" in (report_dir / "report.md").read_text()


@pytest.mark.asyncio
async def test_13_no_run_id_hostile_supplied_citation_never_reaches_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test 13: hostile markup in supplied title/authors never appears in output or gaps."""

    def handler(request: httpx.Request) -> httpx.Response:
        doi = request.url.path.removeprefix("/works/")
        if doi == "10.1000/clean":
            return httpx.Response(
                200,
                json={
                    "message": {
                        "DOI": "10.1000/clean",
                        "title": ["Clean Crossref Paper Title"],
                        "author": [{"family": "CleanAuthor", "given": "C."}],
                        "published-print": {"date-parts": [[2024]]},
                        "container-title": ["Clean Journal"],
                    }
                },
            )
        return httpx.Response(404, json={"message": "not found"})

    _patch_crossref_transport(monkeypatch, handler)
    gen_settings = ReportSettings(
        report_storage_path=str(tmp_path / "hostile_supplied"),
        template_path="src/templates/reports",
    )
    generator = ReportGenerator(gen_settings)
    req = ReportGenerationRequest(
        workflow_data={
            "title": "Hostile Supplied Citations",
            "query": "sanitization",
            "aggregated_results": {
                "citations": [
                    {
                        "title": "Clean Crossref Paper Title",
                        "authors": [
                            "<script>supplied_evil()</script>[x](https://bad.invalid)"
                        ],
                        "year": 1999,
                        "doi": "10.1000/clean",
                    },
                    {
                        "title": "<img src=x onerror=alert(9)>Unconfirmed Hostile",
                        "authors": ["<b>EvilUnconfirmed</b>"],
                        "doi": "10.1000/not-found",
                    },
                ]
            },
        },
        configuration=ReportConfiguration(),
        formats=[OutputFormat.HTML, OutputFormat.MARKDOWN, OutputFormat.JSON],
        save_to_storage=True,
    )
    resp = await generator.generate_report(req)
    assert resp.status == "completed"
    out_dir = tmp_path / "hostile_supplied" / resp.report_id
    html = (out_dir / "report.html").read_text(encoding="utf-8")
    md = (out_dir / "report.md").read_text(encoding="utf-8")
    report_json_text = (out_dir / "report.json").read_text(encoding="utf-8")
    for text in (html, md, report_json_text):
        assert "supplied_evil" not in text
        assert "bad.invalid" not in text
        assert "onerror=alert(9)" not in text
        assert "EvilUnconfirmed" not in text
    assert "CleanAuthor, C." in html
    assert "CleanAuthor, C." in md
    assert "1 reference not shown" in html
    assert "1 reference not shown" in md


@pytest.mark.asyncio
async def test_direct_report_generator_refuses_unbound_run_id_with_supplied_citations(
    tmp_path: Path,
) -> None:
    """Direct ReportGenerator.generate_report with run_id must not print unconfirmed references."""
    gen_settings = ReportSettings(
        report_storage_path=str(tmp_path / "direct_run_id"),
        template_path="src/templates/reports",
    )
    generator = ReportGenerator(gen_settings)
    req = ReportGenerationRequest(
        run_id="nonexistent-run-id",
        workflow_data={
            "title": "Direct Run ID Report",
            "query": "citation safety",
            "aggregated_results": {
                "citations": [
                    {
                        "title": "Unconfirmed Supplied Book Without DOI",
                        "authors": ["UnconfirmedAuthor"],
                        "year": 2021,
                    }
                ]
            },
        },
        configuration=ReportConfiguration(),
        formats=[OutputFormat.HTML, OutputFormat.MARKDOWN],
        save_to_storage=True,
    )

    resp = await generator.generate_report(req)

    assert resp.status == "failed"
    assert resp.formats_generated == []
    assert any("run" in err.lower() for err in resp.errors)
    assert not (tmp_path / "direct_run_id" / resp.report_id).exists()
    with pytest.raises(ReportGenerationError, match="run"):
        await generator._extract_input_data(req)


@pytest.mark.asyncio
async def test_run_bound_process_citations_dedups_and_preserves_source_without_duplicate_doi(
    tmp_path: Path,
) -> None:
    """Run-bound references deduplicate identical refs, preserve source_uri, and never duplicate DOIs."""
    gen_settings = ReportSettings(
        report_storage_path=str(tmp_path / "dedup_refs"),
        template_path="src/templates/reports",
    )
    generator = ReportGenerator(gen_settings)
    report = Report(
        id="dedup-report",
        title="Dedup Report",
        query="surface codes",
        abstract=None,
        executive_summary=None,
    )
    bound_entry = {
        "citation_id": "cit-1",
        "evidence_id": "ev-1",
        "authors": ["FixtureAuthor"],
        "year": "2020",
        "doi": "10.1000/from-fixture",
        "in_text": "(FixtureAuthor, 2020) https://doi.org/10.1000/from-fixture",
        "source_uri": "https://example.org/paper",
    }
    same_doi_source_entry = {
        "citation_id": "cit-2",
        "evidence_id": "ev-2",
        "authors": ["SecondAuthor"],
        "year": "2021",
        "doi": "10.1000/only-doi",
        "in_text": "(SecondAuthor, 2021) https://doi.org/10.1000/only-doi",
        "source_uri": "https://doi.org/10.1000/only-doi",
    }
    no_doi_entry = {
        "citation_id": "cit-3",
        "evidence_id": "ev-3",
        "authors": ["ThirdAuthor"],
        "year": "2022",
        "doi": None,
        "in_text": "(ThirdAuthor, 2022)",
        "source_uri": "https://example.org/preprint",
    }
    await generator._process_citations(
        report,
        {
            "citation_binding": "run_bound",
            "bound_citations": [
                bound_entry,
                {**bound_entry, "citation_id": "cit-1-dup"},
                same_doi_source_entry,
                no_doi_entry,
            ],
        },
    )

    assert len(report.citations) == 3
    assert report.citations[0].rendered == (
        "(FixtureAuthor, 2020) https://doi.org/10.1000/from-fixture "
        "https://example.org/paper"
    )
    assert report.citations[1].rendered == (
        "(SecondAuthor, 2021) https://doi.org/10.1000/only-doi"
    )
    assert report.citations[2].rendered == (
        "(ThirdAuthor, 2022) https://example.org/preprint"
    )
