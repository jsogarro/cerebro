"""Unit tests for L4 citation graph ingestion, DOI validation, provenance, and preprint relations."""

from __future__ import annotations

import json
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import httpx
import pytest
import pytest_asyncio
from sqlalchemy import event, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from src.agents.integrations.mcp_integration import MCPIntegration
from src.agents.integrations.mcp_tool_specs import (
    TOOL_RESOLVE_DOI,
    ResearchToolSet,
)
from src.agents.tools.durable_audit import SessionToolAuditStore
from src.agents.tools.mediation import ToolCallIdentity, build_tool_boundary
from src.core.acquisition.citation_edges import (
    CitationIngestionOptions,
    CitationIngestionSummary,
    ingest_crossref_evidence_citations,
)
from src.core.acquisition.doi import is_valid_citation_doi, normalize_citation_doi
from src.core.acquisition.search_evidence import SearchEvidenceRecorder
from src.core.acquisition.search_result import canonical_doi
from src.core.acquisition.service import SourceAcquisitionService
from src.core.acquisition.snapshots import FilesystemSnapshotStore
from src.core.acquisition.sources import SourceType
from src.core.capabilities.issuer import PlanCapabilityIssuer
from src.core.contracts import (
    ExecutionBudget,
    ToolInvocation,
    ToolInvocationStatus,
    TrustClassification,
    WorkerAssignment,
)
from src.core.contracts.capabilities import (
    CapabilityDecision,
    CapabilityDecisionEffect,
)
from src.core.contracts.redaction import snapshot_digest
from src.core.tools.outbound import CROSSREF_HOST
from src.core.tools.secrets import NullSecretProvider
from src.mcp.tools.citation_tool import MAX_CROSSREF_REFERENCE_DOIS, CitationTool
from src.models.db.base import Base
from src.models.db.evidence import AgentEvidence
from src.models.db.work import (
    Work,
    WorkCitation,
    WorkIdentifier,
    WorkRelation,
)
from src.repositories.artifact_repository import ArtifactRepository
from src.repositories.capability_repository import CapabilityRepository
from src.repositories.evidence_repository import EvidenceRepository
from src.repositories.tool_invocation_repository import ToolInvocationRepository
from src.repositories.work_repository import WorkRepository
from tests.integration.wave4_helpers import seed_run_task_attempt

FIXTURE_PATH = (
    Path(__file__).resolve().parents[3] / "fixtures" / "crossref_work_response.json"
)
ORG_ID = uuid.UUID("00000000-0000-0000-0000-0000000000a4")
NOW = datetime(2026, 12, 25, 12, 0, tzinfo=UTC)


def _crossref_fixture() -> dict[str, Any]:
    return json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))


def _crossref_tool(handler: Any) -> CitationTool:
    tool = CitationTool()
    tool.client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        follow_redirects=False,
    )
    return tool


def _grants(run_id: str, task_id: str) -> Any:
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
        objective="Resolve DOIs",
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


@pytest_asyncio.fixture
async def session_factory() -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")

    @event.listens_for(engine.sync_engine, "connect")
    def _enable_sqlite_fks(dbapi_conn: Any, _record: Any) -> None:
        cursor = dbapi_conn.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    try:
        yield factory
    finally:
        await engine.dispose()


async def _seed_run_chain(
    factory: async_sessionmaker[AsyncSession],
    *,
    run_id: str,
    task_id: str,
    attempt_id: str,
    org_id: uuid.UUID = ORG_ID,
) -> Any:
    grants = _grants(run_id, task_id)
    async with factory() as session:
        await seed_run_task_attempt(
            session,
            organization_id=org_id,
            run_id=run_id,
            task_id=task_id,
            attempt_id=attempt_id,
        )
        cap_repo = CapabilityRepository(session)
        for grant in grants:
            await cap_repo.create_grant(grant, organization_id=org_id)
        await session.commit()
    return grants


async def _record_direct_crossref_evidence(
    factory: async_sessionmaker[AsyncSession],
    store: FilesystemSnapshotStore,
    *,
    run_id: str,
    task_id: str,
    attempt_id: str,
    record: dict[str, Any],
    source_uri: str = "https://doi.org/10.1038/s41586-024-07146-0",
    org_id: uuid.UUID = ORG_ID,
) -> str:
    grants = await _seed_run_chain(
        factory, run_id=run_id, task_id=task_id, attempt_id=attempt_id, org_id=org_id
    )
    inv_id = f"inv-{uuid.uuid4().hex[:12]}"
    content = json.dumps(
        record, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    invocation = ToolInvocation(
        tool_invocation_id=inv_id,
        run_id=run_id,
        task_id=task_id,
        attempt_id=attempt_id,
        tool_name=TOOL_RESOLVE_DOI,
        tool_version="1.0.0",
        capability_scope=grants[0].capability_scope,
        idempotency_key=f"idem-{inv_id}",
        status=ToolInvocationStatus.SUCCEEDED,
        input={"doi": str(record.get("requested_doi") or "10.1038/s41586-024-07146-0")},
        input_trust=TrustClassification.EXTERNAL_UNTRUSTED,
        output={"resolved": True, "reason": None, "record": record},
        output_trust=TrustClassification.EXTERNAL_UNTRUSTED,
        requested_at=NOW,
        completed_at=NOW,
    )
    decision = CapabilityDecision(
        effect=CapabilityDecisionEffect.ALLOW,
        grant_id=grants[0].grant_id,
        request_fingerprint=snapshot_digest(b"fp"),
        decided_at=NOW,
    )
    async with factory() as session:
        await ToolInvocationRepository(session).create_tool_invocation(
            invocation,
            organization_id=org_id,
            capability_decision=decision,
        )
        svc = SourceAcquisitionService(
            boundary=None,
            store=store,
            artifacts=ArtifactRepository(session),
            evidence=EvidenceRepository(session),
            secret_provider=NullSecretProvider(),
            clock=lambda: NOW,
        )
        ev = await svc.record_retrieved_source(
            invocation=invocation,
            organization_id=str(org_id),
            source_uri=source_uri,
            source_type=SourceType.API_RESPONSE,
            content=content,
            media_type="application/json",
        )
        await session.commit()
    assert ev is not None
    return ev.evidence_id


class TestPartACitationEdges:
    """Tests 0-6 from L4-citation-graph.md."""

    @pytest.mark.asyncio
    async def test_0_edges_from_recorded_crossref_response(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        tmp_path: Path,
    ) -> None:
        """Test 0: 12 references (9 DOIs, 3 unstructured) -> 9 stored reference_dois, 9 edges naming evidence row, 3 unresolved counted."""
        payload = _crossref_fixture()
        run_id, task_id, attempt_id = "run-l4-0", "task-l4-0", "att-l4-0"
        grants = await _seed_run_chain(
            session_factory, run_id=run_id, task_id=task_id, attempt_id=attempt_id
        )
        store = FilesystemSnapshotStore(root=tmp_path / "snapshots")
        audit_store = SessionToolAuditStore(session_factory)
        recorder = SearchEvidenceRecorder(
            session_factory=session_factory, store=store, clock=lambda: NOW
        )

        def handler(_req: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json=payload)

        boundary = build_tool_boundary(audit_store=audit_store)
        integration = MCPIntegration(
            mcp_client=ResearchToolSet(citation=_crossref_tool(handler)),
            enable_fallback=False,
            identity=ToolCallIdentity(run_id, task_id, attempt_id, str(ORG_ID)),
            grants=grants,
            boundary=boundary,
            source_recorder=recorder,
        )
        result = await integration.resolve_doi("10.1038/s41586-024-07146-0")

        assert result["resolved"] is True
        evidence_id = result["evidence_id"]
        assert isinstance(evidence_id, str) and evidence_id

        # Stored canonical JSON record has 9 reference_dois and counts 3 without DOI.
        async with session_factory() as session:
            ev_row = await EvidenceRepository(session).get_evidence(
                evidence_id, organization_id=ORG_ID
            )
            assert ev_row is not None
            assert ev_row.run_id == run_id
            art_row = await ArtifactRepository(session).get_artifact(
                ev_row.snapshot_artifact_id, organization_id=ORG_ID
            )
            assert art_row is not None
            stored_record = json.loads(store.get(art_row.storage_uri).decode("utf-8"))
            assert len(stored_record["reference_dois"]) == 9
            assert stored_record["references_without_doi"] == 3

            edges = list(
                (
                    await session.execute(
                        select(WorkCitation).where(
                            WorkCitation.organization_id == ORG_ID
                        )
                    )
                )
                .scalars()
                .all()
            )
            assert len(edges) == 9
            assert all(edge.source == "crossref" for edge in edges)
            assert all(edge.source_evidence_id == evidence_id for edge in edges)

            # Verify citing work matches the Crossref DOI and every edge points to a distinct cited work.
            citing_ident = (
                await session.execute(
                    select(WorkIdentifier).where(
                        WorkIdentifier.organization_id == ORG_ID,
                        WorkIdentifier.scheme == "doi",
                        WorkIdentifier.value == "10.1038/s41586-024-07146-0",
                    )
                )
            ).scalar_one()
            assert {edge.citing_work_id for edge in edges} == {citing_ident.work_id}
            assert len({edge.cited_work_id for edge in edges}) == 9

            # Re-running ingestion directly reports the 3 unresolved references and 0 new edges.
            summary = await ingest_crossref_evidence_citations(
                session,
                store=store,
                evidence_id=evidence_id,
                organization_id=ORG_ID,
                options=CitationIngestionOptions(clock=lambda: NOW),
            )
            assert isinstance(summary, CitationIngestionSummary)
            assert summary.edges_inserted == 0
            assert summary.edges_existing == 9
            assert summary.unresolved_without_doi == 3

    @pytest.mark.asyncio
    async def test_0_mutation_f_reads_recorded_snapshot_not_live_response(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        tmp_path: Path,
    ) -> None:
        """Mutation (f): ingestion reads only the recorded evidence row; a missing evidence row writes zero edges."""
        store = FilesystemSnapshotStore(root=tmp_path / "snapshots")
        async with session_factory() as session:
            summary = await ingest_crossref_evidence_citations(
                session,
                store=store,
                evidence_id="ev-does-not-exist",
                organization_id=ORG_ID,
                options=CitationIngestionOptions(clock=lambda: NOW),
            )
            assert summary.edges_inserted == 0
            edges = (await session.execute(select(WorkCitation))).scalars().all()
            assert edges == []

    @pytest.mark.asyncio
    async def test_1_idempotent_double_ingestion(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        tmp_path: Path,
    ) -> None:
        """Test 1: ingesting the same recorded Crossref record twice adds nothing."""
        store = FilesystemSnapshotStore(root=tmp_path / "snapshots")
        ev_id = await _record_direct_crossref_evidence(
            session_factory,
            store,
            run_id="run-l4-1",
            task_id="task-l4-1",
            attempt_id="att-l4-1",
            record={
                "crossref_doi": "10.1000/citing-paper",
                "requested_doi": "10.1000/citing-paper",
                "title": "Citing Paper",
                "reference_dois": ["10.1000/cited-1", "10.1000/cited-2"],
                "references_without_doi": 0,
                "is_preprint_of": ["10.1000/published-1"],
            },
        )
        async with session_factory() as session:
            first = await ingest_crossref_evidence_citations(
                session,
                store=store,
                evidence_id=ev_id,
                organization_id=ORG_ID,
                options=CitationIngestionOptions(clock=lambda: NOW),
            )
            await session.commit()
            second = await ingest_crossref_evidence_citations(
                session,
                store=store,
                evidence_id=ev_id,
                organization_id=ORG_ID,
                options=CitationIngestionOptions(clock=lambda: NOW),
            )
            await session.commit()

            assert first.edges_inserted == 2
            assert first.relations_inserted == 1
            assert second.edges_inserted == 0
            assert second.edges_existing == 2
            assert second.relations_inserted == 0
            assert second.relations_existing == 1

            edge_count = len(
                (await session.execute(select(WorkCitation))).scalars().all()
            )
            rel_count = len(
                (await session.execute(select(WorkRelation))).scalars().all()
            )
            assert edge_count == 2
            assert rel_count == 1

    @pytest.mark.asyncio
    async def test_2_no_self_edge_and_no_title_matching(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        tmp_path: Path,
    ) -> None:
        """Test 2 & Mutation (a): self-DOI reference dropped; unstructured-only reference never matches by title."""
        store = FilesystemSnapshotStore(root=tmp_path / "snapshots")
        # Seed an existing work with a known title in another snapshot so any title-matching bug would link it.
        async with session_factory() as session:
            await WorkRepository(session, clock=lambda: NOW).resolve_work(
                record={
                    "doi": "10.1000/existing-paper",
                    "title": "Exact Known Title",
                    "provider": "pubmed",
                },
                organization_id=ORG_ID,
                content_sha256=snapshot_digest(b"existing-paper"),
            )
            await session.commit()

        ev_id = await _record_direct_crossref_evidence(
            session_factory,
            store,
            run_id="run-l4-2",
            task_id="task-l4-2",
            attempt_id="att-l4-2",
            record={
                "crossref_doi": "10.1000/Self-Paper",
                "requested_doi": "10.1000/self-paper",
                "title": "Self Paper",
                "reference_dois": ["10.1000/self-paper", "10.1000/SELF-PAPER"],
                "references_without_doi": 1,
                "unstructured_references": ["Exact Known Title"],
            },
        )
        async with session_factory() as session:
            summary = await ingest_crossref_evidence_citations(
                session,
                store=store,
                evidence_id=ev_id,
                organization_id=ORG_ID,
                options=CitationIngestionOptions(clock=lambda: NOW),
            )
            await session.commit()
            assert summary.edges_inserted == 0
            assert summary.self_edges_dropped == 2
            assert summary.unresolved_without_doi == 1
            edges = (await session.execute(select(WorkCitation))).scalars().all()
            assert edges == []

    @pytest.mark.asyncio
    async def test_3_provenance_links_edge_to_existing_run_evidence(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        tmp_path: Path,
    ) -> None:
        """Test 3: every edge names an existing AgentEvidence row of the run that fetched the record."""
        run_id, task_id, attempt_id = "run-l4-3", "task-l4-3", "att-l4-3"
        grants = await _seed_run_chain(
            session_factory, run_id=run_id, task_id=task_id, attempt_id=attempt_id
        )
        store = FilesystemSnapshotStore(root=tmp_path / "snapshots")
        audit_store = SessionToolAuditStore(session_factory)
        recorder = SearchEvidenceRecorder(
            session_factory=session_factory, store=store, clock=lambda: NOW
        )

        def handler(_req: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "message": {
                        "DOI": "10.1000/prov-citing",
                        "title": ["Provenance Citing"],
                        "reference": [{"DOI": "10.1000/prov-cited"}],
                    }
                },
            )

        integration = MCPIntegration(
            mcp_client=ResearchToolSet(citation=_crossref_tool(handler)),
            enable_fallback=False,
            identity=ToolCallIdentity(run_id, task_id, attempt_id, str(ORG_ID)),
            grants=grants,
            boundary=build_tool_boundary(audit_store=audit_store),
            source_recorder=recorder,
        )
        res = await integration.resolve_doi("10.1000/prov-citing")
        assert res["evidence_id"] is not None

        async with session_factory() as session:
            edge = (await session.execute(select(WorkCitation))).scalar_one()
            ev = (
                await session.execute(
                    select(AgentEvidence).where(
                        AgentEvidence.evidence_id == edge.source_evidence_id
                    )
                )
            ).scalar_one()
            assert ev.run_id == run_id
            assert ev.source_type == SourceType.API_RESPONSE.value

    @pytest.mark.asyncio
    async def test_4_preprint_relation_keeps_both_works_unmerged(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        tmp_path: Path,
    ) -> None:
        """Test 4 & Mutation (b): one work_relations row for is_preprint_of; both works remain distinct."""
        store = FilesystemSnapshotStore(root=tmp_path / "snapshots")
        ev_id = await _record_direct_crossref_evidence(
            session_factory,
            store,
            run_id="run-l4-4",
            task_id="task-l4-4",
            attempt_id="att-l4-4",
            record={
                "crossref_doi": "10.1101/2024.01.01.574001",
                "requested_doi": "10.1101/2024.01.01.574001",
                "title": "Preprint Study",
                "reference_dois": [],
                "is_preprint_of": ["10.1038/s41586-024-00001-1"],
            },
        )
        async with session_factory() as session:
            summary = await ingest_crossref_evidence_citations(
                session,
                store=store,
                evidence_id=ev_id,
                organization_id=ORG_ID,
                options=CitationIngestionOptions(clock=lambda: NOW),
            )
            await session.commit()
            assert summary.relations_inserted == 1

            rels = list((await session.execute(select(WorkRelation))).scalars().all())
            assert len(rels) == 1
            rel = rels[0]
            assert rel.relation == "is_preprint_of"
            assert rel.source_evidence_id == ev_id
            assert rel.work_id != rel.related_work_id

            works = list((await session.execute(select(Work))).scalars().all())
            assert {w.id for w in works} == {rel.work_id, rel.related_work_id}

    @pytest.mark.asyncio
    async def test_5_bound_2000_references_ingests_500_counts_1500(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        tmp_path: Path,
    ) -> None:
        """Test 5 & Mutation (c): a record with 2,000 references writes 500 edges and counts 1,500."""
        run_id, task_id, attempt_id = "run-l4-5", "task-l4-5", "att-l4-5"
        grants = await _seed_run_chain(
            session_factory, run_id=run_id, task_id=task_id, attempt_id=attempt_id
        )
        store = FilesystemSnapshotStore(root=tmp_path / "snapshots")
        audit_store = SessionToolAuditStore(session_factory)
        recorder = SearchEvidenceRecorder(
            session_factory=session_factory, store=store, clock=lambda: NOW
        )

        refs = [{"DOI": f"10.1000/bound-{i:04d}"} for i in range(2000)]

        def handler(_req: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "message": {
                        "DOI": "10.1000/huge-review",
                        "title": ["Huge Review"],
                        "reference": refs,
                    }
                },
            )

        integration = MCPIntegration(
            mcp_client=ResearchToolSet(citation=_crossref_tool(handler)),
            enable_fallback=False,
            identity=ToolCallIdentity(run_id, task_id, attempt_id, str(ORG_ID)),
            grants=grants,
            boundary=build_tool_boundary(audit_store=audit_store),
            source_recorder=recorder,
        )
        res = await integration.resolve_doi("10.1000/huge-review")
        evidence_id = res["evidence_id"]
        assert evidence_id is not None
        assert len(res["record"]["reference_dois"]) == MAX_CROSSREF_REFERENCE_DOIS
        assert res["record"]["references_dropped_over_limit"] == 1500

        async with session_factory() as session:
            edges = list((await session.execute(select(WorkCitation))).scalars().all())
            assert len(edges) == 500
            summary = await ingest_crossref_evidence_citations(
                session,
                store=store,
                evidence_id=evidence_id,
                organization_id=ORG_ID,
                options=CitationIngestionOptions(clock=lambda: NOW),
            )
            assert summary.edges_existing == 500
            assert summary.dropped_over_limit == 1500

        # Direct recorded snapshot containing 2,000 raw reference_dois is also bounded to 500.
        ev_direct = await _record_direct_crossref_evidence(
            session_factory,
            store,
            run_id="run-l4-5b",
            task_id="task-l4-5b",
            attempt_id="att-l4-5b",
            record={
                "crossref_doi": "10.1000/direct-huge",
                "requested_doi": "10.1000/direct-huge",
                "title": "Direct Huge",
                "reference_dois": [f"10.2000/ref-{i:04d}" for i in range(2000)],
            },
        )
        async with session_factory() as session:
            direct_summary = await ingest_crossref_evidence_citations(
                session,
                store=store,
                evidence_id=ev_direct,
                organization_id=ORG_ID,
                options=CitationIngestionOptions(clock=lambda: NOW),
            )
            await session.commit()
            assert direct_summary.edges_inserted == 500
            assert direct_summary.dropped_over_limit == 1500

    @pytest.mark.asyncio
    async def test_6_hostile_record_rejected_while_canonical_doi_accepts_markup(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        tmp_path: Path,
    ) -> None:
        """Test 6 & Mutation (e): hostile DOIs rejected and counted; canonical_doi alone would accept markup."""
        markup_doi = "10.1234/<script>alert(1)</script>"
        # Prove canonical_doi alone would have accepted the markup case.
        assert canonical_doi(markup_doi) is not None
        assert not is_valid_citation_doi(markup_doi)
        assert normalize_citation_doi(markup_doi) is None

        hostile_dois = [
            "10.1234/ctrl\x07char",
            markup_doi,
            '10.1234/quote"here',
            "10.1234/single'quote",
            "10.1234/back`tick",
            "10.1234/non-ascii-é",
            "10.1234/" + "a" * 5000,
            "10.1234/../traversal",
        ]
        for bad in hostile_dois:
            assert not is_valid_citation_doi(bad), (
                f"expected hostile DOI rejected: {bad!r}"
            )

        store = FilesystemSnapshotStore(root=tmp_path / "snapshots")
        ev_id = await _record_direct_crossref_evidence(
            session_factory,
            store,
            run_id="run-l4-6",
            task_id="task-l4-6",
            attempt_id="att-l4-6",
            record={
                "crossref_doi": "10.1000/hostile-citing",
                "requested_doi": "10.1000/hostile-citing",
                "title": "Hostile Citing",
                "reference_dois": [*hostile_dois, "10.1000/clean-ref"],
                "is_preprint_of": [markup_doi],
            },
        )
        async with session_factory() as session:
            summary = await ingest_crossref_evidence_citations(
                session,
                store=store,
                evidence_id=ev_id,
                organization_id=ORG_ID,
                options=CitationIngestionOptions(clock=lambda: NOW),
            )
            await session.commit()
            assert summary.edges_inserted == 1
            assert summary.relations_inserted == 0
            assert summary.invalid_doi == len(hostile_dois) + 1

            edges = list((await session.execute(select(WorkCitation))).scalars().all())
            assert len(edges) == 1
            rels = list((await session.execute(select(WorkRelation))).scalars().all())
            assert rels == []

    @pytest.mark.asyncio
    async def test_cross_tenant_evidence_fk_rejected_on_citations_and_relations(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        tmp_path: Path,
    ) -> None:
        """Both edge tables reject source_evidence_id owned by another organization."""
        from sqlalchemy.exc import IntegrityError

        org_b = uuid.UUID("00000000-0000-0000-0000-0000000000b4")
        store = FilesystemSnapshotStore(root=tmp_path / "snapshots")
        org_b_ev_id = await _record_direct_crossref_evidence(
            session_factory,
            store,
            run_id="run-l4-xtenant-b",
            task_id="task-l4-xtenant-b",
            attempt_id="att-l4-xtenant-b",
            record={"crossref_doi": "10.1000/org-b-paper", "title": "Org B"},
            org_id=org_b,
        )

        async with session_factory() as session:
            w1 = Work(id=uuid.uuid4(), organization_id=ORG_ID, created_at=NOW)
            w2 = Work(id=uuid.uuid4(), organization_id=ORG_ID, created_at=NOW)
            session.add_all([w1, w2])
            await session.flush()

            with pytest.raises(IntegrityError):
                async with session.begin_nested():
                    session.add(
                        WorkCitation(
                            organization_id=ORG_ID,
                            citing_work_id=w1.id,
                            cited_work_id=w2.id,
                            source="crossref",
                            source_evidence_id=org_b_ev_id,
                            recorded_at=NOW,
                        )
                    )
                    await session.flush()

            with pytest.raises(IntegrityError):
                async with session.begin_nested():
                    session.add(
                        WorkRelation(
                            organization_id=ORG_ID,
                            work_id=w1.id,
                            related_work_id=w2.id,
                            relation="is_preprint_of",
                            source_evidence_id=org_b_ev_id,
                            recorded_at=NOW,
                        )
                    )
                    await session.flush()

    @pytest.mark.asyncio
    async def test_legacy_record_without_reference_fields_yields_no_edges(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        tmp_path: Path,
    ) -> None:
        """A Crossref record stored before L4 has no reference_dois/is_preprint_of and yields 0 edges."""
        store = FilesystemSnapshotStore(root=tmp_path / "snapshots")
        ev_id = await _record_direct_crossref_evidence(
            session_factory,
            store,
            run_id="run-l4-legacy",
            task_id="task-l4-legacy",
            attempt_id="att-l4-legacy",
            record={
                "crossref_doi": "10.1000/legacy-paper",
                "requested_doi": "10.1000/legacy-paper",
                "title": "Legacy Paper",
            },
        )
        async with session_factory() as session:
            summary = await ingest_crossref_evidence_citations(
                session,
                store=store,
                evidence_id=ev_id,
                organization_id=ORG_ID,
                options=CitationIngestionOptions(clock=lambda: NOW),
            )
            await session.commit()
            assert summary.edges_inserted == 0
            assert summary.relations_inserted == 0
            assert summary.unresolved_without_doi == 0


class _FixedMapEmbedder:
    """Deterministic unit-vector embedder keyed by text substring for Part B tests."""

    embedding_space = "test-space@v1"

    def __init__(self, vectors: dict[str, list[float]]) -> None:
        self._vectors = vectors

    def embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for text in texts:
            vec = self._vectors.get(text)
            if vec is None:
                vec = [0.0] * 384
                vec[0] = 1.0
            out.append(vec)
        return out


def _unit_vec(components: dict[int, float]) -> list[float]:
    import math

    vec = [0.0] * 384
    for idx, val in components.items():
        vec[idx] = val
    norm = math.sqrt(sum(v * v for v in vec))
    return [v / norm for v in vec] if norm > 0 else vec


class TestPartBSnowball:
    """Test 8 from L4-citation-graph.md: two-distinct-work citation snowball in library.search."""

    @pytest.mark.asyncio
    async def test_8_two_distinct_citers_added_one_citer_two_passages_not_added_and_missing_not_fetched(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        tmp_path: Path,
    ) -> None:
        from src.core.library.search import (
            LibrarySearchInput,
            SessionLibrarySearchBackend,
        )
        from src.core.library.snowball import select_snowball_candidates
        from src.repositories.library_passage_repository import (
            LibraryPassageRepository,
            PublicPassageRecord,
        )
        from src.repositories.work_citation_repository import WorkCitationRepository

        run_id = "run-l4-b8"
        await _seed_run_chain(
            session_factory, run_id=run_id, task_id="task-l4-b8", attempt_id="att-l4-b8"
        )
        store = FilesystemSnapshotStore(root=tmp_path / "snapshots")
        ev_id = await _record_direct_crossref_evidence(
            session_factory,
            store,
            run_id="run-l4-b8-ev",
            task_id="task-l4-b8-ev",
            attempt_id="att-l4-b8-ev",
            record={"crossref_doi": "10.1000/ev-seed", "title": "Seed"},
        )

        # Query vector points along axis 0.
        q_vec = _unit_vec({0: 1.0})
        # Two distinct top-hit works (W1 has TWO snapshots/passages; W2 has ONE).
        w1_snap_a = snapshot_digest(b"w1-snap-a")
        w1_snap_b = snapshot_digest(b"w1-snap-b")
        w2_snap = snapshot_digest(b"w2-snap")
        # Cited by BOTH W1 and W2, present in library with two passages (best vs weak):
        cited_two_snap = snapshot_digest(b"cited-two-in-lib")
        # Cited by ONLY W1 (even though W1 has two top-hit snapshots/passages), present in library:
        cited_one_snap = snapshot_digest(b"cited-one-in-lib")

        async with session_factory() as session:
            w_repo = WorkRepository(session, clock=lambda: NOW)
            p_repo = LibraryPassageRepository(session)
            c_repo = WorkCitationRepository(session, clock=lambda: NOW)

            w1_a = await w_repo.resolve_work(
                record={"doi": "10.1000/citer-w1", "provider": "pubmed"},
                organization_id=ORG_ID,
                content_sha256=w1_snap_a,
                run_id=run_id,
            )
            w1_b = await w_repo.resolve_work(
                record={"doi": "10.1000/citer-w1", "provider": "arxiv"},
                organization_id=ORG_ID,
                content_sha256=w1_snap_b,
                run_id=run_id,
            )
            assert w1_a.work_id is not None and w1_a.work_id == w1_b.work_id
            w1_id = w1_a.work_id

            w2 = await w_repo.resolve_work(
                record={"doi": "10.1000/citer-w2", "provider": "pubmed"},
                organization_id=ORG_ID,
                content_sha256=w2_snap,
                run_id=run_id,
            )
            assert w2.work_id is not None
            w2_id = w2.work_id

            cited_two = await w_repo.resolve_work(
                record={"doi": "10.1000/cited-by-two", "provider": "pubmed"},
                organization_id=ORG_ID,
                content_sha256=cited_two_snap,
                run_id=run_id,
            )
            assert cited_two.work_id is not None

            cited_one = await w_repo.resolve_work(
                record={"doi": "10.1000/cited-by-one", "provider": "pubmed"},
                organization_id=ORG_ID,
                content_sha256=cited_one_snap,
                run_id=run_id,
            )
            assert cited_one.work_id is not None

            # Cited by BOTH W1 and W2, but NOT in library (no library_passages row).
            cited_missing = await w_repo.resolve_work(
                record={"doi": "10.1000/cited-not-in-library", "provider": "crossref"},
                organization_id=ORG_ID,
                content_sha256=snapshot_digest(b"crossref-only"),
                link_snapshot=False,
            )
            assert cited_missing.work_id is not None

            # Citation edges
            for citing_id, cited_id in (
                (w1_id, cited_two.work_id),
                (w2_id, cited_two.work_id),
                (w1_id, cited_one.work_id),
                (w1_id, cited_missing.work_id),
                (w2_id, cited_missing.work_id),
            ):
                await c_repo.upsert_citation(
                    organization_id=ORG_ID,
                    citing_work_id=citing_id,
                    cited_work_id=cited_id,
                    source_evidence_id=ev_id,
                )

            # Library passages: W1 has two snapshots both high-sim; W2 high-sim;
            # cited_two has two passages (both below 0.45 cutoff, second is better);
            # cited_one is below cutoff too.
            await p_repo.upsert_public_passages(
                [
                    PublicPassageRecord(
                        content_sha256=w1_snap_a,
                        locator="bytes:0-100",
                        passage_sha256=snapshot_digest(b"w1a-p1"),
                        source_type="search_result",
                        embedding=_unit_vec({0: 0.9, 1: 0.1}),
                        embedding_space="test-space@v1",
                        first_seen_run_id=run_id,
                    ),
                    PublicPassageRecord(
                        content_sha256=w1_snap_b,
                        locator="bytes:0-100",
                        passage_sha256=snapshot_digest(b"w1b-p1"),
                        source_type="search_result",
                        embedding=_unit_vec({0: 0.85, 1: 0.2}),
                        embedding_space="test-space@v1",
                        first_seen_run_id=run_id,
                    ),
                    PublicPassageRecord(
                        content_sha256=w2_snap,
                        locator="bytes:0-100",
                        passage_sha256=snapshot_digest(b"w2-p1"),
                        source_type="search_result",
                        embedding=_unit_vec({0: 0.80, 2: 0.2}),
                        embedding_space="test-space@v1",
                        first_seen_run_id=run_id,
                    ),
                    PublicPassageRecord(
                        content_sha256=cited_two_snap,
                        locator="bytes:0-80",
                        passage_sha256=snapshot_digest(b"c2-weak"),
                        source_type="search_result",
                        embedding=_unit_vec({0: 0.10, 3: 0.99}),
                        embedding_space="test-space@v1",
                        first_seen_run_id=run_id,
                    ),
                    PublicPassageRecord(
                        content_sha256=cited_two_snap,
                        locator="bytes:80-160",
                        passage_sha256=snapshot_digest(b"c2-best"),
                        source_type="search_result",
                        embedding=_unit_vec({0: 0.35, 3: 0.93}),
                        embedding_space="test-space@v1",
                        first_seen_run_id=run_id,
                    ),
                    PublicPassageRecord(
                        content_sha256=cited_one_snap,
                        locator="bytes:0-80",
                        passage_sha256=snapshot_digest(b"c1-p1"),
                        source_type="search_result",
                        embedding=_unit_vec({0: 0.30, 4: 0.95}),
                        embedding_space="test-space@v1",
                        first_seen_run_id=run_id,
                    ),
                ],
                organization_id=ORG_ID,
            )
            await session.commit()

        embedder = _FixedMapEmbedder({"snowball query": q_vec})

        # Default backend keeps Part B out of the default path.
        default_backend = SessionLibrarySearchBackend(
            session_factory=session_factory,
            organization_id=ORG_ID,
            embedder=embedder,  # type: ignore[arg-type]
        )
        default_out = await default_backend.search(
            run_id=run_id, request=LibrarySearchInput(query="snowball query", k=10)
        )
        default_digests = {h["content_sha256"] for h in default_out["hits"]}
        assert default_digests == {w1_snap_a, w1_snap_b, w2_snap}

        # With Part B enabled: cited_two is added with its BEST passage (bytes:80-160);
        # cited_one is NOT added even though W1 had TWO top hits; cited_missing is NOT fetched.
        snowball_backend = SessionLibrarySearchBackend(
            session_factory=session_factory,
            organization_id=ORG_ID,
            embedder=embedder,  # type: ignore[arg-type]
            enable_citation_snowball=True,
        )
        snowball_out = await snowball_backend.search(
            run_id=run_id, request=LibrarySearchInput(query="snowball query", k=10)
        )
        by_digest = {h["content_sha256"]: h for h in snowball_out["hits"]}
        assert cited_two_snap in by_digest
        assert by_digest[cited_two_snap]["passage_locator"] == "bytes:80-160"
        assert cited_one_snap not in by_digest
        assert (
            len(by_digest) == 4
        )  # w1_a, w1_b, w2, cited_two (no missing work fetched)

        # Direct proof on pure selector: two passages of ONE work never trigger snowball.
        assert (
            select_snowball_candidates(
                top_hit_work_scores=[(str(w1_id), 0.9), (str(w1_id), 0.85)],
                citations=[(str(w1_id), str(cited_one.work_id))],
                library_passages_by_work={},
            )
            == []
        )

    @pytest.mark.asyncio
    async def test_snowball_respects_request_k_cap(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        tmp_path: Path,
    ) -> None:
        """Enabling citation snowball never returns more than ``request.k`` handles."""
        from src.core.library.search import (
            LibrarySearchInput,
            SessionLibrarySearchBackend,
        )
        from src.repositories.library_passage_repository import (
            LibraryPassageRepository,
            PublicPassageRecord,
        )
        from src.repositories.work_citation_repository import WorkCitationRepository

        run_id = "run-l4-kcap"
        await _seed_run_chain(
            session_factory,
            run_id=run_id,
            task_id="task-l4-kcap",
            attempt_id="att-l4-kcap",
        )
        store = FilesystemSnapshotStore(root=tmp_path / "snapshots")
        ev_id = await _record_direct_crossref_evidence(
            session_factory,
            store,
            run_id="run-l4-kcap-ev",
            task_id="task-l4-kcap-ev",
            attempt_id="att-l4-kcap-ev",
            record={"crossref_doi": "10.1000/ev-kcap", "title": "Seed"},
        )

        q_vec = _unit_vec({0: 1.0})
        w1_snap = snapshot_digest(b"kcap-w1")
        w2_snap = snapshot_digest(b"kcap-w2")
        w3_weak_snap = snapshot_digest(b"kcap-w3-weak")
        cited_snap = snapshot_digest(b"kcap-cited")

        async with session_factory() as session:
            w_repo = WorkRepository(session, clock=lambda: NOW)
            p_repo = LibraryPassageRepository(session)
            c_repo = WorkCitationRepository(session, clock=lambda: NOW)

            w1 = await w_repo.resolve_work(
                record={"doi": "10.1000/kcap-w1", "provider": "pubmed"},
                organization_id=ORG_ID,
                content_sha256=w1_snap,
                run_id=run_id,
            )
            w2 = await w_repo.resolve_work(
                record={"doi": "10.1000/kcap-w2", "provider": "pubmed"},
                organization_id=ORG_ID,
                content_sha256=w2_snap,
                run_id=run_id,
            )
            w3_weak = await w_repo.resolve_work(
                record={"doi": "10.1000/kcap-w3", "provider": "pubmed"},
                organization_id=ORG_ID,
                content_sha256=w3_weak_snap,
                run_id=run_id,
            )
            cited = await w_repo.resolve_work(
                record={"doi": "10.1000/kcap-cited", "provider": "pubmed"},
                organization_id=ORG_ID,
                content_sha256=cited_snap,
                run_id=run_id,
            )
            assert w1.work_id and w2.work_id and w3_weak.work_id and cited.work_id
            for citing_id in (w1.work_id, w2.work_id):
                await c_repo.upsert_citation(
                    organization_id=ORG_ID,
                    citing_work_id=citing_id,
                    cited_work_id=cited.work_id,
                    source_evidence_id=ev_id,
                )
            await p_repo.upsert_public_passages(
                [
                    PublicPassageRecord(
                        content_sha256=w1_snap,
                        locator="bytes:0-80",
                        passage_sha256=snapshot_digest(b"kcap-w1-p"),
                        source_type="search_result",
                        embedding=_unit_vec({0: 0.95, 1: 0.31}),
                        embedding_space="test-space@v1",
                        first_seen_run_id=run_id,
                    ),
                    PublicPassageRecord(
                        content_sha256=w2_snap,
                        locator="bytes:0-80",
                        passage_sha256=snapshot_digest(b"kcap-w2-p"),
                        source_type="search_result",
                        embedding=_unit_vec({0: 0.90, 2: 0.43}),
                        embedding_space="test-space@v1",
                        first_seen_run_id=run_id,
                    ),
                    PublicPassageRecord(
                        content_sha256=w3_weak_snap,
                        locator="bytes:0-80",
                        passage_sha256=snapshot_digest(b"kcap-w3-p"),
                        source_type="search_result",
                        embedding=_unit_vec({0: 0.50, 3: 0.86}),
                        embedding_space="test-space@v1",
                        first_seen_run_id=run_id,
                    ),
                    PublicPassageRecord(
                        content_sha256=cited_snap,
                        locator="bytes:0-80",
                        passage_sha256=snapshot_digest(b"kcap-cited-p"),
                        source_type="search_result",
                        embedding=_unit_vec({0: 0.25, 4: 0.97}),
                        embedding_space="test-space@v1",
                        first_seen_run_id=run_id,
                    ),
                ],
                organization_id=ORG_ID,
            )
            await session.commit()

        backend = SessionLibrarySearchBackend(
            session_factory=session_factory,
            organization_id=ORG_ID,
            embedder=_FixedMapEmbedder({"kcap query": q_vec}),  # type: ignore[arg-type]
            enable_citation_snowball=True,
        )

        out_k2 = await backend.search(
            run_id=run_id, request=LibrarySearchInput(query="kcap query", k=2)
        )
        assert len(out_k2["hits"]) == 2
        assert {h["content_sha256"] for h in out_k2["hits"]} == {w1_snap, w2_snap}

        out_k3 = await backend.search(
            run_id=run_id, request=LibrarySearchInput(query="kcap query", k=3)
        )
        assert len(out_k3["hits"]) == 3
        assert {h["content_sha256"] for h in out_k3["hits"]} == {
            w1_snap,
            w2_snap,
            cited_snap,
        }
