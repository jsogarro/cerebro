"""Default research workflow searches DOI-bearing sources under host allowlists."""

from __future__ import annotations

import asyncio
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pytest
from sqlalchemy import event, select
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from src.agents.integrations.mcp_integration import MCPIntegration
from src.agents.integrations.mcp_tool_specs import (
    TOOL_ACADEMIC_SEARCH,
    ResearchToolSet,
)
from src.agents.literature_review_agent import LiteratureReviewAgent
from src.agents.tools.durable_audit import SessionToolAuditStore
from src.agents.tools.mediation import ToolCallIdentity, build_tool_boundary
from src.api.services.workflow_catalog import default_workflow_entries
from src.core.acquisition.search_evidence import SearchEvidenceRecorder
from src.core.acquisition.snapshots import FilesystemSnapshotStore
from src.core.acquisition.work_identity import WorkIdentifierScheme
from src.core.capabilities.issuer import PlanCapabilityIssuer
from src.core.contracts import (
    FallbackMode,
    ProviderModelPolicy,
    ProviderModelRoute,
    WorkerAssignment,
)
from src.core.tools.outbound import (
    ACADEMIC_SEARCH_OUTBOUND_HOSTS,
    ARXIV_HOST,
    CROSSREF_HOST,
    DOI_HOST,
    OPENALEX_HOST,
    PUBMED_HOST,
    SEMANTIC_SCHOLAR_HOST,
    OutboundHostNotAllowedError,
    checked_get,
    require_allowed_outbound_host,
)
from src.mcp.tools.academic_search_tool import AcademicSearchTool
from src.models.db.base import Base
from src.models.db.work import Work, WorkIdentifier, WorkSnapshot
from src.models.execution_authority import ExecutionAuthorityBinding
from src.repositories.capability_repository import CapabilityRepository
from tests.integration.wave4_helpers import seed_run_task_attempt

ARXIV_XML = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/abs/2401.00001</id>
    <title>ArXiv Preprint Without DOI</title>
    <summary>Preprint abstract for protein folding benchmarks.</summary>
    <published>2024-01-10T00:00:00Z</published>
    <author><name>Alice Preprint</name></author>
  </entry>
</feed>"""

SEMANTIC_SCHOLAR_DOI = "10.1038/s41586-024-00001-1"
PUBMED_DOI = "10.1056/NEJMoa2400002"
PUBMED_DOI_CANONICAL = "10.1056/nejmoa2400002"


def _default_workflow_binding(*, run_id: str) -> ExecutionAuthorityBinding:
    (entry,) = default_workflow_entries()
    now = datetime.now(UTC)
    provider = entry.routing_policy.provider_allowlist[0]
    return ExecutionAuthorityBinding.create_for_test(
        authority_id="auth-default-research",
        authority_version="1",
        run_id=run_id,
        workflow_definition_id=entry.workflow.workflow_definition_id,
        routing_policy_id=entry.routing_policy.routing_policy_id,
        strategy=entry.routing_policy.strategy,
        collaboration_mode=entry.routing_policy.collaboration_mode,
        domains=entry.domains,
        supervisor_id=None,
        supervisor_type=None,
        workers=(
            WorkerAssignment(
                worker_id="worker-literature",
                worker_type=entry.routing_policy.worker_types[0],
                objective="Review scholarly sources",
                output_schema={},
                permission_scopes=entry.permission_scopes,
                tool_allowlist=entry.tool_allowlist,
                allowed_outbound_hosts=entry.allowed_outbound_hosts,
            ),
        ),
        edges=(),
        provider_model_policy=ProviderModelPolicy(
            primary=ProviderModelRoute(provider=provider, model="test-model"),
            fallback_mode=FallbackMode.FAIL_CLOSED,
            fallbacks=(),
            provider_allowlist=(provider,),
            model_allowlist=("test-model",),
        ),
        budget=entry.budget_ceiling,
        stop_conditions=("complete",),
        evaluator_requirements=(),
        deadline=now + timedelta(minutes=10),
        compiled_at=now,
    )


def _mock_search_transport(captured: list[httpx.Request]) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        host = request.url.host
        if host == ARXIV_HOST:
            return httpx.Response(200, text=ARXIV_XML)
        if host == SEMANTIC_SCHOLAR_HOST:
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "paperId": "s2-paper-1",
                            "title": "Semantic Scholar DOI Study",
                            "abstract": "Peer-reviewed study with a Crossref DOI.",
                            "authors": [{"name": "Carol S2"}],
                            "year": 2024,
                            "venue": "Nature",
                            "citationCount": 42,
                            "url": "https://www.semanticscholar.org/paper/s2-paper-1",
                            "externalIds": {"DOI": SEMANTIC_SCHOLAR_DOI},
                        }
                    ]
                },
            )
        if host == PUBMED_HOST:
            if "esearch.fcgi" in request.url.path:
                return httpx.Response(
                    200, json={"esearchresult": {"idlist": ["39000001"]}}
                )
            if "efetch.fcgi" in request.url.path:
                return httpx.Response(
                    200,
                    text=(
                        '<?xml version="1.0" ?>'
                        '<!DOCTYPE PubmedArticleSet PUBLIC "-//NLM//DTD PubMedArticle, 1st January 2025//EN" '
                        '"https://dtd.nlm.nih.gov/ncbi/pubmed/out/pubmed_250101.dtd">'
                        "<PubmedArticleSet><PubmedArticle><MedlineCitation>"
                        "<PMID>39000001</PMID><Article><Abstract>"
                        "<AbstractText>Clinical trial abstract with a Crossref DOI.</AbstractText>"
                        "</Abstract></Article></MedlineCitation></PubmedArticle></PubmedArticleSet>"
                    ),
                )
            return httpx.Response(
                200,
                json={
                    "result": {
                        "39000001": {
                            "title": "PubMed Clinical DOI Study",
                            "authors": [{"name": "Bob Med"}],
                            "pubdate": "2024 Feb",
                            "source": "NEJM",
                            "articleids": [
                                {"idtype": "pubmed", "value": "39000001"},
                                {"idtype": "doi", "value": PUBMED_DOI},
                            ],
                        }
                    }
                },
            )
        raise AssertionError(f"unexpected outbound host: {host}")

    return httpx.MockTransport(handler)


@pytest.mark.asyncio
async def test_default_research_workflow_outbound_hosts_cover_search_and_deny_others() -> (
    None
):
    (entry,) = default_workflow_entries()
    assert entry.domains == ("research",)
    assert set(ACADEMIC_SEARCH_OUTBOUND_HOSTS).issubset(entry.allowed_outbound_hosts)

    binding = _default_workflow_binding(run_id="run-hosts-1")
    grants = PlanCapabilityIssuer.issue(
        binding,
        run_id="run-hosts-1",
        task_id="task-hosts-1",
        issued_at=datetime.now(UTC) - timedelta(seconds=5),
    )
    (search_grant,) = [g for g in grants if g.tool_name == TOOL_ACADEMIC_SEARCH]
    assert set(search_grant.allowed_hosts) == {
        ARXIV_HOST,
        SEMANTIC_SCHOLAR_HOST,
        PUBMED_HOST,
    }

    for host in (ARXIV_HOST, SEMANTIC_SCHOLAR_HOST, PUBMED_HOST):
        require_allowed_outbound_host(
            f"https://{host}/probe",
            declared_hosts=ACADEMIC_SEARCH_OUTBOUND_HOSTS,
            allowed_hosts=search_grant.allowed_hosts,
        )

    captured: list[httpx.Request] = []
    async with httpx.AsyncClient(transport=_mock_search_transport(captured)) as client:
        for disallowed_host in (
            "evil.example",
            OPENALEX_HOST,
            CROSSREF_HOST,
            DOI_HOST,
        ):
            with pytest.raises(OutboundHostNotAllowedError):
                await checked_get(
                    client,
                    f"https://{disallowed_host}/probe",
                    declared_hosts=ACADEMIC_SEARCH_OUTBOUND_HOSTS,
                    allowed_hosts=search_grant.allowed_hosts,
                )
    assert captured == []


@pytest.mark.asyncio
async def test_default_research_workflow_persists_s2_and_pubmed_dois_to_work_repository(
    tmp_path: Any,
) -> None:
    (entry,) = default_workflow_entries()
    org_id = uuid.UUID("00000000-0000-0000-0000-000000000412")
    run_id = "run-doi-sources-1"
    task_id = "task-doi-sources-1"
    attempt_id = "attempt-doi-sources-1"

    binding = _default_workflow_binding(run_id=run_id)
    grants = PlanCapabilityIssuer.issue(
        binding,
        run_id=run_id,
        task_id=task_id,
        issued_at=datetime.now(UTC) - timedelta(seconds=5),
    )

    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'doi_sources.db'}")

    @event.listens_for(engine.sync_engine, "connect")
    def _enable_foreign_keys(dbapi_conn: Any, _record: Any) -> None:
        cursor = dbapi_conn.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    try:
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        session_factory = async_sessionmaker(
            engine, class_=AsyncSession, expire_on_commit=False
        )
        async with session_factory() as session:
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

        captured: list[httpx.Request] = []
        search_tool = AcademicSearchTool()
        search_tool.client = httpx.AsyncClient(
            transport=_mock_search_transport(captured)
        )
        try:
            store = FilesystemSnapshotStore(root=tmp_path / "snapshots")
            audit_store = SessionToolAuditStore(session_factory)
            recorder = SearchEvidenceRecorder(
                session_factory=session_factory, store=store
            )
            integration = MCPIntegration(
                mcp_client=ResearchToolSet(academic_search=search_tool),
                enable_fallback=False,
                identity=ToolCallIdentity(run_id, task_id, attempt_id, str(org_id)),
                boundary=build_tool_boundary(audit_store=audit_store),
                grants=grants,
                evidence_recorder=recorder,
                source_recorder=recorder,
                snapshot_store=store,
            )
            agent = LiteratureReviewAgent(config={"mcp_integration": integration})

            result = await agent._search_academic_sources(
                {"query": "protein folding", "domains": list(entry.domains)}
            )
        finally:
            await search_tool.client.aclose()

        assert result["success"] is True
        assert result["databases_searched"] == [
            "arxiv",
            "semantic_scholar",
            "pubmed",
        ]
        assert {req.url.host for req in captured} == {
            ARXIV_HOST,
            SEMANTIC_SCHOLAR_HOST,
            PUBMED_HOST,
        }
        assert len(result["source_evidence"]["recorded"]) == 3

        async with session_factory() as session:
            doi_rows = (
                (
                    await session.execute(
                        select(WorkIdentifier).where(
                            WorkIdentifier.organization_id == org_id,
                            WorkIdentifier.scheme == WorkIdentifierScheme.DOI.value,
                        )
                    )
                )
                .scalars()
                .all()
            )
            snapshot_rows = (
                (
                    await session.execute(
                        select(WorkSnapshot).where(
                            WorkSnapshot.organization_id == org_id
                        )
                    )
                )
                .scalars()
                .all()
            )
            work_rows = (
                (
                    await session.execute(
                        select(Work).where(Work.organization_id == org_id)
                    )
                )
                .scalars()
                .all()
            )

        assert {row.value for row in doi_rows} == {
            SEMANTIC_SCHOLAR_DOI,
            PUBMED_DOI_CANONICAL,
        }
        assert {row.provider for row in snapshot_rows} == {
            "arxiv",
            "semantic_scholar",
            "pubmed",
        }
        assert len(work_rows) == 3
    finally:
        await engine.dispose()


def _multi_hit_transport(hits_per_provider: int) -> httpx.MockTransport:
    arxiv_entries = "".join(
        f"""  <entry>
    <id>http://arxiv.org/abs/2401.{i:05d}</id>
    <title>ArXiv Paper {i}</title>
    <summary>Abstract for arXiv paper {i} on protein folding.</summary>
    <published>2024-01-10T00:00:00Z</published>
    <author><name>Alice {i}</name></author>
  </entry>"""
        for i in range(1, hits_per_provider + 1)
    )
    arxiv_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<feed xmlns="http://www.w3.org/2005/Atom">'
        f"{arxiv_entries}</feed>"
    )
    s2_data = [
        {
            "paperId": f"s2-paper-{i}",
            "title": f"S2 DOI Study {i}",
            "abstract": f"Abstract for S2 study {i} on protein folding.",
            "authors": [{"name": f"Carol {i}"}],
            "year": 2024,
            "venue": "Nature",
            "citationCount": 10 + i,
            "url": f"https://www.semanticscholar.org/paper/s2-paper-{i}",
            "externalIds": {"DOI": f"10.1038/s41586-024-{i:05d}-1"},
        }
        for i in range(1, hits_per_provider + 1)
    ]
    pmids = [f"3900000{i}" for i in range(1, hits_per_provider + 1)]
    pubmed_result = {
        pmid: {
            "title": f"PubMed Study {idx}",
            "authors": [{"name": f"Bob {idx}"}],
            "pubdate": "2024 Feb",
            "source": "NEJM",
            "articleids": [
                {"idtype": "pubmed", "value": pmid},
                {"idtype": "doi", "value": f"10.1056/NEJMoa240000{idx}"},
            ],
        }
        for idx, pmid in enumerate(pmids, start=1)
    }
    pubmed_efetch_xml = (
        '<?xml version="1.0" ?>'
        '<!DOCTYPE PubmedArticleSet PUBLIC "-//NLM//DTD PubMedArticle, 1st January 2025//EN" '
        '"https://dtd.nlm.nih.gov/ncbi/pubmed/out/pubmed_250101.dtd">'
        "<PubmedArticleSet>"
        + "".join(
            f"<PubmedArticle><MedlineCitation><PMID>{pmid}</PMID><Article><Abstract>"
            f"<AbstractText>Abstract for PubMed study {idx} on protein folding.</AbstractText>"
            "</Abstract></Article></MedlineCitation></PubmedArticle>"
            for idx, pmid in enumerate(pmids, start=1)
        )
        + "</PubmedArticleSet>"
    )

    def handler(request: httpx.Request) -> httpx.Response:
        host = request.url.host
        if host == ARXIV_HOST:
            return httpx.Response(200, text=arxiv_xml)
        if host == SEMANTIC_SCHOLAR_HOST:
            return httpx.Response(200, json={"data": s2_data})
        if host == PUBMED_HOST:
            if "esearch.fcgi" in request.url.path:
                return httpx.Response(200, json={"esearchresult": {"idlist": pmids}})
            if "efetch.fcgi" in request.url.path:
                return httpx.Response(200, text=pubmed_efetch_xml)
            return httpx.Response(200, json={"result": pubmed_result})
        raise AssertionError(f"unexpected outbound host: {host}")

    return httpx.MockTransport(handler)


@pytest.mark.asyncio
async def test_research_search_keeps_completed_providers_when_delayed_provider_times_out(
    tmp_path: Any,
) -> None:
    (entry,) = default_workflow_entries()
    org_id = uuid.UUID("00000000-0000-0000-0000-000000000413")
    run_id = "run-doi-timeout-1"
    task_id = "task-doi-timeout-1"
    attempt_id = "attempt-doi-timeout-1"

    binding = _default_workflow_binding(run_id=run_id)
    grants = PlanCapabilityIssuer.issue(
        binding,
        run_id=run_id,
        task_id=task_id,
        issued_at=datetime.now(UTC) - timedelta(seconds=5),
    )

    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'timeout.db'}")
    try:
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        session_factory = async_sessionmaker(
            engine, class_=AsyncSession, expire_on_commit=False
        )
        async with session_factory() as session:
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

        pubmed_cancelled = False
        never = asyncio.Event()

        async def delayed_handler(request: httpx.Request) -> httpx.Response:
            nonlocal pubmed_cancelled
            host = request.url.host
            if host == ARXIV_HOST:
                return httpx.Response(200, text=ARXIV_XML)
            if host == SEMANTIC_SCHOLAR_HOST:
                return httpx.Response(
                    200,
                    json={
                        "data": [
                            {
                                "paperId": "s2-paper-1",
                                "title": "Semantic Scholar DOI Study",
                                "abstract": "Peer-reviewed study with a Crossref DOI.",
                                "authors": [{"name": "Carol S2"}],
                                "year": 2024,
                                "venue": "Nature",
                                "citationCount": 42,
                                "url": "https://www.semanticscholar.org/paper/s2-paper-1",
                                "externalIds": {"DOI": SEMANTIC_SCHOLAR_DOI},
                            }
                        ]
                    },
                )
            if host == PUBMED_HOST:
                try:
                    await never.wait()
                except asyncio.CancelledError:
                    pubmed_cancelled = True
                    raise
                raise AssertionError("unreachable")
            raise AssertionError(f"unexpected outbound host: {host}")

        search_tool = AcademicSearchTool()
        search_tool.client = httpx.AsyncClient(
            transport=httpx.MockTransport(delayed_handler)
        )
        try:
            store = FilesystemSnapshotStore(root=tmp_path / "snapshots")
            audit_store = SessionToolAuditStore(session_factory)
            recorder = SearchEvidenceRecorder(
                session_factory=session_factory, store=store
            )
            integration = MCPIntegration(
                mcp_client=ResearchToolSet(academic_search=search_tool),
                config={"tool_timeout_seconds": 0.2},
                enable_fallback=False,
                identity=ToolCallIdentity(run_id, task_id, attempt_id, str(org_id)),
                boundary=build_tool_boundary(audit_store=audit_store),
                grants=grants,
                evidence_recorder=recorder,
                source_recorder=recorder,
                snapshot_store=store,
            )
            agent = LiteratureReviewAgent(config={"mcp_integration": integration})

            result = await asyncio.wait_for(
                agent._search_academic_sources(
                    {"query": "protein folding", "domains": list(entry.domains)}
                ),
                timeout=2.0,
            )
        finally:
            await search_tool.client.aclose()

        assert result["success"] is True
        assert pubmed_cancelled is True
        assert result["databases_searched"] == ["arxiv", "semantic_scholar"]
        assert {src["source"] for src in result["sources"]} == {
            "arxiv",
            "semantic_scholar",
        }
        assert len(result["source_evidence"]["recorded"]) == 2
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_research_search_enforces_aggregate_max_sources_before_recording_evidence(
    tmp_path: Any,
) -> None:
    (entry,) = default_workflow_entries()
    org_id = uuid.UUID("00000000-0000-0000-0000-000000000414")
    run_id = "run-doi-cap-1"
    task_id = "task-doi-cap-1"
    attempt_id = "attempt-doi-cap-1"

    binding = _default_workflow_binding(run_id=run_id)
    grants = PlanCapabilityIssuer.issue(
        binding,
        run_id=run_id,
        task_id=task_id,
        issued_at=datetime.now(UTC) - timedelta(seconds=5),
    )

    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'cap.db'}")
    try:
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        session_factory = async_sessionmaker(
            engine, class_=AsyncSession, expire_on_commit=False
        )
        async with session_factory() as session:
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

        search_tool = AcademicSearchTool()
        search_tool.client = httpx.AsyncClient(
            transport=_multi_hit_transport(hits_per_provider=4)
        )
        try:
            store = FilesystemSnapshotStore(root=tmp_path / "snapshots")
            audit_store = SessionToolAuditStore(session_factory)
            recorder = SearchEvidenceRecorder(
                session_factory=session_factory, store=store
            )
            integration = MCPIntegration(
                mcp_client=ResearchToolSet(academic_search=search_tool),
                enable_fallback=False,
                identity=ToolCallIdentity(run_id, task_id, attempt_id, str(org_id)),
                boundary=build_tool_boundary(audit_store=audit_store),
                grants=grants,
                evidence_recorder=recorder,
                source_recorder=recorder,
                snapshot_store=store,
            )
            agent = LiteratureReviewAgent(config={"mcp_integration": integration})

            result = await agent._search_academic_sources(
                {
                    "query": "protein folding",
                    "domains": list(entry.domains),
                    "max_sources": 5,
                }
            )
        finally:
            await search_tool.client.aclose()

        assert result["success"] is True
        assert len(result["sources"]) == 5
        assert result["total_found"] == 5
        assert len(result["source_evidence"]["recorded"]) == 5
        assert {src["source"] for src in result["sources"]} == {
            "arxiv",
            "semantic_scholar",
            "pubmed",
        }

        async with session_factory() as session:
            work_rows = (
                (
                    await session.execute(
                        select(Work).where(Work.organization_id == org_id)
                    )
                )
                .scalars()
                .all()
            )
        assert len(work_rows) == 5
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_pubmed_hit_with_efetch_abstract_is_recorded_as_evidence(
    tmp_path: Any,
) -> None:
    """Real PubMed esummary omits abstract; efetch supplies it so evidence records."""
    org_id = uuid.UUID("00000000-0000-0000-0000-000000000484")
    run_id = "run-pubmed-evidence-484"
    task_id = "task-pubmed-evidence-484"
    attempt_id = "attempt-pubmed-evidence-484"

    binding = _default_workflow_binding(run_id=run_id)
    grants = PlanCapabilityIssuer.issue(
        binding,
        run_id=run_id,
        task_id=task_id,
        issued_at=datetime.now(UTC) - timedelta(seconds=5),
    )

    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'pubmed_484.db'}")
    try:
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        session_factory = async_sessionmaker(
            engine, class_=AsyncSession, expire_on_commit=False
        )
        async with session_factory() as session:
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

        efetch_xml = """<?xml version="1.0" ?>
<!DOCTYPE PubmedArticleSet PUBLIC "-//NLM//DTD PubMedArticle, 1st January 2025//EN" "https://dtd.nlm.nih.gov/ncbi/pubmed/out/pubmed_250101.dtd">
<PubmedArticleSet>
  <PubmedArticle>
    <MedlineCitation>
      <PMID Version="1">39000484</PMID>
      <Article>
        <Abstract>
          <AbstractText Label="OBJECTIVE">Evaluate mRNA lipid nanoparticle durability.</AbstractText>
          <AbstractText Label="RESULTS">Neutralizing titers persisted past 12 months.</AbstractText>
        </Abstract>
      </Article>
    </MedlineCitation>
  </PubmedArticle>
</PubmedArticleSet>"""

        def pubmed_handler(request: httpx.Request) -> httpx.Response:
            assert request.url.host == PUBMED_HOST
            if "esearch.fcgi" in request.url.path:
                return httpx.Response(
                    200, json={"esearchresult": {"idlist": ["39000484"]}}
                )
            if "esummary.fcgi" in request.url.path:
                # Real NCBI esummary payload has no abstract key.
                return httpx.Response(
                    200,
                    json={
                        "result": {
                            "39000484": {
                                "uid": "39000484",
                                "title": "Lipid Nanoparticle Vaccine Durability",
                                "authors": [{"name": "Patel R"}],
                                "pubdate": "2024 May",
                                "source": "NEJM",
                                "articleids": [
                                    {"idtype": "pubmed", "value": "39000484"},
                                    {"idtype": "doi", "value": "10.1056/NEJMoa2400484"},
                                ],
                            }
                        }
                    },
                )
            if "efetch.fcgi" in request.url.path:
                return httpx.Response(200, text=efetch_xml)
            raise AssertionError(f"unexpected PubMed path: {request.url.path}")

        search_tool = AcademicSearchTool()
        search_tool.client = httpx.AsyncClient(
            transport=httpx.MockTransport(pubmed_handler)
        )
        try:
            store = FilesystemSnapshotStore(root=tmp_path / "snapshots")
            audit_store = SessionToolAuditStore(session_factory)
            recorder = SearchEvidenceRecorder(
                session_factory=session_factory, store=store
            )
            integration = MCPIntegration(
                mcp_client=ResearchToolSet(academic_search=search_tool),
                enable_fallback=False,
                identity=ToolCallIdentity(run_id, task_id, attempt_id, str(org_id)),
                boundary=build_tool_boundary(audit_store=audit_store),
                grants=grants,
                evidence_recorder=recorder,
                source_recorder=recorder,
                snapshot_store=store,
            )

            result = await integration.search_academic_sources(
                "lipid nanoparticle durability",
                databases=["pubmed"],
                max_results=5,
            )
        finally:
            await search_tool.client.aclose()

        assert result["success"] is True
        (source,) = result["sources"]
        assert source["id"] == "39000484"
        assert "Evaluate mRNA lipid nanoparticle durability." in source["abstract"]
        assert "Neutralizing titers persisted past 12 months." in source["abstract"]
        evidence_summary = result["source_evidence"]
        assert evidence_summary["skipped"] == 0
        assert len(evidence_summary["recorded"]) == 1
        assert evidence_summary["sources"][0]["disposition"] == "recorded"
        assert evidence_summary["sources"][0]["reason"] is None
    finally:
        await engine.dispose()
