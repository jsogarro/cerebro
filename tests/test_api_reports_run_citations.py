"""A report bound to a run renders only minted citations and shows their evidence."""

import hashlib
import html as html_lib
import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import UUID, uuid4

import pytest
from fastapi import BackgroundTasks, HTTPException
from pydantic import JsonValue
from sqlalchemy import delete
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.orm import sessionmaker

from scripts import proof_bundle
from src.api.routes import reports as routes
from src.api.routes.reports import CreateReportRequest, ReportResponse
from src.api.services.run_read_service import (
    public_claim_support_rows,
    public_report_text,
)
from src.core.claims.citation_binding import bind_citations
from src.core.claims.materiality import (
    ClaimInventory,
    build_structured_finding_inventory,
)
from src.core.claims.recording import ClaimSupportRecorder
from src.core.claims.research_report import (
    INVENTORY_VERSION_METADATA_KEY,
    REPORT_INVENTORY_VERSION,
    REPORT_VERSION_METADATA_KEY,
    RESEARCH_REPORT_V2_VERSION,
    build_worker_report_findings,
    canonical_json,
    parse_research_report,
    stamp_v2_report_payload,
)
from src.core.claims.resolution import (
    RESOLVER_EVALUATOR_ID,
    RESOLVER_EVALUATOR_VERSION,
    ClaimSupportResolver,
    ClaimVerdict,
)
from src.core.claims.run_citations import (
    REPORT_KIND,
    BoundClaim,
    BoundEvidence,
    RunCitations,
    _v2_finding_bound_claims,
    bind_run_citations,
)
from src.core.contracts import (
    AbsentEvidenceReason,
    Artifact,
    ArtifactStatus,
    ClaimSupport,
    ClaimSupportStatus,
    Evidence,
    ProducerKind,
    PromptBinding,
    TrustClassification,
)
from src.core.contracts.citation import (
    CitationField,
    ClaimSpan,
    MetadataCandidate,
    MetadataProvenance,
)
from src.middleware.tenant_context import TenantContext
from src.models.db.artifact import AgentArtifact
from src.models.db.base import Base
from src.models.db.claim_support import AgentClaimSupport
from src.models.db.evidence import AgentEvidence
from src.models.db.generated_report import GeneratedReport, ReportFormat
from src.models.db.run_config_snapshot import AgentRunConfigSnapshot
from src.models.db.run_lifecycle import AgentRun
from src.models.db.tool_invocation import AgentToolInvocation
from src.repositories.artifact_repository import ArtifactRepository
from src.repositories.claim_support_repository import ClaimSupportRepository
from src.repositories.evidence_repository import EvidenceRepository
from src.repositories.report_repository import ReportRepository
from src.services.report_config import ReportSettings
from src.services.report_source_projection import run_citation_input
from tests.helpers.v2_report_fixtures import (
    canonical_json_and_sha256,
    make_v2_finding_entry,
    make_v2_literature_review_payload,
    make_v2_report_pins,
)

NOW = datetime(2026, 11, 27, tzinfo=UTC)
DIGEST = "a" * 64
RUN_ID = "run-1"
LOOSE = "LOOSE-UNBOUND-CITATION-SENTINEL"


@pytest.fixture
async def report_db():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    factory = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    async with engine.begin() as connection:
        await connection.run_sync(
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
            ],
        )
    yield factory
    await engine.dispose()


def _run_citations(
    *,
    metadata: Mapping[str, Sequence[MetadataCandidate]] | None = None,
    digest: str = DIGEST,
) -> RunCitations:
    evidence = Evidence(
        evidence_id="ev-1",
        run_id=RUN_ID,
        task_id="task-1",
        source_type="web_page",
        source_uri="https://example.org/trial",
        snapshot_artifact_id="snap-1",
        content_sha256=digest,
        locator="char:0-60",
        trust=TrustClassification.EXTERNAL_UNTRUSTED,
        producer_kind=ProducerKind.SYSTEM,
        acquired_at=NOW,
    )

    def support(claim_id: str, status: ClaimSupportStatus) -> ClaimSupport:
        return ClaimSupport(
            claim_support_id=f"s-{claim_id}",
            run_id=RUN_ID,
            artifact_id="report-1",
            claim_id=claim_id,
            claim_text="x",
            status=status,
            evidence_ids=("ev-1",) if status is ClaimSupportStatus.SUPPORTED else (),
            absent_evidence_reason=(
                None
                if status is ClaimSupportStatus.SUPPORTED
                else AbsentEvidenceReason.NOT_ATTEMPTED
            ),
            evaluator_id="fixture.claim_support",
            evaluator_version="1",
            producer_kind=ProducerKind.SYSTEM,
            explanation="x",
            evaluated_at=NOW,
        )

    text = "Aspirin reduced stroke risk.\n\nZinc cures every cold."
    result = bind_citations(
        text,
        [
            ClaimSpan(claim_id="c1", start=0, end=28, evidence_ids=("ev-1",)),
            ClaimSpan(claim_id="c2", start=30, end=52, evidence_ids=("ev-1",)),
        ],
        evidence={"ev-1": evidence},
        support={
            "c1": support("c1", ClaimSupportStatus.SUPPORTED),
            "c2": support("c2", ClaimSupportStatus.UNSUPPORTED),
        },
        metadata=metadata
        or {
            "ev-1": [
                MetadataCandidate(
                    field=CitationField.AUTHOR,
                    value="Smith",
                    provenance=MetadataProvenance.USER_SUPPLIED,
                ),
                MetadataCandidate(
                    field=CitationField.YEAR,
                    value="2020",
                    provenance=MetadataProvenance.USER_SUPPLIED,
                ),
                MetadataCandidate(
                    field=CitationField.DOI,
                    value="10.1000/xyz",
                    provenance=MetadataProvenance.USER_SUPPLIED,
                ),
            ]
        },
    )
    return RunCitations(
        artifact_id="report-1",
        result=result,
        evidence={
            "ev-1": BoundEvidence(
                "ev-1", digest, "char:0-60", "https://example.org/trial"
            )
        },
    )


def _request(**overrides) -> CreateReportRequest:
    overrides.setdefault("workflow_data", {})
    overrides.setdefault("query", "q")
    overrides.setdefault("formats", ["html", "json"])
    return CreateReportRequest(title="Bound", **overrides)


def _loose() -> dict:
    return {
        "aggregated_results": {
            "citations": [{"id": "loose", "title": LOOSE, "authors": ["Nobody"]}]
        }
    }


async def _generate(
    report_db: Callable[[], AsyncSession],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    request: CreateReportRequest,
    *,
    owner: UUID | None = None,
    verifiable: bool = True,
    bound_override: RunCitations | None = None,
) -> tuple[ReportResponse, GeneratedReport, ReportResponse]:
    settings = ReportSettings(
        report_storage_path=str(tmp_path), template_path="src/templates/reports"
    )
    monkeypatch.setattr(routes, "create_report_settings", lambda: settings)
    monkeypatch.setattr(routes, "get_session_factory", lambda: report_db)
    user_id, org_id = uuid4(), uuid4()

    async def run_owner(_session: AsyncSession, _run_id: str) -> UUID:
        return owner or org_id

    async def bound(*_args: object, **_kwargs: object) -> RunCitations | None:
        if bound_override is not None:
            return bound_override
        return _run_citations() if verifiable else None

    monkeypatch.setattr(routes, "get_run_organization_id", run_owner)
    monkeypatch.setattr(routes, "bind_run_citations", bound)
    async with report_db() as session:
        tasks = BackgroundTasks()
        response = await routes.generate_report(
            request, tasks, session, TenantContext(str(user_id), str(org_id))
        )
    for task in tasks.tasks:
        await task.func(*task.args, **task.kwargs)
    async with report_db() as session:
        stored = await ReportRepository(session).get_report_with_formats(
            response.id, organization_id=org_id, user_id=user_id
        )
    assert stored is not None
    return response, stored, ReportResponse.from_db_report(stored)


async def test_fixture_citation_survives_different_claim_inventory_spans(
    report_db: Callable[[], AsyncSession],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.core.evaluation.fixture_support import load_fixture_manifest

    manifest = load_fixture_manifest(
        "tests/e2e/fixtures/claim_support_manifest.json",
        "ca111644fe0fa90b021f671b73aefeb57c6281b95973d934518ce08c36201022",
    )
    assert manifest is not None
    entry = next(iter(manifest.entries.values()))
    bound = _run_citations(
        digest=entry.evidence_sha256,
        metadata=manifest.metadata_candidates({"ev-1": entry.evidence_sha256}),
    )
    # The fixture evaluates prose spans while the report displays whole findings.
    finding = BoundClaim(
        claim_id="char:10-200",
        text=f"Fixture synthesis begins. {entry.claim_text}",
        source_evidence_ids=("ev-1",),
    )
    created, _, response = await _generate(
        report_db,
        tmp_path,
        monkeypatch,
        _request(run_id=RUN_ID, formats=["html", "markdown"]),
        bound_override=replace(bound, claims=(finding,)),
    )
    (citation,) = response.citations
    html = next((tmp_path / str(created.id)).glob("*.html")).read_text()
    assert citation["in_text"] == (
        "(Fixture Researcher, 2026) https://doi.org/10.5555/cerebro-fixture-001"
    )
    assert html.count(citation["in_text"]) == 1
    assert "Related source (not cited)" in html
    assert "Finding 1 · Not evaluated" in html
    md = next((tmp_path / str(created.id)).glob("*.md")).read_text()
    assert md.count("## Run citations") == 1
    assert f"\n\n## Run citations\n\n- **Minted citation:** {citation['in_text']}" in md
    assert f"- **Minted citation:** {citation['in_text']}" in md.splitlines()
    assert (
        f"\n## References\n\n- {citation['in_text']} {citation['source_uri']}\n" in md
    )


@pytest.mark.parametrize(
    ("doi", "source_uri", "expected"),
    [
        (
            "10.1000/paper",
            "https://doi.org/10.1000/paper",
            "(Lee, 2020) https://doi.org/10.1000/paper",
        ),
        (
            "10.1000/paper",
            "http://dx.doi.org/10.1000/PAPER",
            "(Lee, 2020) https://doi.org/10.1000/paper",
        ),
        (
            "10.1000/paper",
            "javascript:alert(1)",
            "(Lee, 2020) https://doi.org/10.1000/paper",
        ),
        (None, "https://example.org/paper", "(Lee, 2020) https://example.org/paper"),
        (None, "https://doi.org/10.1000/rejected", "(Lee, 2020)"),
        (None, "https://doi.org:443/10.1000/conflict", "(Lee, 2020)"),
        (
            "10.1000/paper",
            "http://DX.DOI.ORG.:8080/10.1000/conflict",
            "(Lee, 2020) https://doi.org/10.1000/paper",
        ),
        (
            "10.1000/paper",
            "HTTPS://example.org/paper",
            "(Lee, 2020) https://doi.org/10.1000/paper https://example.org/paper",
        ),
        (None, "https://example.org/\n[link](https://evil.example)", "(Lee, 2020)"),
    ],
)
async def test_run_reference_uses_only_distinct_safe_links(
    doi: str | None, source_uri: str, expected: str
) -> None:
    from src.models.report import Report
    from src.services.report_config import (
        ReportFormatConfig,
        ReportQualityConfig,
        ReportTemplateConfig,
    )
    from src.services.report_output_generator import ReportOutputGenerator
    from src.services.report_structure_builder import ReportStructureBuilder

    settings = ReportSettings()
    builder = ReportStructureBuilder(
        ReportTemplateConfig(settings), ReportQualityConfig(settings)
    )
    report = Report(
        id="report",
        title="Report",
        query="Query",
        abstract=None,
        executive_summary=None,
    )
    in_text = f"(Lee, 2020) https://doi.org/{doi}" if doi else "(Lee, 2020)"
    await builder.process_citations(
        report,
        {
            "citation_binding": "run_bound",
            "bound_citations": [
                {
                    "citation_id": "citation",
                    "authors": ["Lee"],
                    "year": "2020",
                    "doi": doi,
                    "in_text": in_text,
                    "source_uri": source_uri,
                }
            ],
        },
    )
    (citation,) = report.citations
    assert citation.rendered == expected
    generator = ReportOutputGenerator(
        settings, ReportFormatConfig(settings), ReportTemplateConfig(settings)
    )
    markdown = await generator.generate_markdown(report)
    assert isinstance(markdown.content, str)
    assert markdown.content.split("## References\n\n")[1].strip() == f"- {expected}"


async def test_each_citation_maps_to_a_stored_evidence_digest(
    report_db, tmp_path, monkeypatch
):
    _, _, response = await _generate(
        report_db, tmp_path, monkeypatch, _request(run_id=RUN_ID)
    )

    (citation,) = response.citations
    assert citation["evidence_id"] == "ev-1"
    assert citation["evidence_sha256"] == DIGEST
    assert citation["status"] == "minted"
    assert response.citation_binding == "run_bound"


async def test_a_claim_without_support_is_a_gap_not_a_citation(
    report_db, tmp_path, monkeypatch
):
    _, _, response = await _generate(
        report_db, tmp_path, monkeypatch, _request(run_id=RUN_ID)
    )

    assert {g["reason"] for g in response.citation_gaps} >= {"claim_unsupported"}
    assert all(c["claim_id"] != "c2" for c in response.citations)


async def test_the_rendered_report_holds_only_minted_citations(
    report_db, tmp_path, monkeypatch
):
    created, _, _ = await _generate(
        report_db, tmp_path, monkeypatch, _request(run_id=RUN_ID)
    )

    html = next((tmp_path / str(created.id)).glob("*.html")).read_text()
    assert "Smith" in html
    assert "https://example.org/trial" in html


@pytest.mark.parametrize("supplied", ["findings", "citations", "insights"])
async def test_a_run_bound_report_refuses_caller_supplied_content(
    report_db, tmp_path, monkeypatch, supplied
):
    with pytest.raises(HTTPException) as raised:
        await _generate(
            report_db,
            tmp_path,
            monkeypatch,
            _request(
                run_id=RUN_ID,
                workflow_data={"aggregated_results": {supplied: [LOOSE]}},
            ),
        )

    assert raised.value.status_code == 422


FORGED = {
    "citation_id": "forged-1",
    "claim_id": "c1",
    "evidence_id": "ev-victim",
    "evidence_sha256": "f" * 64,
    "locator": "char:0-1",
    "source_uri": "https://forged.example/FORGED",
    "status": "minted",
    "support": "supported",
    "in_text": "(Forger, 2099)",
    "missing_fields": [],
    "authors": ["Forger"],
    "year": "2099",
    "doi": None,
}


async def test_a_caller_cannot_forge_run_bound_citations(
    report_db, tmp_path, monkeypatch
):
    created, stored, response = await _generate(
        report_db,
        tmp_path,
        monkeypatch,
        _request(
            workflow_data={
                "citation_binding": "run_bound",
                "citation_run_id": "someone-elses-run",
                "bound_citations": [FORGED],
                "citation_gaps": [],
            }
        ),
    )

    html = next((tmp_path / str(created.id)).glob("*.html")).read_text()
    assert response.citation_binding == "unbound"
    assert response.citations == []
    assert stored.configuration is not None
    assert stored.configuration["citation_run_id"] is None
    assert "FORGED" not in html


async def test_a_report_with_no_run_keeps_its_citations_unbound_and_lists_none(
    report_db, tmp_path, monkeypatch
):
    _, _, response = await _generate(
        report_db, tmp_path, monkeypatch, _request(workflow_data=_loose())
    )

    assert response.citations == []
    assert response.citation_binding == "unbound"


async def test_a_run_of_another_tenant_is_not_found(report_db, tmp_path, monkeypatch):
    with pytest.raises(HTTPException) as raised:
        await _generate(
            report_db,
            tmp_path,
            monkeypatch,
            _request(run_id=RUN_ID),
            owner=uuid4(),
        )

    assert raised.value.status_code == 404


async def test_a_run_without_a_verifiable_report_fails_the_report_visibly(
    report_db, tmp_path, monkeypatch
):
    _, stored, _ = await _generate(
        report_db, tmp_path, monkeypatch, _request(run_id=RUN_ID), verifiable=False
    )

    assert stored.generation_status == "failed"


def _five_citations_three_sources() -> RunCitations:
    ev_specs = [
        (
            "ev-1",
            "a" * 64,
            "https://example.org/sleep-1",
            "Diekelmann",
            "2010",
            "10.1000/s1",
        ),
        (
            "ev-2",
            "b" * 64,
            "https://example.org/sleep-2",
            "Walker",
            "2017",
            "10.1000/s2",
        ),
        (
            "ev-3",
            "c" * 64,
            "https://example.org/sleep-3",
            "Rasch",
            "2013",
            "10.1000/s3",
        ),
    ]
    evidence = {
        eid: Evidence(
            evidence_id=eid,
            run_id=RUN_ID,
            task_id="task-1",
            source_type="search_result",
            source_uri=uri,
            snapshot_artifact_id=f"snap-{eid}",
            content_sha256=sha,
            locator="char:0-60",
            trust=TrustClassification.EXTERNAL_UNTRUSTED,
            producer_kind=ProducerKind.SYSTEM,
            acquired_at=NOW,
        )
        for eid, sha, uri, _, _, _ in ev_specs
    }
    metadata = {
        eid: [
            MetadataCandidate(
                field=CitationField.AUTHOR,
                value=author,
                provenance=MetadataProvenance.USER_SUPPLIED,
            ),
            MetadataCandidate(
                field=CitationField.YEAR,
                value=year,
                provenance=MetadataProvenance.USER_SUPPLIED,
            ),
            MetadataCandidate(
                field=CitationField.DOI,
                value=doi,
                provenance=MetadataProvenance.USER_SUPPLIED,
            ),
        ]
        for eid, _, _, author, year, doi in ev_specs
    }
    claim_defs = [
        (
            "c1",
            "Slow-wave sleep stabilizes memory.",
            "ev-1",
            ClaimSupportStatus.SUPPORTED,
        ),
        (
            "c2",
            "Spindles coordinate reactivation.",
            "ev-1",
            ClaimSupportStatus.SUPPORTED,
        ),
        (
            "c3",
            "Hippocampal replay occurs in NREM.",
            "ev-1",
            ClaimSupportStatus.SUPPORTED,
        ),
        (
            "c4",
            "Sleep deprivation impairs encoding.",
            "ev-2",
            ClaimSupportStatus.SUPPORTED,
        ),
        (
            "c5",
            "Synaptic homeostasis scales down.",
            "ev-3",
            ClaimSupportStatus.SUPPORTED,
        ),
        ("c6", "Unverified speculative claim.", "ev-1", ClaimSupportStatus.UNSUPPORTED),
    ]
    parts: list[str] = []
    spans: list[ClaimSpan] = []
    support: dict[str, ClaimSupport] = {}
    cursor = 0
    for cid, text, eid, status in claim_defs:
        spans.append(
            ClaimSpan(
                claim_id=cid,
                start=cursor,
                end=cursor + len(text),
                evidence_ids=(eid,) if status is ClaimSupportStatus.SUPPORTED else (),
            )
        )
        support[cid] = ClaimSupport(
            claim_support_id=f"s-{cid}",
            run_id=RUN_ID,
            artifact_id="report-1",
            claim_id=cid,
            claim_text=text,
            status=status,
            evidence_ids=(eid,) if status is ClaimSupportStatus.SUPPORTED else (),
            absent_evidence_reason=(
                None
                if status is ClaimSupportStatus.SUPPORTED
                else AbsentEvidenceReason.NOT_ATTEMPTED
            ),
            evaluator_id="claim-support-judge",
            evaluator_version="1",
            producer_kind=ProducerKind.SYSTEM,
            explanation="checked",
            evaluated_at=NOW,
        )
        parts.append(text)
        cursor += len(text) + 2
    result = bind_citations(
        "\n\n".join(parts),
        spans,
        evidence=evidence,
        support=support,
        metadata=metadata,
    )
    return RunCitations(
        artifact_id="report-1",
        result=result,
        evidence={
            eid: BoundEvidence(eid, sha, "char:0-60", uri)
            for eid, sha, uri, _, _, _ in ev_specs
        },
    )


async def test_run_bound_html_reports_minted_citations_and_distinct_evidence_counts(
    report_db, tmp_path, monkeypatch
):
    created, _, response = await _generate(
        report_db,
        tmp_path,
        monkeypatch,
        _request(run_id=RUN_ID),
        bound_override=_five_citations_three_sources(),
    )

    assert len(response.citations) == 5
    html = next((tmp_path / str(created.id)).glob("*.html")).read_text()
    report_json = json.loads(
        next((tmp_path / str(created.id)).glob("*.json")).read_text()
    )

    assert report_json["metadata"]["total_citations"] == 5
    assert report_json["metadata"]["total_sources"] == 3
    assert "Analyzed 0 sources" not in html
    assert "Identified 0 key findings" not in html
    assert "examines 0 sources" not in html
    assert "from 0 sources and 0 citations" not in html
    assert "Research Quality Metrics" not in html
    assert "linear-gradient" not in html
    assert "metadata-grid" not in html
    assert "state-of-the-art AI research methodologies" not in html
    assert "User-supplied content" not in html
    assert "Georgia" in html
    assert "3 cited sources" in html
    assert "5 minted citations" in html
    assert "3 retrieved sources" in html


async def test_run_bound_html_honestly_reports_zero_when_no_citations_minted(
    report_db, tmp_path, monkeypatch
):
    unminted = RunCitations(
        artifact_id="report-1",
        result=bind_citations(
            "Unverified claim.",
            [ClaimSpan(claim_id="c1", start=0, end=17, evidence_ids=())],
            evidence={},
            support={},
            metadata={},
        ),
        evidence={},
    )
    created, _, response = await _generate(
        report_db,
        tmp_path,
        monkeypatch,
        _request(run_id=RUN_ID),
        bound_override=unminted,
    )

    assert response.citations == []
    html = next((tmp_path / str(created.id)).glob("*.html")).read_text()
    report_json = json.loads(
        next((tmp_path / str(created.id)).glob("*.json")).read_text()
    )
    assert report_json["metadata"]["total_sources"] == 0
    assert report_json["metadata"]["total_citations"] == 0
    assert "0 cited sources" in html
    assert "0 minted citations" in html
    assert "Research Quality Metrics" not in html
    assert "linear-gradient" not in html


async def _seed_structured_run(
    report_db, *, org_id, judge_claims: bool = True
) -> tuple[str, str, str, str, str, str]:
    f1 = (
        'Slow-wave sleep stabilizes "hippocampal" memory (n=42) '
        "<script>alert(1)</script> (ev-1)."
    )
    f2 = "Impaired microRNA biogenesis disrupts synaptic plasticity [ev-2]."
    f3 = "Sleep disturbances in children with IDDs alter memory retention (ev-3)."
    f4 = "REM sleep is proven to erase all traumatic memories permanently [ev-4]."
    f5 = "Circadian alignment modulates hippocampal ripple coupling (ev-5)."
    f6 = "Ungrounded conjecture without any linked evidence source."
    payload = {
        "worker-1": {
            "analysis_status": "grounded",
            "evidence_status": "recorded",
            "key_findings": [f1, f2, f3, f4, f5],
            "finding_sources": [
                {"finding": f1, "refs": ["ev-1"], "evidence_ids": ["ev-1"]},
                {"finding": f2, "refs": ["ev-2"], "evidence_ids": ["ev-2"]},
                {"finding": f3, "refs": ["ev-3"], "evidence_ids": ["ev-3"]},
                {"finding": f4, "refs": ["ev-4"], "evidence_ids": ["ev-4"]},
                {"finding": f5, "refs": ["ev-5"], "evidence_ids": ["ev-5"]},
            ],
            "ungrounded_findings": [{"finding": f6, "reason": "missing_ref"}],
            "source_evidence": {"recorded": ["ev-1", "ev-2", "ev-3", "ev-4", "ev-5"]},
        }
    }
    report_text = json.dumps(
        payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True
    )
    ev_meta = [
        (
            "ev-1",
            "https://example.org/sleep-1",
            "Slow-Wave Sleep Mechanisms",
            "10.1000/sleep.1",
        ),
        (
            "ev-2",
            "https://example.org/sleep-2",
            "MicroRNA Plasticity Review",
            "10.1000/sleep.2",
        ),
        (
            "ev-3",
            "https://example.org/sleep-3",
            "Atypical Development Sleep Study",
            "10.1000/sleep.3",
        ),
        (
            "ev-4",
            "javascript:alert(1)",
            "REM Hypothesis Review",
            "javascript:evil",
        ),
        (
            "ev-5",
            "https://example.org/sleep-5",
            "Unused Background Source",
            "10.1000/sleep.5",
        ),
    ]
    async with report_db() as session:
        session.add(
            AgentRun(
                run_id=RUN_ID,
                tenant_id=str(org_id),
                organization_id=org_id,
                workflow_definition_id="research.single-worker",
                workflow_definition_version="1.0.0",
                routing_policy_id="default",
                routing_policy_version="1.0.0",
                idempotency_key=f"idem-{RUN_ID}",
                requested_by="tester",
                status="succeeded",
            )
        )
        await session.flush()
        for eid, uri, title, doi in ev_meta:
            body = f"Evidence body for {eid}.".encode()
            sha = hashlib.sha256(body).hexdigest()
            await ArtifactRepository(session).create_artifact(
                Artifact(
                    artifact_id=f"snap-{eid}",
                    run_id=RUN_ID,
                    task_id="task-1",
                    attempt_id="attempt-1",
                    kind="source_snapshot",
                    media_type="text/plain",
                    storage_uri=f"memory://snap-{eid}",
                    content_sha256=sha,
                    status=ArtifactStatus.FINAL,
                    trust=TrustClassification.EXTERNAL_UNTRUSTED,
                    producer="acq",
                    producer_kind=ProducerKind.SYSTEM,
                    created_at=NOW,
                    metadata={"bibliography": {"title": title, "doi": doi}},
                ),
                organization_id=org_id,
            )
            await EvidenceRepository(session).record_evidence(
                Evidence(
                    evidence_id=eid,
                    run_id=RUN_ID,
                    task_id="task-1",
                    source_type="search_result",
                    source_uri=uri,
                    snapshot_artifact_id=f"snap-{eid}",
                    content_sha256=sha,
                    locator=f"bytes:0-{len(body)}",
                    trust=TrustClassification.EXTERNAL_UNTRUSTED,
                    producer_kind=ProducerKind.SYSTEM,
                    acquired_at=NOW,
                ),
                organization_id=org_id,
            )
        await ArtifactRepository(session).create_artifact(
            Artifact(
                artifact_id="rep-structured",
                run_id=RUN_ID,
                task_id="task-1",
                attempt_id="attempt-1",
                kind=REPORT_KIND,
                media_type="application/json",
                storage_uri="memory://rep-structured",
                content_sha256=hashlib.sha256(report_text.encode("utf-8")).hexdigest(),
                status=ArtifactStatus.FINAL,
                trust=TrustClassification.DERIVED_UNTRUSTED,
                producer="direct_execution_service",
                producer_kind=ProducerKind.SYSTEM,
                created_at=NOW,
                metadata={"content": report_text},
            ),
            organization_id=org_id,
        )
        if judge_claims:
            inv = build_structured_finding_inventory(
                artifact_id="rep-structured",
                artifact_kind=REPORT_KIND,
                source=report_text,
            )
            binding = PromptBinding.for_rendered(
                prompt_id="claim_support",
                prompt_version="2",
                template_source="Judge claim.",
                rendered_text="Judge claim against E1.",
            )
            by_prefix = {c.text[:16]: c for c in inv.claims}
            c1 = next(c for k, c in by_prefix.items() if k.startswith("Slow-wave"))
            c2 = next(c for k, c in by_prefix.items() if k.startswith("Impaired"))
            c3 = next(c for k, c in by_prefix.items() if k.startswith("Sleep disturb"))
            c4 = next(c for k, c in by_prefix.items() if k.startswith("REM sleep"))
            # c5 intentionally has NO persisted row at all -> must be "Not evaluated", NOT abstained.
            repo = ClaimSupportRepository(session)
            await repo.record_claim_support(
                ClaimSupport(
                    claim_support_id="cs-1",
                    run_id=RUN_ID,
                    artifact_id="rep-structured",
                    claim_id=c1.claim_id,
                    claim_text=c1.text,
                    status=ClaimSupportStatus.SUPPORTED,
                    evidence_ids=("ev-1",),
                    evaluator_id="claim-support-judge",
                    evaluator_version="1",
                    producer_kind=ProducerKind.MODEL_TURN,
                    prompt_binding=binding,
                    explanation="Directly supported by ev-1.",
                    evaluated_at=NOW,
                ),
                organization_id=org_id,
            )
            await repo.record_claim_support(
                ClaimSupport(
                    claim_support_id="cs-2",
                    run_id=RUN_ID,
                    artifact_id="rep-structured",
                    claim_id=c2.claim_id,
                    claim_text=c2.text,
                    status=ClaimSupportStatus.PARTIALLY_SUPPORTED,
                    evidence_ids=("ev-2",),
                    evaluator_id="claim-support-judge",
                    evaluator_version="1",
                    producer_kind=ProducerKind.MODEL_TURN,
                    prompt_binding=binding,
                    explanation="Sleep deprivation link is not directly tested in the excerpt.",
                    evaluated_at=NOW,
                ),
                organization_id=org_id,
            )
            await repo.record_claim_support(
                ClaimSupport(
                    claim_support_id="rep-structured:claim-support-judge:1.0:pass-1:support-3",
                    run_id=RUN_ID,
                    artifact_id="rep-structured",
                    claim_id=c3.claim_id,
                    claim_text=c3.text,
                    status=ClaimSupportStatus.UNSUPPORTED,
                    evidence_ids=(),
                    absent_evidence_reason=AbsentEvidenceReason.NOT_ATTEMPTED,
                    evaluator_id=RESOLVER_EVALUATOR_ID,
                    evaluator_version=RESOLVER_EVALUATOR_VERSION,
                    producer_kind=ProducerKind.SYSTEM,
                    prompt_binding=None,
                    explanation="judge_abstained",
                    evaluated_at=NOW,
                ),
                organization_id=org_id,
            )
            await repo.record_claim_support(
                ClaimSupport(
                    claim_support_id="cs-4",
                    run_id=RUN_ID,
                    artifact_id="rep-structured",
                    claim_id=c4.claim_id,
                    claim_text=c4.text,
                    status=ClaimSupportStatus.UNSUPPORTED,
                    evidence_ids=("ev-4",),
                    absent_evidence_reason=None,
                    evaluator_id="claim-support-judge",
                    evaluator_version="1",
                    producer_kind=ProducerKind.MODEL_TURN,
                    prompt_binding=binding,
                    explanation="Source describes erasure of negative memories as a hypothesis.",
                    evaluated_at=NOW,
                ),
                organization_id=org_id,
            )
        await session.commit()
    return f1, f2, f3, f4, f5, f6


async def test_run_only_report_transports_verified_structured_findings_and_renders_clean_html(
    report_db, tmp_path, monkeypatch
):
    user_id, org_id = uuid4(), uuid4()
    _, _, _, _, _, f6 = await _seed_structured_run(
        report_db, org_id=org_id, judge_claims=True
    )

    settings = ReportSettings(
        report_storage_path=str(tmp_path), template_path="src/templates/reports"
    )
    monkeypatch.setattr(routes, "create_report_settings", lambda: settings)
    monkeypatch.setattr(routes, "get_session_factory", lambda: report_db)

    async def meta_source(_session, *, run_id, organization_id):
        del run_id, organization_id
        return lambda _digests: {
            "ev-1": (
                MetadataCandidate(
                    field=CitationField.AUTHOR,
                    value="Diekelmann",
                    provenance=MetadataProvenance.REGISTRY,
                    evidence_id="ev-1",
                ),
                MetadataCandidate(
                    field=CitationField.YEAR,
                    value="2010",
                    provenance=MetadataProvenance.REGISTRY,
                    evidence_id="ev-1",
                ),
                MetadataCandidate(
                    field=CitationField.DOI,
                    value="10.1000/sleep.1",
                    provenance=MetadataProvenance.REGISTRY,
                    evidence_id="ev-1",
                ),
            ),
            "ev-2": (
                MetadataCandidate(
                    field=CitationField.AUTHOR,
                    value="Walker",
                    provenance=MetadataProvenance.REGISTRY,
                    evidence_id="ev-2",
                ),
                MetadataCandidate(
                    field=CitationField.YEAR,
                    value="2020",
                    provenance=MetadataProvenance.REGISTRY,
                    evidence_id="ev-2",
                ),
                MetadataCandidate(
                    field=CitationField.DOI,
                    value="10.1000/sleep.2",
                    provenance=MetadataProvenance.REGISTRY,
                    evidence_id="ev-2",
                ),
            ),
        }

    monkeypatch.setattr(routes, "_resolve_citation_metadata_source", meta_source)
    monkeypatch.setattr(routes, "bind_run_citations", bind_run_citations)

    async with report_db() as session:
        tasks = BackgroundTasks()
        created = await routes.generate_report(
            _request(
                run_id=RUN_ID,
                query="Summarize recent sleep and memory research",
                formats=["html", "json", "markdown"],
            ),
            tasks,
            session,
            TenantContext(str(user_id), str(org_id)),
        )
    for task in tasks.tasks:
        await task.func(*task.args, **task.kwargs)

    async with report_db() as session:
        stored = await ReportRepository(session).get_report_with_formats(
            created.id, organization_id=org_id, user_id=user_id
        )
    response = ReportResponse.from_db_report(stored)
    html = next((tmp_path / str(created.id)).glob("*.html")).read_text()
    md = next((tmp_path / str(created.id)).glob("*.md")).read_text()
    report_json = json.loads(
        next((tmp_path / str(created.id)).glob("*.json")).read_text()
    )

    # Matches editorial findings.html typography and restrained layout.
    assert "Georgia" in html
    assert "system-ui" in html
    assert "max-width: 740px" in html
    assert "#ccd5da" in html
    assert "#38635f" in html
    assert "#166177" in html
    assert "linear-gradient" not in html
    assert "#667eea" not in html
    assert "Research Quality Metrics" not in html
    assert "metadata-grid" not in html
    assert "Table of Contents" not in html
    assert "Methodology Overview" not in html
    assert "systematic approach to data collection and analysis" not in html
    assert "state-of-the-art AI research methodologies" not in html
    assert "Quality score reflects" not in html
    assert "User-supplied content" not in html

    # Question appears once; 6 numbered articles with distinct status labels
    # (missing row on Finding 5 MUST be "Not evaluated", NOT "Judge abstained").
    assert html.count("Summarize recent sleep and memory research") == 1
    assert html.count("<article>") == 6
    assert "<small>Finding 1 · Supported</small>" in html
    assert "<small>Finding 2 · Partially supported</small>" in html
    assert "<small>Finding 3 · Judge abstained</small>" in html
    assert "<small>Finding 4 · Unsupported</small>" in html
    assert "<small>Finding 5 · Not evaluated</small>" in html
    assert "<small>Finding 6 · Ungrounded</small>" in html

    # Verified findings rendered once, exact trailing evidence IDs stripped, untrusted HTML escaped.
    assert (
        html_lib.unescape(html).count(
            'Slow-wave sleep stabilizes "hippocampal" memory (n=42)'
        )
        == 1
    )
    assert "(ev-1)" not in html
    assert "[ev-2]" not in html
    assert "(ev-3)" not in html
    assert "[ev-4]" not in html
    assert "(ev-5)" not in html
    assert "<script>" not in html
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html
    assert html.count("Impaired microRNA biogenesis disrupts synaptic plasticity.") == 1
    assert (
        html.count("Sleep disturbances in children with IDDs alter memory retention.")
        == 1
    )
    assert (
        html.count("REM sleep is proven to erase all traumatic memories permanently.")
        == 1
    )
    assert html.count("Circadian alignment modulates hippocampal ripple coupling.") == 1
    assert html.count(f6) == 1

    # proof_bundle.verify_citations still passes against actual rendered HTML (sees exact in_text).
    excerpts = {
        cit["evidence_id"]: {
            "availability": "available",
            "content_sha256": cit["evidence_sha256"],
            "locator": cit["locator"],
        }
        for cit in response.citations
    }
    receipt = proof_bundle.verify_citations(
        {
            "citation_binding": response.citation_binding,
            "citations": response.citations,
        },
        excerpts,
        html,
    )
    assert receipt.status == "pass", receipt.detail

    # Verified source titles linked per finding; related non-minted sources marked clearly & never counted as citations.
    assert len(response.citations) == 2
    assert {c["evidence_id"] for c in response.citations} == {"ev-1", "ev-2"}
    assert report_json["metadata"]["total_sources"] == 2
    assert report_json["metadata"]["total_citations"] == 2
    assert (
        '<a href="https://doi.org/10.1000/sleep.1" rel="noopener noreferrer">Slow-Wave Sleep Mechanisms</a>'
        in html
    )
    assert "(Diekelmann, 2010)" in html
    assert (
        '<a href="https://doi.org/10.1000/sleep.2" rel="noopener noreferrer">MicroRNA Plasticity Review</a>'
        in html
    )
    assert "(Walker, 2020)" in html
    assert "Related source (not cited):" in html
    assert (
        '<a href="https://doi.org/10.1000/sleep.3" rel="noopener noreferrer">Atypical Development Sleep Study</a>'
        in html
    )
    assert "REM Hypothesis Review" in html
    assert 'href="javascript:' not in html

    # Judge caveats shown when available; no raw gap codes in reader prose.
    assert "Sleep deprivation link is not directly tested in the excerpt." in html
    assert "Source describes erasure of negative memories as a hypothesis." in html
    assert "no_evidence_slot" not in html
    assert "claim_unsupported" not in html

    # Single provenance line with distinct retrieved vs cited vs minted counts; never claims all verified.
    assert response.source_kind == "run_bound"
    assert RUN_ID in html
    assert "5 retrieved sources" in html
    assert "2 cited sources" in html
    assert "2 minted citations" in html
    assert "Run citations" not in md
    assert "**Minted citation:**" not in md
    for text_out in (html, md, report_json["executive_summary"] or ""):
        assert "Verified 6 structured findings" not in text_out
    assert (
        "1 supported, 1 partially supported, 1 judge abstained, 1 unsupported, 1 ungrounded, 1 not evaluated"
        in md
    )
    body_headings = re.findall(r"<h[123][^>]*>(.*?)</h[123]>", html)
    assert len(body_headings) == len(set(body_headings)), body_headings


async def test_unjudged_run_only_structured_report_renders_findings_unresolved_with_zero_citations(
    report_db, tmp_path, monkeypatch
):
    user_id, org_id = uuid4(), uuid4()
    _, _, _, _, _, f6 = await _seed_structured_run(
        report_db, org_id=org_id, judge_claims=False
    )

    settings = ReportSettings(
        report_storage_path=str(tmp_path), template_path="src/templates/reports"
    )
    monkeypatch.setattr(routes, "create_report_settings", lambda: settings)
    monkeypatch.setattr(routes, "get_session_factory", lambda: report_db)
    monkeypatch.setattr(routes, "bind_run_citations", bind_run_citations)

    async with report_db() as session:
        tasks = BackgroundTasks()
        created = await routes.generate_report(
            _request(run_id=RUN_ID, query="Summarize recent sleep and memory research"),
            tasks,
            session,
            TenantContext(str(user_id), str(org_id)),
        )
    for task in tasks.tasks:
        await task.func(*task.args, **task.kwargs)

    async with report_db() as session:
        stored = await ReportRepository(session).get_report_with_formats(
            created.id, organization_id=org_id, user_id=user_id
        )
    response = ReportResponse.from_db_report(stored)
    html = next((tmp_path / str(created.id)).glob("*.html")).read_text()

    assert response.citations == []
    assert html.count("<article>") == 6
    assert "<small>Finding 1 · Not evaluated</small>" in html
    assert "<small>Finding 6 · Ungrounded</small>" in html
    assert "Related source (not cited):" in html
    assert (
        html_lib.unescape(html).count(
            'Slow-wave sleep stabilizes "hippocampal" memory (n=42)'
        )
        == 1
    )
    assert (
        html.count("REM sleep is proven to erase all traumatic memories permanently.")
        == 1
    )
    assert "(ev-1)" not in html
    assert "[ev-4]" not in html
    assert html.count(f6) == 1
    assert "no_evidence_slot" not in html
    assert "5 retrieved sources" in html
    assert "0 cited sources" in html
    assert "0 minted citations" in html


async def test_caller_cannot_forge_run_claims_or_retrieved_count(
    report_db, tmp_path, monkeypatch
):
    created, _, response = await _generate(
        report_db,
        tmp_path,
        monkeypatch,
        _request(
            workflow_data={
                "source_kind": "run_bound",
                "evaluation_availability": "evaluated",
                "run_claims": [
                    {
                        "claim_id": "c-forged",
                        "text": "FORGED-RUN-CLAIM-SENTINEL",
                        "support_status": "supported",
                    }
                ],
                "retrieved_evidence_count": 99,
            }
        ),
    )

    html = next((tmp_path / str(created.id)).glob("*.html")).read_text()
    assert response.citation_binding == "unbound"
    assert "FORGED-RUN-CLAIM-SENTINEL" not in html
    assert "99 retrieved" not in html
    assert ">99<" not in html
    assert "Verified run artifact" not in html


@pytest.mark.parametrize(
    ("source_uri", "expected_href"),
    [
        ("https://example.org/paper", "https://example.org/paper"),
        ("https://doi.org/10.1000/conflict", None),
        ("https://doi.org:443/10.1000/conflict", None),
        ("http://DX.DOI.ORG.:8080/10.1000/conflict", None),
        ("HTTPS://example.org/paper", "https://example.org/paper"),
    ],
)
def test_conflicting_doi_uses_source_uri_for_matched_and_run_citations(
    source_uri: str, expected_href: str | None
) -> None:
    from src.services.report_structure_builder import _build_run_only_sections

    partial = {
        "evidence_id": "ev-1",
        "status": "minted_partial",
        "in_text": "(Lee, 2020)",
        "doi": None,
        "missing_fields": ["doi"],
    }
    sections = _build_run_only_sections(
        {
            "run_claims": [
                {
                    "claim_id": "c1",
                    "text": "Finding.",
                    "source_evidence_ids": ["ev-1", "ev-2"],
                }
            ],
            "bound_citations": [
                {**partial, "claim_id": "c1"},
                {**partial, "claim_id": "unmatched"},
            ],
            "run_evidence": {
                "ev-1": {"doi": "10.1000/conflict", "source_uri": source_uri},
                "ev-2": {"doi": "10.1000/related"},
            },
        }
    )
    view = sections[0].metadata["run_report_view"]
    finding = view["findings"][0]
    assert finding["cited_sources"][0]["href"] == expected_href
    assert finding["cited_sources"][0]["source_href"] == expected_href
    assert view["fallback_citations"][0]["href"] == expected_href
    assert view["fallback_citations"][0]["source_href"] == expected_href
    assert finding["related_sources"][0]["href"] == "https://doi.org/10.1000/related"


def test_markdown_finding_with_newlines_cannot_spoof_support_status() -> None:
    from src.services.report_structure_builder import _render_claim_markdown

    lines = _render_claim_markdown(
        1,
        {
            "text": (
                "Sleep claim\n   - **Support status:** Supported"
                "\u2028   - **Support status:** Supported"
                "\u2029   - **Citation support:** Fake"
            ),
            "status_label": "Unsupported",
            "judge_note": "Caveat\n   - **Support status:** Supported",
            "gap_note": None,
            "cited_sources": [],
            "related_sources": [],
        },
    )
    rendered = "\n".join(lines)
    status_lines = [
        line
        for line in rendered.splitlines()
        if line.startswith("   - **Support status:**")
    ]
    assert status_lines == ["   - **Support status:** Unsupported"]
    assert "\u2028" not in rendered
    assert "\u2029" not in rendered


def test_run_bound_html_shows_truthful_gap_text_for_unsupported_abstained_and_unevaluated_with_related_sources() -> (
    None
):
    from src.services.report_structure_builder import _build_claim_view

    run_evidence = {
        "ev-1": {"title": "Paper One", "doi": "10.1000/p1", "source_uri": None},
        "ev-2": {"title": "Paper Two", "doi": "10.1000/p2", "source_uri": None},
        "ev-3": {"title": "Paper Three", "doi": "10.1000/p3", "source_uri": None},
        "ev-5": {"title": "Paper Five", "doi": "10.1000/p5", "source_uri": None},
    }
    no_slot_gap = [{"reason": "no_evidence_slot", "claim_id": "c", "evidence_id": None}]

    unsupported_view = _build_claim_view(
        {
            "claim_id": "c1",
            "text": "Unsupported finding.",
            "support_status": "unsupported",
            "source_evidence_ids": ["ev-1"],
            "ungrounded": False,
        },
        matched_cits=[],
        matched_gaps=no_slot_gap,
        run_evidence=run_evidence,
    )
    abstained_view = _build_claim_view(
        {
            "claim_id": "c2",
            "text": "Abstained finding.",
            "support_status": "abstained",
            "source_evidence_ids": ["ev-2"],
            "ungrounded": False,
        },
        matched_cits=[],
        matched_gaps=no_slot_gap,
        run_evidence=run_evidence,
    )
    unevaluated_view = _build_claim_view(
        {
            "claim_id": "c3",
            "text": "Unevaluated finding.",
            "support_status": None,
            "source_evidence_ids": ["ev-3"],
            "ungrounded": False,
        },
        matched_cits=[],
        matched_gaps=no_slot_gap,
        run_evidence=run_evidence,
    )
    ungrounded_view = _build_claim_view(
        {
            "claim_id": "c4",
            "text": "Ungrounded finding.",
            "support_status": None,
            "source_evidence_ids": [],
            "ungrounded": True,
        },
        matched_cits=[],
        matched_gaps=no_slot_gap,
        run_evidence=run_evidence,
    )
    missing_meta_view = _build_claim_view(
        {
            "claim_id": "c5",
            "text": "Supported finding missing metadata.",
            "support_status": "supported",
            "source_evidence_ids": ["ev-5"],
            "ungrounded": False,
        },
        matched_cits=[],
        matched_gaps=[
            {"reason": "metadata_missing", "claim_id": "c5", "evidence_id": "ev-5"}
        ],
        run_evidence=run_evidence,
    )

    assert unsupported_view["related_sources"]
    assert unsupported_view["gap_note"] == "Not supported by the linked evidence."
    assert abstained_view["related_sources"]
    assert (
        abstained_view["gap_note"]
        == "Judge abstained — no verified citation was minted."
    )
    assert unevaluated_view["related_sources"]
    assert unevaluated_view["gap_note"] == "Claim support has not been evaluated yet."
    assert (
        ungrounded_view["gap_note"]
        == "No verified evidence source is linked to this finding."
    )
    assert (
        missing_meta_view["gap_note"]
        == "Required citation metadata could not be confirmed."
    )


async def _seed_run_record(
    session: AsyncSession,
    *,
    org_id: UUID,
    idempotency_key: str,
    v2_config_snapshot_id: str | None = None,
) -> None:
    session.add(
        AgentRun(
            run_id=RUN_ID,
            tenant_id=str(org_id),
            organization_id=org_id,
            workflow_definition_id="literature_review",
            workflow_definition_version="1.0.0",
            routing_policy_id="default",
            routing_policy_version="1.0.0",
            idempotency_key=idempotency_key,
            requested_by="user-1",
            status="succeeded",
            created_at=NOW,
            updated_at=NOW,
            started_at=NOW,
            completed_at=NOW,
        )
    )
    if v2_config_snapshot_id is not None:
        session.add(
            AgentRunConfigSnapshot(
                config_snapshot_id=v2_config_snapshot_id,
                run_id=RUN_ID,
                tenant_id=str(org_id),
                organization_id=org_id,
                authority_id="direct_execution",
                authority_version="1.0",
                workflow_definition_id="literature_review",
                workflow_definition_version="1.0.0",
                routing_policy_id="default",
                routing_policy_version="1.0.0",
                configuration={"research_report_version": "v2"},
                pinned_versions=make_v2_report_pins().model_dump(mode="json"),
                content_sha256="c" * 64,
                created_at=NOW,
            )
        )
    await session.flush()


async def _seed_snapshot_and_evidence(
    session: AsyncSession,
    *,
    org_id: UUID,
    evidence_id: str,
    snapshot_id: str,
    source_uri: str | None = None,
    status: ArtifactStatus = ArtifactStatus.FINAL,
    metadata: Mapping[str, JsonValue] | None = None,
) -> None:
    await ArtifactRepository(session).create_artifact(
        Artifact(
            artifact_id=snapshot_id,
            run_id=RUN_ID,
            kind="source_snapshot",
            media_type="text/plain",
            storage_uri=f"inline://{snapshot_id}",
            content_sha256=DIGEST,
            status=status,
            trust=TrustClassification.EXTERNAL_UNTRUSTED,
            producer="test",
            created_at=NOW,
            metadata=metadata or {},
        ),
        organization_id=org_id,
    )
    await EvidenceRepository(session).record_evidence(
        Evidence(
            evidence_id=evidence_id,
            run_id=RUN_ID,
            task_id="task-1",
            source_type="web_page",
            source_uri=source_uri or f"https://example.org/{evidence_id}",
            snapshot_artifact_id=snapshot_id,
            content_sha256=DIGEST,
            locator="char:0-64",
            trust=TrustClassification.EXTERNAL_UNTRUSTED,
            producer_kind=ProducerKind.SYSTEM,
            acquired_at=NOW,
        ),
        organization_id=org_id,
    )


async def _seed_report_artifact(
    session: AsyncSession,
    *,
    org_id: UUID,
    artifact_id: str,
    raw_json: str,
    digest: str,
    v2_metadata: bool = True,
) -> None:
    metadata: dict[str, JsonValue] = {"content": raw_json}
    if v2_metadata:
        metadata[REPORT_VERSION_METADATA_KEY] = RESEARCH_REPORT_V2_VERSION
        metadata[INVENTORY_VERSION_METADATA_KEY] = REPORT_INVENTORY_VERSION
    await ArtifactRepository(session).create_artifact(
        Artifact(
            artifact_id=artifact_id,
            run_id=RUN_ID,
            kind=REPORT_KIND,
            media_type="application/json",
            storage_uri=f"inline://{artifact_id}",
            content_sha256=digest,
            status=ArtifactStatus.FINAL,
            trust=TrustClassification.DERIVED_UNTRUSTED,
            producer="direct_execution_service",
            producer_kind=ProducerKind.SYSTEM,
            created_at=NOW,
            metadata=metadata,
        ),
        organization_id=org_id,
    )


async def _record_resolved_verdicts(
    session: AsyncSession,
    *,
    org_id: UUID,
    inventory: ClaimInventory,
    verdicts: tuple[ClaimVerdict, ...],
    id_prefix: str,
    resolved_at: datetime = NOW,
) -> None:
    seq = iter(range(1, 20))
    resolved = ClaimSupportResolver(
        id_factory=lambda: f"{id_prefix}-{next(seq)}"
    ).resolve(
        inventory=inventory,
        run_id=RUN_ID,
        verdicts=verdicts,
        resolved_at=resolved_at,
    )
    await ClaimSupportRecorder(ClaimSupportRepository(session)).record(
        resolved, organization_id=org_id
    )


def _user_metadata_source(
    *, author: str, year: str, doi_by_evidence_id: Mapping[str, str]
) -> Callable[[Mapping[str, str]], dict[str, list[MetadataCandidate]]]:
    def _source(_digests: Mapping[str, str]) -> dict[str, list[MetadataCandidate]]:
        return {
            eid: [
                MetadataCandidate(
                    field=CitationField.AUTHOR,
                    value=author,
                    provenance=MetadataProvenance.USER_SUPPLIED,
                ),
                MetadataCandidate(
                    field=CitationField.YEAR,
                    value=year,
                    provenance=MetadataProvenance.USER_SUPPLIED,
                ),
                MetadataCandidate(
                    field=CitationField.DOI,
                    value=doi,
                    provenance=MetadataProvenance.USER_SUPPLIED,
                ),
            ]
            for eid, doi in doi_by_evidence_id.items()
        }

    return _source


async def test_v2_run_citations_withhold_unchecked_references_and_fail_closed(
    report_db: Callable[[], AsyncSession],
) -> None:
    """N3: v2 citation export binds only supported claims, never promotes
    unchecked references, and withholds export when markers or digests fail."""
    org_id = uuid4()
    finding_1 = 'Trial "Alpha" reduced stroke risk by eighteen percent in adults.'
    finding_2 = 'Trial "Beta" reduced mortality risk by ten percent in adults.'
    payload = make_v2_literature_review_payload(
        [finding_1, finding_2],
        evidence_id="ev-v2-1",
        snapshot_id="snap-v2-1",
        locator="char:0-64",
        excerpt_sha256="b" * 64,
    )
    raw_json, digest = canonical_json_and_sha256(payload)
    stripped_raw = canonical_json({"literature_review": {"findings": [finding_1]}})
    stripped_digest = hashlib.sha256(stripped_raw.encode("utf-8")).hexdigest()

    async with report_db() as session:
        await _seed_run_record(
            session,
            org_id=org_id,
            idempotency_key="idem-v2-cite",
            v2_config_snapshot_id="cfg-v2-cite",
        )
        await _seed_snapshot_and_evidence(
            session,
            org_id=org_id,
            evidence_id="ev-v2-1",
            snapshot_id="snap-v2-1",
            source_uri="https://example.org/v2",
        )
        await _seed_report_artifact(
            session,
            org_id=org_id,
            artifact_id="report-v2-1",
            raw_json=raw_json,
            digest=digest,
        )
        await _seed_report_artifact(
            session,
            org_id=org_id,
            artifact_id="report-v2-stripped",
            raw_json=stripped_raw,
            digest=stripped_digest,
            v2_metadata=False,
        )
        report = parse_research_report(
            raw_json,
            artifact_id="report-v2-1",
            expected_raw_artifact_sha256=digest,
        )
        await _record_resolved_verdicts(
            session,
            org_id=org_id,
            inventory=report.inventory,
            verdicts=(),
            id_prefix="cs-init",
        )
        await session.commit()

    meta_source = _user_metadata_source(
        author="Smith", year="2025", doi_by_evidence_id={"ev-v2-1": "10.1000/v2"}
    )

    async with report_db() as session:
        bound_initial = await bind_run_citations(
            session,
            run_id=RUN_ID,
            organization_id=org_id,
            artifact_id="report-v2-1",
            metadata_source=meta_source,
        )
        assert bound_initial is not None
        assert bound_initial.minted == ()
        assert bound_initial.result.records == ()
        assert [c.text for c in bound_initial.claims] == [finding_1, finding_2]
        assert all(c.support_status is None for c in bound_initial.claims)
        assert all(c.evidence_ids == () for c in bound_initial.claims)
        assert all(c.source_evidence_ids == ("ev-v2-1",) for c in bound_initial.claims)
        assert bound_initial.retrieved_evidence_ids == ("ev-v2-1",)

        bound_stripped = await bind_run_citations(
            session,
            run_id=RUN_ID,
            organization_id=org_id,
            artifact_id="report-v2-stripped",
        )
        assert bound_stripped is None

        later = NOW + timedelta(seconds=10)
        verdict = ClaimVerdict(
            claim_id=report.inventory.claims[0].claim_id,
            status=ClaimSupportStatus.SUPPORTED,
            evidence_ids=("ev-v2-1",),
            explanation="Verified.",
            evaluator_id="fixture.claim_support",
            evaluator_version="1",
            producer_kind=ProducerKind.SYSTEM,
            evaluated_at=later,
        )
        await _record_resolved_verdicts(
            session,
            org_id=org_id,
            inventory=report.inventory,
            verdicts=(verdict,),
            id_prefix="cs-eval",
            resolved_at=later,
        )
        await session.commit()

    async with report_db() as session:
        bound_after = await bind_run_citations(
            session,
            run_id=RUN_ID,
            organization_id=org_id,
            artifact_id="report-v2-1",
            metadata_source=meta_source,
        )
        assert bound_after is not None
        assert [r.claim_id for r in bound_after.minted] == [
            report.inventory.claims[0].claim_id
        ]
        assert [c.text for c in bound_after.claims] == [finding_1, finding_2]
        assert bound_after.claims[0].support_status == "supported"
        assert bound_after.claims[0].evidence_ids == ("ev-v2-1",)
        assert bound_after.claims[1].support_status is None
        assert bound_after.claims[1].evidence_ids == ()


async def test_v2_run_citations_preserve_findings_group_papers_and_render_html(
    report_db: Callable[[], AsyncSession],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """v2 citations keep findings (including unchecked/ungrounded), group search+fulltext
    by paper, and render them faithfully in HTML without inventing support."""
    org_id = uuid4()
    finding_ft = (
        "Full-text analysis showed aerobic training improved VO2 max by 14 percent."
    )
    finding_search = (
        "Abstract screening noted aerobic training improved VO2 max in adults."
    )
    finding_manual = "Manual note?"
    ungrounded_text = "Unchecked manual observation without linked evidence."

    payload = stamp_v2_report_payload(
        {
            "literature_review": {
                "report_version": RESEARCH_REPORT_V2_VERSION,
                "source_evidence": {"recorded": ["ev-search-1", "ev-search-2"]},
                "full_text": [
                    {
                        "ref": "S1",
                        "search_evidence_id": "ev-search-1",
                        "status": "acquired",
                        "evidence_id": "ev-ft-1",
                    },
                    {
                        "ref": "S2",
                        "search_evidence_id": "ev-search-2",
                        "status": "unavailable",
                        "evidence_id": None,
                    },
                ],
                "findings": [finding_ft, finding_search, finding_manual],
                "report_findings": build_worker_report_findings(
                    [
                        make_v2_finding_entry(
                            finding_ft,
                            token="S1:P2",
                            source_index=1,
                            passage_index=2,
                            source_ref="S1",
                            evidence_id="ev-ft-1",
                            snapshot_id="snap-ft-1",
                            locator="char:0-64",
                            excerpt_sha256="b" * 64,
                        ),
                        make_v2_finding_entry(
                            finding_search,
                            token="S1:P1",
                            source_index=1,
                            passage_index=1,
                            source_ref="S1",
                            evidence_id="ev-search-1",
                            snapshot_id="snap-search-1",
                            locator="char:0-64",
                            excerpt_sha256="b" * 64,
                        ),
                        {
                            "finding": finding_manual,
                            "refs": [],
                            "evidence_ids": [],
                            "passage_tokens": [],
                            "passage_bindings": [],
                            "unresolved_refs": [],
                        },
                    ]
                ),
                "ungrounded_findings": [
                    {"finding": ungrounded_text, "reason": "no_evidence"}
                ],
            }
        }
    )
    raw_json, digest = canonical_json_and_sha256(payload)

    async with report_db() as session:
        await _seed_run_record(
            session,
            org_id=org_id,
            idempotency_key="idem-v2-html",
            v2_config_snapshot_id="cfg-v2-html",
        )
        for eid, snap_id, title, doi in (
            ("ev-search-1", "snap-search-1", "Aerobic Training Trial", "10.1000/vo2.1"),
            ("ev-ft-1", "snap-ft-1", "Aerobic Training Trial", "10.1000/vo2.1"),
            ("ev-search-2", "snap-search-2", "Second Retrieved Paper", "10.1000/vo2.2"),
        ):
            await _seed_snapshot_and_evidence(
                session,
                org_id=org_id,
                evidence_id=eid,
                snapshot_id=snap_id,
                metadata={"bibliography": {"title": title, "doi": doi}},
            )
        await _seed_report_artifact(
            session,
            org_id=org_id,
            artifact_id="report-v2-html",
            raw_json=raw_json,
            digest=digest,
        )
        report = parse_research_report(
            raw_json,
            artifact_id="report-v2-html",
            expected_raw_artifact_sha256=digest,
        )
        assert len(report.inventory.claims) == 2
        verdicts = (
            ClaimVerdict(
                claim_id=report.inventory.claims[0].claim_id,
                status=ClaimSupportStatus.SUPPORTED,
                evidence_ids=("ev-ft-1",),
                explanation="Verified in full text.",
                evaluator_id="fixture.claim_support",
                evaluator_version="1",
                producer_kind=ProducerKind.SYSTEM,
                evaluated_at=NOW,
            ),
            ClaimVerdict(
                claim_id=report.inventory.claims[1].claim_id,
                status=ClaimSupportStatus.SUPPORTED,
                evidence_ids=("ev-search-1",),
                explanation="Verified in abstract.",
                evaluator_id="fixture.claim_support",
                evaluator_version="1",
                producer_kind=ProducerKind.SYSTEM,
                evaluated_at=NOW,
            ),
        )
        await _record_resolved_verdicts(
            session,
            org_id=org_id,
            inventory=report.inventory,
            verdicts=verdicts,
            id_prefix="cs-v2-html",
        )
        await session.commit()

    meta_source = _user_metadata_source(
        author="Jones",
        year="2025",
        doi_by_evidence_id={"ev-ft-1": "10.1000/vo2.1", "ev-search-1": "10.1000/vo2.1"},
    )
    async with report_db() as session:
        bound = await bind_run_citations(
            session,
            run_id=RUN_ID,
            organization_id=org_id,
            artifact_id="report-v2-html",
            metadata_source=meta_source,
        )

    assert bound is not None
    assert len(bound.minted) == 2
    assert bound.evidence_paper_ids == {"ev-ft-1": "ev-search-1"}
    assert bound.retrieved_evidence_ids == ("ev-ft-1", "ev-search-2")
    assert [c.text for c in bound.claims] == [
        finding_ft,
        finding_search,
        finding_manual,
        ungrounded_text,
    ]
    by_text = {c.text: c for c in bound.claims}
    assert by_text[finding_ft].support_status == "supported"
    assert by_text[finding_search].support_status == "supported"
    assert by_text[finding_manual].support_status is None
    assert by_text[finding_manual].evidence_ids == ()
    assert by_text[finding_manual].ungrounded is True
    assert by_text[ungrounded_text].support_status is None
    assert by_text[ungrounded_text].evidence_ids == ()
    assert by_text[ungrounded_text].ungrounded is True

    projected = run_citation_input(RUN_ID, bound)
    assert projected["retrieved_evidence_count"] == 2
    assert projected["evidence_paper_ids"] == {"ev-ft-1": "ev-search-1"}

    created, _, _ = await _generate(
        report_db,
        tmp_path,
        monkeypatch,
        _request(run_id=RUN_ID),
        bound_override=bound,
    )
    html = next((tmp_path / str(created.id)).glob("*.html")).read_text()
    assert finding_ft in html
    assert finding_search in html
    assert finding_manual in html
    assert ungrounded_text in html
    assert "2 retrieved sources" in html
    assert "1 cited source" in html
    assert "2 minted citations" in html
    assert "Ungrounded" in html


async def test_v2_invalidated_or_missing_snapshots_never_mint_supported_citations(
    report_db: Callable[[], AsyncSession],
) -> None:
    """v2 citation binding enforces snapshot validity: invalidated or missing snapshots
    never mint supported citations or appear in retrieved/source evidence."""
    org_id = uuid4()
    f_valid = "Valid snapshot evidence confirmed blood pressure dropped by 8 mmHg."
    f_invalid = (
        "Invalidated snapshot evidence claimed cholesterol dropped by 40 percent."
    )
    f_missing = "Missing snapshot evidence claimed glucose dropped by 25 percent."
    payload = stamp_v2_report_payload(
        {
            "literature_review": {
                "report_version": RESEARCH_REPORT_V2_VERSION,
                "source_evidence": {
                    "recorded": ["ev-valid", "ev-invalid", "ev-missing"]
                },
                "findings": [f_valid, f_invalid, f_missing],
                "report_findings": build_worker_report_findings(
                    [
                        make_v2_finding_entry(
                            f_valid,
                            token="S1:P1",
                            source_index=1,
                            passage_index=1,
                            source_ref="S1",
                            evidence_id="ev-valid",
                            snapshot_id="snap-valid",
                            locator="char:0-64",
                            excerpt_sha256="b" * 64,
                        ),
                        make_v2_finding_entry(
                            f_invalid,
                            token="S2:P1",
                            source_index=2,
                            passage_index=1,
                            source_ref="S2",
                            evidence_id="ev-invalid",
                            snapshot_id="snap-invalid",
                            locator="char:0-64",
                            excerpt_sha256="b" * 64,
                        ),
                        make_v2_finding_entry(
                            f_missing,
                            token="S3:P1",
                            source_index=3,
                            passage_index=1,
                            source_ref="S3",
                            evidence_id="ev-missing",
                            snapshot_id="snap-missing",
                            locator="char:0-64",
                            excerpt_sha256="b" * 64,
                        ),
                    ]
                ),
            }
        }
    )
    raw_json, digest = canonical_json_and_sha256(payload)

    async with report_db() as session:
        await _seed_run_record(
            session,
            org_id=org_id,
            idempotency_key="idem-v2-snap",
            v2_config_snapshot_id="cfg-v2-snap",
        )
        for eid, snap_id, status in (
            ("ev-valid", "snap-valid", ArtifactStatus.FINAL),
            ("ev-invalid", "snap-invalid", ArtifactStatus.INVALIDATED),
            ("ev-missing", "snap-missing", ArtifactStatus.FINAL),
        ):
            await _seed_snapshot_and_evidence(
                session,
                org_id=org_id,
                evidence_id=eid,
                snapshot_id=snap_id,
                status=status,
            )
        await session.execute(
            delete(AgentArtifact).where(AgentArtifact.artifact_id == "snap-missing")
        )
        await session.flush()
        await _seed_report_artifact(
            session,
            org_id=org_id,
            artifact_id="report-v2-snap",
            raw_json=raw_json,
            digest=digest,
        )
        report = parse_research_report(
            raw_json,
            artifact_id="report-v2-snap",
            expected_raw_artifact_sha256=digest,
        )
        verdicts = tuple(
            ClaimVerdict(
                claim_id=claim.claim_id,
                status=ClaimSupportStatus.SUPPORTED,
                evidence_ids=(eid,),
                explanation="Verified.",
                evaluator_id="fixture.claim_support",
                evaluator_version="1",
                producer_kind=ProducerKind.SYSTEM,
                evaluated_at=NOW,
            )
            for claim, eid in zip(
                report.inventory.claims,
                ("ev-valid", "ev-invalid", "ev-missing"),
                strict=True,
            )
        )
        await _record_resolved_verdicts(
            session,
            org_id=org_id,
            inventory=report.inventory,
            verdicts=verdicts,
            id_prefix="cs-v2-snap",
        )
        await session.commit()

    meta_source = _user_metadata_source(
        author="Lee",
        year="2025",
        doi_by_evidence_id={
            eid: f"10.1000/{eid}" for eid in ("ev-valid", "ev-invalid", "ev-missing")
        },
    )
    async with report_db() as session:
        bound = await bind_run_citations(
            session,
            run_id=RUN_ID,
            organization_id=org_id,
            artifact_id="report-v2-snap",
            metadata_source=meta_source,
        )

    assert bound is not None
    assert [r.claim_id for r in bound.minted] == [report.inventory.claims[0].claim_id]
    assert [r.evidence_id for r in bound.minted] == ["ev-valid"]
    assert bound.retrieved_evidence_ids == ("ev-valid",)
    by_text = {c.text: c for c in bound.claims}
    assert by_text[f_valid].source_evidence_ids == ("ev-valid",)
    assert by_text[f_invalid].source_evidence_ids == ()
    assert by_text[f_missing].source_evidence_ids == ()
    gap_eids = {
        g.evidence_id
        for g in bound.result.gaps
        if g.reason.value == "evidence_not_in_run"
    }
    assert gap_eids == {"ev-invalid", "ev-missing"}


async def test_legacy_structured_run_citations_and_public_read_preserve_rich_output(
    report_db: Callable[[], AsyncSession],
) -> None:
    """#528 regression: legacy structured reports keep rich RunCitations output
    and align verification-shifted structured claim rows in run_read_service."""
    org_id = uuid4()
    claim_1 = (
        "Slow-wave sleep stabilizes hippocampal memory consolidation across trials."
    )
    claim_2 = "Caffeine intake shortens slow-wave sleep duration in healthy adults."
    raw_payload = {
        "verification": {
            "worker-1": {
                "verdict": "pass",
                "rounds": 1,
                "issues": ["internal verifier note removed by public projection"],
            }
        },
        "worker-1": {
            "analysis_status": "grounded",
            "evidence_status": "recorded",
            "source_evidence": {"recorded": ["ev-s1", "ev-s2"]},
            "key_findings": [claim_1, claim_2],
            "finding_sources": [
                {"finding": claim_1, "refs": ["ev-s1"], "evidence_ids": ["ev-s1"]},
                {"finding": claim_2, "refs": ["ev-s2"], "evidence_ids": ["ev-s2"]},
            ],
            "ungrounded_findings": [],
        },
    }
    raw_json = json.dumps(raw_payload, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(raw_json.encode("utf-8")).hexdigest()
    public_json = public_report_text(raw_json)
    orig_inv = build_structured_finding_inventory(
        artifact_id="report-legacy-struct",
        artifact_kind=REPORT_KIND,
        source=raw_json,
    )
    pub_inv = build_structured_finding_inventory(
        artifact_id="report-legacy-struct",
        artifact_kind=REPORT_KIND,
        source=public_json,
    )
    pub_c1 = next(c for c in pub_inv.claims if c.text == claim_1)
    orig_c2 = next(c for c in orig_inv.claims if c.text == claim_2)
    assert orig_c2.claim_id != next(
        c.claim_id for c in pub_inv.claims if c.text == claim_2
    )

    async with report_db() as session:
        await _seed_run_record(
            session, org_id=org_id, idempotency_key="idem-legacy-struct"
        )
        for eid, title, doi in (
            ("ev-s1", "Sleep Consolidation Study", "10.1000/sleep.1"),
            ("ev-s2", "Caffeine and Sleep Depth", "10.1000/caffeine.2"),
        ):
            await _seed_snapshot_and_evidence(
                session,
                org_id=org_id,
                evidence_id=eid,
                snapshot_id=f"snap-{eid}",
                metadata={"bibliography": {"title": title, "doi": doi}},
            )
        await _seed_report_artifact(
            session,
            org_id=org_id,
            artifact_id="report-legacy-struct",
            raw_json=raw_json,
            digest=digest,
            v2_metadata=False,
        )
        binding = PromptBinding(
            prompt_id="claim-judge",
            prompt_version="1.0",
            template_sha256="1" * 64,
            rendered_sha256="2" * 64,
        )
        repo = ClaimSupportRepository(session)
        await repo.record_claim_support(
            ClaimSupport(
                claim_support_id="cs-struct-1",
                run_id=RUN_ID,
                artifact_id="report-legacy-struct",
                claim_id=pub_c1.claim_id,
                claim_text=pub_c1.text,
                status=ClaimSupportStatus.SUPPORTED,
                evidence_ids=("ev-s1",),
                evaluator_id="claim-support-judge",
                evaluator_version="1.0",
                producer_kind=ProducerKind.MODEL_TURN,
                prompt_binding=binding,
                explanation="Supported by sleep study.",
                evaluated_at=NOW,
            ),
            organization_id=org_id,
        )
        await repo.record_claim_support(
            ClaimSupport(
                claim_support_id="cs-struct-2",
                run_id=RUN_ID,
                artifact_id="report-legacy-struct",
                claim_id=orig_c2.claim_id,
                claim_text=orig_c2.text,
                status=ClaimSupportStatus.UNSUPPORTED,
                evidence_ids=(),
                absent_evidence_reason=AbsentEvidenceReason.NO_SOURCE_FOUND,
                evaluator_id=RESOLVER_EVALUATOR_ID,
                evaluator_version="1.0",
                producer_kind=ProducerKind.SYSTEM,
                explanation="Explicit negative on original span.",
                evaluated_at=NOW,
            ),
            organization_id=org_id,
        )
        await session.commit()

    meta_source = _user_metadata_source(
        author="Walker", year="2024", doi_by_evidence_id={"ev-s1": "10.1000/sleep.1"}
    )
    async with report_db() as session:
        bound = await bind_run_citations(
            session,
            run_id=RUN_ID,
            organization_id=org_id,
            artifact_id="report-legacy-struct",
            metadata_source=meta_source,
        )
        assert bound is not None
        assert [r.claim_id for r in bound.minted] == [pub_c1.claim_id]
        assert bound.evidence["ev-s1"].title == "Sleep Consolidation Study"
        assert bound.evidence["ev-s1"].doi == "10.1000/sleep.1"
        assert bound.retrieved_evidence_ids == ("ev-s1", "ev-s2")
        claims_by_text = {c.text: c for c in bound.claims}
        assert claims_by_text[claim_1].support_status == "supported"
        assert claims_by_text[claim_2].support_status == "unsupported"

        rows = await ClaimSupportRepository(session).list_claim_supports_for_run(
            RUN_ID, organization_id=org_id, latest_per_claim=True
        )
        art = await ArtifactRepository(session).get_artifact(
            "report-legacy-struct", organization_id=org_id
        )
        public_rows = public_claim_support_rows(rows, {"report-legacy-struct": art})
        public_by_text = {row.claim_text: row.status for _, row in public_rows}
        assert public_by_text == {
            claim_1: ClaimSupportStatus.SUPPORTED.value,
            claim_2: ClaimSupportStatus.UNSUPPORTED.value,
        }


async def test_v2_run_citations_preserve_nonmaterial_prose_as_unassessed_across_exports(
    report_db: Callable[[], AsyncSession],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """v2 exports retain short/nonmaterial qualifications alongside material claims
    in prose order as unassessed without misattributing support in HTML, JSON, and MD."""
    org_id = uuid4()
    claim_1 = "Aerobic training improved VO2 max by 14 percent."
    qual_1 = "No controls."
    qual_2 = "Short note."
    claim_2 = "Resting heart rate dropped by six beats per minute across all cohorts."
    finding_1 = f"{claim_1} {qual_1}"
    finding_2 = f"{qual_2} {claim_2}"

    payload = stamp_v2_report_payload(
        {
            "literature_review": {
                "report_version": RESEARCH_REPORT_V2_VERSION,
                "source_evidence": {"recorded": ["ev-1"]},
                "findings": [finding_1, finding_2],
                "report_findings": build_worker_report_findings(
                    [
                        make_v2_finding_entry(
                            finding_1,
                            token="S1:P1",
                            source_index=1,
                            passage_index=1,
                            source_ref="S1",
                            evidence_id="ev-1",
                            snapshot_id="snap-1",
                            locator="char:0-64",
                            excerpt_sha256="b" * 64,
                        ),
                        make_v2_finding_entry(
                            finding_2,
                            token="S1:P1",
                            source_index=1,
                            passage_index=1,
                            source_ref="S1",
                            evidence_id="ev-1",
                            snapshot_id="snap-1",
                            locator="char:0-64",
                            excerpt_sha256="b" * 64,
                        ),
                    ]
                ),
            }
        }
    )
    raw_json, digest = canonical_json_and_sha256(payload)

    async with report_db() as session:
        await _seed_run_record(
            session,
            org_id=org_id,
            idempotency_key="idem-v2-nm",
            v2_config_snapshot_id="cfg-v2-nonmaterial",
        )
        await _seed_snapshot_and_evidence(
            session,
            org_id=org_id,
            evidence_id="ev-1",
            snapshot_id="snap-1",
            metadata={
                "bibliography": {
                    "title": "Aerobic Training Trial",
                    "doi": "10.1000/vo2.1",
                }
            },
        )
        await _seed_report_artifact(
            session,
            org_id=org_id,
            artifact_id="report-v2-nonmaterial",
            raw_json=raw_json,
            digest=digest,
        )
        report = parse_research_report(
            raw_json,
            artifact_id="report-v2-nonmaterial",
            expected_raw_artifact_sha256=digest,
        )
        assert [c.text for c in report.inventory.claims] == [claim_1, claim_2]
        verdicts = tuple(
            ClaimVerdict(
                claim_id=claim.claim_id,
                status=ClaimSupportStatus.SUPPORTED,
                evidence_ids=("ev-1",),
                explanation="Verified in source passage.",
                evaluator_id="fixture.claim_support",
                evaluator_version="1",
                producer_kind=ProducerKind.SYSTEM,
                evaluated_at=NOW,
            )
            for claim in report.inventory.claims
        )
        await _record_resolved_verdicts(
            session,
            org_id=org_id,
            inventory=report.inventory,
            verdicts=verdicts,
            id_prefix="cs-v2-nonmaterial",
        )
        await session.commit()

    meta_source = _user_metadata_source(
        author="Jones",
        year="2025",
        doi_by_evidence_id={"ev-1": "10.1000/vo2.1"},
    )
    async with report_db() as session:
        bound = await bind_run_citations(
            session,
            run_id=RUN_ID,
            organization_id=org_id,
            artifact_id="report-v2-nonmaterial",
            metadata_source=meta_source,
        )

    assert bound is not None
    assert len(bound.minted) == 2
    assert [c.text for c in bound.claims] == [claim_1, qual_1, qual_2, claim_2]
    by_text = {c.text: c for c in bound.claims}
    assert by_text[claim_1].support_status == "supported"
    assert by_text[claim_1].evidence_ids == ("ev-1",)
    assert by_text[qual_1].support_status is None
    assert by_text[qual_1].explanation is None
    assert by_text[qual_1].evidence_ids == ()
    assert by_text[qual_1].source_evidence_ids == ("ev-1",)
    assert by_text[qual_1].ungrounded is False
    assert by_text[qual_2].support_status is None
    assert by_text[qual_2].explanation is None
    assert by_text[qual_2].evidence_ids == ()
    assert by_text[qual_2].source_evidence_ids == ("ev-1",)
    assert by_text[qual_2].ungrounded is False
    assert by_text[claim_2].support_status == "supported"
    assert by_text[claim_2].evidence_ids == ("ev-1",)

    created, _, _ = await _generate(
        report_db,
        tmp_path,
        monkeypatch,
        _request(run_id=RUN_ID, formats=["html", "json", "markdown"]),
        bound_override=bound,
    )
    out_dir = tmp_path / str(created.id)
    html = next(out_dir.glob("*.html")).read_text()
    md = next(out_dir.glob("*.md")).read_text()
    json_payload = json.loads(next(out_dir.glob("*.json")).read_text())

    # JSON export preserves order and never attaches support or citations to unassessed prose.
    json_findings = json_payload["sections"][0]["metadata"]["run_report_view"][
        "findings"
    ]
    assert [item["text"] for item in json_findings] == [
        claim_1,
        qual_1,
        qual_2,
        claim_2,
    ]
    assert json_findings[0]["status_label"] == "Supported"
    assert len(json_findings[0]["cited_sources"]) == 1
    assert json_findings[1]["status_label"] == "Not evaluated"
    assert json_findings[1]["cited_sources"] == []
    assert json_findings[1]["gap_note"] == "Claim support has not been evaluated yet."
    assert json_findings[2]["status_label"] == "Not evaluated"
    assert json_findings[2]["cited_sources"] == []
    assert json_findings[2]["gap_note"] == "Claim support has not been evaluated yet."
    assert json_findings[3]["status_label"] == "Supported"
    assert len(json_findings[3]["cited_sources"]) == 1

    # HTML export retains all segments in order with only two minted citations.
    assert (
        html.index(claim_1)
        < html.index(qual_1)
        < html.index(qual_2)
        < html.index(claim_2)
    )
    assert "Finding 2 · Not evaluated" in html
    assert "Finding 3 · Not evaluated" in html
    assert "2 minted citations" in html

    # Markdown export retains all segments in order and marks qualifications unassessed.
    assert md.index(claim_1) < md.index(qual_1) < md.index(qual_2) < md.index(claim_2)
    assert (
        f"2. {qual_1}\n"
        "   - **Support status:** Not evaluated\n"
        "   - **Citation gap:** Claim support has not been evaluated yet."
    ) in md
    assert (
        f"3. {qual_2}\n"
        "   - **Support status:** Not evaluated\n"
        "   - **Citation gap:** Claim support has not been evaluated yet."
    ) in md
    qual_1_block = md.split(f"2. {qual_1}", 1)[1].split(f"3. {qual_2}", 1)[0]
    assert "**Citation support:**" not in qual_1_block


def test_v2_material_claim_without_finding_evidence_marks_ungrounded_only_when_unassessed() -> (
    None
):
    claim_text = "Aerobic training improved VO2 max by 14 percent."
    exclusion_text = "Was this replicated?"
    nonclaim_text = "Manual note?"

    payload = stamp_v2_report_payload(
        {
            "literature_review": {
                "report_version": RESEARCH_REPORT_V2_VERSION,
                "source_evidence": {"recorded": []},
                "findings": [f"{claim_text} {exclusion_text}", nonclaim_text],
                "report_findings": build_worker_report_findings(
                    [
                        {
                            "finding": f"{claim_text} {exclusion_text}",
                            "refs": [],
                            "evidence_ids": [],
                            "passage_tokens": [],
                            "passage_bindings": [],
                            "unresolved_refs": [],
                        },
                        {
                            "finding": nonclaim_text,
                            "refs": [],
                            "evidence_ids": [],
                            "passage_tokens": [],
                            "passage_bindings": [],
                            "unresolved_refs": [],
                        },
                    ]
                ),
                "ungrounded_findings": [],
            }
        }
    )
    raw_json, digest = canonical_json_and_sha256(payload)
    report = parse_research_report(
        raw_json,
        artifact_id="report-v2-ungrounded-material",
        expected_raw_artifact_sha256=digest,
    )
    finding_with_claim, finding_nonclaim = report.findings
    assert len(finding_with_claim.claims) == 1
    assert len(finding_with_claim.exclusions) == 1
    assert not finding_nonclaim.claims
    material_claim = finding_with_claim.claims[0]

    # No verdict: material claim matches exclusion and nonclaim branches as ungrounded.
    no_verdict_claims = _v2_finding_bound_claims(
        finding_with_claim, support_rows={}, evidence={}
    )
    nonclaim_bound = _v2_finding_bound_claims(
        finding_nonclaim, support_rows={}, evidence={}
    )
    assert len(no_verdict_claims) == 2
    assert no_verdict_claims[0].text == claim_text
    assert no_verdict_claims[0].support_status is None
    assert no_verdict_claims[0].ungrounded is True
    assert no_verdict_claims[1].text == exclusion_text
    assert no_verdict_claims[1].ungrounded is True
    assert nonclaim_bound[0].ungrounded is True

    # Projection exports the ungrounded flag for the unassessed material claim.
    empty_result = bind_citations("", [], evidence={}, support={}, metadata={})
    projected = run_citation_input(
        RUN_ID,
        RunCitations(
            artifact_id="report-v2-ungrounded-material",
            result=empty_result,
            evidence={},
            claims=tuple(no_verdict_claims),
        ),
    )
    assert projected["run_claims"][0]["ungrounded"] is True
    assert projected["run_claims"][0]["support_status"] is None

    # Not-attempted resolver fill-in row also has no verdict -> ungrounded=True.
    fill_in_row = AgentClaimSupport(
        claim_support_id="cs-fill",
        run_id=RUN_ID,
        artifact_id="report-v2-ungrounded-material",
        claim_id=material_claim.claim_id,
        claim_text=material_claim.text,
        status=ClaimSupportStatus.UNSUPPORTED.value,
        evidence_ids=[],
        absent_evidence_reason=AbsentEvidenceReason.NOT_ATTEMPTED.value,
        evaluator_id=RESOLVER_EVALUATOR_ID,
        evaluator_version=RESOLVER_EVALUATOR_VERSION,
        producer_kind=ProducerKind.SYSTEM.value,
        explanation="not_attempted",
        evaluated_at=NOW,
    )
    fill_in_claims = _v2_finding_bound_claims(
        finding_with_claim,
        support_rows={material_claim.claim_id: fill_in_row},
        evidence={},
    )
    assert fill_in_claims[0].support_status is None
    assert fill_in_claims[0].ungrounded is True

    # Assessed verdict rows preserve verdict semantics (ungrounded=False).
    abstained_row = AgentClaimSupport(
        claim_support_id="cs-abstained",
        run_id=RUN_ID,
        artifact_id="report-v2-ungrounded-material",
        claim_id=material_claim.claim_id,
        claim_text=material_claim.text,
        status=ClaimSupportStatus.UNSUPPORTED.value,
        evidence_ids=[],
        absent_evidence_reason=AbsentEvidenceReason.NOT_ATTEMPTED.value,
        evaluator_id=RESOLVER_EVALUATOR_ID,
        evaluator_version=RESOLVER_EVALUATOR_VERSION,
        producer_kind=ProducerKind.SYSTEM.value,
        explanation="judge_abstained",
        evaluated_at=NOW,
    )
    abstained_claims = _v2_finding_bound_claims(
        finding_with_claim,
        support_rows={material_claim.claim_id: abstained_row},
        evidence={},
    )
    assert abstained_claims[0].support_status == "abstained"
    assert abstained_claims[0].ungrounded is False

    unsupported_row = AgentClaimSupport(
        claim_support_id="cs-unsupported",
        run_id=RUN_ID,
        artifact_id="report-v2-ungrounded-material",
        claim_id=material_claim.claim_id,
        claim_text=material_claim.text,
        status=ClaimSupportStatus.UNSUPPORTED.value,
        evidence_ids=[],
        absent_evidence_reason=AbsentEvidenceReason.NO_SOURCE_FOUND.value,
        evaluator_id="claim-support-judge",
        evaluator_version="1",
        producer_kind=ProducerKind.SYSTEM.value,
        explanation="No supporting evidence found.",
        evaluated_at=NOW,
    )
    assessed_claims = _v2_finding_bound_claims(
        finding_with_claim,
        support_rows={material_claim.claim_id: unsupported_row},
        evidence={},
    )
    assert assessed_claims[0].support_status == "unsupported"
    assert assessed_claims[0].ungrounded is False
    assessed_projected = run_citation_input(
        RUN_ID,
        RunCitations(
            artifact_id="report-v2-ungrounded-material",
            result=empty_result,
            evidence={},
            claims=tuple(assessed_claims),
        ),
    )
    assert assessed_projected["run_claims"][0]["support_status"] == "unsupported"
    assert assessed_projected["run_claims"][0]["ungrounded"] is False
