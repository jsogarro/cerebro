#!/usr/bin/env python3
"""Evaluate C1 Crossref-confirmed citations and produce owner hand-check tables.

Offline dry-run (default, no network or external database):
    CEREBRO_DISABLE_DOTENV=1 .venv/bin/python scripts/eval_c1_crossref_citations.py

Live owner check (lists up to --max-citations minted citations and, independently,
up to --max-citations confirmed citations from real runs for publisher-page
comparison, reports lookup/coverage counts including coverage.confirmed_dois
counting distinct confirmed DOIs across screened runs before the --max-citations
cap, and prints before/after reference counts for completed projects with no run id):
    .venv/bin/python scripts/eval_c1_crossref_citations.py \\
        --live --database-url "$DATABASE_URL" \\
        --organization-id "$ORGANIZATION_ID" \\
        --snapshot-dir data/source_snapshots \\
        --max-citations 30 --max-runs 10

Exit codes:
  0: evaluation completed cleanly
  2: invalid CLI arguments or missing --database-url / --organization-id in --live mode
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import sys
import tempfile
from collections import Counter
from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import patch
from uuid import UUID, uuid4

import httpx
from fastapi import BackgroundTasks
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.orm import sessionmaker

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Allow offline dry-runs under CEREBRO_DISABLE_DOTENV=1 without loading any .env.
if "--live" not in sys.argv:
    os.environ.setdefault("SECRET_KEY", "x" * 32)
else:
    if not any(
        arg == "--database-url" or arg.startswith("--database-url=") for arg in sys.argv
    ) and not os.environ.get("DATABASE_URL"):
        sys.stderr.write(
            "Error: --live requires --database-url or DATABASE_URL in the environment.\n"
        )
        raise SystemExit(2)
    if not any(
        arg == "--organization-id" or arg.startswith("--organization-id=")
        for arg in sys.argv
    ):
        sys.stderr.write(
            "Error: --live requires --organization-id to scope PostgreSQL row-level security.\n"
        )
        raise SystemExit(2)

from src.agents.integrations.mcp_integration import MCPIntegration  # noqa: E402
from src.agents.integrations.mcp_tool_specs import (  # noqa: E402
    TOOL_RESOLVE_DOI,
    ResearchToolSet,
    crossref_record_matches_doi,
)
from src.api.routes import reports as report_routes  # noqa: E402
from src.api.routes.reports import CreateReportRequest, ReportResponse  # noqa: E402
from src.core.acquisition.doi import encode_doi_path, normalize_doi  # noqa: E402
from src.core.acquisition.service import SourceAcquisitionService  # noqa: E402
from src.core.acquisition.snapshots import (  # noqa: E402
    FilesystemSnapshotStore,
    SnapshotIntegrityError,
    SnapshotNotFoundError,
    SourcePurgedError,
)
from src.core.acquisition.sources import SourceType  # noqa: E402
from src.core.budget import TOOL_BUDGET_CLASSES  # noqa: E402
from src.core.claims.crossref_metadata import (  # noqa: E402
    confirm_unbound_citations,
    preload_run_crossref_metadata,
)
from src.core.claims.materiality import build_inventory  # noqa: E402
from src.core.claims.run_citations import (  # noqa: E402
    REPORT_KIND,
    bind_run_citations,
    evidence_from_row,
)
from src.core.config import settings  # noqa: E402
from src.core.contracts import (  # noqa: E402
    Artifact,
    ArtifactStatus,
    AttemptStatus,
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
from src.core.contracts.citation import BindingGapReason, CitationStatus  # noqa: E402
from src.core.secret_settings import configured_secret_map  # noqa: E402
from src.core.tools.secrets import MappingSecretProvider  # noqa: E402
from src.mcp.tools.citation_tool import CitationTool  # noqa: E402
from src.middleware.tenant_context import TenantContext  # noqa: E402
from src.models.db.artifact import AgentArtifact  # noqa: E402
from src.models.db.base import Base  # noqa: E402
from src.models.db.claim_support import AgentClaimSupport  # noqa: E402
from src.models.db.evidence import AgentEvidence  # noqa: E402
from src.models.db.generated_report import GeneratedReport, ReportFormat  # noqa: E402
from src.models.db.research_project import (  # noqa: E402
    ProjectStatus,
    ResearchProject,
)
from src.models.db.research_result import ResearchResult  # noqa: E402
from src.models.db.run_config_snapshot import AgentRunConfigSnapshot  # noqa: E402
from src.models.db.run_lifecycle import AgentRun, AgentTaskAttempt  # noqa: E402
from src.models.db.session import tenant_session  # noqa: E402
from src.models.db.tool_invocation import AgentToolInvocation  # noqa: E402
from src.repositories.artifact_repository import ArtifactRepository  # noqa: E402
from src.repositories.claim_support_repository import (  # noqa: E402
    ClaimSupportRepository,
)
from src.repositories.evidence_repository import EvidenceRepository  # noqa: E402
from src.repositories.report_repository import ReportRepository  # noqa: E402
from src.repositories.tool_invocation_repository import (  # noqa: E402
    ToolInvocationRepository,
)
from src.services.report_config import ReportSettings  # noqa: E402

NOW = datetime(2026, 12, 20, 12, 0, tzinfo=UTC)


@dataclass(frozen=True)
class _LiveCheckConfig:
    database_url: str
    snapshot_dir: Path
    organization_id: UUID
    max_citations: int
    max_runs: int
    max_projects: int


def _status_counts_from_response(response: ReportResponse) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for rec in response.citations:
        status_val = rec.get("status")
        if isinstance(status_val, str):
            counts[status_val] += 1
    for gap in response.citation_gaps:
        if gap.get("reason") == BindingGapReason.METADATA_MISSING.value:
            counts["metadata_missing"] += 1
    return {
        "minted": counts[CitationStatus.MINTED.value],
        "minted_partial": counts[CitationStatus.MINTED_PARTIAL.value],
        "incomplete": counts[CitationStatus.INCOMPLETE.value],
        "metadata_missing": counts["metadata_missing"],
    }


async def _load_evidence_titles(
    session: AsyncSession, *, run_id: str, organization_id: UUID
) -> dict[str, str]:
    evidence_rows = await EvidenceRepository(session).list_evidence_for_run(
        run_id, organization_id=organization_id
    )
    if not evidence_rows:
        return {}
    artifacts = await ArtifactRepository(session).list_artifacts_for_run(
        run_id, organization_id=organization_id
    )
    artifacts_by_id = {artifact.artifact_id: artifact for artifact in artifacts}
    titles: dict[str, str] = {}
    for row in evidence_rows:
        artifact = artifacts_by_id.get(row.snapshot_artifact_id)
        if (
            artifact is None
            or artifact.content_sha256 != row.content_sha256
            or artifact.status == ArtifactStatus.INVALIDATED.value
            or artifact.producer == TOOL_RESOLVE_DOI
        ):
            continue
        bib = (artifact.metadata_ or {}).get("bibliography")
        if not isinstance(bib, Mapping):
            continue
        raw_title = bib.get("title")
        if isinstance(raw_title, str) and (cleaned := raw_title.strip()):
            titles[row.evidence_id] = cleaned
    return titles


def _dedupe_rows_by_doi(
    rows: Sequence[dict[str, Any]], *, seen_dois: set[str] | None = None
) -> list[dict[str, Any]]:
    seen = seen_dois if seen_dois is not None else set()
    deduped: list[dict[str, Any]] = []
    for row in rows:
        raw_doi = row.get("doi")
        key = normalize_doi(raw_doi) or (
            raw_doi.strip().lower() if isinstance(raw_doi, str) else ""
        )
        if key:
            if key in seen:
                continue
            seen.add(key)
        deduped.append(row)
    return deduped


def _publisher_url(doi: str) -> str:
    return f"https://doi.org/{encode_doi_path(doi)}" if doi else ""


def _minted_rows_from_response(
    run_id: str,
    response: ReportResponse,
    evidence_titles: Mapping[str, str] | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    titles = evidence_titles or {}
    for rec in response.citations:
        if rec.get("status") != CitationStatus.MINTED.value:
            continue
        authors = rec.get("authors") or []
        first_author = authors[0] if authors else ""
        year = rec.get("year") or ""
        doi = rec.get("doi") or ""
        evidence_id = rec.get("evidence_id")
        title = titles.get(evidence_id, "") if isinstance(evidence_id, str) else ""
        rows.append(
            {
                "run_id": run_id,
                "citation_id": rec.get("citation_id"),
                "evidence_id": evidence_id,
                "doi": doi,
                "title": title,
                "year": year,
                "first_author": first_author,
                "publisher_url": _publisher_url(doi),
            }
        )
    return rows


@dataclass(frozen=True)
class _OfflineRouteContext:
    factory: Any
    run_id: str
    org_id: UUID
    user_id: UUID
    snapshot_root: Path


async def _post_offline_run_report(
    ctx: _OfflineRouteContext,
    *,
    report_dir: Path,
    disable_crossref_source: bool = False,
) -> ReportResponse:
    report_settings = ReportSettings(
        report_storage_path=str(report_dir),
        template_path=str(PROJECT_ROOT / "src" / "templates" / "reports"),
    )

    async def _no_metadata_source(*_args: Any, **_kwargs: Any) -> None:
        return None

    with ExitStack() as stack:
        stack.enter_context(
            patch.object(
                report_routes, "create_report_settings", lambda: report_settings
            )
        )
        stack.enter_context(
            patch.object(report_routes, "get_session_factory", lambda: ctx.factory)
        )
        stack.enter_context(
            patch.object(settings, "SOURCE_SNAPSHOT_DIR", str(ctx.snapshot_root))
        )
        stack.enter_context(
            patch.object(settings, "CLAIM_SUPPORT_FIXTURE_MANIFEST", None)
        )
        stack.enter_context(
            patch.object(settings, "CLAIM_SUPPORT_FIXTURE_MANIFEST_SHA256", None)
        )
        if disable_crossref_source:
            stack.enter_context(
                patch.object(
                    report_routes,
                    "_resolve_citation_metadata_source",
                    _no_metadata_source,
                )
            )
        request = CreateReportRequest(
            title="Offline Deterministic Route Check",
            query="surface codes",
            run_id=ctx.run_id,
            formats=["html", "markdown"],
        )
        async with ctx.factory() as session:
            tasks = BackgroundTasks()
            pending = await report_routes.generate_report(
                request,
                tasks,
                session,
                TenantContext(str(ctx.user_id), str(ctx.org_id)),
            )
            await session.commit()
        for task in tasks.tasks:
            await task.func(*task.args, **task.kwargs)
        async with ctx.factory() as session:
            stored = await ReportRepository(session).get_report_with_formats(
                pending.id, organization_id=ctx.org_id, user_id=ctx.user_id
            )
        if stored is None:
            raise RuntimeError("Offline route check failed to store report")
        return ReportResponse.from_db_report(stored)


def _minted_rows_from_bound(
    run_id: str,
    bound: Any,
    evidence_titles: Mapping[str, str] | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if bound is None:
        return rows
    titles = evidence_titles or {}
    for rec in bound.minted:
        first_author = rec.metadata.authors[0].value if rec.metadata.authors else ""
        year = rec.metadata.year.value if rec.metadata.year else ""
        doi = rec.metadata.doi.value if rec.metadata.doi else ""
        crossref_eid = rec.metadata.doi.evidence_id if rec.metadata.doi else None
        title = (
            titles.get(rec.evidence_id, "") if isinstance(rec.evidence_id, str) else ""
        )
        rows.append(
            {
                "run_id": run_id,
                "citation_id": rec.citation_id,
                "evidence_id": rec.evidence_id,
                "crossref_evidence_id": crossref_eid,
                "doi": doi,
                "title": title,
                "year": year,
                "first_author": first_author,
                "publisher_url": _publisher_url(doi),
            }
        )
    return rows


def _offline_crossref_handler(request: httpx.Request) -> httpx.Response:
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
                    "title": ["Unrelated Botanical Survey"],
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
                    "DOI": "10.1000/other-doi",
                    "title": ["Matching Title Wrong DOI"],
                    "author": [{"family": "Other", "given": "O."}],
                    "published-print": {"date-parts": [[2021]]},
                }
            },
        )
    return httpx.Response(404, json={"message": "not found"})


async def _run_offline_dry_check(max_citations: int) -> dict[str, Any]:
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
            ],
        )

    org_id = uuid4()
    user_id = uuid4()
    run_id = "offline-dry-run-1"
    claim_text = "Surface codes reduce logical error rates exponentially with distance."

    with tempfile.TemporaryDirectory() as tmp:
        store = FilesystemSnapshotStore(root=Path(tmp) / "snapshots")
        async with factory() as session:
            session.add(
                AgentRun(
                    run_id=run_id,
                    tenant_id=str(org_id),
                    organization_id=org_id,
                    workflow_definition_id="research.single-worker",
                    workflow_definition_version="1.0.0",
                    routing_policy_id="default",
                    routing_policy_version="1.0.0",
                    idempotency_key="idem-offline-1",
                    requested_by="eval-c1",
                    status="succeeded",
                )
            )
            await session.flush()

            report_id = "report-offline-1"
            await ArtifactRepository(session).create_artifact(
                Artifact(
                    artifact_id=report_id,
                    run_id=run_id,
                    task_id="task-1",
                    attempt_id="attempt-1",
                    kind=REPORT_KIND,
                    media_type="text/plain",
                    storage_uri=f"memory://artifacts/{report_id}",
                    content_sha256=hashlib.sha256(claim_text.encode()).hexdigest(),
                    status=ArtifactStatus.FINAL,
                    trust=TrustClassification.DERIVED_UNTRUSTED,
                    producer="report-builder",
                    producer_kind=ProducerKind.SYSTEM,
                    created_at=NOW,
                    metadata={"content": claim_text},
                ),
                organization_id=org_id,
            )
            claims = build_inventory(
                artifact_id=report_id, artifact_kind=REPORT_KIND, source=claim_text
            ).claims

            search_body = b"Surface codes reduce logical error rates exponentially."
            search_uri = store.put(search_body)
            search_sha = hashlib.sha256(search_body).hexdigest()
            await ArtifactRepository(session).create_artifact(
                Artifact(
                    artifact_id="snap-search-1",
                    run_id=run_id,
                    task_id="task-1",
                    attempt_id="attempt-1",
                    kind="source_snapshot",
                    media_type="text/plain",
                    storage_uri=search_uri,
                    content_sha256=search_sha,
                    status=ArtifactStatus.FINAL,
                    trust=TrustClassification.EXTERNAL_UNTRUSTED,
                    producer="mcp.academic_search",
                    producer_kind=ProducerKind.SYSTEM,
                    created_at=NOW,
                    metadata={
                        "bibliography": {
                            "title": "Surface Codes for Fault-Tolerant Quantum Computation",
                            "doi": "10.1000/surface.2024",
                        }
                    },
                ),
                organization_id=org_id,
            )
            await EvidenceRepository(session).record_evidence(
                Evidence(
                    evidence_id="ev-search-1",
                    run_id=run_id,
                    task_id="task-1",
                    source_type=SourceType.SEARCH_RESULT.value,
                    source_uri="https://example.org/surface",
                    snapshot_artifact_id="snap-search-1",
                    content_sha256=search_sha,
                    locator=f"bytes:0-{len(search_body)}",
                    trust=TrustClassification.EXTERNAL_UNTRUSTED,
                    producer_kind=ProducerKind.SYSTEM,
                    acquired_at=NOW,
                ),
                organization_id=org_id,
            )

            cr_record = {
                "crossref_doi": "10.1000/surface.2024",
                "requested_doi": "10.1000/surface.2024",
                "title": "Surface Codes for Fault-Tolerant Quantum Computation (Crossref)",
                "author_families": ["Fowler", "Kitaev"],
                "authors": ["Fowler, Austin", "Kitaev, Alexei"],
                "year": 2024,
                "journal": "Physical Review A",
            }
            cr_bytes = json.dumps(
                cr_record, sort_keys=True, separators=(",", ":"), ensure_ascii=False
            ).encode("utf-8")
            cr_uri = store.put(cr_bytes)
            cr_sha = hashlib.sha256(cr_bytes).hexdigest()
            inv_id = "inv-cr-1"
            await ToolInvocationRepository(session).create_tool_invocation(
                ToolInvocation(
                    tool_invocation_id=inv_id,
                    run_id=run_id,
                    task_id="task-1",
                    attempt_id="attempt-1",
                    tool_name=TOOL_RESOLVE_DOI,
                    tool_version="1.0.0",
                    status=ToolInvocationStatus.SUCCEEDED,
                    capability_scope=TOOL_RESOLVE_DOI,
                    idempotency_key="idem-inv-cr-1",
                    input={"doi": "10.1000/surface.2024"},
                    input_trust=TrustClassification.EXTERNAL_UNTRUSTED,
                    output={"resolved": True, "record": cr_record},
                    output_trust=TrustClassification.EXTERNAL_UNTRUSTED,
                    producer_kind=ProducerKind.SYSTEM,
                    requested_at=NOW,
                    completed_at=NOW,
                ),
                organization_id=org_id,
                capability_decision=CapabilityDecision(
                    effect=CapabilityDecisionEffect.ALLOW,
                    grant_id="grant-cr-1",
                    request_fingerprint=hashlib.sha256(inv_id.encode()).hexdigest(),
                    decided_at=NOW,
                ),
            )
            await ArtifactRepository(session).create_artifact(
                Artifact(
                    artifact_id="snap-cr-1",
                    run_id=run_id,
                    task_id="task-1",
                    attempt_id="attempt-1",
                    kind="source_snapshot",
                    media_type="application/json",
                    storage_uri=cr_uri,
                    content_sha256=cr_sha,
                    status=ArtifactStatus.FINAL,
                    trust=TrustClassification.EXTERNAL_UNTRUSTED,
                    producer=TOOL_RESOLVE_DOI,
                    producer_kind=ProducerKind.SYSTEM,
                    created_at=NOW,
                    metadata={"source_type": SourceType.API_RESPONSE.value},
                ),
                organization_id=org_id,
            )
            await EvidenceRepository(session).record_evidence(
                Evidence(
                    evidence_id="ev-cr-1",
                    run_id=run_id,
                    task_id="task-1",
                    source_type=SourceType.API_RESPONSE.value,
                    source_uri="https://doi.org/10.1000/surface.2024",
                    snapshot_artifact_id="snap-cr-1",
                    content_sha256=cr_sha,
                    locator=f"bytes:0-{len(cr_bytes)}",
                    trust=TrustClassification.EXTERNAL_UNTRUSTED,
                    producer_kind=ProducerKind.SYSTEM,
                    producer_tool_invocation_id=inv_id,
                    acquired_at=NOW,
                ),
                organization_id=org_id,
            )
            await ClaimSupportRepository(session).record_claim_support(
                ClaimSupport(
                    claim_support_id="cs-offline-1",
                    run_id=run_id,
                    artifact_id=report_id,
                    claim_id=claims[0].claim_id,
                    claim_text=claims[0].text,
                    status=ClaimSupportStatus.SUPPORTED,
                    evidence_ids=("ev-search-1",),
                    evaluator_id="offline.check",
                    evaluator_version="1",
                    producer_kind=ProducerKind.SYSTEM,
                    explanation="offline fixture",
                    evaluated_at=NOW,
                ),
                organization_id=org_id,
            )
            await session.commit()

        route_ctx = _OfflineRouteContext(
            factory=factory,
            run_id=run_id,
            org_id=org_id,
            user_id=user_id,
            snapshot_root=store.root,
        )
        before_response = await _post_offline_run_report(
            route_ctx,
            report_dir=Path(tmp) / "reports_before",
            disable_crossref_source=True,
        )
        after_response = await _post_offline_run_report(
            route_ctx,
            report_dir=Path(tmp) / "reports_after",
            disable_crossref_source=False,
        )
        async with factory() as session:
            evidence_titles = await _load_evidence_titles(
                session, run_id=run_id, organization_id=org_id
            )

    await engine.dispose()

    all_minted_rows = _minted_rows_from_response(
        run_id, after_response, evidence_titles=evidence_titles
    )
    minted_rows = _dedupe_rows_by_doi(all_minted_rows)[:max_citations]

    citation_tool = CitationTool()
    citation_tool.client = httpx.AsyncClient(
        transport=httpx.MockTransport(_offline_crossref_handler),
        follow_redirects=False,
    )
    stub_integration = MCPIntegration(
        mcp_client=ResearchToolSet(citation=citation_tool), enable_fallback=False
    )
    sample_refs = [
        {
            "title": "Analytical Engine Notes",
            "authors": ["WrongSupplied"],
            "year": 1901,
            "doi": "10.1000/good",
        },
        {"title": "Book Without DOI", "authors": ["BookAuthor"], "year": 2015},
        {
            "title": "Quantum Optics Monograph",
            "authors": ["TitleMismatch"],
            "doi": "10.1000/wrong-title",
        },
        {
            "title": "Matching Title Wrong DOI",
            "authors": ["DoiMismatch"],
            "doi": "10.1000/wrong-doi",
        },
    ]
    confirmed_input = await confirm_unbound_citations(
        {"aggregated_results": {"citations": sample_refs}},
        mcp_integration=stub_integration,
    )
    await citation_tool.client.aclose()

    gap_counts = dict(
        Counter(g["reason"] for g in confirmed_input.get("citation_gaps", []))
    )
    return {
        "mode": "offline",
        "deterministic_route_check": {
            "before": _status_counts_from_response(before_response),
            "after": _status_counts_from_response(after_response),
        },
        "minted_citations": minted_rows,
        "coverage": {
            "runs_screened": 1,
            "minted": len(all_minted_rows),
            "doi_lookups_total": 1,
            "skipped_cap_total": 0,
            "agent_tool_invocations_total": 0,
        },
        "no_run_projects": [
            {
                "project_id": "offline-sample-project",
                "title": "Offline Sample Project",
                "references_before": len(sample_refs),
                "references_after": len(
                    confirmed_input["aggregated_results"]["citations"]
                ),
                "gap_reasons": gap_counts,
            }
        ],
    }


_SNAPSHOT_READ_ERRORS = (
    OSError,
    LookupError,
    ValueError,
    TypeError,
    SnapshotIntegrityError,
    SnapshotNotFoundError,
    SourcePurgedError,
)


@dataclass(frozen=True)
class _LiveRunScreenResult:
    minted_rows: list[dict[str, Any]]
    confirmed_rows: list[dict[str, Any]]
    total_minted: int
    total_confirmed_dois: int
    run_stats: list[dict[str, Any]]
    coverage_gaps: Counter[str]


def _extract_confirmation_year_and_author(
    record: Mapping[str, Any] | None,
) -> tuple[str, str]:
    if record is None:
        return "", ""
    raw_year = record.get("year")
    if isinstance(raw_year, int) and not isinstance(raw_year, bool):
        year = str(raw_year)
    elif isinstance(raw_year, str) and (cleaned_year := raw_year.strip()):
        year = cleaned_year
    else:
        year = ""

    first_author = ""
    for key in ("author_families", "authors"):
        raw_authors = record.get(key)
        if not isinstance(raw_authors, list):
            continue
        for item in raw_authors:
            if isinstance(item, str) and (cleaned_author := item.strip()):
                first_author = cleaned_author
                break
        if first_author:
            break
    return year, first_author


async def _load_crossref_records_by_evidence_id(
    session: AsyncSession,
    *,
    run_id: str,
    organization_id: UUID,
    snapshot_root: Path,
    valid_inv_ids: set[str],
) -> dict[str, dict[str, Any]]:
    if not valid_inv_ids:
        return {}
    evidence_repo = EvidenceRepository(session)
    artifact_repo = ArtifactRepository(session)
    evidence_rows = await evidence_repo.list_evidence_for_run(
        run_id, organization_id=organization_id
    )
    if not evidence_rows:
        return {}
    artifacts = await artifact_repo.list_artifacts_for_run(
        run_id, organization_id=organization_id
    )
    artifacts_by_id = {artifact.artifact_id: artifact for artifact in artifacts}
    acquisition = SourceAcquisitionService(
        boundary=None,
        store=FilesystemSnapshotStore(root=snapshot_root),
        artifacts=artifact_repo,
        evidence=evidence_repo,
        secret_provider=MappingSecretProvider(configured_secret_map()),
        clock=lambda: datetime.now(UTC),
    )

    records: dict[str, dict[str, Any]] = {}
    for row in evidence_rows:
        if (
            row.source_type != SourceType.API_RESPONSE.value
            or row.producer_tool_invocation_id not in valid_inv_ids
        ):
            continue
        artifact = artifacts_by_id.get(row.snapshot_artifact_id)
        if (
            artifact is None
            or artifact.content_sha256 != row.content_sha256
            or artifact.status == ArtifactStatus.INVALIDATED.value
        ):
            continue
        try:
            raw_text = await acquisition.read_excerpt(
                evidence_from_row(row), organization_id=str(organization_id)
            )
            parsed = json.loads(raw_text)
        except _SNAPSHOT_READ_ERRORS:
            continue
        if isinstance(parsed, dict):
            records[row.evidence_id] = parsed
    return records


@dataclass(frozen=True)
class _ConfirmedEntry:
    attempt_id: str
    entry: Mapping[str, Any]
    ref_to_search_eid: Mapping[str, str]


def _invocation_crossref_record_for_doi(
    inv_rows: Sequence[AgentToolInvocation],
    canon_doi: str,
    *,
    attempt_id: str,
) -> Mapping[str, Any] | None:
    for inv in inv_rows:
        if (
            inv.attempt_id != attempt_id
            or inv.tool_name != TOOL_RESOLVE_DOI
            or inv.status != ToolInvocationStatus.SUCCEEDED.value
            or not isinstance(inv.output, Mapping)
            or not inv.output.get("resolved")
        ):
            continue
        record = inv.output.get("record")
        if (
            isinstance(record, Mapping)
            and crossref_record_matches_doi(record, canon_doi)[0]
        ):
            return record
    return None


def _extract_worker_confirmations(
    worker_out: Mapping[str, Any],
) -> list[tuple[Mapping[str, Any], dict[str, str]]]:
    confirmations = worker_out.get("doi_confirmation")
    if not isinstance(confirmations, list):
        return []
    ref_to_search_eid: dict[str, str] = {}
    for src in worker_out.get("sources_cited") or ():
        if not isinstance(src, Mapping):
            continue
        ref_val = src.get("ref")
        ev_val = src.get("evidence_id")
        if isinstance(ref_val, str) and ref_val and isinstance(ev_val, str) and ev_val:
            ref_to_search_eid.setdefault(ref_val, ev_val)
    return [
        (entry, ref_to_search_eid)
        for entry in confirmations
        if isinstance(entry, Mapping) and entry.get("status") == "confirmed"
    ]


async def _load_confirmed_entries_for_run(
    session: AsyncSession, *, run_id: str, organization_id: UUID
) -> list[_ConfirmedEntry]:
    attempt_rows = list(
        (
            await session.execute(
                select(AgentTaskAttempt)
                .where(
                    AgentTaskAttempt.run_id == run_id,
                    AgentTaskAttempt.organization_id == organization_id,
                    AgentTaskAttempt.status == AttemptStatus.SUCCEEDED.value,
                )
                .order_by(
                    AgentTaskAttempt.ordinal.desc(),
                    AgentTaskAttempt.created_at.desc(),
                )
            )
        )
        .scalars()
        .all()
    )
    confirmed_entries: list[_ConfirmedEntry] = []
    for attempt in attempt_rows:
        journaled = attempt.journaled_result
        if not isinstance(journaled, Mapping):
            continue
        worker_map = journaled.get("agent_results") or journaled.get("final_output")
        if not isinstance(worker_map, Mapping):
            continue
        for worker_out in worker_map.values():
            if isinstance(worker_out, Mapping):
                for entry, ref_to_search_eid in _extract_worker_confirmations(
                    worker_out
                ):
                    confirmed_entries.append(
                        _ConfirmedEntry(
                            attempt_id=attempt.attempt_id,
                            entry=entry,
                            ref_to_search_eid=ref_to_search_eid,
                        )
                    )
    return confirmed_entries


def _build_confirmed_rows(
    run_id: str,
    confirmed_entries: Sequence[_ConfirmedEntry],
    *,
    crossref_by_eid: Mapping[str, Mapping[str, Any]],
    inv_rows: Sequence[AgentToolInvocation],
    evidence_titles: Mapping[str, str],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for confirmed in confirmed_entries:
        entry = confirmed.entry
        ref_to_search_eid = confirmed.ref_to_search_eid
        raw_doi = entry.get("doi")
        canon_doi = normalize_doi(raw_doi) if isinstance(raw_doi, str) else None
        if canon_doi is None:
            continue
        raw_cr_eid = entry.get("evidence_id")
        crossref_eid = (
            raw_cr_eid if isinstance(raw_cr_eid, str) and raw_cr_eid else None
        )
        record: Mapping[str, Any] | None = None
        if crossref_eid is not None:
            candidate = crossref_by_eid.get(crossref_eid)
            if (
                isinstance(candidate, Mapping)
                and crossref_record_matches_doi(candidate, canon_doi)[0]
            ):
                record = candidate
        else:
            record = _invocation_crossref_record_for_doi(
                inv_rows, canon_doi, attempt_id=confirmed.attempt_id
            )
        year, first_author = _extract_confirmation_year_and_author(record)
        raw_ref = entry.get("ref")
        search_eid = (
            ref_to_search_eid.get(raw_ref) if isinstance(raw_ref, str) else None
        )
        if search_eid is None and isinstance(raw_ref, str) and raw_ref:
            search_eid = raw_ref
        title = evidence_titles.get(search_eid, "") if search_eid else ""
        rows.append(
            {
                "run_id": run_id,
                "evidence_id": search_eid,
                "crossref_evidence_id": crossref_eid,
                "doi": canon_doi,
                "title": title,
                "year": year,
                "first_author": first_author,
                "publisher_url": _publisher_url(canon_doi),
            }
        )
    return rows


async def _screen_live_runs(
    session: AsyncSession, cfg: _LiveCheckConfig
) -> _LiveRunScreenResult:
    minted_rows: list[dict[str, Any]] = []
    seen_dois: set[str] = set()
    confirmed_rows: list[dict[str, Any]] = []
    seen_confirmed_dois: set[str] = set()
    total_minted = 0
    run_stats: list[dict[str, Any]] = []
    coverage_gaps: Counter[str] = Counter()

    run_query = (
        select(AgentRun)
        .where(
            AgentRun.status == "succeeded",
            AgentRun.organization_id == cfg.organization_id,
        )
        .order_by(AgentRun.created_at.desc())
        .limit(cfg.max_runs)
    )
    runs = list((await session.execute(run_query)).scalars().all())

    for run in runs:
        if run.organization_id is None:
            continue
        evidence_titles: dict[str, str] | None = None
        preloaded = await preload_run_crossref_metadata(
            session,
            run_id=run.run_id,
            organization_id=run.organization_id,
            snapshot_root=cfg.snapshot_dir,
        )
        bound = await bind_run_citations(
            session,
            run_id=run.run_id,
            organization_id=run.organization_id,
            metadata_source=preloaded,
        )
        if bound is not None:
            total_minted += len(bound.minted)
            remaining = cfg.max_citations - len(minted_rows)
            if remaining > 0:
                evidence_titles = await _load_evidence_titles(
                    session, run_id=run.run_id, organization_id=run.organization_id
                )
                run_minted = _minted_rows_from_bound(
                    run.run_id, bound, evidence_titles=evidence_titles
                )
                deduped = _dedupe_rows_by_doi(run_minted, seen_dois=seen_dois)
                minted_rows.extend(deduped[:remaining])
            coverage_gaps.update(gap.reason.value for gap in bound.result.gaps)

        inv_rows = list(
            (
                await session.execute(
                    select(AgentToolInvocation).where(
                        AgentToolInvocation.run_id == run.run_id,
                        AgentToolInvocation.organization_id == run.organization_id,
                    )
                )
            )
            .scalars()
            .all()
        )
        confirmed_entries = await _load_confirmed_entries_for_run(
            session, run_id=run.run_id, organization_id=run.organization_id
        )
        if confirmed_entries:
            if evidence_titles is None:
                evidence_titles = await _load_evidence_titles(
                    session, run_id=run.run_id, organization_id=run.organization_id
                )
            valid_resolve_inv_ids = {
                inv.tool_invocation_id
                for inv in inv_rows
                if inv.tool_name == TOOL_RESOLVE_DOI
                and inv.status == ToolInvocationStatus.SUCCEEDED.value
            }
            crossref_by_eid = await _load_crossref_records_by_evidence_id(
                session,
                run_id=run.run_id,
                organization_id=run.organization_id,
                snapshot_root=cfg.snapshot_dir,
                valid_inv_ids=valid_resolve_inv_ids,
            )
            run_confirmed = _build_confirmed_rows(
                run.run_id,
                confirmed_entries,
                crossref_by_eid=crossref_by_eid,
                inv_rows=inv_rows,
                evidence_titles=evidence_titles,
            )
            deduped_confirmed = _dedupe_rows_by_doi(
                run_confirmed, seen_dois=seen_confirmed_dois
            )
            remaining_confirmed = cfg.max_citations - len(confirmed_rows)
            if remaining_confirmed > 0:
                confirmed_rows.extend(deduped_confirmed[:remaining_confirmed])

        doi_lookups = sum(1 for i in inv_rows if i.tool_name == TOOL_RESOLVE_DOI)
        agent_tool_invocations = sum(
            1 for i in inv_rows if i.tool_name not in TOOL_BUDGET_CLASSES
        )
        run_stats.append(
            {
                "run_id": run.run_id,
                "doi_lookups": doi_lookups,
                "agent_tool_invocations": agent_tool_invocations,
            }
        )
    return _LiveRunScreenResult(
        minted_rows=minted_rows,
        confirmed_rows=confirmed_rows,
        total_minted=total_minted,
        total_confirmed_dois=len(seen_confirmed_dois),
        run_stats=run_stats,
        coverage_gaps=coverage_gaps,
    )


async def _screen_live_projects(
    session: AsyncSession, cfg: _LiveCheckConfig
) -> list[dict[str, Any]]:
    proj_query = (
        select(ResearchProject)
        .where(
            ResearchProject.status == ProjectStatus.COMPLETED,
            ResearchProject.deleted_at.is_(None),
            ResearchProject.organization_id == cfg.organization_id,
        )
        .order_by(ResearchProject.created_at.desc())
        .limit(cfg.max_projects)
    )
    projects = list((await session.execute(proj_query)).scalars().all())

    project_rows: list[dict[str, Any]] = []
    for project in projects:
        res_rows = list(
            (
                await session.execute(
                    select(ResearchResult.content)
                    .where(
                        ResearchResult.project_id == project.id,
                        ResearchResult.result_type == "citation",
                        ResearchResult.deleted_at.is_(None),
                    )
                    .order_by(ResearchResult.created_at, ResearchResult.id)
                )
            )
            .scalars()
            .all()
        )
        if not res_rows:
            continue
        confirmed = await confirm_unbound_citations(
            {"aggregated_results": {"citations": list(res_rows)}}
        )
        gap_counts = dict(
            Counter(g["reason"] for g in confirmed.get("citation_gaps", []))
        )
        project_rows.append(
            {
                "project_id": str(project.id),
                "title": project.title,
                "references_before": len(res_rows),
                "references_after": len(confirmed["aggregated_results"]["citations"]),
                "gap_reasons": gap_counts,
            }
        )
    return project_rows


async def _run_live_owner_check(cfg: _LiveCheckConfig) -> dict[str, Any]:
    engine = create_async_engine(cfg.database_url)
    factory = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    async with tenant_session(factory, cfg.organization_id) as session:
        screen = await _screen_live_runs(session, cfg)
        project_rows = await _screen_live_projects(session, cfg)

    await engine.dispose()

    return {
        "mode": "live",
        "minted_citations": screen.minted_rows,
        "confirmed_citations": screen.confirmed_rows,
        "coverage": {
            "runs_screened": len(screen.run_stats),
            "minted": screen.total_minted,
            "confirmed_dois": screen.total_confirmed_dois,
            "gap_counts": dict(screen.coverage_gaps),
            "doi_lookups_total": sum(r["doi_lookups"] for r in screen.run_stats),
            "agent_tool_invocations_total": sum(
                r["agent_tool_invocations"] for r in screen.run_stats
            ),
            "per_run": screen.run_stats,
        },
        "no_run_projects": project_rows,
    }


def _print_citation_table(
    lines: list[str], heading: str, rows: Sequence[Mapping[str, Any]]
) -> None:
    lines.append(heading)
    lines.append(
        f"{'#':<4} {'Run':<22} {'DOI':<28} {'Year':<6} {'First Author':<18} {'Publisher URL'}"
    )
    for idx, item in enumerate(rows, 1):
        lines.append(
            f"{idx:<4} {item['run_id']!s:<22} {item['doi']!s:<28} "
            f"{item['year']!s:<6} {item['first_author']!s:<18} {item['publisher_url']}"
        )
    if not rows:
        lines.append("(none)")
    lines.append("")


def _print_report(payload: dict[str, Any]) -> None:
    lines: list[str] = [f"=== C1 Crossref Citation Check ({payload['mode']}) ===", ""]
    if "deterministic_route_check" in payload:
        det = payload["deterministic_route_check"]
        lines.append("Deterministic Route Check (Test 0: Before vs After)")
        lines.append(
            f"{'Stage':<10} {'Minted':>8} {'Partial':>8} {'Incomplete':>12} {'MetadataMissing':>16}"
        )
        for stage in ("before", "after"):
            row = det[stage]
            lines.append(
                f"{stage:<10} {row['minted']:>8} {row['minted_partial']:>8} "
                f"{row['incomplete']:>12} {row['metadata_missing']:>16}"
            )
        lines.append("")

    _print_citation_table(
        lines,
        "Minted Citations for Publisher Page Comparison",
        payload["minted_citations"],
    )
    if "confirmed_citations" in payload:
        _print_citation_table(
            lines,
            "Confirmed Citations for Publisher Page Comparison",
            payload["confirmed_citations"],
        )

    cov = payload["coverage"]
    lines.append("Coverage & Lookup Summary")
    confirmed_part = (
        f" confirmed_dois={cov['confirmed_dois']}" if "confirmed_dois" in cov else ""
    )
    lines.append(
        f"runs_screened={cov['runs_screened']} minted={cov['minted']}"
        f"{confirmed_part} "
        f"doi_lookups_total={cov['doi_lookups_total']} "
        f"agent_tool_invocations_total={cov['agent_tool_invocations_total']}"
    )
    lines.append("")

    lines.append("Reports With No Run ID (Before vs After)")
    lines.append(
        f"{'Project':<36} {'Before':>8} {'After':>8} {'Delta':>8}  Gap Reasons"
    )
    for proj in payload["no_run_projects"]:
        delta = proj["references_after"] - proj["references_before"]
        lines.append(
            f"{proj['project_id']!s:<36} {proj['references_before']:>8} "
            f"{proj['references_after']:>8} {delta:>+8}  {proj['gap_reasons']}"
        )
    if not payload["no_run_projects"]:
        lines.append("(none)")
    sys.stdout.write("\n".join(lines) + "\n")


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--live",
        action="store_true",
        help="Query a real database and Crossref for owner verification (default: offline dry-run).",
    )
    parser.add_argument(
        "--database-url",
        default=os.environ.get("DATABASE_URL"),
        help="Async SQLAlchemy database URL for --live mode.",
    )
    parser.add_argument(
        "--snapshot-dir",
        default=settings.SOURCE_SNAPSHOT_DIR,
        help="Snapshot directory backing evidence rows in --live mode.",
    )
    parser.add_argument(
        "--organization-id",
        default=None,
        help="Organization UUID to scope PostgreSQL RLS and queries in --live mode (required with --live).",
    )
    parser.add_argument(
        "--max-citations",
        type=int,
        default=30,
        help=(
            "Maximum deduplicated rows emitted per citation table "
            "(caps minted_citations and confirmed_citations independently; "
            "coverage.minted and coverage.confirmed_dois report pre-cap totals)."
        ),
    )
    parser.add_argument("--max-runs", type=int, default=10)
    parser.add_argument("--max-projects", type=int, default=20)
    parser.add_argument("--json-out", type=Path, default=None)
    return parser.parse_args(argv)


def _validate_json_out(path: Path) -> Path:
    resolved = path.resolve()
    if resolved.is_relative_to(PROJECT_ROOT.resolve()):
        raise ValueError("--json-out path must be outside the repository")
    if resolved.exists():
        raise FileExistsError(f"--json-out destination already exists: {resolved}")
    return resolved


def _write_output_safely(path: Path, payload: dict[str, Any]) -> None:
    resolved = _validate_json_out(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(
        str(resolved),
        os.O_WRONLY | os.O_CREAT | os.O_EXCL,
        0o600,
    )
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, indent=2, default=str))


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.json_out is not None:
        try:
            _validate_json_out(args.json_out)
        except (ValueError, FileExistsError) as exc:
            sys.stderr.write(f"Error: {exc}\n")
            return 2
    if args.live:
        if not args.database_url:
            sys.stderr.write(
                "Error: --live requires --database-url or DATABASE_URL in the environment.\n"
            )
            return 2
        if not args.organization_id:
            sys.stderr.write(
                "Error: --live requires --organization-id to scope PostgreSQL row-level security.\n"
            )
            return 2
        try:
            org_uuid = UUID(args.organization_id)
        except ValueError:
            sys.stderr.write(
                f"Error: invalid --organization-id UUID: {args.organization_id!r}\n"
            )
            return 2
        cfg = _LiveCheckConfig(
            database_url=args.database_url,
            snapshot_dir=Path(args.snapshot_dir),
            organization_id=org_uuid,
            max_citations=args.max_citations,
            max_runs=args.max_runs,
            max_projects=args.max_projects,
        )
        payload = asyncio.run(_run_live_owner_check(cfg))
    else:
        payload = asyncio.run(_run_offline_dry_check(max_citations=args.max_citations))

    _print_report(payload)
    if args.json_out is not None:
        try:
            _write_output_safely(args.json_out, payload)
        except (ValueError, FileExistsError) as exc:
            sys.stderr.write(f"Error: {exc}\n")
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
