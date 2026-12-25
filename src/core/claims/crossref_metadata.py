"""Crossref-confirmed citation metadata for run-bound and unbound reports.

Run-bound reports preload Crossref ``api_response`` evidence recorded by a
succeeded ``citation.resolve_doi`` invocation of the same run, confirm each
supporting source's DOI and title against Crossref's own values, and emit
``registry`` candidates whose ``evidence_id`` names the Crossref evidence row.
Provider records are never emitted as candidates.
"""

from __future__ import annotations

import json
import uuid
from collections import defaultdict
from collections.abc import Mapping, Sequence
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from structlog import get_logger

from src.agents.integrations.mcp_integration import MCPIntegration
from src.agents.integrations.mcp_tool_specs import (
    TOOL_RESOLVE_DOI,
    ResearchToolSet,
    crossref_record_matches_doi,
    crossref_record_matches_title,
)
from src.core.acquisition.doi import is_valid_doi, normalize_doi
from src.core.acquisition.search_result import canonical_doi
from src.core.acquisition.service import SourceAcquisitionService
from src.core.acquisition.snapshots import (
    FilesystemSnapshotStore,
    SnapshotIntegrityError,
    SnapshotNotFoundError,
    SourcePurgedError,
)
from src.core.acquisition.sources import SourceType
from src.core.claims.run_citations import MetadataSource, evidence_from_row
from src.core.config import settings
from src.core.contracts import ArtifactStatus, ToolInvocationStatus
from src.core.contracts.citation import (
    CitationField,
    MetadataCandidate,
    MetadataProvenance,
)
from src.core.secret_settings import configured_secret_map
from src.core.tools.secrets import MappingSecretProvider
from src.models.db.artifact import AgentArtifact
from src.models.db.evidence import AgentEvidence
from src.models.db.tool_invocation import AgentToolInvocation
from src.repositories.artifact_repository import ArtifactRepository
from src.repositories.evidence_repository import EvidenceRepository
from src.repositories.tenant_scope import normalize_organization_id

logger = get_logger()

_SNAPSHOT_READ_ERRORS = (
    OSError,
    LookupError,
    ValueError,
    TypeError,
    SnapshotIntegrityError,
    SnapshotNotFoundError,
    SourcePurgedError,
)
_UNBOUND_LOOKUP_ERRORS = (
    httpx.HTTPError,
    OSError,
    RuntimeError,
    ValueError,
    TypeError,
    LookupError,
    TimeoutError,
)


def _extract_author_families(record: Mapping[str, Any]) -> list[str]:
    raw_families = record.get("author_families")
    if not isinstance(raw_families, list):
        return []
    return [
        cleaned
        for item in raw_families
        if isinstance(item, str) and (cleaned := item.strip())
    ]


def _extract_year_string(record: Mapping[str, Any]) -> str | None:
    raw_year = record.get("year")
    if isinstance(raw_year, bool) or raw_year is None:
        return None
    if isinstance(raw_year, int):
        return str(raw_year)
    if isinstance(raw_year, str) and (cleaned := raw_year.strip()):
        return cleaned
    return None


def _extract_crossref_doi(record: Mapping[str, Any]) -> tuple[str, str] | None:
    raw = record.get("crossref_doi")
    if not isinstance(raw, str):
        return None
    cleaned = raw.strip()
    canon = canonical_doi(cleaned)
    if canon is None:
        return None
    display = cleaned if is_valid_doi(cleaned) else canon
    return canon, display


def _candidates_from_crossref_record(
    record: Mapping[str, Any], *, crossref_evidence_id: str
) -> list[MetadataCandidate]:
    doi_pair = _extract_crossref_doi(record)
    families = _extract_author_families(record)
    if doi_pair is None or not families:
        return []
    _, display_doi = doi_pair

    candidates: list[MetadataCandidate] = []
    try:
        for position, family in enumerate(families):
            candidates.append(
                MetadataCandidate(
                    field=CitationField.AUTHOR,
                    value=family,
                    provenance=MetadataProvenance.REGISTRY,
                    evidence_id=crossref_evidence_id,
                    position=position,
                )
            )
        year_str = _extract_year_string(record)
        if year_str is not None:
            candidates.append(
                MetadataCandidate(
                    field=CitationField.YEAR,
                    value=year_str,
                    provenance=MetadataProvenance.REGISTRY,
                    evidence_id=crossref_evidence_id,
                )
            )
        candidates.append(
            MetadataCandidate(
                field=CitationField.DOI,
                value=display_doi,
                provenance=MetadataProvenance.REGISTRY,
                evidence_id=crossref_evidence_id,
            )
        )
    except ValidationError:
        return []
    return candidates


async def _succeeded_resolve_doi_invocations(
    session: AsyncSession,
    *,
    run_id: str,
    organization_id: uuid.UUID,
    invocation_ids: set[str],
) -> set[str]:
    if not invocation_ids:
        return set()
    query = select(AgentToolInvocation.tool_invocation_id).where(
        AgentToolInvocation.tool_invocation_id.in_(invocation_ids),
        AgentToolInvocation.run_id == run_id,
        AgentToolInvocation.organization_id == organization_id,
        AgentToolInvocation.tool_name == TOOL_RESOLVE_DOI,
        AgentToolInvocation.status == ToolInvocationStatus.SUCCEEDED.value,
    )
    result = await session.execute(query)
    return set(result.scalars().all())


def _is_valid_snapshot_artifact(
    row: AgentEvidence, artifacts_by_id: Mapping[str, AgentArtifact]
) -> AgentArtifact | None:
    artifact = artifacts_by_id.get(row.snapshot_artifact_id)
    if (
        artifact is None
        or artifact.content_sha256 != row.content_sha256
        or artifact.status == ArtifactStatus.INVALIDATED.value
    ):
        return None
    return artifact


async def _load_crossref_records_for_run(
    evidence_rows: Sequence[AgentEvidence],
    artifacts_by_id: Mapping[str, AgentArtifact],
    valid_inv_ids: set[str],
    acquisition: SourceAcquisitionService,
    organization_id: str,
) -> tuple[dict[str, list[tuple[str, dict[str, Any]]]], set[str]]:
    crossref_by_doi: dict[str, list[tuple[str, dict[str, Any]]]] = defaultdict(list)
    crossref_evidence_ids: set[str] = set()

    for row in evidence_rows:
        if (
            row.source_type != SourceType.API_RESPONSE.value
            or row.producer_tool_invocation_id not in valid_inv_ids
            or _is_valid_snapshot_artifact(row, artifacts_by_id) is None
        ):
            continue
        try:
            raw_text = await acquisition.read_excerpt(
                evidence_from_row(row), organization_id=organization_id
            )
            parsed = json.loads(raw_text)
        except _SNAPSHOT_READ_ERRORS as error:
            logger.warning(
                "crossref_evidence_read_failed",
                evidence_id=row.evidence_id,
                error_type=type(error).__name__,
            )
            continue
        if not isinstance(parsed, dict):
            continue
        doi_pair = _extract_crossref_doi(parsed)
        if doi_pair is None or not _extract_author_families(parsed):
            continue
        crossref_canon, _ = doi_pair
        crossref_evidence_ids.add(row.evidence_id)
        crossref_by_doi[crossref_canon].append((row.evidence_id, parsed))

    return crossref_by_doi, crossref_evidence_ids


def _match_supporting_row_candidates(
    row: AgentEvidence,
    artifacts_by_id: Mapping[str, AgentArtifact],
    crossref_by_doi: Mapping[str, list[tuple[str, dict[str, Any]]]],
) -> tuple[MetadataCandidate, ...]:
    artifact = _is_valid_snapshot_artifact(row, artifacts_by_id)
    if artifact is None:
        return ()
    bib = (artifact.metadata_ or {}).get("bibliography")
    if not isinstance(bib, Mapping):
        return ()
    source_doi = canonical_doi(
        bib.get("doi") if isinstance(bib.get("doi"), str) else None
    )
    source_title = bib.get("title")
    if (
        source_doi is None
        or not isinstance(source_title, str)
        or not source_title.strip()
    ):
        return ()

    matched: list[MetadataCandidate] = []
    for crossref_eid, record in crossref_by_doi.get(source_doi, ()):
        doi_ok, matched_key = crossref_record_matches_doi(record, source_doi)
        if not doi_ok or not crossref_record_matches_title(
            record, source_title, matched_key=matched_key
        ):
            continue
        matched.extend(
            _candidates_from_crossref_record(record, crossref_evidence_id=crossref_eid)
        )
    return tuple(matched)


async def preload_run_crossref_metadata(
    session: AsyncSession,
    *,
    run_id: str,
    organization_id: uuid.UUID | str,
    snapshot_root: Path | None = None,
) -> MetadataSource:
    """Preload Crossref-confirmed metadata candidates keyed by supporting evidence id."""
    normalized_org = normalize_organization_id(organization_id)
    evidence_repo = EvidenceRepository(session)
    artifact_repo = ArtifactRepository(session)

    evidence_rows = await evidence_repo.list_evidence_for_run(
        run_id, organization_id=normalized_org
    )
    if not evidence_rows:
        return lambda _digests: {}

    candidate_inv_ids = {
        row.producer_tool_invocation_id
        for row in evidence_rows
        if row.source_type == SourceType.API_RESPONSE.value
        and row.producer_tool_invocation_id
    }
    valid_inv_ids = await _succeeded_resolve_doi_invocations(
        session,
        run_id=run_id,
        organization_id=normalized_org,
        invocation_ids=candidate_inv_ids,
    )
    if not valid_inv_ids:
        return lambda _digests: {}

    artifacts = await artifact_repo.list_artifacts_for_run(
        run_id, organization_id=normalized_org
    )
    artifacts_by_id = {a.artifact_id: a for a in artifacts}
    store = FilesystemSnapshotStore(
        root=snapshot_root or Path(settings.SOURCE_SNAPSHOT_DIR)
    )
    acquisition = SourceAcquisitionService(
        boundary=None,
        store=store,
        artifacts=artifact_repo,
        evidence=evidence_repo,
        secret_provider=MappingSecretProvider(configured_secret_map()),
        clock=lambda: datetime.now(UTC),
    )

    crossref_by_doi, crossref_evidence_ids = await _load_crossref_records_for_run(
        evidence_rows,
        artifacts_by_id,
        valid_inv_ids,
        acquisition,
        str(normalized_org),
    )
    if not crossref_by_doi:
        return lambda _digests: {}

    preloaded = {
        row.evidence_id: matched
        for row in evidence_rows
        if row.evidence_id not in crossref_evidence_ids
        and (
            matched := _match_supporting_row_candidates(
                row, artifacts_by_id, crossref_by_doi
            )
        )
    }

    def _source(
        digests: Mapping[str, str],
    ) -> Mapping[str, tuple[MetadataCandidate, ...]]:
        return {eid: cands for eid, cands in preloaded.items() if eid in digests}

    return _source


def _extract_display_authors(record: Mapping[str, Any]) -> list[str]:
    for key in ("authors", "author_families"):
        raw = record.get(key)
        if isinstance(raw, list):
            cleaned = [a.strip() for a in raw if isinstance(a, str) and a.strip()]
            if cleaned:
                return cleaned
    return ["Unknown"]


def _extract_year_int(record: Mapping[str, Any]) -> int | None:
    raw = record.get("year")
    if isinstance(raw, int) and not isinstance(raw, bool):
        return raw
    if isinstance(raw, str) and raw.strip().isdigit():
        return int(raw.strip())
    return None


def _rebuild_citation_from_crossref(
    record: Mapping[str, Any], *, position: int
) -> dict[str, Any] | None:
    doi_pair = _extract_crossref_doi(record)
    if doi_pair is None or not _extract_author_families(record):
        return None
    _, display_doi = doi_pair
    raw_title = record.get("title")
    title = (
        raw_title.strip()
        if isinstance(raw_title, str) and raw_title.strip()
        else "Untitled"
    )
    raw_journal = record.get("journal")
    journal = (
        raw_journal.strip()
        if isinstance(raw_journal, str) and raw_journal.strip()
        else None
    )
    return {
        "id": f"crossref-{position}",
        "authors": _extract_display_authors(record),
        "title": title,
        "year": _extract_year_int(record),
        "journal": journal,
        "doi": display_doi,
    }


async def _close_unbound_integration(integration: MCPIntegration) -> None:
    client = integration._client
    if isinstance(client, ResearchToolSet) and client._citation is not None:
        http_client = getattr(client._citation, "client", None)
        if http_client is not None and hasattr(http_client, "aclose"):
            with suppress(Exception):
                await http_client.aclose()


def _evaluate_unbound_lookup(
    entry: Mapping[str, Any], canon: str, lookup: Any, *, position: int
) -> tuple[dict[str, Any] | None, str | None]:
    if not isinstance(lookup, Mapping) or not lookup.get("resolved"):
        reason = lookup.get("reason") if isinstance(lookup, Mapping) else None
        if reason in ("not_found", "skipped_cap"):
            return None, str(reason)
        return None, "lookup_failed"

    record = lookup.get("record")
    if not isinstance(record, Mapping):
        return None, "lookup_failed"

    doi_ok, matched_key = crossref_record_matches_doi(record, canon)
    if not doi_ok:
        return None, "doi_mismatch"

    supplied_title = entry.get("title") if isinstance(entry.get("title"), str) else None
    if not crossref_record_matches_title(
        record, supplied_title, matched_key=matched_key
    ):
        return None, "title_mismatch"

    rebuilt = _rebuild_citation_from_crossref(record, position=position)
    return (rebuilt, None) if rebuilt is not None else (None, "lookup_failed")


async def _confirm_unbound_entry(
    entry: Mapping[str, Any],
    canon: str,
    integration: MCPIntegration,
    *,
    position: int,
) -> tuple[dict[str, Any] | None, str | None]:
    try:
        lookup = await integration.resolve_doi(canon)
    except _UNBOUND_LOOKUP_ERRORS as error:
        logger.warning(
            "unbound_report_doi_lookup_failed",
            position=position,
            error_type=type(error).__name__,
        )
        return None, "lookup_failed"
    return _evaluate_unbound_lookup(entry, canon, lookup, position=position)


async def confirm_unbound_citations(
    input_data: dict[str, Any],
    *,
    mcp_integration: MCPIntegration | None = None,
) -> dict[str, Any]:
    """Confirm references on a no-run-id report through Crossref and record gaps."""
    raw_results = input_data.get("aggregated_results")
    raw_citations = (
        raw_results.get("citations") if isinstance(raw_results, Mapping) else None
    )
    if (
        input_data.get("citation_binding") == "run_bound"
        or not isinstance(raw_results, Mapping)
        or not isinstance(raw_citations, list)
        or not raw_citations
    ):
        return input_data

    cap = settings.DOI_LOOKUPS_PER_RUN
    attempts = 0
    confirmed: list[dict[str, Any]] = []
    gaps: list[dict[str, Any]] = []
    owned_integration: MCPIntegration | None = None
    active_integration = mcp_integration

    try:
        for position, entry in enumerate(raw_citations):
            raw_doi = entry.get("doi") if isinstance(entry, Mapping) else None
            canon = normalize_doi(raw_doi) if isinstance(raw_doi, str) else None
            if canon is None or not isinstance(entry, Mapping):
                gaps.append({"position": position, "reason": "no_doi", "detail": ""})
                continue
            if attempts >= cap:
                gaps.append(
                    {"position": position, "reason": "skipped_cap", "detail": ""}
                )
                continue
            if active_integration is None:
                owned_integration = MCPIntegration(enable_fallback=False)
                active_integration = owned_integration

            attempts += 1
            rebuilt, gap_reason = await _confirm_unbound_entry(
                entry, canon, active_integration, position=position
            )
            if rebuilt is not None:
                confirmed.append(rebuilt)
            elif gap_reason is not None:
                gaps.append({"position": position, "reason": gap_reason, "detail": ""})
    finally:
        if owned_integration is not None:
            await _close_unbound_integration(owned_integration)

    updated_results = {**dict(raw_results), "citations": confirmed}
    return {
        **input_data,
        "aggregated_results": updated_results,
        "citation_gaps": gaps,
    }


__all__ = ["confirm_unbound_citations", "preload_run_crossref_metadata"]
