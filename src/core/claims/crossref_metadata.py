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
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from structlog import get_logger

from src.agents.integrations.mcp_tool_specs import (
    TOOL_RESOLVE_DOI,
    crossref_record_matches_doi,
    crossref_record_matches_title,
)
from src.core.acquisition.doi import is_valid_doi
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


def _extract_author_families(record: Mapping[str, Any]) -> list[str]:
    raw_families = record.get("author_families")
    if not isinstance(raw_families, list):
        return []
    families: list[str] = []
    for item in raw_families:
        if isinstance(item, str) and (cleaned := item.strip()):
            families.append(cleaned)
    return families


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

    artifacts = await artifact_repo.list_artifacts_for_run(
        run_id, organization_id=normalized_org
    )
    artifacts_by_id = {a.artifact_id: a for a in artifacts}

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

    crossref_by_doi: dict[str, list[tuple[str, dict[str, Any]]]] = defaultdict(list)
    crossref_evidence_ids: set[str] = set()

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
                evidence_from_row(row), organization_id=str(normalized_org)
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

    if not crossref_by_doi:
        return lambda _digests: {}

    preloaded: dict[str, tuple[MetadataCandidate, ...]] = {}
    for row in evidence_rows:
        if row.evidence_id in crossref_evidence_ids:
            continue
        artifact = artifacts_by_id.get(row.snapshot_artifact_id)
        if (
            artifact is None
            or artifact.content_sha256 != row.content_sha256
            or artifact.status == ArtifactStatus.INVALIDATED.value
        ):
            continue
        bib = (artifact.metadata_ or {}).get("bibliography")
        if not isinstance(bib, Mapping):
            continue
        source_doi = canonical_doi(
            bib.get("doi") if isinstance(bib.get("doi"), str) else None
        )
        source_title = bib.get("title")
        if (
            source_doi is None
            or not isinstance(source_title, str)
            or not source_title.strip()
        ):
            continue

        matched_candidates: list[MetadataCandidate] = []
        for crossref_eid, record in crossref_by_doi.get(source_doi, ()):
            doi_ok, matched_key = crossref_record_matches_doi(record, source_doi)
            if not doi_ok:
                continue
            if not crossref_record_matches_title(
                record, source_title, matched_key=matched_key
            ):
                continue
            matched_candidates.extend(
                _candidates_from_crossref_record(
                    record, crossref_evidence_id=crossref_eid
                )
            )
        if matched_candidates:
            preloaded[row.evidence_id] = tuple(matched_candidates)

    def _source(
        digests: Mapping[str, str],
    ) -> Mapping[str, tuple[MetadataCandidate, ...]]:
        return {eid: cands for eid, cands in preloaded.items() if eid in digests}

    return _source


__all__ = ["preload_run_crossref_metadata"]
