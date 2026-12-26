"""Ingest directed citation edges and preprint relations from recorded Crossref evidence.

Reads only from a persisted, digest-checked ``api_response`` evidence snapshot
never from a live HTTP response. Every reference or relation DOI is validated
against ``is_valid_citation_doi`` (N13's DOI rule plus printable ASCII without
markup quotes), resolved through ``WorkRepository.resolve_work`` without title
matching or work merging, and bounded to ``MAX_CROSSREF_REFERENCE_DOIS`` (500).
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Final

from sqlalchemy.ext.asyncio import AsyncSession
from structlog import get_logger

from src.core.acquisition.doi import normalize_citation_doi
from src.core.acquisition.service import SourceAcquisitionService
from src.core.acquisition.snapshots import (
    SnapshotIntegrityError,
    SnapshotNotFoundError,
    SnapshotStore,
    SourcePurgedError,
)
from src.core.acquisition.sources import SourceType
from src.core.claims.run_citations import evidence_from_row
from src.core.secret_settings import configured_secret_map
from src.core.tools.secrets import MappingSecretProvider, SecretProvider
from src.mcp.tools.citation_tool import MAX_CROSSREF_REFERENCE_DOIS
from src.repositories.artifact_repository import ArtifactRepository
from src.repositories.evidence_repository import EvidenceRepository
from src.repositories.tenant_scope import normalize_organization_id
from src.repositories.work_citation_repository import WorkCitationRepository
from src.repositories.work_repository import WorkRepository

CROSSREF_RESOLVE_DOI_TOOL: Final[str] = "citation.resolve_doi"
MAX_CROSSREF_RELATION_DOIS: Final[int] = 500

logger = get_logger(__name__)

_SNAPSHOT_READ_ERRORS: Final[tuple[type[BaseException], ...]] = (
    SnapshotNotFoundError,
    SnapshotIntegrityError,
    SourcePurgedError,
    OSError,
    UnicodeDecodeError,
    json.JSONDecodeError,
    ValueError,
    TypeError,
)


@dataclass(frozen=True, slots=True)
class CitationIngestionSummary:
    """Counts produced when ingesting citation edges from one Crossref evidence row."""

    evidence_id: str
    citing_work_id: uuid.UUID | None = None
    edges_inserted: int = 0
    edges_existing: int = 0
    relations_inserted: int = 0
    relations_existing: int = 0
    unresolved_without_doi: int = 0
    invalid_doi: int = 0
    self_edges_dropped: int = 0
    dropped_over_limit: int = 0
    work_conflicts: int = 0


def _non_negative_int(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        return 0
    return max(0, value)


def _reading_secret_provider(extra: SecretProvider | None) -> SecretProvider:
    merged = configured_secret_map()
    if extra is not None:
        for idx, value in enumerate(sorted(extra.secret_values())):
            merged[f"configured_provider:{idx}"] = value
    return MappingSecretProvider(merged)


async def _load_recorded_crossref_record(
    session: AsyncSession,
    *,
    store: SnapshotStore,
    evidence_id: str,
    org_id: uuid.UUID,
    secret_provider: SecretProvider | None,
    clock: Callable[[], datetime],
) -> tuple[str, str, str, Mapping[str, Any]] | None:
    row = await EvidenceRepository(session).get_evidence(
        evidence_id, organization_id=org_id
    )
    if row is None or row.source_type != SourceType.API_RESPONSE.value:
        return None

    acquisition = SourceAcquisitionService(
        boundary=None,
        store=store,
        artifacts=ArtifactRepository(session),
        evidence=EvidenceRepository(session),
        secret_provider=_reading_secret_provider(secret_provider),
        clock=clock,
    )
    try:
        raw_text = await acquisition.read_excerpt(
            evidence_from_row(row), organization_id=str(org_id)
        )
        parsed = json.loads(raw_text)
    except _SNAPSHOT_READ_ERRORS as exc:
        logger.warning(
            "crossref_citation_record_unreadable",
            evidence_id=evidence_id,
            error_type=type(exc).__name__,
        )
        return None
    if not isinstance(parsed, Mapping):
        return None
    return row.content_sha256, row.source_uri, row.run_id, parsed


async def ingest_crossref_evidence_citations(
    session: AsyncSession,
    *,
    store: SnapshotStore,
    evidence_id: str,
    organization_id: uuid.UUID | str,
    secret_provider: SecretProvider | None = None,
    clock: Callable[[], datetime] | None = None,
) -> CitationIngestionSummary:
    """Ingest ``work_citations`` and ``work_relations`` from one recorded Crossref evidence row."""
    org_id = normalize_organization_id(organization_id)
    now_fn = clock or (lambda: datetime.now(UTC))

    loaded = await _load_recorded_crossref_record(
        session,
        store=store,
        evidence_id=evidence_id,
        org_id=org_id,
        secret_provider=secret_provider,
        clock=now_fn,
    )
    if loaded is None:
        return CitationIngestionSummary(evidence_id=evidence_id)

    content_sha256, source_uri, run_id, record = loaded
    if record.get("doi_matched") is False:
        return CitationIngestionSummary(evidence_id=evidence_id)

    citing_doi = normalize_citation_doi(record.get("crossref_doi"))
    if citing_doi is None:
        return CitationIngestionSummary(evidence_id=evidence_id)

    work_repo = WorkRepository(session, clock=now_fn)
    citation_repo = WorkCitationRepository(session, clock=now_fn)

    citing_res = await work_repo.resolve_work(
        record={"doi": citing_doi, "provider": "crossref"},
        organization_id=org_id,
        content_sha256=content_sha256,
        source_uri=source_uri,
        run_id=run_id,
        link_snapshot=False,
    )
    if citing_res.work_id is None:
        return CitationIngestionSummary(
            evidence_id=evidence_id,
            work_conflicts=1,
        )
    citing_work_id = citing_res.work_id

    unresolved_without_doi = _non_negative_int(record.get("references_without_doi"))
    invalid_doi = _non_negative_int(
        record.get("references_invalid_doi")
    ) + _non_negative_int(record.get("relations_invalid_doi"))
    dropped_over_limit = _non_negative_int(record.get("references_dropped_over_limit"))
    self_edges_dropped = 0
    edges_inserted = 0
    edges_existing = 0
    relations_inserted = 0
    relations_existing = 0
    work_conflicts = 0

    raw_refs = record.get("reference_dois")
    if isinstance(raw_refs, list):
        ingested_refs = 0
        for raw_ref in raw_refs:
            cited_doi = normalize_citation_doi(raw_ref)
            if cited_doi is None:
                invalid_doi += 1
                continue
            if ingested_refs >= MAX_CROSSREF_REFERENCE_DOIS:
                dropped_over_limit += 1
                continue
            ingested_refs += 1
            if cited_doi == citing_doi:
                self_edges_dropped += 1
                continue
            cited_res = await work_repo.resolve_work(
                record={"doi": cited_doi, "provider": "crossref"},
                organization_id=org_id,
                content_sha256=content_sha256,
                source_uri=source_uri,
                run_id=run_id,
                link_snapshot=False,
            )
            if cited_res.work_id is None:
                work_conflicts += 1
                continue
            if cited_res.work_id == citing_work_id:
                self_edges_dropped += 1
                continue
            inserted = await citation_repo.upsert_citation(
                organization_id=org_id,
                citing_work_id=citing_work_id,
                cited_work_id=cited_res.work_id,
                source_evidence_id=evidence_id,
                source="crossref",
            )
            if inserted:
                edges_inserted += 1
            else:
                edges_existing += 1

    raw_preprints = record.get("is_preprint_of")
    if isinstance(raw_preprints, list):
        ingested_rels = 0
        for raw_rel in raw_preprints:
            rel_doi = normalize_citation_doi(raw_rel)
            if rel_doi is None:
                invalid_doi += 1
                continue
            if ingested_rels >= MAX_CROSSREF_RELATION_DOIS:
                break
            ingested_rels += 1
            if rel_doi == citing_doi:
                self_edges_dropped += 1
                continue
            rel_res = await work_repo.resolve_work(
                record={"doi": rel_doi, "provider": "crossref"},
                organization_id=org_id,
                content_sha256=content_sha256,
                source_uri=source_uri,
                run_id=run_id,
                link_snapshot=False,
            )
            if rel_res.work_id is None:
                work_conflicts += 1
                continue
            if rel_res.work_id == citing_work_id:
                self_edges_dropped += 1
                continue
            inserted = await citation_repo.upsert_relation(
                organization_id=org_id,
                work_id=citing_work_id,
                related_work_id=rel_res.work_id,
                source_evidence_id=evidence_id,
                relation="is_preprint_of",
            )
            if inserted:
                relations_inserted += 1
            else:
                relations_existing += 1

    return CitationIngestionSummary(
        evidence_id=evidence_id,
        citing_work_id=citing_work_id,
        edges_inserted=edges_inserted,
        edges_existing=edges_existing,
        relations_inserted=relations_inserted,
        relations_existing=relations_existing,
        unresolved_without_doi=unresolved_without_doi,
        invalid_doi=invalid_doi,
        self_edges_dropped=self_edges_dropped,
        dropped_over_limit=dropped_over_limit,
        work_conflicts=work_conflicts,
    )


__all__ = [
    "CROSSREF_RESOLVE_DOI_TOOL",
    "MAX_CROSSREF_RELATION_DOIS",
    "CitationIngestionSummary",
    "ingest_crossref_evidence_citations",
]
