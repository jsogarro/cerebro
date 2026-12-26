"""Ingest directed citation edges and preprint relations from recorded Crossref evidence.

Reads only from a persisted, digest-checked ``api_response`` evidence snapshot,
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
class CitationIngestionOptions:
    """Optional secret provider and clock overrides for citation ingestion."""

    secret_provider: SecretProvider | None = None
    clock: Callable[[], datetime] | None = None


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


@dataclass(frozen=True, slots=True)
class _LoadedRecord:
    content_sha256: str
    source_uri: str
    run_id: str
    record: Mapping[str, Any]


@dataclass(slots=True)
class _IngestionCounts:
    edges_inserted: int = 0
    edges_existing: int = 0
    relations_inserted: int = 0
    relations_existing: int = 0
    invalid_doi: int = 0
    self_edges_dropped: int = 0
    dropped_over_limit: int = 0
    work_conflicts: int = 0


@dataclass(frozen=True, slots=True)
class _EdgeWriter:
    org_id: uuid.UUID
    evidence_id: str
    citing_doi: str
    citing_work_id: uuid.UUID
    loaded: _LoadedRecord
    work_repo: WorkRepository
    citation_repo: WorkCitationRepository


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
    options: CitationIngestionOptions,
) -> _LoadedRecord | None:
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
        secret_provider=_reading_secret_provider(options.secret_provider),
        clock=options.clock or (lambda: datetime.now(UTC)),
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
    return _LoadedRecord(
        content_sha256=row.content_sha256,
        source_uri=row.source_uri,
        run_id=row.run_id,
        record=parsed,
    )


async def _resolve_target_work(
    writer: _EdgeWriter, target_doi: str
) -> uuid.UUID | None:
    res = await writer.work_repo.resolve_work(
        record={"doi": target_doi, "provider": "crossref"},
        organization_id=writer.org_id,
        content_sha256=writer.loaded.content_sha256,
        source_uri=writer.loaded.source_uri,
        run_id=writer.loaded.run_id,
        link_snapshot=False,
    )
    return res.work_id


async def _ingest_reference_dois(
    writer: _EdgeWriter,
    raw_refs: Any,
    counts: _IngestionCounts,
) -> None:
    if not isinstance(raw_refs, list):
        return
    ingested_refs = 0
    for raw_ref in raw_refs:
        cited_doi = normalize_citation_doi(raw_ref)
        if cited_doi is None:
            counts.invalid_doi += 1
            continue
        if ingested_refs >= MAX_CROSSREF_REFERENCE_DOIS:
            counts.dropped_over_limit += 1
            continue
        ingested_refs += 1
        if cited_doi == writer.citing_doi:
            counts.self_edges_dropped += 1
            continue
        target_work_id = await _resolve_target_work(writer, cited_doi)
        if target_work_id is None:
            counts.work_conflicts += 1
            continue
        if target_work_id == writer.citing_work_id:
            counts.self_edges_dropped += 1
            continue
        inserted = await writer.citation_repo.upsert_citation(
            organization_id=writer.org_id,
            citing_work_id=writer.citing_work_id,
            cited_work_id=target_work_id,
            source_evidence_id=writer.evidence_id,
            source="crossref",
        )
        if inserted:
            counts.edges_inserted += 1
        else:
            counts.edges_existing += 1


async def _ingest_preprint_relations(
    writer: _EdgeWriter,
    raw_preprints: Any,
    counts: _IngestionCounts,
) -> None:
    if not isinstance(raw_preprints, list):
        return
    ingested_rels = 0
    for raw_rel in raw_preprints:
        rel_doi = normalize_citation_doi(raw_rel)
        if rel_doi is None:
            counts.invalid_doi += 1
            continue
        if ingested_rels >= MAX_CROSSREF_RELATION_DOIS:
            break
        ingested_rels += 1
        if rel_doi == writer.citing_doi:
            counts.self_edges_dropped += 1
            continue
        target_work_id = await _resolve_target_work(writer, rel_doi)
        if target_work_id is None:
            counts.work_conflicts += 1
            continue
        if target_work_id == writer.citing_work_id:
            counts.self_edges_dropped += 1
            continue
        inserted = await writer.citation_repo.upsert_relation(
            organization_id=writer.org_id,
            work_id=writer.citing_work_id,
            related_work_id=target_work_id,
            source_evidence_id=writer.evidence_id,
            relation="is_preprint_of",
        )
        if inserted:
            counts.relations_inserted += 1
        else:
            counts.relations_existing += 1


async def ingest_crossref_evidence_citations(
    session: AsyncSession,
    *,
    store: SnapshotStore,
    evidence_id: str,
    organization_id: uuid.UUID | str,
    options: CitationIngestionOptions | None = None,
) -> CitationIngestionSummary:
    """Ingest ``work_citations`` and ``work_relations`` from one recorded Crossref evidence row."""
    opts = options if options is not None else CitationIngestionOptions()
    org_id = normalize_organization_id(organization_id)
    now_fn = opts.clock or (lambda: datetime.now(UTC))

    loaded = await _load_recorded_crossref_record(
        session,
        store=store,
        evidence_id=evidence_id,
        org_id=org_id,
        options=opts,
    )
    if loaded is None or loaded.record.get("doi_matched") is False:
        return CitationIngestionSummary(evidence_id=evidence_id)

    citing_doi = normalize_citation_doi(loaded.record.get("crossref_doi"))
    if citing_doi is None:
        return CitationIngestionSummary(evidence_id=evidence_id)

    work_repo = WorkRepository(session, clock=now_fn)
    citing_res = await work_repo.resolve_work(
        record={"doi": citing_doi, "provider": "crossref"},
        organization_id=org_id,
        content_sha256=loaded.content_sha256,
        source_uri=loaded.source_uri,
        run_id=loaded.run_id,
        link_snapshot=False,
    )
    if citing_res.work_id is None:
        return CitationIngestionSummary(evidence_id=evidence_id, work_conflicts=1)

    record = loaded.record
    counts = _IngestionCounts(
        invalid_doi=(
            _non_negative_int(record.get("references_invalid_doi"))
            + _non_negative_int(record.get("relations_invalid_doi"))
        ),
        dropped_over_limit=_non_negative_int(
            record.get("references_dropped_over_limit")
        ),
    )
    writer = _EdgeWriter(
        org_id=org_id,
        evidence_id=evidence_id,
        citing_doi=citing_doi,
        citing_work_id=citing_res.work_id,
        loaded=loaded,
        work_repo=work_repo,
        citation_repo=WorkCitationRepository(session, clock=now_fn),
    )
    await _ingest_reference_dois(writer, record.get("reference_dois"), counts)
    await _ingest_preprint_relations(writer, record.get("is_preprint_of"), counts)

    return CitationIngestionSummary(
        evidence_id=evidence_id,
        citing_work_id=citing_res.work_id,
        edges_inserted=counts.edges_inserted,
        edges_existing=counts.edges_existing,
        relations_inserted=counts.relations_inserted,
        relations_existing=counts.relations_existing,
        unresolved_without_doi=_non_negative_int(record.get("references_without_doi")),
        invalid_doi=counts.invalid_doi,
        self_edges_dropped=counts.self_edges_dropped,
        dropped_over_limit=counts.dropped_over_limit,
        work_conflicts=counts.work_conflicts,
    )


__all__ = [
    "CROSSREF_RESOLVE_DOI_TOOL",
    "MAX_CROSSREF_RELATION_DOIS",
    "CitationIngestionOptions",
    "CitationIngestionSummary",
    "ingest_crossref_evidence_citations",
]
