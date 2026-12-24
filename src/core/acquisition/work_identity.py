"""Pure cross-run paper identity normalization and resolution rules.

Extracts normalized scholarly identifiers (DOI, arXiv ID, PMID) from either
live search records (``source``/``id``) or stored snapshot bibliographies
(``provider``/``provider_id``). Provider-supplied values are untrusted: they
are length-bounded, stripped of control characters, validated by strict syntax,
and matched by equality only. Titles are never used to match.
"""

from __future__ import annotations

import re
import unicodedata
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Final
from urllib.parse import urlsplit

from src.core.acquisition.search_result import canonical_doi
from src.core.contracts.redaction import REDACTION_MARKER

__all__ = [
    "MAX_WORK_IDENTIFIER_LENGTH",
    "NormalizedWorkRecord",
    "WorkIdentifierKey",
    "WorkIdentifierScheme",
    "WorkResolutionDecision",
    "WorkResolutionStatus",
    "decide_work_resolution",
    "extract_work_identifiers",
    "normalize_source_record",
]

MAX_WORK_IDENTIFIER_LENGTH: Final[int] = 256
_MAX_ARXIV_LENGTH: Final[int] = 64
_MAX_PROVIDER_LENGTH: Final[int] = 64
_REDACTION_MARKER_LOWER: Final[str] = REDACTION_MARKER.lower()
_ARXIV_DOI_PREFIX: Final[str] = "10.48550/arxiv."
_ARXIV_VERSION_RE: Final[re.Pattern[str]] = re.compile(r"v\d+$", re.IGNORECASE)
_ARXIV_ID_RE: Final[re.Pattern[str]] = re.compile(
    r"^(?:arxiv:)?(\d{4}\.\d{4,5}|[a-z-]+(?:\.[a-z-]+)?/\d{7})(?:v\d+)?$",
    re.IGNORECASE | re.ASCII,
)
_PMID_RE: Final[re.Pattern[str]] = re.compile(
    r"^(?:pmid[:\-])?([1-9]\d{0,15})$",
    re.IGNORECASE | re.ASCII,
)
_PREFIXED_ARXIV_RE: Final[re.Pattern[str]] = re.compile(
    r"^arxiv:(\d{4}\.\d{4,5}|[a-z-]+(?:\.[a-z-]+)?/\d{7})(?:v\d+)?$",
    re.IGNORECASE | re.ASCII,
)
_PREFIXED_PMID_RE: Final[re.Pattern[str]] = re.compile(
    r"^pmid[:\-]([1-9]\d{0,15})$",
    re.IGNORECASE | re.ASCII,
)
_ARXIV_URL_HOSTS: Final[frozenset[str]] = frozenset({"arxiv.org", "export.arxiv.org"})
_PUBMED_URL_HOSTS: Final[frozenset[str]] = frozenset({"pubmed.ncbi.nlm.nih.gov"})
_LEGACY_PUBMED_HOSTS: Final[frozenset[str]] = frozenset(
    {"ncbi.nlm.nih.gov", "www.ncbi.nlm.nih.gov"}
)
_DOI_URL_HOSTS: Final[frozenset[str]] = frozenset({"doi.org", "dx.doi.org"})


class WorkIdentifierScheme(StrEnum):
    """Supported scholarly identifier schemes."""

    DOI = "doi"
    ARXIV = "arxiv"
    PMID = "pmid"


_SCHEME_ORDER: Final[dict[WorkIdentifierScheme, int]] = {
    WorkIdentifierScheme.DOI: 0,
    WorkIdentifierScheme.ARXIV: 1,
    WorkIdentifierScheme.PMID: 2,
}


class WorkResolutionStatus(StrEnum):
    """Outcome of resolving a source record against existing works."""

    CREATED = "created"
    MATCHED = "matched"
    CONFLICT = "identity_conflict"
    NO_IDENTIFIERS = "no_identifiers"


@dataclass(frozen=True, slots=True)
class WorkIdentifierKey:
    """One normalized ``(scheme, value)`` scholarly identifier."""

    scheme: WorkIdentifierScheme
    value: str


@dataclass(frozen=True, slots=True)
class NormalizedWorkRecord:
    """Unified view over live search records and stored snapshot bibliographies."""

    provider: str | None
    provider_id: str | None
    doi: str | None
    arxiv_id: str | None
    pmid: str | None
    url: str | None
    external_ids: Mapping[str, str]


@dataclass(frozen=True, slots=True)
class WorkResolutionDecision:
    """Pure decision produced before any database write."""

    status: WorkResolutionStatus
    work_id: uuid.UUID | None
    identifiers_to_attach: tuple[WorkIdentifierKey, ...]
    matched_work_ids: tuple[uuid.UUID, ...] = ()


def _has_control_char(value: str) -> bool:
    return any(unicodedata.category(ch).startswith("C") for ch in value)


def _clean_text(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    if _has_control_char(value):
        return None
    cleaned = value.strip()
    return cleaned or None


def _contains_redaction_marker(value: str) -> bool:
    return _REDACTION_MARKER_LOWER in value.lower()


def _doi_resolver_path(raw_url: str) -> str | None:
    try:
        parts = urlsplit(raw_url)
    except ValueError:
        return None
    if parts.scheme not in ("http", "https") or not parts.netloc or "@" in parts.netloc:
        return None
    if parts.netloc.lower() not in _DOI_URL_HOSTS:
        return None
    return parts.path.strip("/") or None


def _normalize_doi(raw: str | None) -> str | None:
    if raw is None or _has_control_char(raw):
        return None
    cleaned = raw.strip()
    if not cleaned:
        return None
    if cleaned.lower().startswith(("http://", "https://")):
        candidate = _doi_resolver_path(cleaned)
        if candidate is None:
            return None
    else:
        candidate = cleaned
    doi = canonical_doi(candidate)
    if (
        doi is None
        or len(doi) > MAX_WORK_IDENTIFIER_LENGTH
        or _contains_redaction_marker(doi)
    ):
        return None
    if any(ch.isspace() or unicodedata.category(ch).startswith("C") for ch in doi):
        return None
    return doi


def _normalize_arxiv_id(raw: str | None) -> str | None:
    if raw is None or _has_control_char(raw):
        return None
    cleaned = raw.strip()
    if (
        not cleaned
        or len(cleaned) > _MAX_ARXIV_LENGTH
        or _contains_redaction_marker(cleaned)
    ):
        return None
    match = _ARXIV_ID_RE.match(cleaned)
    if match is None:
        return None
    base = _ARXIV_VERSION_RE.sub("", match.group(1)).lower()
    return base if base and len(base) <= _MAX_ARXIV_LENGTH else None


def _normalize_pmid(raw: str | None) -> str | None:
    if raw is None or _has_control_char(raw):
        return None
    cleaned = raw.strip()
    if not cleaned or len(cleaned) > 32 or _contains_redaction_marker(cleaned):
        return None
    match = _PMID_RE.match(cleaned)
    return match.group(1) if match is not None else None


def normalize_source_record(record: Mapping[str, Any]) -> NormalizedWorkRecord:
    """Normalize both ``source``/``id`` and ``provider``/``provider_id`` shapes."""
    raw_provider = _clean_text(record.get("provider")) or _clean_text(
        record.get("source")
    )
    provider = (
        raw_provider.lower()
        if raw_provider is not None and len(raw_provider) <= _MAX_PROVIDER_LENGTH
        else None
    )
    provider_id = _clean_text(record.get("provider_id")) or _clean_text(
        record.get("id")
    )
    raw_external = record.get("externalIds") or record.get("external_ids")
    external_ids: dict[str, str] = {}
    if isinstance(raw_external, Mapping):
        for key, value in raw_external.items():
            if isinstance(key, str):
                cleaned_val = _clean_text(value)
                if cleaned_val is not None:
                    external_ids[key.lower()] = cleaned_val

    return NormalizedWorkRecord(
        provider=provider,
        provider_id=provider_id,
        doi=_clean_text(record.get("doi")),
        arxiv_id=_clean_text(record.get("arxiv_id"))
        or _clean_text(record.get("arxiv")),
        pmid=_clean_text(record.get("pmid")),
        url=_clean_text(record.get("url")),
        external_ids=external_ids,
    )


def _extract_arxiv_from_path(path: str) -> WorkIdentifierKey | None:
    prefix, _, rest = path.partition("/")
    if prefix not in ("abs", "pdf") or not rest:
        return None
    if prefix == "pdf" and rest.lower().endswith(".pdf"):
        rest = rest[:-4]
    arxiv_id = _normalize_arxiv_id(rest)
    return (
        WorkIdentifierKey(WorkIdentifierScheme.ARXIV, arxiv_id)
        if arxiv_id is not None
        else None
    )


def _extract_pmid_from_url(host: str, path: str) -> WorkIdentifierKey | None:
    if host in _PUBMED_URL_HOSTS:
        candidate = path
    elif host in _LEGACY_PUBMED_HOSTS:
        prefix, _, rest = path.partition("/")
        if prefix.lower() != "pubmed" or not rest:
            return None
        candidate = rest
    else:
        return None
    pmid = _normalize_pmid(candidate)
    return (
        WorkIdentifierKey(WorkIdentifierScheme.PMID, pmid) if pmid is not None else None
    )


def _extract_from_url(url: str) -> list[WorkIdentifierKey]:
    try:
        parts = urlsplit(url)
    except ValueError:
        return []
    if parts.scheme not in ("http", "https") or not parts.netloc or "@" in parts.netloc:
        return []
    host = parts.netloc.lower()
    path = parts.path.strip("/")

    if host in _DOI_URL_HOSTS:
        doi = _normalize_doi(path)
        return [WorkIdentifierKey(WorkIdentifierScheme.DOI, doi)] if doi else []
    if host in _ARXIV_URL_HOSTS:
        ident = _extract_arxiv_from_path(path)
        return [ident] if ident is not None else []
    pmid_ident = _extract_pmid_from_url(host, path)
    return [pmid_ident] if pmid_ident is not None else []


def _collect_explicit_identifiers(
    normalized: NormalizedWorkRecord,
) -> tuple[set[WorkIdentifierKey], bool]:
    found: set[WorkIdentifierKey] = set()
    explicit_doi_found = False

    for raw_doi in (normalized.doi, normalized.external_ids.get("doi")):
        doi = _normalize_doi(raw_doi)
        if doi is not None:
            found.add(WorkIdentifierKey(WorkIdentifierScheme.DOI, doi))
            explicit_doi_found = True

    for raw_arxiv in (normalized.arxiv_id, normalized.external_ids.get("arxiv")):
        arxiv_id = _normalize_arxiv_id(raw_arxiv)
        if arxiv_id is not None:
            found.add(WorkIdentifierKey(WorkIdentifierScheme.ARXIV, arxiv_id))

    for raw_pmid in (normalized.pmid, normalized.external_ids.get("pubmed")):
        pmid = _normalize_pmid(raw_pmid)
        if pmid is not None:
            found.add(WorkIdentifierKey(WorkIdentifierScheme.PMID, pmid))

    return found, explicit_doi_found


def _collect_provider_identifiers(
    normalized: NormalizedWorkRecord,
) -> list[WorkIdentifierKey]:
    pid = normalized.provider_id
    if pid is None:
        return []
    if normalized.provider == "arxiv":
        arxiv_id = _normalize_arxiv_id(pid)
        return (
            [WorkIdentifierKey(WorkIdentifierScheme.ARXIV, arxiv_id)]
            if arxiv_id
            else []
        )
    if normalized.provider == "pubmed":
        pmid = _normalize_pmid(pid)
        return [WorkIdentifierKey(WorkIdentifierScheme.PMID, pmid)] if pmid else []

    found: list[WorkIdentifierKey] = []
    arxiv_match = _PREFIXED_ARXIV_RE.match(pid)
    if arxiv_match is not None:
        arxiv_id = _normalize_arxiv_id(arxiv_match.group(1))
        if arxiv_id is not None:
            found.append(WorkIdentifierKey(WorkIdentifierScheme.ARXIV, arxiv_id))
    pmid_match = _PREFIXED_PMID_RE.match(pid)
    if pmid_match is not None:
        found.append(WorkIdentifierKey(WorkIdentifierScheme.PMID, pmid_match.group(1)))
    return found


def _expand_arxiv_dois(found: set[WorkIdentifierKey]) -> None:
    for ident in list(found):
        if ident.scheme is WorkIdentifierScheme.DOI and ident.value.startswith(
            _ARXIV_DOI_PREFIX
        ):
            arxiv_id = _normalize_arxiv_id(ident.value[len(_ARXIV_DOI_PREFIX) :])
            if arxiv_id is not None:
                found.add(WorkIdentifierKey(WorkIdentifierScheme.ARXIV, arxiv_id))


def extract_work_identifiers(
    record: Mapping[str, Any],
) -> tuple[WorkIdentifierKey, ...]:
    """Extract normalized ``(scheme, value)`` identifiers from a source record.

    Returns a deterministic, deduplicated tuple ordered by scheme
    (``doi``, ``arxiv``, ``pmid``) then value. Returns ``()`` when the record
    carries none of the three schemes.
    """
    normalized = normalize_source_record(record)
    found, explicit_doi_found = _collect_explicit_identifiers(normalized)
    found.update(_collect_provider_identifiers(normalized))

    if normalized.url is not None:
        for ident in _extract_from_url(normalized.url):
            if ident.scheme is WorkIdentifierScheme.DOI and explicit_doi_found:
                continue
            found.add(ident)

    _expand_arxiv_dois(found)
    return tuple(
        sorted(found, key=lambda item: (_SCHEME_ORDER[item.scheme], item.value))
    )


def decide_work_resolution(
    identifiers: Sequence[WorkIdentifierKey],
    existing_matches: Mapping[WorkIdentifierKey, uuid.UUID],
) -> WorkResolutionDecision:
    """Decide whether to create, attach to one work, or reject as conflict.

    Never merges two existing works: when ``identifiers`` resolve to more than
    one distinct work id, returns ``CONFLICT`` with nothing to attach.
    """
    unique_ids = tuple(dict.fromkeys(identifiers))
    if not unique_ids:
        return WorkResolutionDecision(
            status=WorkResolutionStatus.NO_IDENTIFIERS,
            work_id=None,
            identifiers_to_attach=(),
        )

    matched_work_ids = tuple(
        dict.fromkeys(
            existing_matches[key] for key in unique_ids if key in existing_matches
        )
    )
    if len(matched_work_ids) > 1:
        return WorkResolutionDecision(
            status=WorkResolutionStatus.CONFLICT,
            work_id=None,
            identifiers_to_attach=(),
            matched_work_ids=matched_work_ids,
        )
    if len(matched_work_ids) == 1:
        target_work_id = matched_work_ids[0]
        to_attach = tuple(key for key in unique_ids if key not in existing_matches)
        return WorkResolutionDecision(
            status=WorkResolutionStatus.MATCHED,
            work_id=target_work_id,
            identifiers_to_attach=to_attach,
            matched_work_ids=matched_work_ids,
        )
    return WorkResolutionDecision(
        status=WorkResolutionStatus.CREATED,
        work_id=None,
        identifiers_to_attach=unique_ids,
    )
