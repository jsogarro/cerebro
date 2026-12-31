"""The typed shape of one academic search hit and of what recording it did.

``RetrievedSource`` is the single reading of a provider record: which source it
names, what text it contributes, and what bibliographic identity it carries.
Nothing is synthesized; a field the provider did not supply stays absent.
``SourceRecordingOutcome`` is what the recorder reports per source, so a caller
can tell a recorded source from a skipped or failed one and, on replay, still
learns the stable evidence id.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Final
from urllib.parse import urlsplit, urlunsplit

from pydantic import BaseModel, ConfigDict, JsonValue

from src.core.acquisition.doi import DOI_URI_PREFIX, normalize_doi
from src.core.acquisition.resolution import locate
from src.core.budget import estimate_prompt_tokens
from src.core.library.search import (
    LIBRARY_SEMANTIC_BOOST_FLOOR,
    LIBRARY_SIMILARITY_CUTOFF,
)
from src.security.content_sanitizer import escape_for_delimited_prompt

if TYPE_CHECKING:
    from src.core.acquisition.passages import SelectedPassage

__all__ = [
    "DEFAULT_MAX_PROMPT_SOURCES",
    "MAX_SOURCE_URI_LENGTH",
    "MIN_SOURCE_SHARE_TOKENS",
    "BoundedSelectionResult",
    "DisplayedPassageBinding",
    "PromptSourceEntry",
    "RetrievedSource",
    "SelectionDiagnostics",
    "SelectionReason",
    "SourceDisposition",
    "SourceRecordingOutcome",
    "canonical_doi",
    "canonical_provider_id",
    "canonical_url",
    "idf_weights",
    "query_identifiers",
    "render_fulltext_source_block",
    "render_selection_sources",
    "render_selection_sources_v2",
    "score_span",
    "select_bounded_sources",
    "snapshot_artifact_id_for_evidence",
    "source_ref",
    "source_text",
    "source_uri",
    "tokenize",
]

MAX_SOURCE_URI_LENGTH: Final[int] = 2048
DEFAULT_MAX_PROMPT_SOURCES: Final[int] = 10
MIN_SOURCE_SHARE_TOKENS: Final[int] = 80
_CHARS_PER_TOKEN: Final[int] = 3
_DOI = re.compile(r"^10\.\d{4,9}/\S+$")
_ARXIV_VERSION = re.compile(r"v\d+$", re.IGNORECASE)
_ARXIV_ID_RE = re.compile(
    r"^(?:arxiv:)?(\d{4}\.\d{4,5}(?:v\d+)?|[a-z-]+(?:\.[a-z-]+)?/\d{7}(?:v\d+)?)$",
    re.IGNORECASE,
)
_PREFIXED_ID_RE = re.compile(
    r"^(?:pmid|pmcid|pmc|s2|openalex|biorxiv|medrxiv|ssrn|isbn|issn|orcid)[:\-][a-z0-9._/-]*\d[a-z0-9._/-]*$",
    re.IGNORECASE,
)
_PMC_ID_RE = re.compile(r"^pmc\d{5,}$", re.IGNORECASE)
_LONG_HEX_ID_RE = re.compile(
    r"^(?=[0-9a-f]{16,}$)(?=.*[a-f])(?=.*\d)[0-9a-f]+$",
    re.IGNORECASE,
)
_YEAR = re.compile(r"^\d{4}$")
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_STOPWORDS: Final[frozenset[str]] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "in",
        "into",
        "is",
        "it",
        "of",
        "on",
        "or",
        "our",
        "that",
        "the",
        "this",
        "to",
        "we",
        "with",
    }
)


def source_text(source: Mapping[str, Any]) -> str:
    """The text a search record contributes: its title and abstract."""

    abstract = str(source.get("abstract") or "").strip()
    if not abstract:
        return ""
    title = str(source.get("title") or "").strip()
    return f"{title}\n\n{abstract}" if title else abstract


def source_uri(source: Mapping[str, Any]) -> str | None:
    """Name the record's source from an http(s) URL or a DOI, else ``None``.

    Provider-supplied strings are untrusted: anything else, or anything over
    the length cap, is refused rather than normalized.
    """

    url = str(source.get("url") or "").strip()
    if url:
        try:
            parts = urlsplit(url)
        except ValueError:
            parts = None
        if parts is not None:
            valid = (
                parts.scheme in ("http", "https")
                and bool(parts.netloc)
                and "@" not in parts.netloc  # userinfo can carry credentials
            )
            return url if valid and len(url) <= MAX_SOURCE_URI_LENGTH else None
        return None
    doi = str(source.get("doi") or "").strip()
    if _DOI.match(doi) and len(doi) <= MAX_SOURCE_URI_LENGTH - 16:
        return f"https://doi.org/{doi}"
    return None


def _year(value: Any) -> int | None:
    text = str(value or "").strip()
    return int(text) if _YEAR.match(text) else None


def _text(value: Any) -> str | None:
    return str(value).strip() or None if value is not None else None


def _external_ids(record: Mapping[str, Any]) -> dict[str, str]:
    raw = record.get("externalIds") or record.get("external_ids")
    if not isinstance(raw, Mapping):
        return {}
    out: dict[str, str] = {}
    for key, value in raw.items():
        if isinstance(key, str):
            text = _text(value)
            if text is not None:
                out[key.lower()] = text
    return out


class RetrievedSource(BaseModel):
    model_config = ConfigDict(frozen=True)

    provider: str | None = None
    provider_id: str | None = None
    title: str = ""
    abstract: str = ""
    authors: tuple[str, ...] = ()
    year: int | None = None
    venue: str | None = None
    url: str | None = None
    doi: str | None = None
    arxiv_id: str | None = None
    pmid: str | None = None

    @classmethod
    def from_record(cls, record: Mapping[str, Any]) -> RetrievedSource:
        authors = record.get("authors")
        ext_ids = _external_ids(record)
        return cls(
            provider=_text(record.get("source")),
            provider_id=_text(record.get("id")),
            title=str(record.get("title") or "").strip(),
            abstract=str(record.get("abstract") or "").strip(),
            authors=tuple(
                str(a).strip()
                for a in (authors if isinstance(authors, Sequence) else ())
                if not isinstance(authors, str) and str(a).strip()
            ),
            year=_year(record.get("year")),
            venue=_text(record.get("venue") or record.get("journal")),
            url=_text(record.get("url")),
            doi=_text(record.get("doi")) or ext_ids.get("doi"),
            arxiv_id=(
                _text(record.get("arxiv_id"))
                or _text(record.get("arxiv"))
                or ext_ids.get("arxiv")
            ),
            pmid=_text(record.get("pmid")) or ext_ids.get("pubmed"),
        )

    def text(self) -> str:
        return source_text(self.model_dump())

    def uri(self) -> str | None:
        return source_uri(self.model_dump())

    def bibliography(self) -> dict[str, JsonValue]:
        """Identity and citation fields kept with the snapshot, absent ones omitted."""

        fields: dict[str, JsonValue] = {
            "provider": self.provider,
            "provider_id": self.provider_id,
            "title": self.title or None,
            "authors": list(self.authors) or None,
            "year": self.year,
            "venue": self.venue,
            "url": self.url,
            "doi": self.doi,
            "arxiv_id": self.arxiv_id,
            "pmid": self.pmid,
        }
        return {k: v for k, v in fields.items() if v is not None}


class SourceDisposition(StrEnum):
    RECORDED = "recorded"
    ALREADY_RECORDED = "already_recorded"
    SKIPPED = "skipped"
    FAILED = "failed"


class SourceRecordingOutcome(BaseModel):
    """What happened to the source at ``index`` of the search result."""

    model_config = ConfigDict(frozen=True)

    index: int
    disposition: SourceDisposition
    source_uri: str | None = None
    provider: str | None = None
    provider_id: str | None = None
    doi: str | None = None
    year: int | None = None
    evidence_id: str | None = None
    snapshot_artifact_id: str | None = None
    reason: str | None = None


class SelectionReason(StrEnum):
    """Low-cardinality reason codes for source omission, dedupe, or truncation."""

    NOT_RECORDED = "not_recorded"
    MISSING_IDENTITY = "missing_identity"
    OUT_OF_YEAR_RANGE = "out_of_year_range"
    UNKNOWN_YEAR = "unknown_year"
    DUPLICATE_DOI = "duplicate_doi"
    DUPLICATE_PROVIDER_ID = "duplicate_provider_id"
    DUPLICATE_URL = "duplicate_url"
    SOURCE_CAP = "source_cap"
    CONTEXT_BUDGET = "context_budget"
    OMITTED_BUDGET = "omitted_budget"
    EXCERPT_TRUNCATED = "excerpt_truncated"


def canonical_doi(value: str | None) -> str | None:
    """Normalize a DOI string or doi.org URL using ASCII-only case folding."""
    if not value:
        return None
    return normalize_doi(str(value), max_length=MAX_SOURCE_URI_LENGTH - 16)


def canonical_url(value: str | None) -> str | None:
    """Normalize an http(s) URL for deduplication without trusting credentials."""
    if not value:
        return None
    raw = str(value).strip()
    if not raw or len(raw) > MAX_SOURCE_URI_LENGTH:
        return None
    try:
        parts = urlsplit(raw)
    except ValueError:
        return None
    if parts.scheme not in ("http", "https") or not parts.netloc or "@" in parts.netloc:
        return None
    host = parts.netloc.lower()
    if host.endswith(":80") and parts.scheme == "http":
        host = host[:-3]
    elif host.endswith(":443") and parts.scheme == "https":
        host = host[:-4]
    path = parts.path.rstrip("/")
    return urlunsplit(("https", host, path, parts.query, ""))


def canonical_provider_id(source: Mapping[str, Any]) -> tuple[str, str] | None:
    """Canonical ``(provider, provider_id)`` identity when both are present."""
    provider = _text(source.get("source"))
    provider_id = _text(source.get("id"))
    if not provider or not provider_id:
        return None
    norm_provider = provider.lower()
    if (pid_doi := canonical_doi(provider_id)) is not None:
        return (norm_provider, pid_doi)
    norm_id = (
        _ARXIV_VERSION.sub("", provider_id) if norm_provider == "arxiv" else provider_id
    )
    return (norm_provider, norm_id.lower())


def _source_doi(source: Mapping[str, Any]) -> str | None:
    doi = canonical_doi(_text(source.get("doi")))
    if doi:
        return doi
    url = _text(source.get("url"))
    if url and DOI_URI_PREFIX.match(url):
        return canonical_doi(url)
    return None


def source_ref(source: Mapping[str, Any]) -> str | None:
    """A stable citation identity for a source without a recorded evidence id."""
    doi = _source_doi(source)
    if doi:
        return f"doi:{doi}"
    uri = source_uri(source)
    if uri:
        return f"url-sha256:{hashlib.sha256(uri.encode()).hexdigest()[:16]}"
    prov = canonical_provider_id(source)
    if prov:
        return f"{prov[0]}:{prov[1]}"
    return None


@dataclass(frozen=True, slots=True)
class PromptSourceEntry:
    """One bounded source block selected for the model prompt."""

    index: int
    ref: str
    evidence_id: str | None
    locator: str | None
    excerpt: str
    excerpt_sha256: str | None
    original_bytes: int
    excerpt_bytes: int
    truncated: bool
    query_score: float
    relevance_rank: int
    duplicate_count: int
    rendered_block: str
    tokens_used: int
    fulltext_evidence_id: str | None = None
    passages: tuple[SelectedPassage, ...] = ()
    is_upload: bool = False
    document_id: str | None = None


@dataclass(frozen=True, slots=True)
class SelectionDiagnostics:
    """Body-free diagnostics describing source survival, truncation, and budget."""

    retrieved_count: int
    eligible_count: int
    deduped_count: int
    selected_count: int
    truncated_count: int
    omitted_count: int
    reason_counts: dict[str, int]
    context_window_tokens: int
    output_reserve_tokens: int
    instruction_tokens: int
    evidence_budget_tokens: int
    evidence_tokens_used: int
    prompt_tokens_estimated: int
    sources: tuple[dict[str, Any], ...]
    omitted_sources: tuple[dict[str, Any], ...]
    budget_cap_tokens: int | None = None
    fulltext_sources: int = 0
    passages_shown: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "retrieved_count": self.retrieved_count,
            "eligible_count": self.eligible_count,
            "deduped_count": self.deduped_count,
            "selected_count": self.selected_count,
            "truncated_count": self.truncated_count,
            "omitted_count": self.omitted_count,
            "reason_counts": dict(self.reason_counts),
            "context_window_tokens": self.context_window_tokens,
            "budget_cap_tokens": self.budget_cap_tokens,
            "output_reserve_tokens": self.output_reserve_tokens,
            "instruction_tokens": self.instruction_tokens,
            "evidence_budget_tokens": self.evidence_budget_tokens,
            "evidence_tokens_used": self.evidence_tokens_used,
            "prompt_tokens_estimated": self.prompt_tokens_estimated,
            "fulltext_sources": self.fulltext_sources,
            "passages_shown": self.passages_shown,
            "sources": [dict(s) for s in self.sources],
            "omitted_sources": [dict(s) for s in self.omitted_sources],
        }


@dataclass(frozen=True, slots=True)
class DisplayedPassageBinding:
    """Server-side binding for one final displayed passage token."""

    token: str
    source_index: int
    passage_index: int
    source_ref: str
    evidence_id: str | None
    snapshot_id: str | None
    locator: str | None
    excerpt_sha256: str | None
    is_upload: bool = False
    document_id: str | None = None
    page: int | None = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class BoundedSelectionResult:
    """Output of deduplication, relevance ranking, and prompt-budgeted selection."""

    eligible_sources: list[dict[str, Any]]
    prompt_entries: list[PromptSourceEntry]
    rendered_sources: str
    diagnostics: SelectionDiagnostics


def _provenance_entry(
    source: Mapping[str, Any],
    *,
    ref: str,
    evidence_id: str | None,
    duplicate_reason: SelectionReason | None = None,
) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "provider": _text(source.get("source")),
        "provider_id": _text(source.get("id")),
        "doi": _source_doi(source),
        "url": source_uri(source),
        "ref": ref,
        "evidence_id": evidence_id,
        "duplicate_reason": duplicate_reason.value if duplicate_reason else None,
    }
    return {k: v for k, v in entry.items() if v is not None}


def _tokenize(text: str) -> list[str]:
    raw = _TOKEN_RE.findall(text.lower())
    filtered = [tok for tok in raw if len(tok) >= 2 and tok not in _STOPWORDS]
    return filtered or raw


def _query_identifiers(query: str) -> set[str]:
    identifiers: set[str] = set()
    for raw_token in query.split():
        cleaned = raw_token.strip(".,;:()[]{}<>\"'")
        if not cleaned:
            continue
        doi = canonical_doi(cleaned)
        if doi:
            identifiers.add(doi)
            continue
        url = canonical_url(cleaned)
        if url:
            identifiers.add(url)
            continue
        arxiv_match = _ARXIV_ID_RE.match(cleaned)
        if arxiv_match:
            bare = arxiv_match.group(1).lower()
            identifiers.add(bare)
            identifiers.add(_ARXIV_VERSION.sub("", bare))
            continue
        lowered = cleaned.lower()
        if (
            _PREFIXED_ID_RE.match(lowered)
            or _PMC_ID_RE.match(lowered)
            or _LONG_HEX_ID_RE.match(lowered)
        ):
            identifiers.add(lowered)
    return identifiers


def _source_matches_query_id(source: Mapping[str, Any], query_ids: set[str]) -> bool:
    if not query_ids:
        return False
    records: list[Mapping[str, Any]] = [source, *(source.get("provenance") or ())]
    for rec in records:
        doi = _source_doi(rec)
        if doi and doi in query_ids:
            return True
        url = canonical_url(_text(rec.get("url")))
        if url and url in query_ids:
            return True
        pid = _text(rec.get("id") or rec.get("provider_id"))
        if pid:
            pid_doi = canonical_doi(pid)
            if pid_doi is not None:
                if pid_doi in query_ids:
                    return True
            else:
                norm = pid.lower()
                if norm in query_ids or _ARXIV_VERSION.sub("", norm) in query_ids:
                    return True
    return False


def _is_upload_source(source: Mapping[str, Any]) -> bool:
    return source.get("retrieved_from") == "library_upload"


def _upload_passage_text(
    source: Mapping[str, Any], upload_texts: Mapping[str, str] | None
) -> str:
    if not upload_texts:
        return ""
    ev_id = source.get("evidence_id") or source.get("ref")
    if not isinstance(ev_id, str) or not ev_id:
        return ""
    return upload_texts.get(ev_id, "")


def _idf_weights(
    query_terms: list[str],
    sources: Sequence[Mapping[str, Any]],
    *,
    upload_texts: Mapping[str, str] | None = None,
) -> dict[str, float]:
    unique_terms = list(dict.fromkeys(query_terms))
    if not unique_terms:
        return {}
    n_docs = len(sources)
    doc_freq: Counter[str] = Counter()
    for source in sources:
        if _is_upload_source(source):
            doc_tokens = set(_tokenize(_upload_passage_text(source, upload_texts)))
        else:
            doc_tokens = set(
                _tokenize(f"{source.get('title') or ''} {source.get('abstract') or ''}")
            )
        for term in unique_terms:
            if term in doc_tokens:
                doc_freq[term] += 1
    return {
        term: math.log(1.0 + (n_docs + 1.0) / (doc_freq[term] + 1.0))
        for term in unique_terms
    }


def _score_source(
    source: Mapping[str, Any],
    *,
    query_lower: str,
    query_terms: list[str],
    query_ids: set[str],
    idf: Mapping[str, float],
    upload_texts: Mapping[str, str] | None = None,
) -> float:
    if not _is_upload_source(source) and _source_matches_query_id(source, query_ids):
        return 1.0
    lexical = 0.0
    if query_terms and idf:
        if _is_upload_source(source):
            title = ""
            abstract = _upload_passage_text(source, upload_texts)
        else:
            title = str(source.get("title") or "")
            abstract = str(source.get("abstract") or "")
        title_counts = Counter(_tokenize(title))
        abstract_counts = Counter(_tokenize(abstract))
        total_weight = sum(idf.values())
        if total_weight > 0:
            matched = 0.0
            for term, weight in idf.items():
                weighted_tf = 2.0 * title_counts.get(term, 0) + float(
                    abstract_counts.get(term, 0)
                )
                if weighted_tf > 0:
                    matched += weight * (weighted_tf / (weighted_tf + 1.0))
            base = matched / total_weight
            phrase_bonus = 0.0
            if len(query_terms) >= 2:
                phrase = " ".join(query_terms)
                combined = " ".join(_TOKEN_RE.findall(f"{title} {abstract}".lower()))
                if phrase in combined or query_lower in f"{title} {abstract}".lower():
                    phrase_bonus = 0.15
            lexical = round(min(base + phrase_bonus, 0.999), 6)

    raw_lib_score = source.get("library_score")
    if (
        isinstance(raw_lib_score, (int, float))
        and not isinstance(raw_lib_score, bool)
        and math.isfinite(float(raw_lib_score))
        and float(raw_lib_score) >= LIBRARY_SEMANTIC_BOOST_FLOOR
    ):
        semantic = min(
            0.999,
            (float(raw_lib_score) - LIBRARY_SIMILARITY_CUTOFF)
            / (1.0 - LIBRARY_SIMILARITY_CUTOFF),
        )
        return max(lexical, round(semantic, 6))
    return lexical


def _sentence_spans(text: str) -> list[tuple[int, int, str]]:
    spans: list[tuple[int, int, str]] = []
    start = 0
    for match in _SENTENCE_SPLIT_RE.finditer(text):
        end = match.start()
        if end > start:
            spans.append((start, end, text[start:end]))
        start = match.end()
    if start < len(text):
        spans.append((start, len(text), text[start:]))
    return spans or [(0, len(text), text)]


def _score_span(
    span_text: str,
    *,
    query_terms: list[str],
    query_ids: set[str],
    idf: Mapping[str, float],
) -> float:
    counts = Counter(_tokenize(span_text))
    score = 0.0
    for term, weight in idf.items():
        tf = counts.get(term, 0)
        if tf:
            score += weight * (tf / (tf + 1.0))
    lowered = span_text.lower()
    if any(qid in lowered for qid in query_ids):
        # Add an exact-ID boost on top of IDF so duplicate mentions still prefer answer-rich spans.
        score += 100.0
    return score


tokenize = _tokenize
query_identifiers = _query_identifiers
idf_weights = _idf_weights
score_span = _score_span


def _word_aligned_window(
    text: str,
    *,
    max_chars: int,
    query_terms: list[str],
    query_ids: set[str],
) -> tuple[int, int]:
    if len(text) <= max_chars:
        return (0, len(text))
    lowered = text.lower()
    anchor = -1
    for target in (*query_ids, *query_terms):
        pos = lowered.find(target)
        if pos != -1 and (anchor == -1 or pos < anchor):
            anchor = pos
    if anchor == -1:
        anchor = 0
    start = max(0, anchor - max_chars // 3)
    end = min(len(text), start + max_chars)
    start = max(0, end - max_chars)
    if start > 0 and not text[start - 1].isspace():
        next_space = text.find(" ", start, end)
        if next_space != -1 and next_space + 1 < end:
            start = next_space + 1
    if end < len(text) and not text[end].isspace():
        prev_space = text.rfind(" ", start, end)
        if prev_space > start:
            end = prev_space
    if end <= start:
        end = min(len(text), start + max(1, max_chars))
    return (start, end)


def _extract_bounded_excerpt(
    abstract: str,
    *,
    max_chars: int,
    query_terms: list[str],
    query_ids: set[str],
    idf: Mapping[str, float],
) -> tuple[int, int]:
    """Select an intact, query-centered slice ``(start, end)`` within ``max_chars``."""
    if len(abstract) <= max_chars:
        return (0, len(abstract))
    spans = _sentence_spans(abstract)
    scores = [
        _score_span(s_text, query_terms=query_terms, query_ids=query_ids, idf=idf)
        for _, _, s_text in spans
    ]
    best_idx = max(range(len(spans)), key=lambda i: (scores[i], -i))
    best_start, _best_end, best_text = spans[best_idx]
    if len(best_text) > max_chars:
        rel_start, rel_end = _word_aligned_window(
            best_text,
            max_chars=max_chars,
            query_terms=query_terms,
            query_ids=query_ids,
        )
        return (best_start + rel_start, best_start + rel_end)

    left = right = best_idx
    while True:
        candidates: list[tuple[float, int, int, int]] = []
        if left > 0:
            new_start = spans[left - 1][0]
            if spans[right][1] - new_start <= max_chars:
                candidates.append((scores[left - 1], 0, left - 1, right))
        if right + 1 < len(spans):
            new_end = spans[right + 1][1]
            if new_end - spans[left][0] <= max_chars:
                # Prefer expanding right on tie so trailing figures/results stay intact.
                candidates.append((scores[right + 1], 1, left, right + 1))
        if not candidates:
            break
        _, _, left, right = max(candidates, key=lambda item: (item[0], item[1]))
    return (spans[left][0], spans[right][1])


def _escape_single_line(value: Any) -> str:
    # Collapsing whitespace stops a field forging a line of its own.
    return escape_for_delimited_prompt(" ".join(str(value).split()))


def render_prompt_ref(ref: str) -> str:
    """Return the exact escaped single-line form shown after ``Ref:`` in prompts."""
    return _escape_single_line(ref)


def _render_source_block(
    *,
    index: int,
    source: Mapping[str, Any],
    ref: str,
    evidence_id: str | None,
    locator: str | None,
    digest: str | None,
    excerpt: str,
) -> str:
    lines = [f'<SOURCE index="{index}">']
    lines.append(f"Title: {_escape_single_line(source.get('title', 'Unknown Title'))}")
    authors = source.get("authors")
    if authors:
        lines.append(f"Authors: {_escape_single_line(', '.join(authors[:3]))}")
    if source.get("year"):
        lines.append(f"Year: {_escape_single_line(source['year'])}")
    if source.get("retrieved_from") == "library" and source.get("first_acquired_at"):
        lines.append(
            f"Retrieved: {_escape_single_line(source['first_acquired_at'])} (from library)"
        )
    lines.append(f"Ref: {render_prompt_ref(ref)}")
    if evidence_id and locator:
        lines.append(
            f"Evidence: {_escape_single_line(evidence_id)} @ {_escape_single_line(locator)}"
        )
    elif locator:
        lines.append(f"Locator: {_escape_single_line(locator)}")
    if digest:
        lines.append(f"Digest: sha256:{digest}")
    if excerpt:
        lines.append(f"Abstract: {_escape_single_line(excerpt)}")
    lines.append("</SOURCE>")
    return "\n".join(lines)


def _source_block_header_lines(
    *,
    index: int,
    source: Mapping[str, Any],
    ref: str,
) -> list[str]:
    lines = [f'<SOURCE index="{index}">']
    lines.append(f"Title: {_escape_single_line(source.get('title', 'Unknown Title'))}")
    authors = source.get("authors")
    if authors:
        lines.append(f"Authors: {_escape_single_line(', '.join(authors[:3]))}")
    if source.get("year"):
        lines.append(f"Year: {_escape_single_line(source['year'])}")
    if source.get("retrieved_from") == "library" and source.get("first_acquired_at"):
        lines.append(
            f"Retrieved: {_escape_single_line(source['first_acquired_at'])} (from library)"
        )
    lines.append(f"Ref: {render_prompt_ref(ref)}")
    return lines


def _format_passage_locators(passages: Sequence[SelectedPassage]) -> str:
    if passages and all(p.locator.startswith("bytes:") for p in passages):
        ranges = ",".join(
            _escape_single_line(p.locator.removeprefix("bytes:")) for p in passages
        )
        return f"bytes:{ranges}"
    return ",".join(_escape_single_line(p.locator) for p in passages)


def render_fulltext_source_block(
    *,
    index: int,
    source: Mapping[str, Any],
    ref: str,
    fulltext_evidence_id: str,
    passages: Sequence[SelectedPassage],
    passage_tokens: Sequence[str] | None = None,
) -> str:
    """Render a source block whose body is selected full-text passages."""
    lines = _source_block_header_lines(index=index, source=source, ref=ref)
    if passages:
        escaped_ev_id = _escape_single_line(fulltext_evidence_id)
        if passage_tokens is not None:
            for tok, passage in zip(passage_tokens, passages, strict=True):
                escaped_tok = _escape_single_line(tok)
                escaped_loc = _escape_single_line(passage.locator)
                escaped_text = _escape_single_line(passage.text)
                lines.append(
                    f"Passage [{escaped_tok}] ({escaped_ev_id} @ {escaped_loc}): {escaped_text}"
                )
        else:
            locators = _format_passage_locators(passages)
            body = " ".join(_escape_single_line(p.text) for p in passages)
            lines.append(f"Evidence: {escaped_ev_id} @ {locators}: {body}")
    lines.append("</SOURCE>")
    return "\n".join(lines)


def _render_upload_source_block(
    entry: PromptSourceEntry,
    passage_text: str,
    *,
    passage_token: str | None = None,
) -> str:
    lines = [
        f'<SOURCE index="{entry.index}">',
        "Title: Uploaded document",
        "Source: your uploaded document",
        f"Ref: {render_prompt_ref(entry.ref)}",
    ]
    if passage_token is not None:
        lines.append(f"PassageRef: {_escape_single_line(passage_token)}")
    if entry.evidence_id and entry.locator:
        lines.append(
            f"Evidence: {_escape_single_line(entry.evidence_id)} @ {_escape_single_line(entry.locator)}"
        )
    elif entry.locator:
        lines.append(f"Locator: {_escape_single_line(entry.locator)}")
    if entry.excerpt_sha256:
        lines.append(f"Digest: sha256:{entry.excerpt_sha256}")
    if passage_text:
        lines.append(f"Passage: {_escape_single_line(passage_text)}")
    lines.append("</SOURCE>")
    return "\n".join(lines)


def _inject_passage_ref_line(rendered_block: str, token: str) -> str:
    """Insert ``PassageRef: <token>`` after the ``Ref:`` line without re-escaping."""
    lines = rendered_block.splitlines()
    marker = f"PassageRef: {_escape_single_line(token)}"
    for idx, line in enumerate(lines):
        if line.startswith("Ref: "):
            lines.insert(idx + 1, marker)
            return "\n".join(lines)
    if len(lines) >= 2:
        lines.insert(1, marker)
        return "\n".join(lines)
    return f"{marker}\n{rendered_block}" if rendered_block else marker


def snapshot_artifact_id_for_evidence(
    evidence_id: str | None,
    *,
    artifact_prefix: str,
) -> str | None:
    """Derive the stored snapshot artifact id for a canonical ``evidence-<key>`` id."""
    if not isinstance(evidence_id, str):
        return None
    stripped = evidence_id.strip()
    key = stripped.removeprefix("evidence-")
    if key == stripped or not key or any(ch.isspace() for ch in key):
        return None
    return f"{artifact_prefix}{key}"


def _resolve_snapshot_identity(
    *,
    evidence_id: str | None,
    source_snapshots: Mapping[str, str] | None,
    artifact_prefix: str | None = None,
) -> str | None:
    if source_snapshots and evidence_id:
        snap = source_snapshots.get(evidence_id)
        if isinstance(snap, str) and snap.strip():
            return snap.strip()
    if artifact_prefix is not None:
        return snapshot_artifact_id_for_evidence(
            evidence_id, artifact_prefix=artifact_prefix
        )
    return None


def render_selection_sources_v2(
    selection: BoundedSelectionResult,
    *,
    upload_texts: Mapping[str, str] | None = None,
    source_snapshots: Mapping[str, str] | None = None,
) -> tuple[str, tuple[DisplayedPassageBinding, ...]]:
    """Render final post-budget, post-deletion sources with unambiguous passage tokens."""
    if not selection.prompt_entries:
        return "No sources found.", ()

    source_by_ref: dict[str, Mapping[str, Any]] = {}
    for src in selection.eligible_sources:
        raw_ref = src.get("ref")
        if isinstance(raw_ref, str) and raw_ref:
            source_by_ref.setdefault(raw_ref, src)

    blocks: list[str] = []
    bindings: list[DisplayedPassageBinding] = []
    next_token_num = 1

    for entry in selection.prompt_entries:
        source = source_by_ref.get(entry.ref)
        if entry.passages and entry.fulltext_evidence_id:
            entry_tokens: list[str] = []
            snap_id = _resolve_snapshot_identity(
                evidence_id=entry.fulltext_evidence_id,
                source_snapshots=source_snapshots,
                artifact_prefix="fulltext-",
            )
            for p_idx, passage in enumerate(entry.passages, start=1):
                token = f"P{next_token_num}"
                next_token_num += 1
                entry_tokens.append(token)
                bindings.append(
                    DisplayedPassageBinding(
                        token=token,
                        source_index=entry.index,
                        passage_index=p_idx,
                        source_ref=entry.ref,
                        evidence_id=entry.fulltext_evidence_id,
                        snapshot_id=snap_id,
                        locator=passage.locator,
                        excerpt_sha256=passage.passage_sha256,
                        is_upload=False,
                        document_id=None,
                        page=passage.page,
                    )
                )
            blocks.append(
                render_fulltext_source_block(
                    index=entry.index,
                    source=source or {},
                    ref=entry.ref,
                    fulltext_evidence_id=entry.fulltext_evidence_id,
                    passages=entry.passages,
                    passage_tokens=entry_tokens,
                )
            )
        elif entry.is_upload:
            token = f"P{next_token_num}"
            next_token_num += 1
            passage_text = (
                upload_texts.get(entry.evidence_id, "")
                if upload_texts and entry.evidence_id
                else ""
            )
            digest = entry.excerpt_sha256 or (
                hashlib.sha256(passage_text.encode("utf-8")).hexdigest()
                if passage_text
                else None
            )
            snap_id = _resolve_snapshot_identity(
                evidence_id=entry.evidence_id,
                source_snapshots=source_snapshots,
            )
            bindings.append(
                DisplayedPassageBinding(
                    token=token,
                    source_index=entry.index,
                    passage_index=1,
                    source_ref=entry.ref,
                    evidence_id=entry.evidence_id,
                    snapshot_id=snap_id,
                    locator=entry.locator,
                    excerpt_sha256=digest,
                    is_upload=True,
                    document_id=entry.document_id,
                    page=None,
                )
            )
            blocks.append(
                _render_upload_source_block(entry, passage_text, passage_token=token)
            )
        else:
            token = f"P{next_token_num}"
            next_token_num += 1
            snap_id = _resolve_snapshot_identity(
                evidence_id=entry.evidence_id,
                source_snapshots=source_snapshots,
                artifact_prefix="snapshot-",
            )
            bindings.append(
                DisplayedPassageBinding(
                    token=token,
                    source_index=entry.index,
                    passage_index=1,
                    source_ref=entry.ref,
                    evidence_id=entry.evidence_id,
                    snapshot_id=snap_id,
                    locator=entry.locator,
                    excerpt_sha256=entry.excerpt_sha256,
                    is_upload=False,
                    document_id=None,
                    page=None,
                )
            )
            blocks.append(_inject_passage_ref_line(entry.rendered_block, token))

    return "\n\n".join(blocks), tuple(bindings)


def render_selection_sources(
    selection: BoundedSelectionResult,
    *,
    upload_texts: Mapping[str, str] | None = None,
) -> str:
    """Render all selected prompt entries, reading upload passage text only from ``upload_texts``."""
    if not selection.prompt_entries:
        return "No sources found."
    if not any(entry.is_upload for entry in selection.prompt_entries):
        return selection.rendered_sources
    blocks: list[str] = []
    for entry in selection.prompt_entries:
        if entry.is_upload:
            passage_text = (
                upload_texts.get(entry.evidence_id, "")
                if upload_texts and entry.evidence_id
                else ""
            )
            blocks.append(_render_upload_source_block(entry, passage_text))
        else:
            blocks.append(entry.rendered_block)
    return "\n\n".join(blocks)


def _deduplicate_candidates(
    candidates: list[dict[str, Any]],
    *,
    reason_counts: Counter[str],
    omitted_sources: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    groups: list[dict[str, Any]] = []
    doi_index: dict[str, int] = {}
    prov_index: dict[tuple[str, str], int] = {}
    url_index: dict[str, int] = {}
    upload_index: dict[tuple[str, str], int] = {}

    for candidate in candidates:
        if _is_upload_source(candidate):
            upload_key = (
                str(candidate.get("document_id") or candidate.get("evidence_id") or ""),
                str(candidate.get("locator") or ""),
            )
            if upload_key in upload_index:
                continue
            idx = len(groups)
            groups.append(
                {
                    **candidate,
                    "provenance": [
                        _provenance_entry(
                            candidate,
                            ref=candidate["ref"],
                            evidence_id=candidate.get("evidence_id"),
                        )
                    ],
                    "_duplicate_count": 0,
                }
            )
            upload_index[upload_key] = idx
            continue

        doi = _source_doi(candidate)
        prov = canonical_provider_id(candidate)
        url = canonical_url(_text(candidate.get("url")))

        match_idx: int | None = None
        match_reason: SelectionReason | None = None
        if doi and doi in doi_index:
            match_idx = doi_index[doi]
            match_reason = SelectionReason.DUPLICATE_DOI
        elif prov and prov in prov_index:
            existing_doi = _source_doi(groups[prov_index[prov]])
            if not (doi and existing_doi and doi != existing_doi):
                match_idx = prov_index[prov]
                match_reason = SelectionReason.DUPLICATE_PROVIDER_ID
        if match_idx is None and url and url in url_index:
            existing_doi = _source_doi(groups[url_index[url]])
            if not (doi and existing_doi and doi != existing_doi):
                match_idx = url_index[url]
                match_reason = SelectionReason.DUPLICATE_URL

        if match_idx is None:
            idx = len(groups)
            entry = {
                **candidate,
                "provenance": [
                    _provenance_entry(
                        candidate,
                        ref=candidate["ref"],
                        evidence_id=candidate.get("evidence_id"),
                    )
                ],
                "_duplicate_count": 0,
            }
            groups.append(entry)
            if doi:
                doi_index[doi] = idx
            if prov:
                prov_index[prov] = idx
            if url:
                url_index[url] = idx
            continue

        assert match_reason is not None
        existing = groups[match_idx]
        existing_prov = list(existing["provenance"])
        existing_prov.append(
            _provenance_entry(
                candidate,
                ref=candidate["ref"],
                evidence_id=candidate.get("evidence_id"),
                duplicate_reason=match_reason,
            )
        )
        new_dup_count = existing["_duplicate_count"] + 1
        # Keep the representative's text and evidence_id paired; prefer recorded
        # evidence, then the more complete abstract so late answer spans survive.
        existing_rank = (
            1 if existing.get("evidence_id") else 0,
            len(str(existing.get("abstract") or "").encode("utf-8")),
        )
        candidate_rank = (
            1 if candidate.get("evidence_id") else 0,
            len(str(candidate.get("abstract") or "").encode("utf-8")),
        )
        if candidate_rank > existing_rank:
            winner, loser = candidate, existing
        else:
            winner, loser = existing, candidate

        reason_counts[match_reason.value] += 1
        omitted_sources.append(
            {
                "ref": loser["ref"],
                "provider": _text(loser.get("source")),
                "reason": match_reason.value,
            }
        )
        merged = {
            **winner,
            "provenance": existing_prov,
            "_duplicate_count": new_dup_count,
        }
        # Preserve canonical DOI if the non-winning duplicate carried it.
        if not _source_doi(merged) and (doi or _source_doi(existing)):
            merged["doi"] = doi or _source_doi(existing)
        # Preserve best semantic library score if either duplicate came from library.
        lib_scores = [
            float(s)
            for s in (existing.get("library_score"), candidate.get("library_score"))
            if isinstance(s, (int, float))
            and not isinstance(s, bool)
            and math.isfinite(float(s))
        ]
        if lib_scores:
            merged["library_score"] = max(lib_scores)
        groups[match_idx] = merged
        if doi and doi not in doi_index:
            doi_index[doi] = match_idx
        if prov and prov not in prov_index:
            prov_index[prov] = match_idx
        if url and url not in url_index:
            url_index[url] = match_idx

    return groups


def _budget_passage_token(index: int) -> str:
    """Conservative passage token width matching v2 rendering (two-digit floor)."""
    return f"P{max(index, 99)}"


def _build_prompt_entry(
    *,
    index: int,
    source: Mapping[str, Any],
    query_terms: list[str],
    query_ids: set[str],
    idf: Mapping[str, float],
    max_tokens: int,
    include_passage_tokens: bool = False,
) -> PromptSourceEntry | None:
    ref = str(source["ref"])
    evidence_id = source.get("evidence_id")
    title = str(source.get("title") or "").strip()
    abstract = str(source.get("abstract") or "").strip()
    full_text = source_text(source)
    full_bytes = full_text.encode("utf-8") if full_text else b""
    passage_token = _budget_passage_token(index) if include_passage_tokens else None

    def _for_budget(block: str) -> str:
        if passage_token is not None:
            return _inject_passage_ref_line(block, passage_token)
        return block

    full_locator = locate("bytes", 0, len(full_bytes)) if full_bytes else None
    full_digest = hashlib.sha256(full_bytes).hexdigest() if full_bytes else None
    full_block = _render_source_block(
        index=index,
        source=source,
        ref=ref,
        evidence_id=evidence_id,
        locator=full_locator,
        digest=full_digest,
        excerpt=abstract,
    )
    full_tokens = estimate_prompt_tokens(_for_budget(full_block))
    if full_tokens <= max_tokens:
        return PromptSourceEntry(
            index=index,
            ref=ref,
            evidence_id=evidence_id,
            locator=full_locator,
            excerpt=abstract,
            excerpt_sha256=full_digest,
            original_bytes=len(full_bytes),
            excerpt_bytes=len(full_bytes),
            truncated=False,
            query_score=float(source.get("selection_score", 0.0)),
            relevance_rank=int(source.get("selection_rank", index)),
            duplicate_count=int(source.get("_duplicate_count", 0)),
            rendered_block=full_block,
            tokens_used=full_tokens,
        )

    if not abstract:
        return None

    # Measure fixed header/metadata overhead using a representative locator/digest.
    placeholder_locator = locate("bytes", 0, len(full_bytes)) if full_bytes else None
    skeleton = _render_source_block(
        index=index,
        source=source,
        ref=ref,
        evidence_id=evidence_id,
        locator=placeholder_locator,
        digest="0" * 64,
        excerpt="",
    )
    overhead_tokens = estimate_prompt_tokens(_for_budget(skeleton))
    available_for_excerpt = max_tokens - overhead_tokens - 2
    if available_for_excerpt <= 0:
        return None

    prefix_bytes = len(f"{title}\n\n".encode()) if title else 0
    max_chars = max(16, available_for_excerpt * _CHARS_PER_TOKEN)

    for _ in range(8):
        start_char, end_char = _extract_bounded_excerpt(
            abstract,
            max_chars=max_chars,
            query_terms=query_terms,
            query_ids=query_ids,
            idf=idf,
        )
        excerpt = abstract[start_char:end_char]
        start_byte = prefix_bytes + len(abstract[:start_char].encode("utf-8"))
        end_byte = prefix_bytes + len(abstract[:end_char].encode("utf-8"))
        if end_byte <= start_byte:
            return None
        locator = locate("bytes", start_byte, end_byte)
        excerpt_bytes = full_bytes[start_byte:end_byte]
        digest = hashlib.sha256(excerpt_bytes).hexdigest()
        block = _render_source_block(
            index=index,
            source=source,
            ref=ref,
            evidence_id=evidence_id,
            locator=locator,
            digest=digest,
            excerpt=excerpt,
        )
        block_tokens = estimate_prompt_tokens(_for_budget(block))
        if block_tokens <= max_tokens:
            return PromptSourceEntry(
                index=index,
                ref=ref,
                evidence_id=evidence_id,
                locator=locator,
                excerpt=excerpt,
                excerpt_sha256=digest,
                original_bytes=len(full_bytes),
                excerpt_bytes=len(excerpt_bytes),
                truncated=True,
                query_score=float(source.get("selection_score", 0.0)),
                relevance_rank=int(source.get("selection_rank", index)),
                duplicate_count=int(source.get("_duplicate_count", 0)),
                rendered_block=block,
                tokens_used=block_tokens,
            )
        # Escaped characters can push token estimates slightly over; tighten and retry.
        overshoot_chars = (block_tokens - max_tokens + 1) * _CHARS_PER_TOKEN
        max_chars = max(0, len(excerpt) - overshoot_chars)
        if max_chars < 16:
            return None
    return None


def _build_upload_prompt_entry(
    *,
    index: int,
    source: Mapping[str, Any],
    upload_texts: Mapping[str, str] | None,
    max_tokens: int,
    include_passage_tokens: bool = False,
) -> PromptSourceEntry | None:
    """Build a text-free upload ``PromptSourceEntry`` only if the passage fits whole."""
    ref = str(source["ref"])
    evidence_id = source.get("evidence_id")
    locator = source.get("locator")
    digest = source.get("passage_sha256")
    passage_text = _upload_passage_text(source, upload_texts)
    if not passage_text or not isinstance(locator, str) or not locator:
        return None
    passage_len = len(passage_text.encode("utf-8"))
    raw_doc_id = source.get("document_id")
    probe = PromptSourceEntry(
        index=index,
        ref=ref,
        evidence_id=str(evidence_id) if evidence_id else None,
        locator=locator,
        # Upload text lives exclusively in the turn's in-memory map, never on selector entries.
        excerpt="",
        excerpt_sha256=str(digest) if digest else None,
        original_bytes=passage_len,
        excerpt_bytes=passage_len,
        truncated=False,
        query_score=float(source.get("selection_score", 0.0)),
        relevance_rank=int(source.get("selection_rank", index)),
        duplicate_count=int(source.get("_duplicate_count", 0)),
        rendered_block="",
        tokens_used=0,
        is_upload=True,
        document_id=str(raw_doc_id) if raw_doc_id is not None else None,
    )
    passage_token = _budget_passage_token(index) if include_passage_tokens else None
    block = _render_upload_source_block(
        probe, passage_text, passage_token=passage_token
    )
    full_tokens = estimate_prompt_tokens(block)
    if full_tokens > max_tokens:
        return None
    return PromptSourceEntry(
        index=probe.index,
        ref=probe.ref,
        evidence_id=probe.evidence_id,
        locator=probe.locator,
        excerpt="",
        excerpt_sha256=probe.excerpt_sha256,
        original_bytes=probe.original_bytes,
        excerpt_bytes=probe.excerpt_bytes,
        truncated=False,
        query_score=probe.query_score,
        relevance_rank=probe.relevance_rank,
        duplicate_count=probe.duplicate_count,
        rendered_block="",
        tokens_used=full_tokens,
        is_upload=True,
        document_id=probe.document_id,
    )


def select_bounded_sources(
    sources: Sequence[Mapping[str, Any]],
    *,
    query: str,
    evidence_budget_tokens: int,
    source_evidence: Mapping[str, Any] | None = None,
    max_prompt_sources: int = DEFAULT_MAX_PROMPT_SOURCES,
    year_start: int | None = None,
    year_end: int | None = None,
    context_window_tokens: int = 0,
    budget_cap_tokens: int | None = None,
    output_reserve_tokens: int = 0,
    instruction_tokens: int = 0,
    upload_texts: Mapping[str, str] | None = None,
    include_passage_tokens: bool = False,
) -> BoundedSelectionResult:
    """Filter, deduplicate, rank, and budget sources for grounded analysis."""
    recording = source_evidence or {}
    recorded_mode = "recorded" in recording
    evidence_by_index = {
        outcome["index"]: outcome["evidence_id"]
        for outcome in recording.get("sources", [])
        if outcome.get("evidence_id")
    }
    year_bounded = year_start is not None or year_end is not None

    reason_counts: Counter[str] = Counter()
    omitted_sources: list[dict[str, Any]] = []
    eligible_raw: list[dict[str, Any]] = []

    for index, raw in enumerate(sources):
        source = dict(raw)
        if _is_upload_source(source):
            if recorded_mode:
                if index not in evidence_by_index:
                    reason_counts[SelectionReason.NOT_RECORDED.value] += 1
                    omitted_sources.append(
                        {
                            "ref": source.get("evidence_id"),
                            "provider": "library_upload",
                            "reason": SelectionReason.NOT_RECORDED.value,
                        }
                    )
                    continue
                ev_id = str(evidence_by_index[index])
            else:
                raw_ev = source.get("evidence_id")
                if not isinstance(raw_ev, str) or not raw_ev.strip():
                    reason_counts[SelectionReason.MISSING_IDENTITY.value] += 1
                    omitted_sources.append(
                        {
                            "ref": None,
                            "provider": "library_upload",
                            "reason": SelectionReason.MISSING_IDENTITY.value,
                        }
                    )
                    continue
                ev_id = raw_ev.strip()
            source["ref"] = ev_id
            source["evidence_id"] = ev_id
            if not _upload_passage_text(source, upload_texts):
                reason_counts[SelectionReason.NOT_RECORDED.value] += 1
                omitted_sources.append(
                    {
                        "ref": ev_id,
                        "provider": "library_upload",
                        "reason": SelectionReason.NOT_RECORDED.value,
                    }
                )
                continue
            eligible_raw.append(source)
            continue

        if recorded_mode:
            if index not in evidence_by_index:
                reason_counts[SelectionReason.NOT_RECORDED.value] += 1
                omitted_sources.append(
                    {
                        "ref": source_ref(source),
                        "provider": _text(source.get("source")),
                        "reason": SelectionReason.NOT_RECORDED.value,
                    }
                )
                continue
            ev_id = str(evidence_by_index[index])
            full_len = len(source_text(source).encode("utf-8"))
            source["ref"] = ev_id
            source["evidence_id"] = ev_id
            if full_len > 0:
                source["locator"] = locate("bytes", 0, full_len)
        else:
            ref = source_ref(source)
            if not ref:
                reason_counts[SelectionReason.MISSING_IDENTITY.value] += 1
                omitted_sources.append(
                    {
                        "ref": None,
                        "provider": _text(source.get("source")),
                        "reason": SelectionReason.MISSING_IDENTITY.value,
                    }
                )
                continue
            source["ref"] = ref

        if year_bounded:
            parsed_year = _year(source.get("year"))
            if parsed_year is None:
                reason_counts[SelectionReason.UNKNOWN_YEAR.value] += 1
                omitted_sources.append(
                    {
                        "ref": source["ref"],
                        "provider": _text(source.get("source")),
                        "reason": SelectionReason.UNKNOWN_YEAR.value,
                    }
                )
                continue
            if (year_start is not None and parsed_year < year_start) or (
                year_end is not None and parsed_year > year_end
            ):
                reason_counts[SelectionReason.OUT_OF_YEAR_RANGE.value] += 1
                omitted_sources.append(
                    {
                        "ref": source["ref"],
                        "provider": _text(source.get("source")),
                        "reason": SelectionReason.OUT_OF_YEAR_RANGE.value,
                    }
                )
                continue
            source["year"] = parsed_year

        eligible_raw.append(source)

    deduped = _deduplicate_candidates(
        eligible_raw,
        reason_counts=reason_counts,
        omitted_sources=omitted_sources,
    )

    query_lower = query.strip().lower()
    query_terms = _tokenize(query)
    query_ids = _query_identifiers(query)
    idf = _idf_weights(query_terms, deduped, upload_texts=upload_texts)

    scored: list[tuple[int, float, dict[str, Any]]] = []
    for orig_idx, src in enumerate(deduped):
        q_score = _score_source(
            src,
            query_lower=query_lower,
            query_terms=query_terms,
            query_ids=query_ids,
            idf=idf,
            upload_texts=upload_texts,
        )
        scored.append((orig_idx, q_score, src))

    scored.sort(
        key=lambda item: (
            -item[1],
            -float(item[2].get("relevance_score", 0.0)),
            item[0],
        )
    )

    ranked_sources: list[dict[str, Any]] = []
    for rank, (_, q_score, src) in enumerate(scored, start=1):
        enriched = {
            **src,
            "selection_score": q_score,
            "selection_rank": rank,
        }
        if "relevance_score" not in enriched:
            enriched["relevance_score"] = q_score
        ranked_sources.append(enriched)

    prompt_candidates = ranked_sources[:max_prompt_sources]
    capped_sources = ranked_sources[max_prompt_sources:]

    prompt_entries: list[PromptSourceEntry] = []
    source_diags: list[dict[str, Any]] = []

    def _omit_ranked(src: Mapping[str, Any], reason: SelectionReason) -> None:
        reason_counts[reason.value] += 1
        omitted_sources.append(
            {
                "ref": src["ref"],
                "provider": (
                    "library_upload"
                    if _is_upload_source(src)
                    else _text(src.get("source"))
                ),
                "reason": reason.value,
            }
        )
        orig_bytes = (
            len(_upload_passage_text(src, upload_texts).encode("utf-8"))
            if _is_upload_source(src)
            else len(source_text(src).encode("utf-8"))
        )
        source_diags.append(
            {
                "ref": src["ref"],
                "evidence_id": src.get("evidence_id"),
                "status": "omitted",
                "reason": reason.value,
                "locator": None,
                "excerpt_sha256": None,
                "original_bytes": orig_bytes,
                "excerpt_bytes": 0,
                "relevance_rank": src["selection_rank"],
                "query_score": src["selection_score"],
                "duplicate_count": int(src.get("_duplicate_count", 0)),
            }
        )

    def _entry_rendered_for_budget(entry: PromptSourceEntry) -> str:
        passage_token = (
            _budget_passage_token(entry.index) if include_passage_tokens else None
        )
        if entry.is_upload:
            passage_text = (
                upload_texts.get(entry.evidence_id, "")
                if upload_texts and entry.evidence_id
                else ""
            )
            return _render_upload_source_block(
                entry, passage_text, passage_token=passage_token
            )
        if passage_token is not None:
            return _inject_passage_ref_line(entry.rendered_block, passage_token)
        return entry.rendered_block

    if prompt_candidates and evidence_budget_tokens > 0:
        # Try fitting all prompt candidates intact first before truncating any.
        intact_entries: list[PromptSourceEntry] = []
        for idx, src in enumerate(prompt_candidates, start=1):
            if _is_upload_source(src):
                full_entry = _build_upload_prompt_entry(
                    index=idx,
                    source=src,
                    upload_texts=upload_texts,
                    max_tokens=evidence_budget_tokens,
                    include_passage_tokens=include_passage_tokens,
                )
            else:
                full_entry = _build_prompt_entry(
                    index=idx,
                    source=src,
                    query_terms=query_terms,
                    query_ids=query_ids,
                    idf=idf,
                    max_tokens=evidence_budget_tokens,
                    include_passage_tokens=include_passage_tokens,
                )
            if full_entry is None or full_entry.truncated:
                intact_entries = []
                break
            intact_entries.append(full_entry)

        if (
            intact_entries
            and estimate_prompt_tokens(
                "\n\n".join(_entry_rendered_for_budget(e) for e in intact_entries)
            )
            <= evidence_budget_tokens
        ):
            prompt_entries = intact_entries
        else:
            remaining = evidence_budget_tokens
            total_candidates = len(prompt_candidates)
            for idx, src in enumerate(prompt_candidates):
                sources_left = total_candidates - idx
                separator_tokens = 1 if prompt_entries else 0
                usable = remaining - separator_tokens
                if usable <= 0:
                    break
                target = min(
                    usable,
                    max(MIN_SOURCE_SHARE_TOKENS, usable // sources_left),
                )
                if _is_upload_source(src):
                    entry = _build_upload_prompt_entry(
                        index=len(prompt_entries) + 1,
                        source=src,
                        upload_texts=upload_texts,
                        max_tokens=target,
                        include_passage_tokens=include_passage_tokens,
                    )
                    if entry is None:
                        _omit_ranked(src, SelectionReason.OMITTED_BUDGET)
                        continue
                else:
                    entry = _build_prompt_entry(
                        index=len(prompt_entries) + 1,
                        source=src,
                        query_terms=query_terms,
                        query_ids=query_ids,
                        idf=idf,
                        max_tokens=target,
                        include_passage_tokens=include_passage_tokens,
                    )
                    if entry is None:
                        # Fall back to full remaining budget when one source needs more than a share.
                        entry = _build_prompt_entry(
                            index=len(prompt_entries) + 1,
                            source=src,
                            query_terms=query_terms,
                            query_ids=query_ids,
                            idf=idf,
                            max_tokens=usable,
                            include_passage_tokens=include_passage_tokens,
                        )
                    if entry is None:
                        _omit_ranked(src, SelectionReason.CONTEXT_BUDGET)
                        continue
                candidate_rendered = "\n\n".join(
                    [
                        *(_entry_rendered_for_budget(e) for e in prompt_entries),
                        _entry_rendered_for_budget(entry),
                    ]
                )
                if estimate_prompt_tokens(candidate_rendered) > evidence_budget_tokens:
                    _omit_ranked(
                        src,
                        SelectionReason.OMITTED_BUDGET
                        if _is_upload_source(src)
                        else SelectionReason.CONTEXT_BUDGET,
                    )
                    continue
                prompt_entries.append(entry)
                remaining = evidence_budget_tokens - estimate_prompt_tokens(
                    candidate_rendered
                )

            included_ranks = {e.relevance_rank for e in prompt_entries}
            already_recorded_ranks = {d["relevance_rank"] for d in source_diags}
            for src in prompt_candidates:
                if (
                    src["selection_rank"] not in included_ranks
                    and src["selection_rank"] not in already_recorded_ranks
                ):
                    _omit_ranked(
                        src,
                        SelectionReason.OMITTED_BUDGET
                        if _is_upload_source(src)
                        else SelectionReason.CONTEXT_BUDGET,
                    )
    elif prompt_candidates:
        for src in prompt_candidates:
            _omit_ranked(
                src,
                SelectionReason.OMITTED_BUDGET
                if _is_upload_source(src)
                else SelectionReason.CONTEXT_BUDGET,
            )

    for src in capped_sources:
        _omit_ranked(src, SelectionReason.SOURCE_CAP)

    for entry in prompt_entries:
        if entry.truncated:
            reason_counts[SelectionReason.EXCERPT_TRUNCATED.value] += 1
        source_diags.append(
            {
                "ref": entry.ref,
                "evidence_id": entry.evidence_id,
                "status": "truncated" if entry.truncated else "included",
                "reason": SelectionReason.EXCERPT_TRUNCATED.value
                if entry.truncated
                else None,
                "locator": entry.locator,
                "excerpt_sha256": entry.excerpt_sha256,
                "original_bytes": entry.original_bytes,
                "excerpt_bytes": entry.excerpt_bytes,
                "relevance_rank": entry.relevance_rank,
                "query_score": entry.query_score,
                "duplicate_count": entry.duplicate_count,
            }
        )

    source_diags.sort(key=lambda d: d["relevance_rank"])

    has_upload = any(entry.is_upload for entry in prompt_entries)
    if not prompt_entries:
        rendered_sources = "No sources found."
        evidence_tokens_used = 0
    elif has_upload:
        # Keep upload text out of BoundedSelectionResult; render_selection_sources
        # reads upload_texts on demand when building the prompt.
        evidence_tokens_used = estimate_prompt_tokens(
            "\n\n".join(_entry_rendered_for_budget(entry) for entry in prompt_entries)
        )
        rendered_sources = ""
    else:
        rendered_sources = "\n\n".join(entry.rendered_block for entry in prompt_entries)
        evidence_tokens_used = (
            estimate_prompt_tokens(
                "\n\n".join(
                    _entry_rendered_for_budget(entry) for entry in prompt_entries
                )
            )
            if include_passage_tokens
            else estimate_prompt_tokens(rendered_sources)
        )

    # Strip internal counters before exposing sources to downstream steps.
    clean_eligible = [
        {k: v for k, v in src.items() if not k.startswith("_")}
        for src in ranked_sources
    ]

    diagnostics = SelectionDiagnostics(
        retrieved_count=len(sources),
        eligible_count=len(eligible_raw),
        deduped_count=len(ranked_sources),
        selected_count=len(prompt_entries),
        truncated_count=sum(1 for e in prompt_entries if e.truncated),
        omitted_count=len(omitted_sources),
        reason_counts=dict(reason_counts),
        context_window_tokens=context_window_tokens,
        budget_cap_tokens=budget_cap_tokens,
        output_reserve_tokens=output_reserve_tokens,
        instruction_tokens=instruction_tokens,
        evidence_budget_tokens=evidence_budget_tokens,
        evidence_tokens_used=evidence_tokens_used,
        prompt_tokens_estimated=instruction_tokens + evidence_tokens_used,
        sources=tuple(source_diags),
        omitted_sources=tuple(omitted_sources),
    )

    return BoundedSelectionResult(
        eligible_sources=clean_eligible,
        prompt_entries=prompt_entries,
        rendered_sources=rendered_sources,
        diagnostics=diagnostics,
    )
