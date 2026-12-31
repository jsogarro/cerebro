"""
Literature Review Agent implementation.

This agent specializes in conducting comprehensive literature reviews,
searching academic sources, and identifying research gaps.
"""

from __future__ import annotations

import asyncio
import contextvars
import hashlib
import inspect
import uuid
from collections import defaultdict
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field, replace
from typing import Any, Final
from urllib.parse import urlsplit

import httpx
import orjson
from pydantic import ValidationError
from sqlalchemy.exc import SQLAlchemyError
from structlog import get_logger

from src.agents.critique.model import content_tracing_enabled
from src.agents.delegation_contract import (
    DELEGATION_BRIEF_CONTEXT_KEY,
    DelegationContract,
)
from src.agents.integrations.mcp_integration import MCPIntegration
from src.agents.integrations.mcp_tool_specs import (
    TOOL_LIBRARY_SEARCH,
    crossref_record_matches_doi,
    crossref_record_matches_title,
)
from src.agents.llm_worker_base import (
    REVISION_FEEDBACK_CONTEXT_KEY,
    LLMWorkerAgentBase,
)
from src.agents.models import AgentResult, AgentTask
from src.agents.tools.mediation import RUN_ID_CONTEXT_KEY, ToolCallIdentity
from src.core.acquisition.doi import normalize_doi
from src.core.acquisition.fetch_tool import is_valid_arxiv_id
from src.core.acquisition.passages import (
    DEFAULT_TOP_K_PASSAGES,
    DEFAULT_WINDOW_CHARS,
    SelectedPassage,
    estimate_dense_tokens,
    select_passages,
)
from src.core.acquisition.search_result import (
    DEFAULT_MAX_PROMPT_SOURCES,
    BoundedSelectionResult,
    DisplayedPassageBinding,
    PromptSourceEntry,
    RetrievedSource,
    SelectionReason,
    _escape_single_line,
    _source_block_header_lines,
    render_fulltext_source_block,
    render_prompt_ref,
    render_selection_sources,
    render_selection_sources_v2,
    select_bounded_sources,
    snapshot_artifact_id_for_evidence,
    source_ref,
)
from src.core.acquisition.snapshots import (
    SnapshotIntegrityError,
    SnapshotNotFoundError,
    SourcePurgedError,
)
from src.core.acquisition.sources import SourceType
from src.core.budget import (
    BUDGET_LEDGER_CONTEXT_KEY,
    MIN_WORKER_CALL_TOKENS,
    BudgetExceededError,
    estimate_prompt_tokens,
)
from src.core.capabilities import PINNED_VERSIONS_CONTEXT_KEY
from src.core.claims.research_report import build_worker_report_findings
from src.core.config import settings
from src.core.constants import LONG_TERM_CACHE_TTL
from src.core.contracts.pinning import PinnedComponentKind, PinnedVersions
from src.core.contracts.trust import TrustClassification
from src.core.library.search import (
    DEFAULT_LIBRARY_SEARCH_K,
    LIBRARY_SEARCH_MAX_QUERY_CHARS,
    LibrarySearchInput,
)
from src.core.library.withhold import (
    scrub_structure_verbatim,
    withhold_upload_verbatim,
)
from src.core.observability import record_literature_selection
from src.core.tools import RenderedPrompt, ToolOutcomeStatus
from src.core.tools.errors import PromptBindingRefusedError
from src.models.research_project import ResearchDepth
from src.services.parsers.json_parser import parse_json_response
from src.services.prompts import agent_prompts
from src.services.prompts.agent_prompts import (
    REPORT_VERSION_CONTEXT_KEY,
    REPORT_VERSION_PIN_COMPONENT_ID,
    REPORT_VERSION_V1,
    REPORT_VERSION_V2,
    get_agent_prompt_pin,
    get_agent_prompt_version,
    get_report_version_pin,
)

logger = get_logger()

_CURRENT_CALL_IDENTITY: contextvars.ContextVar[ToolCallIdentity | None] = (
    contextvars.ContextVar("literature_call_identity", default=None)
)

DEFAULT_CONTEXT_WINDOW_TOKENS: Final[int] = 100_000
DEFAULT_OUTPUT_TOKEN_RESERVE: Final[int] = MIN_WORKER_CALL_TOKENS
_FULL_TEXT_FETCH_TIMEOUT_SECONDS: Final[float] = 30.0
_FULL_TEXT_FETCH_CLEANUP_TIMEOUT_SECONDS: Final[float] = 2.0
_MIN_MULTI_PASSAGE_SLOT_CHARS: Final[int] = 120
_MIN_SENTENCE_WINDOW_CHARS: Final[int] = 180
_MIN_SINGLE_PASSAGE_CHARS: Final[int] = 24
_PER_PASSAGE_LOCATOR_OVERHEAD_CHARS: Final[int] = len("99999-99999, ")
_FULLTEXT_BODY_TOKEN_SAFETY_FACTOR: Final[float] = 0.85
_PASSAGE_CHARS_PER_DENSE_TOKEN: Final[float] = 4.0
_PASSAGE_READ_ERRORS: Final[tuple[type[BaseException], ...]] = (
    LookupError,
    OSError,
    ValueError,
    TypeError,
    SQLAlchemyError,
    SnapshotNotFoundError,
    SnapshotIntegrityError,
    SourcePurgedError,
)
_BACKGROUND_FETCH_CLEANUP_TASKS: set[asyncio.Task[Any]] = set()


_DOI_LOOKUP_ERRORS: Final[tuple[type[BaseException], ...]] = (
    httpx.HTTPError,
    OSError,
    RuntimeError,
    ValueError,
    TypeError,
    LookupError,
    TimeoutError,
    SQLAlchemyError,
)


def _consume_task_exception(task: asyncio.Task[Any]) -> None:
    if not task.cancelled():
        with suppress(BaseException):
            task.exception()


def _release_background_fetch_task(task: asyncio.Task[Any]) -> None:
    """Drop reference and consume any late exception once a quarantined fetch settles."""
    _BACKGROUND_FETCH_CLEANUP_TASKS.discard(task)
    _consume_task_exception(task)


_ARXIV_ELIGIBLE_HOSTS: Final[frozenset[str]] = frozenset(
    {"arxiv.org", "export.arxiv.org"}
)


def _extract_arxiv_path_id(path: str) -> str | None:
    if path.startswith("/abs/"):
        candidate = path[len("/abs/") :]
    elif path.startswith("/pdf/"):
        candidate = path[len("/pdf/") :]
        if candidate.lower().endswith(".pdf"):
            candidate = candidate[:-4]
    else:
        return None
    if ".." in candidate.split("/") or not is_valid_arxiv_id(candidate):
        return None
    return candidate


def _extract_arxiv_id(url: Any) -> str | None:
    """Return the arXiv identifier when ``url`` is an arXiv ``/abs/`` or ``/pdf/`` link."""
    if not isinstance(url, str) or not url.strip():
        return None
    try:
        parsed = urlsplit(url.strip())
        port = parsed.port
    except ValueError:
        return None
    if (
        parsed.scheme not in ("http", "https")
        or parsed.username
        or parsed.password
        or port is not None
        or (parsed.hostname or "").lower() not in _ARXIV_ELIGIBLE_HOSTS
    ):
        return None
    return _extract_arxiv_path_id(parsed.path)


def _classify_fetch_result(result: dict[str, Any]) -> tuple[str, str | None]:
    """Map an ``MCPIntegration.fetch_source`` payload to ``(status, evidence_id)``."""
    tool_outcome = result.get("tool_outcome")
    if tool_outcome == "skipped_cap" or result.get("status") == "skipped_cap":
        return "skipped_cap", None
    if tool_outcome == ToolOutcomeStatus.DENIED.value:
        return "denied", None
    if not result.get("success"):
        return "failed", None
    recording = result.get("recording")
    evidence_id = result.get("evidence_id")
    if recording == "recorded" and isinstance(evidence_id, str) and evidence_id:
        return "acquired", evidence_id
    if recording == "no_text" or not result.get("extracted_text_sha256"):
        return "fetched_no_text", None
    return (
        ("fetched_not_recorded", None)
        if recording == "not_recorded"
        else ("failed", None)
    )


def _source_ref(source: dict[str, Any]) -> str | None:
    """A stable identity for a source with no recorded evidence."""
    return source_ref(source)


def _trusted_source_snapshots(merged_sources: Mapping[str, Any]) -> dict[str, str]:
    """Build a trusted ``evidence_id -> snapshot_artifact_id`` map from recording metadata."""
    recording = merged_sources.get("source_evidence")
    if not isinstance(recording, Mapping):
        return {}
    outcomes = recording.get("sources")
    if not isinstance(outcomes, Sequence) or isinstance(outcomes, (str, bytes)):
        return {}
    raw_sources = merged_sources.get("sources")
    source_list = (
        raw_sources
        if isinstance(raw_sources, Sequence)
        and not isinstance(raw_sources, (str, bytes))
        else ()
    )
    snapshots: dict[str, str] = {}
    for outcome in outcomes:
        if not isinstance(outcome, Mapping):
            continue
        raw_ev = outcome.get("evidence_id")
        if not isinstance(raw_ev, str) or not raw_ev.strip():
            continue
        ev_id = raw_ev.strip()
        explicit = outcome.get("snapshot_artifact_id")
        if isinstance(explicit, str) and explicit.strip():
            snapshots[ev_id] = explicit.strip()
            continue
        idx = outcome.get("index")
        if (
            isinstance(idx, int)
            and not isinstance(idx, bool)
            and 0 <= idx < len(source_list)
            and isinstance(source_list[idx], Mapping)
            and source_list[idx].get("retrieved_from") == "library_upload"
        ):
            continue
        if (
            derived := snapshot_artifact_id_for_evidence(
                ev_id, artifact_prefix="snapshot-"
            )
        ) is not None:
            snapshots[ev_id] = derived
    return snapshots


@dataclass(frozen=True, slots=True)
class _FullTextRenderContext:
    query: str
    reader: Any
    call_identity: ToolCallIdentity


@dataclass(frozen=True, slots=True)
class _FullTextEntryBudget:
    max_block_chars: int
    max_dense_tokens: int
    fixed_dense_tokens: int
    avail_passage_dense: int


@dataclass(frozen=True, slots=True)
class _LibrarySearchTurn:
    sources: list[dict[str, Any]]
    source_evidence: dict[str, Any]
    upload_texts: dict[str, str]
    library_candidates: int = 0
    dropped_unverifiable: int = 0
    skipped_reason: str | None = None
    uploads_skipped_reason: str | None = None
    tool_invocation_id: str | None = None


def _empty_library_turn(
    *,
    skipped_reason: str | None = None,
    uploads_skipped_reason: str | None = None,
) -> _LibrarySearchTurn:
    return _LibrarySearchTurn(
        sources=[],
        source_evidence={
            "recorded": [],
            "already_recorded": 0,
            "skipped": 0,
            "failed": [],
            "sources": [],
        },
        upload_texts={},
        skipped_reason=skipped_reason,
        uploads_skipped_reason=uploads_skipped_reason,
    )


def _merge_live_and_library(
    academic_sources: dict[str, Any],
    library_turn: _LibrarySearchTurn,
) -> dict[str, Any]:
    live_valid = academic_sources.get("data_source") == "mcp_tools" and bool(
        academic_sources.get("sources")
    )
    lib_sources = list(library_turn.sources)
    if not lib_sources:
        return academic_sources
    if not live_valid:
        return {
            **academic_sources,
            "success": True,
            "data_source": "mcp_tools",
            "sources": lib_sources,
            "total_found": len(lib_sources),
            "source_evidence": dict(library_turn.source_evidence),
        }

    live_sources = list(academic_sources.get("sources") or ())
    offset = len(live_sources)
    live_se = academic_sources.get("source_evidence") or {}
    lib_se = library_turn.source_evidence or {}
    offset_lib_outcomes = [
        {**outcome, "index": int(outcome["index"]) + offset}
        for outcome in (lib_se.get("sources") or ())
        if isinstance(outcome, Mapping) and "index" in outcome
    ]
    if "recorded" in live_se:
        merged_se: dict[str, Any] = {
            "recorded": [
                *(live_se.get("recorded") or ()),
                *(lib_se.get("recorded") or ()),
            ],
            "already_recorded": int(live_se.get("already_recorded", 0))
            + int(lib_se.get("already_recorded", 0)),
            "skipped": int(live_se.get("skipped", 0)) + int(lib_se.get("skipped", 0)),
            "failed": [
                *(live_se.get("failed") or ()),
                *(lib_se.get("failed") or ()),
            ],
            "sources": [
                *(live_se.get("sources") or ()),
                *offset_lib_outcomes,
            ],
        }
    else:
        merged_se = {
            **lib_se,
            "sources": offset_lib_outcomes,
        }
    if library_turn.tool_invocation_id:
        merged_se["library_invocation_id"] = library_turn.tool_invocation_id

    merged_sources = [*live_sources, *lib_sources]
    return {
        **academic_sources,
        "success": True,
        "data_source": "mcp_tools",
        "sources": merged_sources,
        "total_found": len(merged_sources),
        "source_evidence": merged_se,
    }


def _library_diagnostics_patch(
    library_turn: _LibrarySearchTurn,
    *,
    selection: BoundedSelectionResult | None = None,
    upload_verbatim_withheld: int = 0,
) -> dict[str, Any]:
    library_shown = 0
    upload_passages_shown = 0
    if selection is not None:
        by_ref = {
            str(src["ref"]): src
            for src in selection.eligible_sources
            if isinstance(src.get("ref"), str)
        }
        for entry in selection.prompt_entries:
            if entry.is_upload:
                upload_passages_shown += 1
                library_shown += 1
            else:
                src = by_ref.get(entry.ref)
                if src is not None and src.get("retrieved_from") in (
                    "library",
                    "library_upload",
                ):
                    library_shown += 1
    return {
        "library_candidates": library_turn.library_candidates,
        "library_shown": library_shown,
        "library_dropped_unverifiable": library_turn.dropped_unverifiable,
        "library_skipped_reason": library_turn.skipped_reason,
        "uploads_skipped_reason": library_turn.uploads_skipped_reason,
        "upload_passages_shown": upload_passages_shown,
        "upload_verbatim_withheld": upload_verbatim_withheld,
    }


def _apply_verbatim_withholding_to_analysis(
    validated: ValidatedFindings,
    gaps: list[str],
    methodologies: list[str],
    quality: str,
    shown_upload_passages: Sequence[tuple[str, str]],
) -> tuple[
    list[str],
    list[dict[str, Any]],
    list[dict[str, str]],
    list[str],
    list[str],
    str,
    int,
]:
    if not shown_upload_passages:
        return (
            validated.key_findings,
            validated.finding_sources,
            validated.ungrounded_findings,
            gaps,
            methodologies,
            quality,
            0,
        )

    withheld_count = 0

    def _scan_one(raw: str) -> str:
        nonlocal withheld_count
        cleaned, matched = withhold_upload_verbatim(raw, shown_upload_passages)
        if matched:
            withheld_count += 1
        return cleaned

    new_findings: list[str] = []
    new_finding_sources: list[dict[str, Any]] = []
    for text, fs in zip(validated.key_findings, validated.finding_sources, strict=True):
        cleaned = _scan_one(text)
        new_findings.append(cleaned)
        new_finding_sources.append({**fs, "finding": cleaned})

    new_ungrounded = [
        {**item, "finding": _scan_one(item["finding"])}
        for item in validated.ungrounded_findings
    ]
    new_gaps = [_scan_one(g) for g in gaps]
    new_methods = [_scan_one(m) for m in methodologies]
    new_quality = _scan_one(quality) if isinstance(quality, str) else quality

    return (
        new_findings,
        new_finding_sources,
        new_ungrounded,
        new_gaps,
        new_methods,
        new_quality,
        withheld_count,
    )


@dataclass(frozen=True, slots=True)
class ValidatedFindings:
    """Grounded and ungrounded findings validated against shown prompt entries."""

    key_findings: list[str]
    finding_sources: list[dict[str, Any]]
    ungrounded_findings: list[dict[str, str]]
    sources_cited: list[dict[str, Any]]
    findings_total: int
    findings_grounded: int
    refs_not_shown: int
    refs_unknown: int
    refs_ambiguous: int = 0


def _normalize_ref(value: str) -> str:
    """Apply the same whitespace collapse used by the prompt renderer."""
    return " ".join(value.split())


def _parse_raw_finding(item: Any) -> tuple[str, list[Any]] | None:
    if isinstance(item, str):
        text = item.strip()
        return (text, []) if text else None
    if isinstance(item, dict):
        raw_text = item.get("finding")
        if not isinstance(raw_text, str):
            return None
        text = raw_text.strip()
        if not text:
            return None
        candidate_refs = item.get("refs")
        return text, candidate_refs if isinstance(candidate_refs, list) else []
    return None


def _evaluate_finding_refs(
    raw_refs: list[Any],
    shown_by_ref: dict[str, list[PromptSourceEntry]],
    eligible_by_ref: dict[str, dict[str, Any]],
) -> tuple[list[str], list[str], set[str], int, int]:
    accepted_refs: list[str] = []
    accepted_evidence_ids: list[str] = []
    seen_refs: set[str] = set()
    seen_evidence_ids: set[str] = set()
    cited_norm: set[str] = set()
    not_shown = 0
    unknown = 0

    for raw_ref in raw_refs:
        norm = _normalize_ref(raw_ref) if isinstance(raw_ref, str) else ""
        if norm and norm in shown_by_ref:
            entries = shown_by_ref[norm]
            canonical_ref = entries[0].ref
            if canonical_ref not in seen_refs:
                seen_refs.add(canonical_ref)
                accepted_refs.append(canonical_ref)
            cited_norm.add(norm)
            for entry in entries:
                for ev_id in (entry.evidence_id, entry.fulltext_evidence_id):
                    if ev_id and ev_id not in seen_evidence_ids:
                        seen_evidence_ids.add(ev_id)
                        accepted_evidence_ids.append(ev_id)
        elif norm and norm in eligible_by_ref:
            not_shown += 1
        else:
            unknown += 1

    return accepted_refs, accepted_evidence_ids, cited_norm, not_shown, unknown


def _collect_cited_sources(
    selection: BoundedSelectionResult,
    eligible_by_ref: dict[str, dict[str, Any]],
    cited_norm_refs: set[str],
) -> list[dict[str, Any]]:
    sources_cited: list[dict[str, Any]] = []
    seen: set[str] = set()
    for entry in selection.prompt_entries:
        norm = render_prompt_ref(entry.ref)
        if norm in cited_norm_refs and norm not in seen:
            seen.add(norm)
            source = eligible_by_ref.get(norm)
            if source is not None:
                sources_cited.append(source)
    return sources_cited


@dataclass(slots=True)
class _V2RefAccumulator:
    accepted_refs: list[str] = field(default_factory=list)
    accepted_evidence_ids: list[str] = field(default_factory=list)
    accepted_tokens: list[str] = field(default_factory=list)
    accepted_bindings: list[dict[str, Any]] = field(default_factory=list)
    unresolved_refs: list[dict[str, Any]] = field(default_factory=list)
    seen_refs: set[str] = field(default_factory=set)
    seen_evidence_ids: set[str] = field(default_factory=set)
    seen_tokens: set[str] = field(default_factory=set)
    cited_norm: set[str] = field(default_factory=set)

    def accept(self, binding: DisplayedPassageBinding) -> None:
        if binding.token not in self.seen_tokens:
            self.seen_tokens.add(binding.token)
            self.accepted_tokens.append(binding.token)
            self.accepted_bindings.append(binding.as_dict())
        if binding.source_ref not in self.seen_refs:
            self.seen_refs.add(binding.source_ref)
            self.accepted_refs.append(binding.source_ref)
        norm_source = render_prompt_ref(binding.source_ref)
        if norm_source:
            self.cited_norm.add(norm_source)
        if binding.evidence_id and binding.evidence_id not in self.seen_evidence_ids:
            self.seen_evidence_ids.add(binding.evidence_id)
            self.accepted_evidence_ids.append(binding.evidence_id)


def _evaluate_finding_refs_v2(
    raw_refs: list[Any],
    bindings_by_token: dict[str, DisplayedPassageBinding],
    bindings_by_source_ref: dict[str, list[DisplayedPassageBinding]],
    eligible_by_ref: dict[str, dict[str, Any]],
) -> tuple[
    list[str],
    list[str],
    list[str],
    list[dict[str, Any]],
    list[dict[str, Any]],
    set[str],
    int,
    int,
    int,
]:
    acc = _V2RefAccumulator()
    not_shown = 0
    unknown = 0
    ambiguous = 0

    for raw_ref in raw_refs:
        norm = _normalize_ref(raw_ref) if isinstance(raw_ref, str) else ""
        if not norm:
            unknown += 1
            continue
        binding = bindings_by_token.get(norm)
        if binding is None and norm in bindings_by_source_ref:
            candidates = bindings_by_source_ref[norm]
            if len(candidates) == 1:
                binding = candidates[0]
            else:
                ambiguous += 1
                acc.unresolved_refs.append(
                    {
                        "ref": norm,
                        "reason": "ambiguous_source_ref",
                        "candidate_tokens": [c.token for c in candidates],
                    }
                )
                continue
        if binding is not None:
            acc.accept(binding)
        elif norm in eligible_by_ref:
            not_shown += 1
        else:
            unknown += 1

    return (
        acc.accepted_refs,
        acc.accepted_evidence_ids,
        acc.accepted_tokens,
        acc.accepted_bindings,
        acc.unresolved_refs,
        acc.cited_norm,
        not_shown,
        unknown,
        ambiguous,
    )


def validate_literature_findings(
    raw_findings: Any,
    selection: BoundedSelectionResult,
    *,
    passage_bindings: Sequence[DisplayedPassageBinding] | None = None,
) -> ValidatedFindings:
    """Accept only findings citing at least one ref shown in ``selection.prompt_entries``."""
    shown_by_ref: dict[str, list[PromptSourceEntry]] = defaultdict(list)
    for entry in selection.prompt_entries:
        norm = render_prompt_ref(entry.ref)
        if norm:
            shown_by_ref[norm].append(entry)

    eligible_by_ref: dict[str, dict[str, Any]] = {}
    for source in selection.eligible_sources:
        raw_ref = source.get("ref")
        if isinstance(raw_ref, str) and (norm := render_prompt_ref(raw_ref)):
            eligible_by_ref.setdefault(norm, source)

    bindings_by_token: dict[str, DisplayedPassageBinding] = {}
    bindings_by_source_ref: dict[str, list[DisplayedPassageBinding]] = defaultdict(list)
    if passage_bindings is not None:
        for binding in passage_bindings:
            bindings_by_token[_normalize_ref(binding.token)] = binding
            norm_src = render_prompt_ref(binding.source_ref)
            if norm_src:
                bindings_by_source_ref[norm_src].append(binding)

    items = raw_findings if isinstance(raw_findings, list) else []
    key_findings: list[str] = []
    finding_sources: list[dict[str, Any]] = []
    ungrounded_findings: list[dict[str, str]] = []
    cited_norm_refs: set[str] = set()
    findings_total = 0
    refs_not_shown = 0
    refs_unknown = 0
    refs_ambiguous = 0

    for item in items:
        findings_total += 1
        parsed = _parse_raw_finding(item)
        if parsed is None:
            ungrounded_findings.append({"finding": "", "reason": "malformed_finding"})
            continue
        text, raw_refs = parsed
        if passage_bindings is not None:
            (
                accepted_refs,
                evidence_ids,
                accepted_tokens,
                accepted_bindings,
                unresolved_refs,
                cited_norm,
                not_shown,
                unknown,
                ambiguous,
            ) = _evaluate_finding_refs_v2(
                raw_refs,
                bindings_by_token,
                bindings_by_source_ref,
                eligible_by_ref,
            )
            refs_not_shown += not_shown
            refs_unknown += unknown
            refs_ambiguous += ambiguous
            cited_norm_refs.update(cited_norm)
            if accepted_tokens:
                key_findings.append(text)
                finding_sources.append(
                    {
                        "finding": text,
                        "refs": accepted_refs,
                        "evidence_ids": evidence_ids,
                        "passage_tokens": accepted_tokens,
                        "passage_bindings": accepted_bindings,
                        "unresolved_refs": unresolved_refs,
                    }
                )
            else:
                reason = (
                    "ambiguous_ref"
                    if ambiguous
                    else (
                        "ref_not_shown"
                        if not_shown
                        else ("ref_unknown" if unknown else "missing_ref")
                    )
                )
                ungrounded_findings.append({"finding": text, "reason": reason})
            continue

        accepted_refs, evidence_ids, cited_norm, not_shown, unknown = (
            _evaluate_finding_refs(raw_refs, shown_by_ref, eligible_by_ref)
        )
        refs_not_shown += not_shown
        refs_unknown += unknown
        cited_norm_refs.update(cited_norm)

        if accepted_refs:
            key_findings.append(text)
            finding_sources.append(
                {
                    "finding": text,
                    "refs": accepted_refs,
                    "evidence_ids": evidence_ids,
                }
            )
        else:
            reason = (
                "ref_not_shown"
                if not_shown
                else ("ref_unknown" if unknown else "missing_ref")
            )
            ungrounded_findings.append({"finding": text, "reason": reason})

    return ValidatedFindings(
        key_findings=key_findings,
        finding_sources=finding_sources,
        ungrounded_findings=ungrounded_findings,
        sources_cited=_collect_cited_sources(
            selection, eligible_by_ref, cited_norm_refs
        ),
        findings_total=findings_total,
        findings_grounded=len(key_findings),
        refs_not_shown=refs_not_shown,
        refs_unknown=refs_unknown,
        refs_ambiguous=refs_ambiguous,
    )


class LiteratureAnalysisError(Exception):
    """The model produced nothing usable; the message is the failure reason."""


class LiteratureReviewAgent(LLMWorkerAgentBase):
    """
    Agent specialized in conducting systematic literature reviews.

    This agent searches for academic sources, extracts key findings,
    identifies research gaps, and generates comprehensive literature summaries.
    """

    def get_agent_type(self) -> str:
        """Return the agent type identifier."""
        return "literature_review"

    def _build_prompt(self, input_data: dict[str, Any]) -> str:  # type: ignore[override]
        return agent_prompts.generate_literature_agent_prompt(input_data)

    def _build_prompt_v2(self, input_data: dict[str, Any]) -> str:
        return agent_prompts.generate_literature_agent_prompt_v2(input_data)

    def _resolve_admitted_report_version(self, task: AgentTask) -> str:
        context = task.context or {}
        pinned, requires_pins = self._resolve_task_pins(task)
        ctx_rv = context.get(REPORT_VERSION_CONTEXT_KEY)
        pin_rv = (
            pinned.version_of(
                PinnedComponentKind.POLICY, REPORT_VERSION_PIN_COMPONENT_ID
            )
            if isinstance(pinned, PinnedVersions)
            else None
        )
        if ctx_rv not in (None, REPORT_VERSION_V1, REPORT_VERSION_V2):
            raise PromptBindingRefusedError(
                f"unsupported research_report_version in task context: {ctx_rv!r}"
            )
        if pin_rv not in (None, REPORT_VERSION_V1, REPORT_VERSION_V2):
            raise PromptBindingRefusedError(
                f"unsupported research_report_version in pinned_versions: {pin_rv!r}"
            )
        if ctx_rv is not None and pin_rv is not None and ctx_rv != pin_rv:
            raise PromptBindingRefusedError(
                f"task research_report_version {ctx_rv!r} contradicts pinned version {pin_rv!r}"
            )
        effective_rv = pin_rv or ctx_rv or REPORT_VERSION_V1
        if effective_rv == REPORT_VERSION_V2 and requires_pins:
            expected_pin = get_report_version_pin(REPORT_VERSION_V2)
            if not isinstance(pinned, PinnedVersions):
                raise PromptBindingRefusedError(
                    "report v2 refused: run-bound task carries no admitted pinned_versions"
                )
            if (
                pinned.version_of(
                    PinnedComponentKind.POLICY, REPORT_VERSION_PIN_COMPONENT_ID
                )
                != expected_pin.version
                or pinned.content_hash_of(
                    PinnedComponentKind.POLICY, REPORT_VERSION_PIN_COMPONENT_ID
                )
                != expected_pin.content_sha256
            ):
                raise PromptBindingRefusedError(
                    "report v2 refused: admitted pinned_versions does not honor research-report:version=v2"
                )
        return effective_rv

    async def _generate_tracked_v2_with_routing(
        self, task: AgentTask, enhanced_input: dict[str, Any]
    ) -> tuple[str | None, float, RenderedPrompt | None]:
        return await self._generate_tracked_with_routing(
            task,
            enhanced_input,
            builder=self._build_prompt_v2,
            report_version=REPORT_VERSION_V2,
        )

    async def _lookup_cached_result(
        self, task: AgentTask, *, identity: ToolCallIdentity
    ) -> tuple[str | None, AgentResult | None]:
        if not self._should_use_result_cache(task, identity=identity):
            return None, None
        cache_key = self._generate_cache_key(task, identity=identity)
        cached_result = await self.get_cached_result(cache_key)
        if cached_result:
            self.log_info(f"Using cached result for task {task.id}")
        return cache_key, cached_result

    async def execute(self, task: AgentTask) -> AgentResult:
        """
        Execute a literature review task.

        Args:
            task: The literature review task to execute

        Returns:
            AgentResult containing sources, findings, and gaps
        """
        full_text: list[dict[str, Any]] | None = None
        upload_texts: dict[str, str] = {}
        shown_upload_passages: list[tuple[str, str]] = []
        upload_bearing_turn = False
        try:
            query = task.input_data.get("query", "").strip()
            if not query:
                return self._finalize_turn_result(
                    self.handle_error(task, ValueError("Query cannot be empty")),
                    shown_upload_passages=shown_upload_passages,
                    is_upload_bearing=upload_bearing_turn,
                )

            call_identity = self._resolve_call_identity(task)
            report_version = self._resolve_admitted_report_version(task)

            cache_key, cached_result = await self._lookup_cached_result(
                task, identity=call_identity
            )
            if cached_result:
                return cached_result

            identity_token = _CURRENT_CALL_IDENTITY.set(call_identity)
            try:
                academic_sources = await self._search_academic_sources(
                    task.input_data, task
                )
                library_turn = await self._search_library_sources(
                    task.input_data, call_identity=call_identity
                )
                upload_texts = dict(library_turn.upload_texts)
                upload_bearing_turn = bool(upload_texts)
                merged_sources = _merge_live_and_library(academic_sources, library_turn)
                # Only sources the tool boundary retrieved count, and when
                # evidence is recorded only those that became evidence. Anything
                # less is a failed run, never model-named or canned findings.
                if not (
                    merged_sources.get("data_source") == "mcp_tools"
                    and merged_sources.get("sources")
                ):
                    return self._finalize_turn_result(
                        self._failed_result(
                            task,
                            merged_sources,
                            "INSUFFICIENT_EVIDENCE",
                            str(
                                merged_sources.get("error_code")
                                or merged_sources.get("tool_outcome")
                                or "no_sources_retrieved"
                            ),
                            is_upload_bearing=upload_bearing_turn,
                        ),
                        shown_upload_passages=shown_upload_passages,
                        is_upload_bearing=upload_bearing_turn,
                    )
                selection = (
                    self._select_bounded_sources(
                        task.input_data,
                        merged_sources,
                        task,
                        upload_texts=upload_texts,
                    )
                    if upload_texts
                    else self._select_bounded_sources(
                        task.input_data,
                        merged_sources,
                        task,
                    )
                )
                diagnostics = {
                    **selection.diagnostics.as_dict(),
                    **_library_diagnostics_patch(library_turn, selection=selection),
                }
                selected = selection.eligible_sources
                if not selected:
                    reason = (
                        "no_source_in_year_range"
                        if (
                            diagnostics["reason_counts"].get(
                                SelectionReason.OUT_OF_YEAR_RANGE.value, 0
                            )
                            or diagnostics["reason_counts"].get(
                                SelectionReason.UNKNOWN_YEAR.value, 0
                            )
                        )
                        and not diagnostics["reason_counts"].get(
                            SelectionReason.NOT_RECORDED.value, 0
                        )
                        else "no_source_became_evidence"
                    )
                    return self._finalize_turn_result(
                        self._failed_result(
                            task,
                            merged_sources,
                            "INSUFFICIENT_EVIDENCE",
                            reason,
                            selection_diagnostics=diagnostics,
                            is_upload_bearing=upload_bearing_turn,
                        ),
                        shown_upload_passages=shown_upload_passages,
                        is_upload_bearing=upload_bearing_turn,
                    )
                if not selection.prompt_entries:
                    return self._finalize_turn_result(
                        self._failed_result(
                            task,
                            merged_sources,
                            "INSUFFICIENT_EVIDENCE",
                            "context_budget_exhausted",
                            selection_diagnostics=diagnostics,
                            is_upload_bearing=upload_bearing_turn,
                        ),
                        shown_upload_passages=shown_upload_passages,
                        is_upload_bearing=upload_bearing_turn,
                    )
                # Everything below sees only what the analysis was allowed to use.
                grounded = {**merged_sources, "sources": selected}
                source_snapshots: dict[str, str] = (
                    _trusted_source_snapshots(merged_sources)
                    if report_version == REPORT_VERSION_V2
                    else {}
                )
                full_text = await self._fetch_full_text_sources(
                    selection,
                    task,
                    snapshots_out=source_snapshots
                    if report_version == REPORT_VERSION_V2
                    else None,
                )
                selection = await self._apply_full_text_passages(
                    selection,
                    full_text,
                    query,
                    task,
                    upload_texts=upload_texts,
                )
                selection = await self._recheck_live_uploads(
                    selection,
                    upload_texts,
                    call_identity=call_identity,
                    task=task,
                )
                selected = selection.eligible_sources
                grounded = {**merged_sources, "sources": selected}
                diagnostics = {
                    **selection.diagnostics.as_dict(),
                    **_library_diagnostics_patch(library_turn, selection=selection),
                }
                if not selection.prompt_entries:
                    return self._finalize_turn_result(
                        self._failed_result(
                            task,
                            merged_sources,
                            "INSUFFICIENT_EVIDENCE",
                            "uploaded_document_deleted",
                            selection_diagnostics=diagnostics,
                            full_text=full_text,
                            is_upload_bearing=upload_bearing_turn,
                        ),
                        shown_upload_passages=shown_upload_passages,
                        is_upload_bearing=upload_bearing_turn,
                    )
                shown_upload_passages = [
                    (entry.evidence_id, upload_texts[entry.evidence_id])
                    for entry in selection.prompt_entries
                    if entry.is_upload
                    and entry.evidence_id
                    and entry.evidence_id in upload_texts
                ]
                passage_bindings: tuple[DisplayedPassageBinding, ...] | None = None
                try:
                    if report_version == REPORT_VERSION_V2:
                        (
                            literature_analysis_dict,
                            rendered_prompt,
                            passage_bindings,
                        ) = await self._analyze_literature_with_prompt_v2(
                            task,
                            selection=selection,
                            upload_texts=upload_texts or None,
                            source_snapshots=source_snapshots,
                        )
                    else:
                        (
                            literature_analysis_dict,
                            rendered_prompt,
                        ) = (
                            await self._analyze_literature_with_prompt(
                                task.input_data,
                                merged_sources,
                                task,
                                selection=selection,
                                upload_texts=upload_texts,
                            )
                            if upload_texts
                            else await self._analyze_literature_with_prompt(
                                task.input_data,
                                merged_sources,
                                task,
                                selection=selection,
                            )
                        )
                except LiteratureAnalysisError as error:
                    return self._finalize_turn_result(
                        self._failed_result(
                            task,
                            grounded,
                            "ANALYSIS_FAILED",
                            str(error),
                            selection_diagnostics=diagnostics,
                            full_text=full_text,
                            is_upload_bearing=upload_bearing_turn,
                        ),
                        shown_upload_passages=shown_upload_passages,
                        is_upload_bearing=upload_bearing_turn,
                    )
                validated = validate_literature_findings(
                    literature_analysis_dict.get("key_findings"),
                    selection,
                    passage_bindings=passage_bindings,
                )
                raw_gaps = literature_analysis_dict.get("research_gaps", [])
                raw_methods = literature_analysis_dict.get("methodologies_used", [])
                raw_quality = literature_analysis_dict.get("quality_assessment", "")
                if (
                    not isinstance(raw_gaps, list)
                    or not all(isinstance(g, str) for g in raw_gaps)
                    or not isinstance(raw_methods, list)
                    or not all(isinstance(m, str) for m in raw_methods)
                    or not isinstance(raw_quality, str)
                ):
                    from src.agents.schemas import LiteratureAnalysisSchema

                    LiteratureAnalysisSchema(
                        sources=[],
                        key_findings=validated.key_findings,
                        research_gaps=raw_gaps,
                        methodologies_used=raw_methods,
                        quality_assessment=raw_quality,
                    )
                (
                    key_findings,
                    finding_sources,
                    ungrounded_findings,
                    gaps,
                    methodologies_used,
                    quality_assessment,
                    withheld_count,
                ) = _apply_verbatim_withholding_to_analysis(
                    validated,
                    list(raw_gaps),
                    list(raw_methods),
                    str(raw_quality),
                    shown_upload_passages,
                )
                diagnostics = {
                    **diagnostics,
                    **_library_diagnostics_patch(
                        library_turn,
                        selection=selection,
                        upload_verbatim_withheld=withheld_count,
                    ),
                    "findings_total": validated.findings_total,
                    "findings_grounded": validated.findings_grounded,
                    "refs_not_shown": validated.refs_not_shown,
                    "refs_unknown": validated.refs_unknown,
                }
                if report_version == REPORT_VERSION_V2:
                    diagnostics["refs_ambiguous"] = validated.refs_ambiguous
                if not key_findings:
                    return self._finalize_turn_result(
                        self._failed_result(
                            task,
                            grounded,
                            "ANALYSIS_FAILED",
                            "no_grounded_finding",
                            selection_diagnostics=diagnostics,
                            full_text=full_text,
                            ungrounded_findings=ungrounded_findings,
                            finding_sources=[],
                            sources_cited=[],
                            is_upload_bearing=upload_bearing_turn,
                        ),
                        shown_upload_passages=shown_upload_passages,
                        is_upload_bearing=upload_bearing_turn,
                    )
                from src.agents.schemas import LiteratureAnalysisSchema

                literature_analysis = LiteratureAnalysisSchema(
                    sources=[],
                    key_findings=key_findings,
                    research_gaps=gaps,
                    methodologies_used=methodologies_used,
                    quality_assessment=quality_assessment,
                )

                doi_confirmation = await self._confirm_cited_source_dois(
                    validated, task
                )

                # Step 3: Format citations properly
                formatted_citations = await self._format_source_citations(
                    grounded,
                    task,
                    prompt=rendered_prompt,
                )
            finally:
                _CURRENT_CALL_IDENTITY.reset(identity_token)

            ranked_sources = selected

            # Analyze research gaps with enhanced analysis
            gaps = literature_analysis.research_gaps
            gap_analysis = self._analyze_research_gaps(gaps, ranked_sources)

            confidence = self._calculate_confidence(
                sources=ranked_sources,
                quality=literature_analysis.quality_assessment,
                findings=literature_analysis.key_findings,
                mcp_data_quality=merged_sources.get("success", False),
            )

            output = {
                "sources_found": ranked_sources,
                "sources_cited": validated.sources_cited,
                "key_findings": literature_analysis.key_findings,
                "finding_sources": finding_sources,
                "ungrounded_findings": ungrounded_findings,
                "research_gaps": gaps,
                "gap_analysis": gap_analysis,
                "methodologies_used": literature_analysis.methodologies_used,
                "quality_assessment": literature_analysis.quality_assessment,
                "search_strategy": merged_sources.get(
                    "search_strategy", "Multi-database academic search"
                ),
                "total_sources": len(ranked_sources),
                "databases_searched": merged_sources.get("databases_searched", []),
                "formatted_citations": formatted_citations,
                "analysis_status": "grounded",
                "evidence_status": "recorded"
                if "recorded" in (merged_sources.get("source_evidence") or {})
                else "not_recorded",
                "source_evidence": merged_sources.get("source_evidence", {}),
                "full_text": full_text,
                "doi_confirmation": doi_confirmation,
                "selection_diagnostics": diagnostics,
                # Reported by the tool boundary, not inferred here. The
                # expression this replaces read `success` alone, and every
                # fallback set `success: True` -- so a fabricated stand-in was
                # labelled `mcp_tools`. The flag is now trustworthy, and taking
                # the label from its source removes the inference entirely.
                "data_source": merged_sources["data_source"],
                "mcp_integration_status": self._get_mcp_status(),
            }
            if report_version == REPORT_VERSION_V2:
                output["report_version"] = REPORT_VERSION_V2
                output["displayed_passages"] = [
                    b.as_dict() for b in (passage_bindings or ())
                ]
                output["report_findings"] = build_worker_report_findings(
                    finding_sources
                )

            depth_level = task.input_data.get(
                "depth_level", ResearchDepth.COMPREHENSIVE.value
            )
            if depth_level == ResearchDepth.EXHAUSTIVE.value:
                output["search_strategy"] = "Exhaustive " + output.get(
                    "search_strategy", "search"
                )

            result = self._finalize_turn_result(
                AgentResult(
                    task_id=task.id,
                    status="success",
                    output=output,
                    confidence=confidence,
                    execution_time=0.0,  # Would be calculated in real implementation
                    metadata=self.build_execution_metadata(
                        sources_count=len(ranked_sources),
                        gaps_identified=len(gaps),
                        selection_truncated=selection.diagnostics.truncated_count,
                        selection_omitted=selection.diagnostics.omitted_count,
                    ),
                ),
                shown_upload_passages=shown_upload_passages,
                is_upload_bearing=upload_bearing_turn,
            )

            if cache_key is not None:
                await self.cache_result(
                    cache_key, result, ttl=LONG_TERM_CACHE_TTL
                )  # 24 hours

            return result

        except (BudgetExceededError, asyncio.CancelledError):
            raise
        except Exception as e:
            if upload_bearing_turn:
                self.log_error(
                    "literature_review_failed",
                    error_type=type(e).__name__,
                    error_code="WORKER_EXCEPTION",
                )
                failed = AgentResult(
                    task_id=task.id,
                    status="failed",
                    output={
                        "error": type(e).__name__,
                        "error_type": type(e).__name__,
                    },
                    confidence=0.0,
                    execution_time=0.0,
                    metadata=self.build_execution_metadata(task_type=task.agent_type),
                )
            else:
                self.log_error(f"Literature review failed: {e!s}")
                failed = self.handle_error(task, e)
            if full_text is not None:
                failed.output["full_text"] = full_text
            return self._finalize_turn_result(
                failed,
                shown_upload_passages=shown_upload_passages,
                is_upload_bearing=upload_bearing_turn,
            )

    async def validate_result(self, result: AgentResult) -> bool:
        """
        Validate the literature review result.

        Args:
            result: The result to validate

        Returns:
            True if valid, False otherwise
        """
        if result.status != "success":
            return result.status == "failed"  # Failed results are valid

        output = result.output

        # Check required fields
        required_fields = ["sources_found", "key_findings", "research_gaps"]
        for field_name in required_fields:
            if field_name not in output:
                self.log_warning(f"Missing required field: {field_name}")
                return False

        sources = output.get("sources_found", [])
        if not isinstance(sources, list):
            return False

        # At least some findings should be present
        findings = output.get("key_findings", [])
        if not isinstance(findings, list) or len(findings) == 0:
            return False

        # Research gaps should be identified
        gaps = output.get("research_gaps", [])
        return not (not isinstance(gaps, list) or len(gaps) == 0)

    def _rank_sources_by_relevance(
        self, sources: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """
        Rank sources by relevance score in descending order.

        Args:
            sources: List of source dictionaries

        Returns:
            Sorted list of sources
        """
        return sorted(
            sources, key=lambda x: x.get("relevance_score", 0.0), reverse=True
        )

    def _analyze_research_gaps(
        self,
        gaps: list[str],
        sources: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """
        Analyze research gaps in context of found sources.

        Args:
            gaps: List of identified gaps
            sources: List of sources found

        Returns:
            Gap analysis dictionary
        """
        return {
            "total_gaps": len(gaps),
            "gap_categories": self._categorize_gaps(gaps),
            "coverage_assessment": self._assess_coverage(sources),
            "priority_gaps": gaps[:3] if gaps else [],  # Top 3 priority gaps
        }

    def _categorize_gaps(self, gaps: list[str]) -> dict[str, list[str]]:
        """
        Categorize research gaps by type.

        Args:
            gaps: List of gap descriptions

        Returns:
            Categorized gaps
        """
        categories: dict[str, list[str]] = {
            "methodological": [],
            "geographical": [],
            "temporal": [],
            "theoretical": [],
            "other": [],
        }

        for gap in gaps:
            gap_lower = gap.lower()
            if "method" in gap_lower or "approach" in gap_lower:
                categories["methodological"].append(gap)
            elif (
                "geographic" in gap_lower
                or "region" in gap_lower
                or "country" in gap_lower
            ):
                categories["geographical"].append(gap)
            elif (
                "longitudinal" in gap_lower
                or "time" in gap_lower
                or "period" in gap_lower
            ):
                categories["temporal"].append(gap)
            elif (
                "theory" in gap_lower
                or "model" in gap_lower
                or "framework" in gap_lower
            ):
                categories["theoretical"].append(gap)
            else:
                categories["other"].append(gap)

        # Remove empty categories
        return {k: v for k, v in categories.items() if v}

    def _assess_coverage(self, sources: list[dict[str, Any]]) -> str:
        """
        Assess literature coverage based on sources.

        Args:
            sources: List of sources

        Returns:
            Coverage assessment
        """
        count = len(sources)
        if count >= 50:
            return "Comprehensive coverage"
        elif count >= 20:
            return "Good coverage"
        elif count >= 10:
            return "Moderate coverage"
        else:
            return "Limited coverage"

    def _calculate_confidence(
        self,
        sources: list[dict[str, Any]],
        quality: str,
        findings: list[str],
        mcp_data_quality: bool = False,
    ) -> float:
        """
        Calculate confidence score based on multiple factors.

        Args:
            sources: List of sources found
            quality: Quality assessment string
            findings: List of key findings

        Returns:
            Confidence score between 0.0 and 1.0
        """
        confidence = 0.5  # Base confidence

        # Factor 1: Number of sources (max +0.2)
        source_count = len(sources)
        if source_count >= 20:
            confidence += 0.2
        elif source_count >= 10:
            confidence += 0.15
        elif source_count >= 5:
            confidence += 0.1
        elif source_count >= 1:
            confidence += 0.05

        # Factor 2: Quality assessment (max +0.2)
        quality_lower = quality.lower()
        if "high" in quality_lower and "quality" in quality_lower:
            confidence += 0.2
        elif "good" in quality_lower or "peer" in quality_lower:
            confidence += 0.15
        elif "moderate" in quality_lower:
            confidence += 0.1
        elif "limited" in quality_lower:
            confidence += 0.0
        else:
            confidence += 0.05

        # Factor 3: Number of findings (max +0.1)
        finding_count = len(findings)
        if finding_count >= 3:
            confidence += 0.1
        elif finding_count >= 2:
            confidence += 0.07
        elif finding_count >= 1:
            confidence += 0.04

        # Factor 4: Average relevance score (max +0.1)
        if sources:
            avg_relevance = sum(s.get("relevance_score", 0.0) for s in sources) / len(
                sources
            )
            confidence += avg_relevance * 0.1

        # Factor 5: MCP data quality bonus (max +0.1)
        if mcp_data_quality:
            confidence += 0.1

        # Ensure confidence is within bounds
        return min(max(confidence, 0.0), 1.0)

    def _resolve_call_identity(self, task: AgentTask | None) -> ToolCallIdentity:
        """Resolve task identity once against any bound integration scope."""
        bound = (
            self.mcp_integration.identity
            if isinstance(self.mcp_integration, MCPIntegration)
            else None
        )
        return ToolCallIdentity.from_agent_task(task, bound=bound)

    def _current_or_task_identity(self, task: AgentTask | None) -> ToolCallIdentity:
        current = _CURRENT_CALL_IDENTITY.get()
        if current is not None:
            return current
        return self._resolve_call_identity(task)

    def _should_use_result_cache(
        self, task: AgentTask, *, identity: ToolCallIdentity | None = None
    ) -> bool:
        """Disable whole-result caching for mediated or durable evidence scopes."""
        if not self.cache_client:
            return False
        if isinstance(self.mcp_integration, MCPIntegration):
            return False
        resolved = (
            identity if identity is not None else self._resolve_call_identity(task)
        )
        return not resolved.durable

    def _admitted_prompt_pin_key(self, task: AgentTask) -> dict[str, str | None] | None:
        context = task.context or {}
        run_id = context.get(RUN_ID_CONTEXT_KEY)
        has_run_id = isinstance(run_id, str) and bool(run_id.strip())
        pinned = context.get(PINNED_VERSIONS_CONTEXT_KEY)
        if PINNED_VERSIONS_CONTEXT_KEY not in context and not has_run_id:
            resolved_identity = self._resolved_integration_identity(task)
            if resolved_identity is not None and resolved_identity.durable:
                mcp_pins = getattr(
                    getattr(self, "mcp_integration", None), "pinned_versions", None
                )
                if isinstance(mcp_pins, PinnedVersions):
                    pinned = mcp_pins
        report_version = self._resolve_admitted_report_version(task)
        installed_pin = get_agent_prompt_pin(
            self.get_agent_type(),
            report_version=report_version
            if report_version == REPORT_VERSION_V2
            else None,
        )
        if not isinstance(pinned, PinnedVersions) or installed_pin is None:
            return None
        prompt_id = installed_pin.component_id
        return {
            "prompt_id": prompt_id,
            "version": pinned.version_of(PinnedComponentKind.PROMPT, prompt_id),
            "content_sha256": pinned.content_hash_of(
                PinnedComponentKind.PROMPT, prompt_id
            ),
        }

    def _generate_cache_key(
        self, task: AgentTask, *, identity: ToolCallIdentity | None = None
    ) -> str:
        """Generate a scope-isolated cache key for the task."""
        resolved = (
            identity if identity is not None else self._resolve_call_identity(task)
        )
        context = task.context or {}
        raw_feedback = context.get(REVISION_FEEDBACK_CONTEXT_KEY)
        revision_feedback = (
            raw_feedback
            if isinstance(raw_feedback, str) and raw_feedback.strip()
            else None
        )
        raw_brief = context.get(DELEGATION_BRIEF_CONTEXT_KEY)
        delegation_brief = (
            raw_brief.render()
            if isinstance(raw_brief, DelegationContract) and not raw_brief.validate()
            else None
        )
        raw_domains = task.input_data.get("domains", [])
        domains = (
            list(raw_domains) if isinstance(raw_domains, list | tuple) else raw_domains
        )
        report_version = self._resolve_admitted_report_version(task)
        payload = {
            "v": 5,
            "agent_type": self.get_agent_type(),
            "prompt_version": get_agent_prompt_version(
                self.get_agent_type(),
                report_version=report_version
                if report_version == REPORT_VERSION_V2
                else None,
            ),
            "admitted_prompt_pin": self._admitted_prompt_pin_key(task),
            "agent_task_id": task.id,
            "query": task.input_data.get("query", ""),
            "domains": domains,
            "max_sources": task.input_data.get("max_sources", 20),
            "prompt_max_sources": task.input_data.get("max_sources", 50),
            "year_start": task.input_data.get("year_start"),
            "year_end": task.input_data.get("year_end"),
            "depth_level": task.input_data.get(
                "depth_level", ResearchDepth.COMPREHENSIVE.value
            ),
            "revision_feedback": revision_feedback,
            "delegation_brief": delegation_brief,
            "organization_id": resolved.organization_id,
            "run_id": resolved.run_id,
            "task_id": resolved.task_id,
            "attempt_id": resolved.attempt_id,
            "worker_scope": resolved.worker_scope,
        }
        if report_version == REPORT_VERSION_V2:
            payload["report_version"] = REPORT_VERSION_V2
        return hashlib.sha256(
            orjson.dumps(payload, option=orjson.OPT_SORT_KEYS, default=str)
        ).hexdigest()

    async def _search_academic_sources(
        self, input_data: dict[str, Any], task: AgentTask | None = None
    ) -> dict[str, Any]:
        """
        Search academic sources using MCP tools.

        Args:
            input_data: Task input data
            task: Optional AgentTask for routing context

        Returns:
            Academic search results
        """
        if not self.mcp_integration:
            return self._no_evidence_search("search_unavailable")

        query = input_data.get("query", "")
        domains = input_data.get("domains", [])
        max_sources = input_data.get("max_sources", 20)

        # Determine databases based on domains
        databases = self._determine_databases(domains)

        filters = {}
        if input_data.get("year_start"):
            filters["year_start"] = input_data["year_start"]
        if input_data.get("year_end"):
            filters["year_end"] = input_data["year_end"]

        try:
            result = await self.mcp_integration.search_academic_sources(
                query=query,
                databases=databases,
                max_results=max_sources,
                filters=filters,
                identity=self._current_or_task_identity(task),
            )

        except OSError as e:
            self.log_error(f"MCP academic search failed: {e}")
            return self._no_evidence_search("search_unreachable")

        if not isinstance(result, dict):
            return self._no_evidence_search("malformed_search_result")
        self.log_info(
            f"Academic search completed: {result.get('total_found', 0)} sources found"
        )
        return result

    async def _search_library_sources(
        self,
        input_data: dict[str, Any],
        *,
        call_identity: ToolCallIdentity,
    ) -> _LibrarySearchTurn:
        """Optionally query the persistent passage library without risking a budget breach."""
        mcp = self.mcp_integration
        if mcp is None or not getattr(mcp, "has_library_support", False):
            return _empty_library_turn(skipped_reason="unavailable")

        allowlist = self.config.get("tool_allowlist")
        if allowlist is None or TOOL_LIBRARY_SEARCH not in allowlist:
            return _empty_library_turn(skipped_reason="not_allowlisted")

        has_grant = getattr(mcp, "has_grant", None)
        if callable(has_grant) and not has_grant(
            TOOL_LIBRARY_SEARCH, identity=call_identity
        ):
            return _empty_library_turn(skipped_reason="no_grant")

        include_uploads = True
        uploads_skipped_reason: str | None = None
        if content_tracing_enabled():
            include_uploads = False
            uploads_skipped_reason = "tracing_enabled"
        else:
            has_cipher = getattr(mcp, "has_upload_cipher", None)
            if callable(has_cipher) and not has_cipher():
                include_uploads = False
                uploads_skipped_reason = "no_cipher"

        library_query = str(input_data.get("query") or "").strip()[
            :LIBRARY_SEARCH_MAX_QUERY_CHARS
        ]
        try:
            library_request = LibrarySearchInput(
                query=library_query,
                k=DEFAULT_LIBRARY_SEARCH_K,
                year_start=input_data.get("year_start"),
                year_end=input_data.get("year_end"),
                include_uploads=include_uploads,
            )
        except ValidationError:
            return _empty_library_turn(
                skipped_reason="invalid_input",
                uploads_skipped_reason=uploads_skipped_reason,
            )

        raw = await mcp.search_library(
            library_request,
            identity=call_identity,
        )
        return _LibrarySearchTurn(
            sources=list(raw.get("sources") or ()),
            source_evidence=dict(raw.get("source_evidence") or {}),
            upload_texts=dict(raw.get("upload_texts") or {}),
            library_candidates=int(raw.get("library_candidates", 0)),
            dropped_unverifiable=int(raw.get("dropped_unverifiable", 0)),
            skipped_reason=raw.get("skipped_reason"),
            uploads_skipped_reason=(
                uploads_skipped_reason or raw.get("uploads_skipped_reason")
            ),
            tool_invocation_id=raw.get("tool_invocation_id"),
        )

    @staticmethod
    def _filter_live_upload_entries(
        entries: Sequence[PromptSourceEntry],
        live_ids: set[str],
        upload_texts: dict[str, str],
    ) -> tuple[list[PromptSourceEntry], set[str]]:
        kept_entries: list[PromptSourceEntry] = []
        dropped_refs: set[str] = set()
        for entry in entries:
            if entry.is_upload and entry.document_id not in live_ids:
                dropped_refs.add(entry.ref)
                if entry.evidence_id:
                    upload_texts.pop(entry.evidence_id, None)
                continue
            kept_entries.append(replace(entry, index=len(kept_entries) + 1))
        return kept_entries, dropped_refs

    @staticmethod
    def _estimate_selection_evidence_tokens(
        selection: BoundedSelectionResult,
        *,
        upload_texts: Mapping[str, str] | None,
        report_version: str,
    ) -> int:
        if not selection.prompt_entries:
            return 0
        if report_version == REPORT_VERSION_V2:
            rendered_for_tokens, _ = render_selection_sources_v2(
                selection, upload_texts=upload_texts
            )
        else:
            rendered_for_tokens = render_selection_sources(
                selection, upload_texts=upload_texts
            )
        return estimate_prompt_tokens(rendered_for_tokens)

    async def _recheck_live_uploads(
        self,
        selection: BoundedSelectionResult,
        upload_texts: dict[str, str],
        *,
        call_identity: ToolCallIdentity,
        task: AgentTask | None = None,
    ) -> BoundedSelectionResult:
        """Drop upload entries whose backing document was deleted or expired before model dispatch."""
        shown_doc_ids: list[uuid.UUID] = []
        for entry in selection.prompt_entries:
            if entry.is_upload and entry.document_id:
                with suppress(ValueError):
                    shown_doc_ids.append(uuid.UUID(entry.document_id))
        checker = getattr(self.mcp_integration, "live_document_ids", None)
        if not shown_doc_ids or not callable(checker):
            return selection

        live_ids = {
            str(doc_id)
            for doc_id in await checker(shown_doc_ids, identity=call_identity)
        }
        kept_entries, dropped_refs = self._filter_live_upload_entries(
            selection.prompt_entries, live_ids, upload_texts
        )
        if not dropped_refs:
            return selection

        kept_eligible = [
            src
            for src in selection.eligible_sources
            if src.get("ref") not in dropped_refs
        ]
        had_upload = any(entry.is_upload for entry in selection.prompt_entries)
        has_upload = any(entry.is_upload for entry in kept_entries)
        report_version = (
            self._resolve_admitted_report_version(task)
            if task is not None
            else REPORT_VERSION_V1
        )
        if not kept_entries:
            rendered_sources = "No sources found."
        elif has_upload:
            rendered_sources = ""
        else:
            rendered_sources = "\n\n".join(e.rendered_block for e in kept_entries)

        candidate = BoundedSelectionResult(
            eligible_sources=kept_eligible,
            prompt_entries=kept_entries,
            rendered_sources=rendered_sources,
            diagnostics=selection.diagnostics,
        )
        evidence_tokens_used = self._estimate_selection_evidence_tokens(
            candidate,
            upload_texts=upload_texts,
            report_version=report_version,
        )
        instruction_tokens = selection.diagnostics.instruction_tokens
        if task is not None and has_upload != had_upload:
            instruction_tokens = self._estimate_instruction_tokens(
                task.input_data,
                task,
                has_upload_passages=has_upload,
                report_version=report_version,
            )

        updated_diag = replace(
            selection.diagnostics,
            selected_count=len(kept_entries),
            instruction_tokens=instruction_tokens,
            evidence_tokens_used=evidence_tokens_used,
            prompt_tokens_estimated=instruction_tokens + evidence_tokens_used,
        )
        return replace(candidate, diagnostics=updated_diag)

    @staticmethod
    def _finalize_turn_result(
        result: AgentResult,
        *,
        shown_upload_passages: Sequence[tuple[str, str]],
        is_upload_bearing: bool,
    ) -> AgentResult:
        """Run on every return path before anything is logged, cached, or returned."""
        del is_upload_bearing
        if not shown_upload_passages:
            return result
        scrubbed_output = scrub_structure_verbatim(result.output, shown_upload_passages)
        return AgentResult(
            task_id=result.task_id,
            status=result.status,
            output=scrubbed_output,
            confidence=result.confidence,
            execution_time=result.execution_time,
            metadata=result.metadata,
        )

    @staticmethod
    def _no_evidence_search(reason: str) -> dict[str, Any]:
        return {
            "success": False,
            "sources": [],
            "total_found": 0,
            "databases_searched": [],
            "search_strategy": "No source search available",
            "data_source": "no_evidence",
            "error_code": reason,
        }

    def _resolve_context_window(self, task: AgentTask | None) -> int:
        configured = self.config.get("context_window")
        if isinstance(configured, int) and configured > 0:
            return configured

        route = self._select_generation_route(task)
        if route is not None:
            primary = route.routing_decision.get("primary_model") or {}
            provider_name = primary.get("provider")
            model_name = primary.get("name") or ""
            try:
                provider = route.router.registry.providers.get(provider_name)
                if provider is not None and hasattr(
                    provider, "_get_model_context_window"
                ):
                    window = int(provider._get_model_context_window(model_name))
                    if window > 0:
                        return window
            except (AttributeError, KeyError, TypeError, ValueError):
                pass

        for candidate in (
            getattr(self.gemini_service, "context_window", None),
            getattr(
                getattr(self.gemini_service, "config", None), "context_window", None
            ),
        ):
            if isinstance(candidate, int) and candidate > 0:
                return candidate

        return DEFAULT_CONTEXT_WINDOW_TOKENS

    def _resolve_output_reserve(self) -> int:
        configured = self.config.get("output_token_reserve")
        if isinstance(configured, int) and configured > 0:
            return configured
        return DEFAULT_OUTPUT_TOKEN_RESERVE

    def _estimate_instruction_tokens(
        self,
        input_data: Mapping[str, Any],
        task: AgentTask | None,
        *,
        has_upload_passages: bool,
        report_version: str,
    ) -> int:
        prompt_builder = (
            self._build_prompt_v2
            if report_version == REPORT_VERSION_V2
            else self._build_prompt
        )
        # Render with a sentinel space so the <RETRIEVED_SOURCES> wrapper is counted too.
        wrapper_prompt = self._with_brief(
            prompt_builder(
                {
                    **input_data,
                    "found_sources": " ",
                    "has_upload_passages": has_upload_passages,
                },
            ),
            task,
        )
        return estimate_prompt_tokens(wrapper_prompt)

    def _resolve_evidence_budget(
        self,
        input_data: dict[str, Any],
        task: AgentTask | None,
        *,
        has_upload_candidates: bool = False,
        report_version: str = REPORT_VERSION_V1,
    ) -> tuple[int, int, int, int, int | None]:
        """Compute ``(context_window, output_reserve, instruction_tokens, evidence_budget, budget_cap)``."""
        context_window = self._resolve_context_window(task)
        output_reserve = self._resolve_output_reserve()
        instruction_tokens = self._estimate_instruction_tokens(
            input_data,
            task,
            has_upload_passages=has_upload_candidates,
            report_version=report_version,
        )

        ledger = None
        if task is not None:
            ctx = self._invocation_context(task)
            ledger = (
                ctx.ledger
                if ctx is not None
                else task.context.get(BUDGET_LEDGER_CONTEXT_KEY)
            )
        remaining = getattr(ledger, "remaining_tokens", None)
        effective_window = context_window
        budget_cap: int | None = None
        # Leave an exhausted ledger (<= fixed overhead) to BudgetExceededError
        # instead of relabelling it as INSUFFICIENT_EVIDENCE.
        if (
            isinstance(remaining, int)
            and remaining > instruction_tokens + output_reserve
            and remaining < context_window
        ):
            effective_window = remaining
            budget_cap = remaining

        evidence_budget = max(0, effective_window - output_reserve - instruction_tokens)
        return (
            context_window,
            output_reserve,
            instruction_tokens,
            evidence_budget,
            budget_cap,
        )

    def _select_bounded_sources(
        self,
        input_data: dict[str, Any],
        academic_sources: dict[str, Any],
        task: AgentTask | None,
        *,
        upload_texts: Mapping[str, str] | None = None,
        report_version: str | None = None,
    ) -> BoundedSelectionResult:
        sources = academic_sources.get("sources") or []
        has_upload_candidates = any(
            isinstance(src, Mapping) and src.get("retrieved_from") == "library_upload"
            for src in sources
        )
        effective_version = (
            report_version
            if report_version is not None
            else (
                self._resolve_admitted_report_version(task)
                if task is not None
                else REPORT_VERSION_V1
            )
        )
        (
            context_window,
            output_reserve,
            instruction_tokens,
            evidence_budget,
            budget_cap,
        ) = self._resolve_evidence_budget(
            input_data,
            task,
            has_upload_candidates=has_upload_candidates,
            report_version=effective_version,
        )
        max_prompt_sources = int(
            self.config.get("max_prompt_sources", DEFAULT_MAX_PROMPT_SOURCES)
        )
        result = select_bounded_sources(
            sources,
            query=str(input_data.get("query") or ""),
            evidence_budget_tokens=evidence_budget,
            source_evidence=academic_sources.get("source_evidence"),
            max_prompt_sources=max_prompt_sources,
            year_start=input_data.get("year_start"),
            year_end=input_data.get("year_end"),
            context_window_tokens=context_window,
            budget_cap_tokens=budget_cap,
            output_reserve_tokens=output_reserve,
            instruction_tokens=instruction_tokens,
            upload_texts=upload_texts,
            include_passage_tokens=(effective_version == REPORT_VERSION_V2),
        )
        diag = result.diagnostics
        record_literature_selection(
            retrieved_count=diag.retrieved_count,
            eligible_count=diag.eligible_count,
            deduped_count=diag.deduped_count,
            selected_count=diag.selected_count,
            truncated_count=diag.truncated_count,
            omitted_count=diag.omitted_count,
            context_window_tokens=diag.context_window_tokens,
            budget_cap_tokens=diag.budget_cap_tokens,
            output_reserve_tokens=diag.output_reserve_tokens,
            instruction_tokens=diag.instruction_tokens,
            evidence_budget_tokens=diag.evidence_budget_tokens,
            evidence_tokens_used=diag.evidence_tokens_used,
            reason_counts=diag.reason_counts,
        )
        return result

    async def _analyze_literature_with_prompt(
        self,
        input_data: dict[str, Any],
        academic_sources: dict[str, Any],
        task: AgentTask,
        *,
        selection: BoundedSelectionResult | None = None,
        upload_texts: Mapping[str, str] | None = None,
    ) -> tuple[dict[str, Any], RenderedPrompt]:
        """Analyze literature using tracked prompt verification and return the binding."""
        if selection is None:
            selection = self._select_bounded_sources(
                input_data, academic_sources, task, upload_texts=upload_texts
            )
        enhanced_input = input_data.copy()
        enhanced_input["found_sources"] = render_selection_sources(
            selection, upload_texts=upload_texts
        )
        enhanced_input["has_upload_passages"] = any(
            entry.is_upload for entry in selection.prompt_entries
        )

        (
            content,
            _confidence,
            rendered_prompt,
        ) = await self._generate_tracked_with_routing(task, enhanced_input)
        return self._parse_literature_analysis_output(content, rendered_prompt)

    @staticmethod
    def _parse_literature_analysis_output(
        content: str | None,
        rendered_prompt: RenderedPrompt | None,
    ) -> tuple[dict[str, Any], RenderedPrompt]:
        if content is None or rendered_prompt is None:
            raise LiteratureAnalysisError("no_model_output")
        try:
            parsed_response = parse_json_response(content)
        except (ValueError, TypeError) as e:
            raise LiteratureAnalysisError("unparseable_model_output") from e
        result = parsed_response.get("literature_analysis")
        if not isinstance(result, dict):
            raise LiteratureAnalysisError("unparseable_model_output")
        return dict(result), rendered_prompt

    async def _analyze_literature_with_prompt_v2(
        self,
        task: AgentTask,
        *,
        selection: BoundedSelectionResult,
        upload_texts: Mapping[str, str] | None = None,
        source_snapshots: Mapping[str, str] | None = None,
    ) -> tuple[dict[str, Any], RenderedPrompt, tuple[DisplayedPassageBinding, ...]]:
        """Analyze literature under report v2 with passage-level local tokens."""
        rendered_sources, bindings = render_selection_sources_v2(
            selection,
            upload_texts=upload_texts,
            source_snapshots=source_snapshots,
        )
        enhanced_input = task.input_data.copy()
        enhanced_input["found_sources"] = rendered_sources
        enhanced_input["has_upload_passages"] = any(
            entry.is_upload for entry in selection.prompt_entries
        )

        (
            content,
            _confidence,
            rendered_prompt,
        ) = await self._generate_tracked_v2_with_routing(task, enhanced_input)
        analysis, verified_prompt = self._parse_literature_analysis_output(
            content, rendered_prompt
        )
        return analysis, verified_prompt, bindings

    async def _analyze_literature_with_gemini(
        self,
        input_data: dict[str, Any],
        academic_sources: dict[str, Any],
        task: AgentTask,
        *,
        selection: BoundedSelectionResult | None = None,
    ) -> dict[str, Any]:
        """Analyze literature using Gemini with bounded, grounded academic sources."""
        result, _rendered_prompt = await self._analyze_literature_with_prompt(
            input_data, academic_sources, task, selection=selection
        )
        return result

    def _select_sources(self, academic_sources: dict[str, Any]) -> list[dict[str, Any]]:
        """Eligible, deduplicated sources tagged with the ref each is cited by."""
        return select_bounded_sources(
            academic_sources.get("sources") or [],
            query="",
            evidence_budget_tokens=DEFAULT_CONTEXT_WINDOW_TOKENS,
            source_evidence=academic_sources.get("source_evidence"),
        ).eligible_sources

    def _failed_result(
        self,
        task: AgentTask,
        academic_sources: dict[str, Any],
        error_code: str,
        reason: str,
        *,
        selection_diagnostics: dict[str, Any] | None = None,
        full_text: list[dict[str, Any]] | None = None,
        ungrounded_findings: list[dict[str, str]] | None = None,
        finding_sources: list[dict[str, Any]] | None = None,
        sources_cited: list[dict[str, Any]] | None = None,
        is_upload_bearing: bool = False,
    ) -> AgentResult:
        """A failed result that carries what was retrieved and why it stopped."""
        if is_upload_bearing:
            self.log_warning(
                "literature_review_failed",
                error_code=error_code,
                error_type="AgentFailure",
            )
        else:
            self.log_warning(
                "literature_review_failed", error_code=error_code, reason=reason
            )
        retrieved = (
            []
            if error_code == "INSUFFICIENT_EVIDENCE"
            else academic_sources.get("sources", [])
        )
        output: dict[str, Any] = {
            "error": f"{error_code}: {reason}",
            "error_code": error_code,
            "reason": reason,
            "analysis_status": "no_evidence"
            if error_code == "INSUFFICIENT_EVIDENCE"
            else "analysis_failed",
            "data_source": "no_evidence"
            if error_code == "INSUFFICIENT_EVIDENCE"
            else academic_sources.get("data_source"),
            "sources_found": retrieved,
            "total_sources": len(retrieved),
            "key_findings": [],
            "research_gaps": [],
            "methodologies_used": [],
            "source_evidence": academic_sources.get("source_evidence", {}),
        }
        if selection_diagnostics is not None:
            output["selection_diagnostics"] = selection_diagnostics
        if full_text is not None:
            output["full_text"] = full_text
        if ungrounded_findings is not None:
            output["ungrounded_findings"] = ungrounded_findings
        if finding_sources is not None:
            output["finding_sources"] = finding_sources
        if sources_cited is not None:
            output["sources_cited"] = sources_cited
        return AgentResult(
            task_id=task.id,
            status="failed",
            output=output,
            confidence=0.0,
            execution_time=0.0,
            metadata=self.build_execution_metadata(task_type=task.agent_type),
        )

    @staticmethod
    def _plan_arxiv_fetches(
        selection: BoundedSelectionResult, max_fetches: int
    ) -> tuple[dict[int, tuple[str, str | None]], dict[str, dict[str, Any]]]:
        sources_by_ref: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for source in selection.eligible_sources:
            ref = source.get("ref")
            if isinstance(ref, str) and ref:
                sources_by_ref[ref].append(source)

        slot_results: dict[int, tuple[str, str | None]] = {}
        planned: dict[str, dict[str, Any]] = {}
        for idx, entry in enumerate(selection.prompt_entries):
            matches = sources_by_ref.get(entry.ref, [])
            if len(matches) != 1:
                slot_results[idx] = ("failed", None)
                continue
            source = matches[0]
            arxiv_id = _extract_arxiv_id(source.get("url"))
            if arxiv_id is None:
                slot_results[idx] = ("skipped_not_open_access", None)
                continue
            canonical_id = arxiv_id.lower()
            if canonical_id in planned:
                planned[canonical_id]["indices"].append(idx)
            elif len(planned) < max_fetches:
                planned[canonical_id] = {
                    "arxiv_id": arxiv_id,
                    "bibliography": RetrievedSource.from_record(source).bibliography(),
                    "search_evidence_id": entry.evidence_id,
                    "indices": [idx],
                }
            else:
                slot_results[idx] = ("skipped_cap", None)
        return slot_results, planned

    async def _run_planned_fetches(
        self,
        planned: dict[str, dict[str, Any]],
        task: AgentTask,
        slot_results: dict[int, tuple[str, str | None]],
        *,
        snapshots_out: dict[str, str] | None = None,
    ) -> None:
        mcp_integration = self.mcp_integration
        if mcp_integration is None:
            for plan in planned.values():
                for idx in plan["indices"]:
                    slot_results[idx] = ("failed", None)
            return

        call_identity = self._current_or_task_identity(task)

        async def _run_fetch(plan: dict[str, Any]) -> dict[str, Any]:
            result = await mcp_integration.fetch_source(
                f"https://arxiv.org/pdf/{plan['arxiv_id']}",
                source_type=SourceType.ACADEMIC_PAPER,
                identity=call_identity,
                input_trust=TrustClassification.EXTERNAL_UNTRUSTED,
                bibliography=plan["bibliography"],
                search_evidence_id=plan["search_evidence_id"],
            )
            return dict(result)

        tasks = {
            cid: asyncio.create_task(_run_fetch(plan)) for cid, plan in planned.items()
        }
        task_to_id = {t: cid for cid, t in tasks.items()}
        completed, remaining = await self._await_fetch_tasks(set(tasks.values()))
        await self._cancel_pending_fetches(remaining, task_to_id, planned, slot_results)
        self._collect_completed_fetches(
            completed,
            task_to_id,
            planned,
            slot_results,
            snapshots_out=snapshots_out,
        )

    @classmethod
    async def _await_fetch_tasks(
        cls,
        pending_tasks: set[asyncio.Task[dict[str, Any]]],
    ) -> tuple[
        set[asyncio.Task[dict[str, Any]]],
        set[asyncio.Task[dict[str, Any]]],
    ]:
        remaining = set(pending_tasks)
        completed: set[asyncio.Task[dict[str, Any]]] = set()
        fatal: BaseException | None = None
        loop = asyncio.get_running_loop()
        deadline = loop.time() + _FULL_TEXT_FETCH_TIMEOUT_SECONDS
        try:
            while remaining:
                time_left = deadline - loop.time()
                if time_left <= 0:
                    break
                done, remaining = await asyncio.wait(
                    remaining,
                    timeout=time_left,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if not done:
                    break
                completed.update(done)
                fatal = cls._first_fatal_fetch_error(done)
                if fatal is not None:
                    break
        except asyncio.CancelledError:
            await cls._cancel_and_join_tasks(remaining)
            raise

        if fatal is not None:
            await cls._cancel_and_join_tasks(remaining)
            raise fatal
        return completed, remaining

    @staticmethod
    def _cancel_pending_fetch_tasks(
        tasks: set[asyncio.Task[dict[str, Any]]],
    ) -> set[asyncio.Task[dict[str, Any]]]:
        pending: set[asyncio.Task[dict[str, Any]]] = set()
        for task in tasks:
            if task.done():
                _consume_task_exception(task)
            else:
                task.cancel()
                pending.add(task)
        return pending

    @staticmethod
    def _quarantine_pending_fetch_tasks(
        pending: set[asyncio.Task[dict[str, Any]]],
    ) -> None:
        logger.warning(
            "full_text_fetch_cleanup_timed_out",
            pending_count=len(pending),
            cleanup_timeout_seconds=_FULL_TEXT_FETCH_CLEANUP_TIMEOUT_SECONDS,
        )
        for task in pending:
            if task.done():
                _consume_task_exception(task)
            else:
                _BACKGROUND_FETCH_CLEANUP_TASKS.add(task)
                task.add_done_callback(_release_background_fetch_task)

    @classmethod
    async def _cancel_and_join_tasks(
        cls,
        tasks: set[asyncio.Task[dict[str, Any]]],
    ) -> None:
        pending = cls._cancel_pending_fetch_tasks(tasks)
        if not pending:
            return

        loop = asyncio.get_running_loop()
        cleanup_deadline = loop.time() + _FULL_TEXT_FETCH_CLEANUP_TIMEOUT_SECONDS
        caught_cancel: asyncio.CancelledError | None = None
        while pending:
            time_left = cleanup_deadline - loop.time()
            if time_left <= 0:
                break
            try:
                done, pending = await asyncio.wait(pending, timeout=time_left)
            except asyncio.CancelledError as exc:
                caught_cancel = exc
                continue
            for task in done:
                _consume_task_exception(task)
            if not done:
                break

        if pending:
            cls._quarantine_pending_fetch_tasks(pending)
        if caught_cancel is not None:
            raise caught_cancel

    @staticmethod
    def _first_fatal_fetch_error(
        done: set[asyncio.Task[dict[str, Any]]],
    ) -> BaseException | None:
        fatal: BaseException | None = None
        for t in done:
            if t.cancelled():
                if fatal is None:
                    fatal = asyncio.CancelledError()
                continue
            exc = t.exception()
            if fatal is None and isinstance(
                exc, (BudgetExceededError, asyncio.CancelledError)
            ):
                fatal = exc
        return fatal

    @classmethod
    async def _cancel_pending_fetches(
        cls,
        pending: set[asyncio.Task[dict[str, Any]]],
        task_to_id: dict[asyncio.Task[dict[str, Any]], str],
        planned: dict[str, dict[str, Any]],
        slot_results: dict[int, tuple[str, str | None]],
    ) -> None:
        if not pending:
            return
        await cls._cancel_and_join_tasks(pending)
        for t in pending:
            for idx in planned[task_to_id[t]]["indices"]:
                slot_results[idx] = ("failed", None)

    @staticmethod
    def _collect_completed_fetches(
        done: set[asyncio.Task[dict[str, Any]]],
        task_to_id: dict[asyncio.Task[dict[str, Any]], str],
        planned: dict[str, dict[str, Any]],
        slot_results: dict[int, tuple[str, str | None]],
        *,
        snapshots_out: dict[str, str] | None = None,
    ) -> None:
        for t in done:
            raw_result = None if t.exception() is not None else t.result()
            outcome_pair = (
                ("failed", None)
                if raw_result is None
                else _classify_fetch_result(raw_result)
            )
            if (
                snapshots_out is not None
                and raw_result is not None
                and outcome_pair[0] == "acquired"
                and outcome_pair[1] is not None
            ):
                explicit = raw_result.get("snapshot_artifact_id")
                snap = (
                    explicit.strip()
                    if isinstance(explicit, str) and explicit.strip()
                    else snapshot_artifact_id_for_evidence(
                        outcome_pair[1], artifact_prefix="fulltext-"
                    )
                )
                if snap is not None:
                    snapshots_out[outcome_pair[1]] = snap
            for idx in planned[task_to_id[t]]["indices"]:
                slot_results[idx] = outcome_pair

    async def _fetch_full_text_sources(
        self,
        selection: BoundedSelectionResult,
        task: AgentTask,
        *,
        snapshots_out: dict[str, str] | None = None,
    ) -> list[dict[str, Any]]:
        """Fetch arXiv PDF full text for selected prompt entries without feeding it to the model."""
        slot_results, planned = self._plan_arxiv_fetches(
            selection, settings.SOURCE_FETCH_MAX_PER_RUN
        )
        if planned:
            await self._run_planned_fetches(
                planned, task, slot_results, snapshots_out=snapshots_out
            )

        full_text: list[dict[str, Any]] = []
        for idx, entry in enumerate(selection.prompt_entries):
            status, evidence_id = slot_results[idx]
            record: dict[str, Any] = {
                "ref": entry.ref,
                "search_evidence_id": entry.evidence_id,
                "status": status,
            }
            if status == "acquired" and evidence_id is not None:
                record["evidence_id"] = evidence_id
            full_text.append(record)
        return full_text

    @staticmethod
    def _classify_doi_confirmation(
        source: dict[str, Any],
        canon_doi: str,
        lookup: Any,
    ) -> tuple[str, str | None]:
        if not isinstance(lookup, dict):
            return "failed", None
        if not lookup.get("resolved"):
            reason = lookup.get("reason")
            status = reason if reason in ("not_found", "skipped_cap") else "failed"
            return status, None
        raw_eid = lookup.get("evidence_id")
        evidence_id = raw_eid if isinstance(raw_eid, str) and raw_eid else None
        record = lookup.get("record")
        if not isinstance(record, dict):
            return "failed", evidence_id
        doi_ok, matched_key = crossref_record_matches_doi(record, canon_doi)
        if not doi_ok:
            return "doi_mismatch", evidence_id
        status = (
            "confirmed"
            if crossref_record_matches_title(
                record, source.get("title"), matched_key=matched_key
            )
            else "title_mismatch"
        )
        return status, evidence_id

    @staticmethod
    def _order_cited_sources(validated: ValidatedFindings) -> list[dict[str, Any]]:
        cite_counts: dict[str, int] = defaultdict(int)
        for finding in validated.finding_sources:
            for ref in finding.get("refs", ()):
                if isinstance(ref, str) and (norm := render_prompt_ref(ref)):
                    cite_counts[norm] += 1
        ordered = sorted(
            enumerate(validated.sources_cited),
            key=lambda item: (
                -cite_counts.get(
                    render_prompt_ref(item[1].get("ref", ""))
                    if isinstance(item[1].get("ref"), str)
                    else "",
                    0,
                ),
                item[0],
            ),
        )
        return [source for _, source in ordered]

    async def _confirm_single_cited_source(
        self,
        source: dict[str, Any],
        call_identity: ToolCallIdentity,
        lookup_cache: dict[str, dict[str, Any]],
    ) -> dict[str, Any]:
        raw_doi = RetrievedSource.from_record(source).doi
        if not raw_doi:
            return {
                "ref": source.get("ref"),
                "doi": None,
                "status": "no_doi",
                "evidence_id": None,
            }
        canon_doi = normalize_doi(raw_doi)
        resolve_doi = getattr(self.mcp_integration, "resolve_doi", None)
        if canon_doi is None or not callable(resolve_doi):
            return {
                "ref": source.get("ref"),
                "doi": canon_doi,
                "status": "failed",
                "evidence_id": None,
            }

        if canon_doi in lookup_cache:
            lookup: Any = lookup_cache[canon_doi]
        else:
            try:
                lookup = await resolve_doi(canon_doi, identity=call_identity)
            except (BudgetExceededError, asyncio.CancelledError):
                raise
            except _DOI_LOOKUP_ERRORS as error:
                self.log_warning(
                    f"DOI confirmation failed for {canon_doi}: {type(error).__name__}"
                )
                return {
                    "ref": source.get("ref"),
                    "doi": canon_doi,
                    "status": "failed",
                    "evidence_id": None,
                }
            if isinstance(lookup, dict) and (
                lookup.get("resolved") or lookup.get("reason") == "not_found"
            ):
                lookup_cache[canon_doi] = lookup

        status, evidence_id = self._classify_doi_confirmation(source, canon_doi, lookup)
        return {
            "ref": source.get("ref"),
            "doi": canon_doi,
            "status": status,
            "evidence_id": evidence_id,
        }

    async def _confirm_cited_source_dois(
        self, validated: ValidatedFindings, task: AgentTask
    ) -> list[dict[str, Any]]:
        """Resolve DOIs of cited sources (most-cited first) via MCPIntegration.resolve_doi."""
        if not validated.sources_cited:
            return []
        call_identity = _CURRENT_CALL_IDENTITY.get() or self._resolve_call_identity(
            task
        )
        lookup_cache: dict[str, dict[str, Any]] = {}
        return [
            await self._confirm_single_cited_source(source, call_identity, lookup_cache)
            for source in self._order_cited_sources(validated)
        ]

    @staticmethod
    def _choose_passage_window_chars(
        body_chars: int,
        base_overhead: int,
        per_passage_overhead: int,
        k: int,
    ) -> int | None:
        for count in range(k, 1, -1):
            avail = body_chars - base_overhead - count * per_passage_overhead
            if avail >= count * _MIN_MULTI_PASSAGE_SLOT_CHARS:
                per_slot = avail // count
                return min(
                    DEFAULT_WINDOW_CHARS,
                    max(per_slot, min(_MIN_SENTENCE_WINDOW_CHARS, avail)),
                )
        single_avail = body_chars - base_overhead - per_passage_overhead
        if single_avail >= _MIN_SINGLE_PASSAGE_CHARS:
            return min(DEFAULT_WINDOW_CHARS, single_avail)
        return None

    @staticmethod
    def _fit_passages_to_block(
        *,
        entry: PromptSourceEntry,
        source: dict[str, Any],
        fulltext_evidence_id: str,
        selected: list[SelectedPassage],
        budget: _FullTextEntryBudget,
        include_passage_tokens: bool = False,
    ) -> tuple[list[SelectedPassage], str]:
        chosen = list(selected)

        def _render(items: list[SelectedPassage]) -> str:
            tokens = (
                tuple(f"P{99 + i}" for i in range(len(items)))
                if include_passage_tokens
                else None
            )
            return render_fulltext_source_block(
                index=entry.index,
                source=source,
                ref=entry.ref,
                fulltext_evidence_id=fulltext_evidence_id,
                passages=items,
                passage_tokens=tokens,
            )

        rendered = _render(chosen)
        while chosen and (
            len(rendered) > budget.max_block_chars
            or estimate_prompt_tokens(rendered) > entry.tokens_used
            or estimate_dense_tokens(rendered) > budget.max_dense_tokens
        ):
            if len(chosen) == 1:
                return [], rendered
            drop_idx = min(
                range(len(chosen)),
                key=lambda i: (chosen[i].score, -i),
            )
            chosen.pop(drop_idx)
            rendered = _render(chosen)
        return chosen, rendered

    @staticmethod
    def _compute_tightened_window_chars(
        *,
        window_max_chars: int,
        budget: _FullTextEntryBudget,
        rendered: str,
        windows: list[Any],
    ) -> int | None:
        candidates: list[int] = []
        if rendered:
            if len(rendered) > budget.max_block_chars:
                candidates.append(
                    window_max_chars - (len(rendered) - budget.max_block_chars) - 16
                )
            rendered_dense = estimate_dense_tokens(rendered)
            if rendered_dense > budget.max_dense_tokens:
                rendered_passage_dense = max(
                    1, rendered_dense - budget.fixed_dense_tokens
                )
                candidates.append(
                    int(
                        window_max_chars
                        * (budget.avail_passage_dense / rendered_passage_dense)
                    )
                    - 16
                )
        elif windows:
            # Every initial window exceeded avail_passage_dense before rendering.
            min_window_dense = min(estimate_dense_tokens(win.text) for win in windows)
            if min_window_dense > budget.avail_passage_dense:
                candidates.append(
                    int(
                        window_max_chars
                        * (budget.avail_passage_dense / min_window_dense)
                    )
                    - 16
                )
        if not candidates:
            return None
        tight_chars = max(_MIN_SINGLE_PASSAGE_CHARS, min(candidates))
        return tight_chars if tight_chars < window_max_chars else None

    async def _read_windows_safely(
        self,
        *,
        fulltext_evidence_id: str,
        max_chars: int,
        ctx: _FullTextRenderContext,
    ) -> list[Any]:
        try:
            windows: list[Any] = await ctx.reader(
                fulltext_evidence_id,
                identity=ctx.call_identity,
                max_chars=max_chars,
                overlap_chars=0,
            )
        except _PASSAGE_READ_ERRORS as error:
            self.log_warning(
                "fulltext_passage_read_failed",
                evidence_id=fulltext_evidence_id,
                error=type(error).__name__,
            )
            return []
        return windows

    async def _rerender_fulltext_entry(
        self,
        *,
        entry: PromptSourceEntry,
        source: dict[str, Any],
        fulltext_evidence_id: str,
        ctx: _FullTextRenderContext,
        include_passage_tokens: bool = False,
    ) -> PromptSourceEntry | None:
        header_lines = _source_block_header_lines(
            index=entry.index, source=source, ref=entry.ref
        )
        skeleton = "\n".join([*header_lines, "</SOURCE>"])
        max_block_chars = len(entry.rendered_block)
        ev_prefix = (
            f"\nEvidence: {_escape_single_line(fulltext_evidence_id)} @ bytes:: "
        )

        base_dense_tokens = estimate_dense_tokens(entry.rendered_block)
        skeleton_dense_tokens = estimate_dense_tokens(skeleton)
        base_body_dense = max(0, base_dense_tokens - skeleton_dense_tokens)
        avail_body_dense = max(
            1, int(base_body_dense * _FULLTEXT_BODY_TOKEN_SAFETY_FACTOR)
        )
        max_dense_tokens = skeleton_dense_tokens + avail_body_dense
        ev_prefix_dense = estimate_dense_tokens(ev_prefix)
        avail_passage_dense = avail_body_dense - ev_prefix_dense
        if avail_passage_dense <= 0:
            return None

        # Size adaptive windows from the reduced dense-token body budget.
        body_chars = min(
            max_block_chars - len(skeleton),
            len(ev_prefix) + int(avail_passage_dense * _PASSAGE_CHARS_PER_DENSE_TOKEN),
        )
        window_max_chars = self._choose_passage_window_chars(
            body_chars,
            len(ev_prefix),
            _PER_PASSAGE_LOCATOR_OVERHEAD_CHARS,
            DEFAULT_TOP_K_PASSAGES,
        )
        if window_max_chars is None:
            return None

        windows = await self._read_windows_safely(
            fulltext_evidence_id=fulltext_evidence_id,
            max_chars=window_max_chars,
            ctx=ctx,
        )
        if not windows:
            return None

        selected = select_passages(
            ctx.query,
            windows,
            k=DEFAULT_TOP_K_PASSAGES,
            token_budget=avail_passage_dense,
            per_passage_overhead_tokens=0,
            token_counter=estimate_dense_tokens,
        )
        budget = _FullTextEntryBudget(
            max_block_chars=max_block_chars,
            max_dense_tokens=max_dense_tokens,
            fixed_dense_tokens=skeleton_dense_tokens + ev_prefix_dense,
            avail_passage_dense=avail_passage_dense,
        )
        chosen: list[SelectedPassage] = []
        rendered = ""
        if selected:
            chosen, rendered = self._fit_passages_to_block(
                entry=entry,
                source=source,
                fulltext_evidence_id=fulltext_evidence_id,
                selected=selected,
                budget=budget,
                include_passage_tokens=include_passage_tokens,
            )
        if not chosen:
            tight_chars = self._compute_tightened_window_chars(
                window_max_chars=window_max_chars,
                budget=budget,
                rendered=rendered,
                windows=windows,
            )
            if tight_chars is not None:
                tight_windows = await self._read_windows_safely(
                    fulltext_evidence_id=fulltext_evidence_id,
                    max_chars=tight_chars,
                    ctx=ctx,
                )
                tight_selected = select_passages(
                    ctx.query,
                    tight_windows,
                    k=1,
                    token_budget=avail_passage_dense,
                    per_passage_overhead_tokens=0,
                    token_counter=estimate_dense_tokens,
                )
                if tight_selected:
                    chosen, rendered = self._fit_passages_to_block(
                        entry=entry,
                        source=source,
                        fulltext_evidence_id=fulltext_evidence_id,
                        selected=tight_selected,
                        budget=budget,
                        include_passage_tokens=include_passage_tokens,
                    )
        if not chosen:
            return None

        return replace(
            entry,
            rendered_block=rendered,
            tokens_used=estimate_prompt_tokens(rendered),
            fulltext_evidence_id=fulltext_evidence_id,
            passages=tuple(chosen),
        )

    async def _apply_full_text_passages(
        self,
        selection: BoundedSelectionResult,
        full_text: list[dict[str, Any]],
        query: str,
        task: AgentTask,
        *,
        upload_texts: Mapping[str, str] | None = None,
    ) -> BoundedSelectionResult:
        """Replace acquired full-text entries with lexically selected passages."""
        report_version = self._resolve_admitted_report_version(task)
        reader = getattr(self.mcp_integration, "read_evidence_passages", None)
        if not (
            isinstance(self.mcp_integration, MCPIntegration)
            or inspect.iscoroutinefunction(reader)
        ):
            return selection

        acquired_by_idx = {
            idx: str(rec["evidence_id"])
            for idx, rec in enumerate(full_text)
            if rec.get("status") == "acquired"
            and isinstance(rec.get("evidence_id"), str)
            and rec["evidence_id"]
        }
        if not acquired_by_idx:
            return selection

        source_by_ref = {
            str(src["ref"]): src
            for src in selection.eligible_sources
            if isinstance(src.get("ref"), str)
        }
        render_ctx = _FullTextRenderContext(
            query=query,
            reader=reader,
            call_identity=self._current_or_task_identity(task),
        )

        updated_entries: list[PromptSourceEntry] = []
        replaced_by_rank: dict[int, PromptSourceEntry] = {}
        fulltext_sources = 0
        passages_shown = 0

        for idx, entry in enumerate(selection.prompt_entries):
            ft_evidence_id = acquired_by_idx.get(idx)
            source = source_by_ref.get(entry.ref)
            if ft_evidence_id is None or source is None:
                updated_entries.append(entry)
                continue
            rerendered = await self._rerender_fulltext_entry(
                entry=entry,
                source=source,
                fulltext_evidence_id=ft_evidence_id,
                ctx=render_ctx,
                include_passage_tokens=(report_version == REPORT_VERSION_V2),
            )
            if rerendered is None:
                updated_entries.append(entry)
                continue
            updated_entries.append(rerendered)
            replaced_by_rank[rerendered.relevance_rank] = rerendered
            fulltext_sources += 1
            passages_shown += len(rerendered.passages)

        if fulltext_sources == 0:
            return selection

        has_upload = any(entry.is_upload for entry in updated_entries)
        rendered_sources = (
            "" if has_upload else "\n\n".join(e.rendered_block for e in updated_entries)
        )
        candidate_selection = BoundedSelectionResult(
            eligible_sources=selection.eligible_sources,
            prompt_entries=updated_entries,
            rendered_sources=rendered_sources,
            diagnostics=selection.diagnostics,
        )
        evidence_tokens_used = self._estimate_selection_evidence_tokens(
            candidate_selection,
            upload_texts=upload_texts,
            report_version=report_version,
        )

        updated_source_diags: list[dict[str, Any]] = []
        for diag_entry in selection.diagnostics.sources:
            rep = replaced_by_rank.get(int(diag_entry["relevance_rank"]))
            if rep is None:
                updated_source_diags.append(dict(diag_entry))
            else:
                passage_byte_counts = [
                    len(p.text.encode("utf-8")) for p in rep.passages
                ]
                passage_records = [
                    {
                        "locator": p.locator,
                        "passage_sha256": p.passage_sha256,
                        "excerpt_bytes": byte_count,
                        "page": p.page,
                    }
                    for p, byte_count in zip(
                        rep.passages, passage_byte_counts, strict=True
                    )
                ]
                updated_source_diags.append(
                    {
                        **diag_entry,
                        "fulltext_evidence_id": rep.fulltext_evidence_id,
                        "fulltext_excerpt_bytes": sum(passage_byte_counts),
                        "passages": passage_records,
                    }
                )

        updated_diagnostics = replace(
            selection.diagnostics,
            evidence_tokens_used=evidence_tokens_used,
            prompt_tokens_estimated=(
                selection.diagnostics.instruction_tokens + evidence_tokens_used
            ),
            fulltext_sources=fulltext_sources,
            passages_shown=passages_shown,
            sources=tuple(updated_source_diags),
        )
        return BoundedSelectionResult(
            eligible_sources=selection.eligible_sources,
            prompt_entries=updated_entries,
            rendered_sources=rendered_sources,
            diagnostics=updated_diagnostics,
        )

    async def _format_source_citations(
        self,
        academic_sources: dict[str, Any],
        task: AgentTask | None = None,
        *,
        prompt: RenderedPrompt | None = None,
    ) -> dict[str, Any]:
        """
        Format citations using MCP citation tool.

        Args:
            academic_sources: Academic search results

        Returns:
            Formatted citations
        """
        if not self.mcp_integration:
            return {"success": False, "citations": []}

        sources = [
            s
            for s in academic_sources.get("sources", [])
            if s.get("retrieved_from") != "library_upload"
        ]
        if not sources:
            return {"success": True, "citations": []}

        citation_sources = []
        for source in sources:
            citation_source = {
                "title": source.get("title", "Unknown Title"),
                "authors": source.get("authors", ["Unknown Author"]),
                "year": source.get("year", "n.d."),
                "journal": source.get("journal", ""),
                "doi": source.get("doi", ""),
            }
            citation_sources.append(citation_source)

        result = await self.mcp_integration.format_citations(
            sources=citation_sources,
            style="APA",
            identity=self._current_or_task_identity(task),
            prompt=prompt,
        )
        self.log_info(f"Formatted {len(citation_sources)} citations")
        return dict(result)

    def _determine_databases(self, domains: list[str]) -> list[str]:
        """
        Determine which databases to search based on domains.

        Args:
            domains: Research domains

        Returns:
            List of database names
        """
        databases = ["arxiv"]  # Default

        domain_mapping = {
            "medicine": ["pubmed"],
            "health": ["pubmed"],
            "biology": ["pubmed"],
            "ai": ["arxiv"],
            "computer science": ["arxiv"],
            "physics": ["arxiv"],
            "engineering": ["arxiv"],
            "general": ["arxiv", "pubmed"],
        }

        for domain in domains:
            domain_lower = domain.lower()
            if domain_lower == "research":
                databases.extend(["arxiv", "semantic_scholar", "pubmed"])
            for key, dbs in domain_mapping.items():
                if key in domain_lower:
                    databases.extend(dbs)

        # Preserve insertion order while deduplicating so boundary inputs stay deterministic.
        return list(dict.fromkeys(databases))

    def _prepare_sources_for_analysis(
        self,
        sources: list[dict[str, Any]],
        *,
        query: str = "",
        evidence_budget_tokens: int = DEFAULT_CONTEXT_WINDOW_TOKENS,
    ) -> str:
        """Render bounded, escaped source blocks with digests and byte locators."""
        if not sources:
            return "No sources found."
        return select_bounded_sources(
            sources,
            query=query,
            evidence_budget_tokens=evidence_budget_tokens,
        ).rendered_sources

    def _get_mcp_status(self) -> dict[str, Any]:
        """Get MCP integration status."""
        if not self.mcp_integration:
            return {"enabled": False, "status": "not_configured"}

        return {
            "enabled": True,
            "status": "configured",
            "fallback_enabled": getattr(self.mcp_integration, "enable_fallback", False),
        }
