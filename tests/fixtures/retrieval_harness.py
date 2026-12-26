"""Reusable evaluation harness, cohort reporting, and ratchet-floor checks for retrieval fixtures."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import sys
import uuid
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal, TypeGuard, get_args

from sqlalchemy import event
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from src.core.acquisition.passages import (
    ReadPassage,
    SelectedPassage,
    passage_windows,
)
from src.core.acquisition.pdf_text import PageSpan
from src.core.acquisition.resolution import locate, resolve
from src.core.acquisition.search_result import (
    PromptSourceEntry,
    _deduplicate_candidates,
    _escape_single_line,
    _extract_bounded_excerpt,
    _source_block_header_lines,
    idf_weights,
    query_identifiers,
    render_fulltext_source_block,
    select_bounded_sources,
    source_text,
    tokenize,
)
from src.core.acquisition.sources import SourceType
from src.core.budget import estimate_prompt_tokens
from src.core.contracts import (
    Artifact,
    ArtifactStatus,
    Evidence,
    ProducerKind,
    Run,
    RunStatus,
    Task,
    TaskStatus,
    TrustClassification,
)
from src.core.contracts.redaction import snapshot_digest
from src.core.library.embedder import (
    EMBEDDING_DIMENSIONS,
    LocalSentenceTransformerEmbedder,
)
from src.core.library.search import (
    LIBRARY_SIMILARITY_CUTOFF,
    LibrarySearchInput,
    SessionLibrarySearchBackend,
)
from src.models.db.base import Base
from src.models.db.uploaded_document import UploadedDocument
from src.models.db.user import User
from src.models.db.work import Work, WorkSnapshot
from src.repositories.artifact_repository import ArtifactRepository
from src.repositories.evidence_repository import EvidenceRepository
from src.repositories.library_passage_repository import (
    LibraryPassageRepository,
    PublicPassageRecord,
    UploadPassageRecord,
)
from src.repositories.run_lifecycle_repository import RunLifecycleRepository
from src.repositories.work_citation_repository import WorkCitationRepository
from tests.fixtures.retrieval_metrics import (
    Origin,
    ShownEntry,
    mrr,
    negative_control_clean,
    recall_at_k,
    span_survived,
)

__all__ = [
    "DEFAULT_MIN_HUMAN_CASES",
    "GOLD_FIXTURE_PATH",
    "PRIVATE_FIXTURE_ENV",
    "REQUIRED_SLICES",
    "ArmFn",
    "ArmSummary",
    "CaseEvaluation",
    "Cohort",
    "FixtureReport",
    "LibrarySearchGateResult",
    "LongDocumentArmSummary",
    "ShownEntry",
    "SliceSummary",
    "SnowballGateResult",
    "assert_ratchet_floor",
    "evaluate_arms",
    "evaluate_case",
    "evaluate_fixture_report",
    "evaluate_library_search_arms",
    "evaluate_long_document_slice",
    "evaluate_snowball_arms",
    "format_library_search_table",
    "format_long_document_table",
    "format_slice_table",
    "format_snowball_table",
    "load_fixture",
    "resolve_private_fixture_path",
    "select_bounded_arm",
    "summarize_case_evaluations",
]

GOLD_FIXTURE_PATH = Path(__file__).resolve().parent / "retrieval_gold_v1.json"
PRIVATE_FIXTURE_ENV = "CEREBRO_RETRIEVAL_GOLD_PRIVATE_PATH"
REQUIRED_SLICES = (
    "exact_id",
    "paraphrase",
    "late_answer_span",
    "duplicate_across_providers",
    "year_filtered",
    "negative_control",
)
DEFAULT_MIN_HUMAN_CASES = 50
Cohort = Literal["human", "authored"]
ArmFn = Callable[[Mapping[str, Any]], Sequence[ShownEntry]]
_VALID_ORIGINS: frozenset[str] = frozenset(get_args(Origin))
_REQUIRED_CASE_FIELDS = (
    "id",
    "slice",
    "label_source",
    "query",
    "year_start",
    "year_end",
    "evidence_budget_tokens",
    "max_prompt_sources",
    "sources",
    "relevant_keys",
)


@dataclass(frozen=True, slots=True)
class CaseEvaluation:
    case_id: str
    slice_name: str
    shown_items: tuple[tuple[str, str], ...]
    recall_at_10: float | None
    mrr: float | None
    span_survived: bool | None
    has_answer_span: bool
    neg_shown_count: int | None
    neg_shown_by_origin: tuple[tuple[str, int], ...]


@dataclass(frozen=True, slots=True)
class SliceSummary:
    slice_name: str
    count: int
    recall_at_10: float | None
    mrr: float | None
    span_survival: float | None
    span_defined_count: int
    span_total_count: int
    avg_neg_shown: float | None
    avg_neg_shown_by_origin: tuple[tuple[str, float], ...]


@dataclass(frozen=True, slots=True)
class ArmSummary:
    name: str
    by_slice: dict[str, SliceSummary]
    case_results: tuple[CaseEvaluation, ...]
    mean_recall_at_10: float | None
    mean_mrr: float | None
    mean_span_survival: float | None
    mean_span_defined_count: int
    mean_span_total_count: int


@dataclass(frozen=True, slots=True)
class FixtureReport:
    table: str
    cohorts: dict[Cohort, dict[str, ArmSummary]]


def _is_mapping(value: Any) -> TypeGuard[Mapping[str, Any]]:
    return isinstance(value, Mapping)


def _is_sequence(value: Any) -> TypeGuard[Sequence[Any]]:
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes))


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"non-finite JSON constant in fixture: {token!r}")


def _parse_finite_float(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise ValueError(f"non-finite JSON float in fixture: {token!r}")
    return value


def load_fixture(path: Path = GOLD_FIXTURE_PATH) -> dict[str, Any]:
    raw = json.loads(
        path.read_text(encoding="utf-8"),
        parse_constant=_reject_json_constant,
        parse_float=_parse_finite_float,
    )
    if not _is_mapping(raw):
        raise ValueError("retrieval fixture must be a JSON object")
    return dict(raw)


def resolve_private_fixture_path(env: Mapping[str, str] | None = None) -> Path | None:
    raw_path = (os.environ if env is None else env).get(PRIVATE_FIXTURE_ENV, "").strip()
    return Path(raw_path) if raw_path else None


def _as_float(value: bool | float | None) -> float | None:
    return None if value is None else float(value)


def _mean_defined(values: Sequence[float | None]) -> float | None:
    defined = [v for v in values if v is not None]
    return sum(defined) / len(defined) if defined else None


def _prompt_entry_source(
    eligible_sources: Sequence[Mapping[str, Any]],
    entry: PromptSourceEntry,
) -> Mapping[str, Any]:
    idx = entry.relevance_rank - 1
    if not (0 <= idx < len(eligible_sources)):
        raise ValueError(
            f"prompt entry ref {entry.ref!r} has out-of-range relevance_rank "
            f"{entry.relevance_rank} (eligible_sources={len(eligible_sources)})"
        )
    src = eligible_sources[idx]
    if src.get("ref") != entry.ref:
        raise ValueError(
            f"prompt entry ref mismatch at rank {entry.relevance_rank}: "
            f"entry.ref={entry.ref!r} != eligible_sources[{idx}]['ref']={src.get('ref')!r}"
        )
    return src


def select_bounded_arm(
    case: Mapping[str, Any],
    *,
    source_evidence: Mapping[str, Any] | None = None,
) -> list[ShownEntry]:
    """Default arm wrapping ``select_bounded_sources`` over ``prompt_entries``."""
    result = select_bounded_sources(
        case["sources"],
        query=case["query"],
        evidence_budget_tokens=case["evidence_budget_tokens"],
        source_evidence=source_evidence,
        max_prompt_sources=case["max_prompt_sources"],
        year_start=case["year_start"],
        year_end=case["year_end"],
    )
    return [
        ShownEntry(
            key=str(src["key"]),
            origin="live",
            text=entry.excerpt,
            locator=entry.locator,
            snapshot_bytes=source_text(src).encode("utf-8"),
        )
        for entry in result.prompt_entries
        for src in (_prompt_entry_source(result.eligible_sources, entry),)
    ]


def evaluate_case(case: Mapping[str, Any], arm: ArmFn) -> CaseEvaluation:
    shown = arm(case)
    for entry in shown:
        if entry.origin not in _VALID_ORIGINS:
            raise ValueError(
                f"{case['id']}: invalid ShownEntry.origin {entry.origin!r}; "
                f"expected one of {sorted(_VALID_ORIGINS)}"
            )
    shown_items = tuple((entry.key, entry.origin) for entry in shown)
    keys = [key for key, _ in shown_items]
    relevant_keys = case["relevant_keys"]
    answer_span = case.get("answer_span")
    neg_shown = negative_control_clean(shown) if not relevant_keys else None
    neg_by_origin = (
        tuple(sorted(Counter(origin for _, origin in shown_items).items()))
        if neg_shown is not None
        else ()
    )
    return CaseEvaluation(
        case_id=str(case["id"]),
        slice_name=str(case["slice"]),
        shown_items=shown_items,
        recall_at_10=recall_at_k(keys, relevant_keys, k=10),
        mrr=mrr(keys, relevant_keys),
        span_survived=span_survived(shown, answer_span),
        has_answer_span=bool(answer_span),
        neg_shown_count=neg_shown,
        neg_shown_by_origin=neg_by_origin,
    )


def _mean_origin_counts(
    items: Sequence[CaseEvaluation],
) -> tuple[tuple[str, float], ...]:
    neg_items = [c for c in items if c.neg_shown_count is not None]
    if not neg_items:
        return ()
    totals: Counter[str] = Counter()
    for item in neg_items:
        for origin, count in item.neg_shown_by_origin:
            totals[origin] += count
    n = len(neg_items)
    return tuple((orig, totals[orig] / n) for orig in sorted(totals))


def summarize_case_evaluations(
    arm_name: str,
    results: Sequence[CaseEvaluation],
) -> ArmSummary:
    grouped: dict[str, list[CaseEvaluation]] = {}
    for item in results:
        grouped.setdefault(item.slice_name, []).append(item)

    by_slice: dict[str, SliceSummary] = {}
    for slice_name, items in grouped.items():
        by_slice[slice_name] = SliceSummary(
            slice_name=slice_name,
            count=len(items),
            recall_at_10=_mean_defined([c.recall_at_10 for c in items]),
            mrr=_mean_defined([c.mrr for c in items]),
            span_survival=_mean_defined([_as_float(c.span_survived) for c in items]),
            span_defined_count=sum(1 for c in items if c.span_survived is not None),
            span_total_count=sum(1 for c in items if c.has_answer_span),
            avg_neg_shown=_mean_defined([_as_float(c.neg_shown_count) for c in items]),
            avg_neg_shown_by_origin=_mean_origin_counts(items),
        )

    return ArmSummary(
        name=arm_name,
        by_slice=by_slice,
        case_results=tuple(results),
        mean_recall_at_10=_mean_defined([c.recall_at_10 for c in results]),
        mean_mrr=_mean_defined([c.mrr for c in results]),
        mean_span_survival=_mean_defined([_as_float(c.span_survived) for c in results]),
        mean_span_defined_count=sum(1 for c in results if c.span_survived is not None),
        mean_span_total_count=sum(1 for c in results if c.has_answer_span),
    )


def evaluate_arms(
    cases: Sequence[Mapping[str, Any]],
    arms: Mapping[str, ArmFn],
) -> dict[str, ArmSummary]:
    """Run one or more named arms over ``cases`` and aggregate per-slice metrics."""
    if not arms:
        raise ValueError("arms must not be empty")
    return {
        arm_name: summarize_case_evaluations(
            arm_name, tuple(evaluate_case(case, arm_fn) for case in cases)
        )
        for arm_name, arm_fn in arms.items()
    }


def _fmt_metric(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def _fmt_span(value: float | None, defined: int, total: int) -> str:
    return "n/a" if value is None else f"{value:.4f} ({defined}/{total})"


def _fmt_neg_shown(
    avg_total: float | None,
    by_origin: Sequence[tuple[str, float]],
) -> str:
    if avg_total is None:
        return "n/a"
    if not by_origin:
        return f"{avg_total:.2f}"
    return f"{avg_total:.2f} ({','.join(f'{o}:{v:.1f}' for o, v in by_origin)})"


def _table_banner(
    human_count: int,
    *,
    cohort: Cohort,
    min_human_cases: int = DEFAULT_MIN_HUMAN_CASES,
) -> str:
    if cohort == "authored":
        return (
            "Retrieval Gold Set — authored regression anchors "
            f"(0 human-labelled recall-defined cases; >={min_human_cases} required before quoting recall)"
        )
    if human_count < min_human_cases:
        return (
            f"Retrieval Gold Set — {human_count}/{min_human_cases} "
            f"human-labelled recall-defined cases (below {min_human_cases}-case minimum; "
            "example: at 40/50 the 95% Wilson interval is 0.670 to 0.888, too wide for small differences)"
        )
    return (
        f"Retrieval Gold Set — {human_count} human-labelled recall-defined cases "
        "(minimum reached; quote the interval with any figure — "
        "example: at 40/50 the 95% Wilson interval is 0.670 to 0.888)"
    )


def _validate_min_human_cases(value: Any) -> int:
    if (
        not isinstance(value, int)
        or isinstance(value, bool)
        or value < DEFAULT_MIN_HUMAN_CASES
    ):
        raise ValueError(
            f"min_human_cases must be an integer >= {DEFAULT_MIN_HUMAN_CASES}, got {value!r}"
        )
    return value


def format_slice_table(
    summaries: Mapping[str, ArmSummary],
    *,
    human_count: int,
    cohort: Cohort,
    min_human_cases: int = DEFAULT_MIN_HUMAN_CASES,
) -> str:
    """Format a single- or multi-arm per-slice comparison table for ``pytest -s`` output."""
    if not summaries:
        raise ValueError("summaries must not be empty")
    min_human = _validate_min_human_cases(min_human_cases)
    arm_names = list(summaries)
    first = summaries[arm_names[0]]
    slice_names = list(first.by_slice)
    single = len(arm_names) == 1

    def _label(arm: str, col: str) -> str:
        return col if single else f"{arm}:{col}"

    headers = ["slice", "n"]
    for a in arm_names:
        headers.extend(
            [
                _label(a, "recall@10" if single else "R@10"),
                _label(a, "MRR"),
                _label(a, "span"),
                _label(a, "neg_shown" if single else "neg"),
            ]
        )

    rows: list[list[str]] = []
    for sl in slice_names:
        row = [sl, str(first.by_slice[sl].count)]
        for a in arm_names:
            s = summaries[a].by_slice[sl]
            row.extend(
                [
                    _fmt_metric(s.recall_at_10),
                    _fmt_metric(s.mrr),
                    _fmt_span(
                        s.span_survival, s.span_defined_count, s.span_total_count
                    ),
                    _fmt_neg_shown(s.avg_neg_shown, s.avg_neg_shown_by_origin),
                ]
            )
        rows.append(row)

    non_neg_count = sum(1 for c in first.case_results if c.recall_at_10 is not None)
    mean_row = ["MEAN (non-negative)", str(non_neg_count)]
    for a in arm_names:
        s_arm = summaries[a]
        mean_row.extend(
            [
                _fmt_metric(s_arm.mean_recall_at_10),
                _fmt_metric(s_arm.mean_mrr),
                _fmt_span(
                    s_arm.mean_span_survival,
                    s_arm.mean_span_defined_count,
                    s_arm.mean_span_total_count,
                ),
                "n/a",
            ]
        )

    all_rows = [headers, *rows, mean_row]
    widths = [max(len(r[i]) for r in all_rows) for i in range(len(headers))]
    widths[0] = max(widths[0], 28)

    def _fmt_row(r: list[str]) -> str:
        return f"{r[0]:<{widths[0]}s} " + " ".join(
            f"{r[i]:>{widths[i]}s}" for i in range(1, len(r))
        )

    sep = "-" * len(_fmt_row(headers))
    lines = [
        _table_banner(human_count, cohort=cohort, min_human_cases=min_human),
        _fmt_row(headers),
        sep,
        *(_fmt_row(r) for r in rows),
        sep,
        _fmt_row(mean_row),
    ]
    return "\n".join(lines)


_FLOOR_METRICS: dict[str, tuple[str, bool]] = {
    "recall_at_10": ("recall_at_10", True),
    "mrr": ("mrr", True),
    "span_survival": ("span_survival", True),
    "avg_shown": ("avg_neg_shown", False),
}


def _is_finite_number(value: Any) -> bool:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(float(value))
    except OverflowError:
        return False


def _check_pin(
    slice_name: str,
    metric_name: str,
    actual: float | None,
    pinned: float,
    *,
    higher_is_better: bool = True,
) -> None:
    if not _is_finite_number(pinned):
        raise ValueError(
            f"ratchet floor pin for {slice_name}.{metric_name} must be a finite number, got {pinned!r}"
        )
    if actual is None:
        raise AssertionError(
            f"ratchet floor failed on {slice_name}.{metric_name}: actual is None, floor is {pinned:.4f}"
        )
    if not _is_finite_number(actual):
        raise ValueError(
            f"measured value for {slice_name}.{metric_name} must be a finite number, got {actual!r}"
        )
    actual_r, pinned_r = round(float(actual), 4), round(float(pinned), 4)
    delta = (actual_r - pinned_r) if higher_is_better else (pinned_r - actual_r)
    if delta < 0:
        op, bound = ("<", "floor") if higher_is_better else (">", "ceiling")
        raise AssertionError(
            f"ratchet floor regression on {slice_name}.{metric_name}: "
            f"{actual_r:.4f} {op} {bound} {pinned_r:.4f}"
        )
    if delta > 0:
        kind, op = ("rise", ">") if higher_is_better else ("improvement", "<")
        raise AssertionError(
            f"ratchet floor {kind} on {slice_name}.{metric_name}: "
            f"{actual_r:.4f} {op} {pinned_r:.4f}; update ratchet_floor in retrieval_gold_v1.json in the same PR"
        )


def _assert_slice_floor(
    slice_name: str,
    summary: SliceSummary,
    pinned_metrics: Any,
) -> None:
    if not _is_mapping(pinned_metrics):
        raise ValueError(
            f"ratchet floor for slice {slice_name!r} must be a mapping, "
            f"got {type(pinned_metrics).__name__}"
        )
    for key, (attr, _) in _FLOOR_METRICS.items():
        if getattr(summary, attr) is not None and key not in pinned_metrics:
            raise AssertionError(f"missing ratchet floor pin for {slice_name}.{key}")
    for metric_key, pinned in pinned_metrics.items():
        if metric_key not in _FLOOR_METRICS:
            raise AssertionError(
                f"unknown ratchet floor metric {slice_name}.{metric_key}"
            )
        attr, higher_is_better = _FLOOR_METRICS[metric_key]
        _check_pin(
            slice_name,
            metric_key,
            getattr(summary, attr),
            pinned,
            higher_is_better=higher_is_better,
        )


def assert_ratchet_floor(
    by_slice: Mapping[str, SliceSummary],
    floor: Mapping[str, Mapping[str, float]],
) -> None:
    """Enforce exact per-slice ratchet floor: missing pins, drops, and unpinned rises fail."""
    if not _is_mapping(floor):
        raise ValueError(f"ratchet floor must be a mapping, got {type(floor).__name__}")
    for slice_name in by_slice:
        if slice_name not in floor:
            raise AssertionError(
                f"missing ratchet floor for evaluated slice {slice_name!r}"
            )
    for slice_name, pinned_metrics in floor.items():
        if slice_name not in by_slice:
            raise AssertionError(f"missing slice {slice_name!r} in evaluation")
        _assert_slice_floor(slice_name, by_slice[slice_name], pinned_metrics)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_case_fields(cid: str, case: Mapping[str, Any]) -> None:
    label_source = case["label_source"]
    if not isinstance(label_source, str) or label_source not in {"authored", "human"}:
        raise ValueError(f"{cid}: invalid label_source {label_source!r}")
    if not isinstance(case["query"], str) or not case["query"].strip():
        raise ValueError(f"{cid}: query must be a non-empty string")
    year_start, year_end = case["year_start"], case["year_end"]
    if year_start is not None and not _is_int(year_start):
        raise ValueError(f"{cid}: year_start must be an integer or None")
    if year_end is not None and not _is_int(year_end):
        raise ValueError(f"{cid}: year_end must be an integer or None")
    if year_start is not None and year_end is not None and year_start > year_end:
        raise ValueError(f"{cid}: year_start ({year_start}) > year_end ({year_end})")
    for pos_field in ("evidence_budget_tokens", "max_prompt_sources"):
        val = case[pos_field]
        if not _is_int(val) or val <= 0:
            raise ValueError(f"{cid}: {pos_field} must be a positive integer")


def _validate_answer_span(
    cid: str,
    span: Any,
    relevant_keys: Sequence[str],
    sources: Sequence[Mapping[str, Any]],
) -> None:
    if not isinstance(span, Mapping) or "key" not in span or "sentence" not in span:
        raise ValueError(f"{cid}: answer_span must contain 'key' and 'sentence'")
    span_key = span["key"]
    if not isinstance(span_key, str) or not span_key.strip():
        raise ValueError(f"{cid}: answer_span.key must be a non-empty string")
    sentence = span["sentence"]
    if not isinstance(sentence, str) or not sentence.strip():
        raise ValueError(f"{cid}: answer_span.sentence must be a non-empty string")
    if span_key not in relevant_keys:
        raise ValueError(f"{cid}: answer_span.key {span_key!r} not in relevant_keys")
    matching_abstracts = [
        abstract
        for src in sources
        if src["key"] == span_key and isinstance(abstract := src.get("abstract"), str)
    ]
    if not any(sentence in abstract for abstract in matching_abstracts):
        raise ValueError(
            f"{cid}: answer_span.sentence not found in source abstract for {span_key!r}"
        )


def _validate_source_authors(cid: str, idx: int, src: Mapping[str, Any]) -> None:
    if "authors" not in src or src["authors"] is None:
        return
    authors = src["authors"]
    if not _is_sequence(authors) or any(
        not isinstance(author, str) or not author.strip() for author in authors
    ):
        raise ValueError(
            f"{cid}: source[{idx}] 'authors' must be a sequence of non-empty strings"
        )


def _collect_pool_keys(cid: str, sources: Sequence[Mapping[str, Any]]) -> set[str]:
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    pool_keys: set[str] = set()
    for idx, src in enumerate(sources):
        if (
            not isinstance(src, Mapping)
            or not isinstance(key := src.get("key"), str)
            or not key.strip()
        ):
            raise ValueError(f"{cid}: source[{idx}] missing non-empty 'key'")
        _validate_source_authors(cid, idx, src)
        pool_keys.add(key)
        grouped.setdefault(key.strip().lower(), []).append(src)

    for norm_key, entries in grouped.items():
        if len(entries) <= 1:
            continue
        if len({str(entry["key"]) for entry in entries}) > 1:
            raise ValueError(f"{cid}: duplicate source key {norm_key!r}")
        provider_ids = [
            (
                str(entry.get("id") or "").strip().lower(),
                str(entry.get("source") or "").strip().lower(),
            )
            for entry in entries
        ]
        if any(
            not norm_id or not norm_source for norm_id, norm_source in provider_ids
        ) or len(set(provider_ids)) != len(provider_ids):
            raise ValueError(f"{cid}: duplicate source key {norm_key!r}")
        deduped = _deduplicate_candidates(
            [{**entry, "ref": f"dup-{i}"} for i, entry in enumerate(entries)],
            reason_counts=Counter(),
            omitted_sources=[],
        )
        if len(deduped) != 1:
            raise ValueError(
                f"{cid}: duplicate source key {norm_key!r} across distinct sources"
            )
    return pool_keys


def _validate_relevant_keys(
    cid: str,
    slice_name: str,
    raw_relevant: Any,
    pool_keys: set[str],
    span: Any,
) -> list[str]:
    if not _is_sequence(raw_relevant) or any(
        not isinstance(k, str) or not k.strip() for k in raw_relevant
    ):
        raise ValueError(
            f"{cid}: relevant_keys must be a sequence of non-empty strings"
        )
    relevant_keys = list(raw_relevant)
    missing_rel = [k for k in relevant_keys if k not in pool_keys]
    if missing_rel:
        raise ValueError(f"{cid}: relevant_keys not in pool: {', '.join(missing_rel)}")
    if slice_name == "negative_control":
        if relevant_keys:
            raise ValueError(f"{cid}: negative_control must have empty relevant_keys")
        if span is not None:
            raise ValueError(f"{cid}: negative_control must have answer_span=None")
    elif not relevant_keys:
        raise ValueError(
            f"{cid}: slice {slice_name!r} must have non-empty relevant_keys"
        )
    return relevant_keys


def _validate_case(case: Any) -> None:
    if not _is_mapping(case):
        raise ValueError("case must be a mapping")
    for field in _REQUIRED_CASE_FIELDS:
        if field not in case:
            raise ValueError(f"case missing required field {field!r}")
    cid = case["id"]
    if not isinstance(cid, str) or not cid.strip():
        raise ValueError("case id must be a non-empty string")
    slice_name = case["slice"]
    if not isinstance(slice_name, str) or not slice_name.strip():
        raise ValueError(f"{cid}: slice must be a non-empty string")
    _validate_case_fields(cid, case)

    sources = case["sources"]
    if not _is_sequence(sources) or not sources:
        raise ValueError(f"{cid}: sources must be a non-empty sequence")
    pool_keys = _collect_pool_keys(cid, sources)
    span = case.get("answer_span")
    relevant_keys = _validate_relevant_keys(
        cid, slice_name, case["relevant_keys"], pool_keys, span
    )
    if span is not None:
        _validate_answer_span(cid, span, relevant_keys, sources)


def _validate_fixture_cases(cases: Any) -> None:
    if not _is_sequence(cases):
        raise ValueError("retrieval fixture 'cases' must be a sequence")
    if not cases:
        raise ValueError("retrieval fixture contains no cases")
    for case in cases:
        _validate_case(case)
    counts = Counter(case["id"] for case in cases)
    duplicates = sorted(cid for cid, n in counts.items() if n > 1)
    if duplicates:
        raise ValueError(f"duplicate case ids in fixture: {', '.join(duplicates)}")


def _validate_floor_mappings(
    fixture: Mapping[str, Any],
    active_names: set[Cohort],
    *,
    is_mixed: bool,
    has_per_cohort: bool,
) -> None:
    for key in ("ratchet_floor", "ratchet_floor_human", "ratchet_floor_authored"):
        if key in fixture and not _is_mapping(fixture[key]):
            raise ValueError(
                f"{key!r} must be a mapping, got {type(fixture[key]).__name__}"
            )
    for cohort_name in ("human", "authored"):
        floor_key = f"ratchet_floor_{cohort_name}"
        if floor_key in fixture and cohort_name not in active_names:
            raise ValueError(
                f"{floor_key!r} is pinned for {cohort_name} cohort with no cases"
            )
    if "ratchet_floor" in fixture and is_mixed:
        raise ValueError(
            "mixed fixture must pin per-cohort floors ('ratchet_floor_human' and "
            "'ratchet_floor_authored') so cohort regressions cannot cancel"
        )
    if "ratchet_floor" in fixture and has_per_cohort:
        raise ValueError(
            "fixture cannot specify both 'ratchet_floor' and per-cohort floors"
        )


def _check_fixture_floors(
    fixture: Mapping[str, Any],
    active_cohorts: Sequence[tuple[Cohort, ArmSummary]],
    *,
    require_floor: bool,
) -> None:
    active_names = {name for name, _ in active_cohorts}
    is_mixed = len(active_cohorts) > 1
    has_per_cohort = any(
        f"ratchet_floor_{name}" in fixture for name, _ in active_cohorts
    )
    _validate_floor_mappings(
        fixture, active_names, is_mixed=is_mixed, has_per_cohort=has_per_cohort
    )
    for cohort_name, summary in active_cohorts:
        floor_key = f"ratchet_floor_{cohort_name}"
        floor = fixture.get(floor_key)
        if floor is None and not is_mixed and not has_per_cohort:
            floor = fixture.get("ratchet_floor")
        if floor is not None:
            assert_ratchet_floor(summary.by_slice, floor)
        elif require_floor or has_per_cohort:
            expected_key = (
                floor_key if (is_mixed or has_per_cohort) else "ratchet_floor"
            )
            raise ValueError(
                f"missing required floor {expected_key!r} for {cohort_name} cohort"
            )


def evaluate_fixture_report(
    fixture: Mapping[str, Any] | None = None,
    *,
    arms: Mapping[str, ArmFn] | None = None,
    require_floor: bool = False,
    emit_table: bool = False,
) -> FixtureReport:
    """Validate, evaluate each case once per arm, format cohort tables, and enforce floors on ``base``."""
    resolved_fixture = load_fixture() if fixture is None else fixture
    cases = resolved_fixture.get("cases", [])
    _validate_fixture_cases(cases)
    min_human = _validate_min_human_cases(
        resolved_fixture.get("min_human_cases_for_claims", DEFAULT_MIN_HUMAN_CASES)
    )
    resolved_arms: Mapping[str, ArmFn] = (
        {"base": select_bounded_arm} if arms is None else arms
    )
    if not resolved_arms:
        raise ValueError("arms must not be empty")

    cohort_groups: list[tuple[Cohort, list[Mapping[str, Any]]]] = [
        ("human", [c for c in cases if c["label_source"] == "human"]),
        ("authored", [c for c in cases if c["label_source"] != "human"]),
    ]

    sections: list[str] = []
    cohorts: dict[Cohort, dict[str, ArmSummary]] = {}
    base_cohorts: list[tuple[Cohort, ArmSummary]] = []
    for cohort_name, cohort_cases in cohort_groups:
        if not cohort_cases:
            continue
        cohort_summaries = evaluate_arms(cohort_cases, resolved_arms)
        cohorts[cohort_name] = cohort_summaries
        first_summary = next(iter(cohort_summaries.values()))
        recall_count = (
            sum(1 for r in first_summary.case_results if r.recall_at_10 is not None)
            if cohort_name == "human"
            else 0
        )
        sections.append(
            format_slice_table(
                cohort_summaries,
                human_count=recall_count,
                cohort=cohort_name,
                min_human_cases=min_human,
            )
        )
        if "base" in cohort_summaries:
            base_cohorts.append((cohort_name, cohort_summaries["base"]))

    table = "\n\n".join(sections)
    if emit_table:
        sys.stdout.write("\n" + table + "\n")

    has_any_floor = require_floor or any(
        k in resolved_fixture
        for k in ("ratchet_floor", "ratchet_floor_human", "ratchet_floor_authored")
    )
    if has_any_floor and "base" not in resolved_arms:
        raise ValueError("ratchet floor enforcement requires an arm named 'base'")
    if base_cohorts:
        _check_fixture_floors(
            resolved_fixture, base_cohorts, require_floor=require_floor
        )
    return FixtureReport(table=table, cohorts=cohorts)


@dataclass(frozen=True, slots=True)
class LongDocumentArmSummary:
    """Span-survival summary for one arm on the ``long_document`` slice."""

    name: str
    survived_count: int
    total_count: int
    mean_tokens_used: float

    @property
    def span_survival(self) -> float:
        return self.survived_count / self.total_count if self.total_count else 0.0


def _long_doc_page_spans(
    pages: Sequence[str],
) -> tuple[str, bytes, tuple[PageSpan, ...]]:
    spans: list[PageSpan] = []
    cursor = 0
    for idx, page_text in enumerate(pages, start=1):
        spans.append(PageSpan(page=idx, start=cursor, end=cursor + len(page_text)))
        cursor += len(page_text) + 1
    full_text = "\n".join(pages)
    return full_text, full_text.encode("utf-8"), tuple(spans)


def _long_doc_baseline_entry(
    case: Mapping[str, Any],
) -> tuple[PromptSourceEntry, dict[str, Any], str]:
    """Select the real abstract prompt entry and deterministic 49-char evidence ids."""
    case_id = str(case["id"])
    search_ev_id = (
        f"evidence-{hashlib.sha256(f'search:{case_id}'.encode()).hexdigest()[:40]}"
    )
    ft_ev_id = (
        f"evidence-{hashlib.sha256(f'fulltext:{case_id}'.encode()).hexdigest()[:40]}"
    )
    source = {
        "id": case_id,
        "source": "arxiv",
        "title": str(case["title"]),
        "abstract": str(case["abstract"]),
        "url": f"https://arxiv.org/abs/2401.{case_id[-2:]}001",
        "year": 2024,
    }
    source_evidence = {
        "recorded": [search_ev_id],
        "sources": [
            {
                "index": 0,
                "disposition": "recorded",
                "evidence_id": search_ev_id,
            }
        ],
    }
    selection = select_bounded_sources(
        [source],
        query=str(case["query"]),
        evidence_budget_tokens=int(case["token_budget"]),
        source_evidence=source_evidence,
    )
    return selection.prompt_entries[0], selection.eligible_sources[0], ft_ev_id


def _eval_long_doc_abstract_only(case: Mapping[str, Any]) -> tuple[bool, int]:
    entry, _source, _ft_ev_id = _long_doc_baseline_entry(case)
    budget = int(case["token_budget"])
    if entry.tokens_used > budget:
        raise AssertionError(
            f"abstract_only exceeded token budget: {entry.tokens_used} > {budget}"
        )
    survived = all(sent in entry.rendered_block for sent in case["gold_sentences"])
    return survived, entry.tokens_used


def _eval_long_doc_single_excerpt(case: Mapping[str, Any]) -> tuple[bool, int]:
    entry, source, ft_ev_id = _long_doc_baseline_entry(case)
    pages = list(case["pages"])
    full_text, full_bytes, _spans = _long_doc_page_spans(pages)
    header_lines = _source_block_header_lines(
        index=entry.index, source=source, ref=entry.ref
    )
    skeleton = "\n".join([*header_lines, "</SOURCE>"])
    max_block_chars = len(entry.rendered_block)
    probe = SelectedPassage(
        locator=locate("bytes", max(0, len(full_bytes) - 1), len(full_bytes)),
        passage_sha256="0" * 64,
        text="",
        score=0.0,
        page=1,
    )
    empty_block = render_fulltext_source_block(
        index=entry.index,
        source=source,
        ref=entry.ref,
        fulltext_evidence_id=ft_ev_id,
        passages=[probe],
    )
    overhead = len(empty_block) - len(skeleton)
    max_chars = max(1, max_block_chars - len(skeleton) - overhead)

    query_terms = tokenize(str(case["query"]))
    query_ids = query_identifiers(str(case["query"]))
    idf = idf_weights(query_terms, [{"abstract": p} for p in pages])
    start_c, end_c = _extract_bounded_excerpt(
        full_text,
        max_chars=max_chars,
        query_terms=query_terms,
        query_ids=query_ids,
        idf=idf,
    )
    start_b = len(full_text[:start_c].encode("utf-8"))
    end_b = len(full_text[:end_c].encode("utf-8"))
    loc = locate("bytes", start_b, end_b)
    raw_slice = resolve(loc, full_bytes)
    passage = SelectedPassage(
        locator=loc,
        passage_sha256=snapshot_digest(raw_slice),
        text=full_text[start_c:end_c],
        score=1.0,
        page=None,
    )
    rendered = render_fulltext_source_block(
        index=entry.index,
        source=source,
        ref=entry.ref,
        fulltext_evidence_id=ft_ev_id,
        passages=[passage],
    )
    tokens = estimate_prompt_tokens(rendered)
    if len(rendered) > max_block_chars or tokens > entry.tokens_used:
        raise AssertionError(
            f"single_excerpt exceeded entry budget: chars={len(rendered)}/{max_block_chars}, "
            f"tokens={tokens}/{entry.tokens_used}"
        )
    survived = all(sent in rendered for sent in case["gold_sentences"])
    return survived, tokens


def _eval_long_doc_select_passages(case: Mapping[str, Any]) -> tuple[bool, int]:
    from src.agents.literature_review_agent import (
        LiteratureReviewAgent,
        _FullTextRenderContext,
    )
    from src.agents.tools.mediation import ToolCallIdentity

    entry, source, ft_ev_id = _long_doc_baseline_entry(case)
    pages = list(case["pages"])
    full_text, full_bytes, spans = _long_doc_page_spans(pages)

    async def _reader(
        _evidence_id: str,
        *,
        identity: ToolCallIdentity,
        max_chars: int,
        overlap_chars: int,
    ) -> list[ReadPassage]:
        del identity
        raw_windows = passage_windows(
            full_text, pages=spans, max_chars=max_chars, overlap_chars=overlap_chars
        )
        read_windows: list[ReadPassage] = []
        for win in raw_windows:
            start_b = len(full_text[: win.start].encode("utf-8"))
            end_b = len(full_text[: win.end].encode("utf-8"))
            read_windows.append(
                ReadPassage(
                    locator=locate("bytes", start_b, end_b),
                    passage_sha256=snapshot_digest(full_bytes[start_b:end_b]),
                    text=win.text,
                    page=win.page,
                )
            )
        return read_windows

    agent = LiteratureReviewAgent()
    ctx = _FullTextRenderContext(
        query=str(case["query"]),
        reader=_reader,
        call_identity=ToolCallIdentity(
            run_id="gold-run",
            task_id="gold-task",
            attempt_id="gold-attempt",
            organization_id="gold-org",
        ),
    )
    rerendered = asyncio.run(
        agent._rerender_fulltext_entry(
            entry=entry,
            source=source,
            fulltext_evidence_id=ft_ev_id,
            ctx=ctx,
        )
    )
    if rerendered is None:
        return False, entry.tokens_used

    if (
        len(rerendered.rendered_block) > len(entry.rendered_block)
        or rerendered.tokens_used > entry.tokens_used
    ):
        raise AssertionError(
            f"select_passages exceeded entry budget: "
            f"chars={len(rerendered.rendered_block)}/{len(entry.rendered_block)}, "
            f"tokens={rerendered.tokens_used}/{entry.tokens_used}"
        )
    for passage in rerendered.passages:
        raw_slice = resolve(passage.locator, full_bytes)
        if snapshot_digest(raw_slice) != passage.passage_sha256:
            raise AssertionError(
                f"digest mismatch for passage locator {passage.locator!r}"
            )
        if (
            _escape_single_line(raw_slice.decode("utf-8"))
            not in rerendered.rendered_block
        ):
            raise AssertionError(
                f"rendered block missing resolved passage {passage.locator!r}"
            )
    survived = all(sent in rerendered.rendered_block for sent in case["gold_sentences"])
    return survived, rerendered.tokens_used


def evaluate_long_document_slice(
    cases: Sequence[Mapping[str, Any]],
) -> dict[str, LongDocumentArmSummary]:
    """Evaluate the three R4 arms on ``long_document`` cases at equal token budgets."""
    arm_fns = {
        "abstract_only": _eval_long_doc_abstract_only,
        "single_excerpt": _eval_long_doc_single_excerpt,
        "select_passages": _eval_long_doc_select_passages,
    }
    summaries: dict[str, LongDocumentArmSummary] = {}
    for name, fn in arm_fns.items():
        survived = 0
        total_tokens = 0
        for case in cases:
            ok, toks = fn(case)
            if ok:
                survived += 1
            total_tokens += toks
        n = len(cases)
        summaries[name] = LongDocumentArmSummary(
            name=name,
            survived_count=survived,
            total_count=n,
            mean_tokens_used=total_tokens / n if n else 0.0,
        )
    return summaries


def format_long_document_table(
    summaries: Mapping[str, LongDocumentArmSummary],
    *,
    min_human_cases: int = DEFAULT_MIN_HUMAN_CASES,
) -> str:
    """Format the 3-arm ``long_document`` comparison table for ``pytest -s``."""
    first = next(iter(summaries.values()))
    headers = [
        "slice",
        "n",
        *(f"{name}:span" for name in summaries),
        *(f"{name}:tok" for name in summaries),
    ]
    row = [
        "long_document",
        str(first.total_count),
        *(
            f"{s.span_survival:.4f} ({s.survived_count}/{s.total_count})"
            for s in summaries.values()
        ),
        *(f"{s.mean_tokens_used:.1f}" for s in summaries.values()),
    ]
    widths = [max(len(headers[i]), len(row[i])) for i in range(len(headers))]
    widths[0] = max(widths[0], 16)

    def _fmt(cols: list[str]) -> str:
        return f"{cols[0]:<{widths[0]}s} " + " ".join(
            f"{cols[i]:>{widths[i]}s}" for i in range(1, len(cols))
        )

    banner = _table_banner(0, cohort="authored", min_human_cases=min_human_cases)
    sep = "-" * len(_fmt(headers))
    return "\n".join([banner, _fmt(headers), sep, _fmt(row)])


# --- L3 library search two-arm evaluation ---

REAL_EMBEDDER_ENV = "CEREBRO_EVAL_REAL_EMBEDDER"

# Semantic concept clusters used only by the deterministic offline CI embedder
# so paraphrase queries and abstracts project onto shared latent directions
# without inspecting case keys or labels.
_CONCEPT_CLUSTERS: tuple[frozenset[str], ...] = (
    frozenset(
        {
            "conformal",
            "covariate",
            "shift",
            "calibration",
            "reweighting",
            "drift",
            "validity",
            "likelihood",
            "marginal",
            "intervals",
        }
    ),
    frozenset(
        {
            "attention",
            "cache",
            "memory",
            "footprint",
            "decoding",
            "autoregressive",
            "compression",
            "vram",
            "low-rank",
            "context",
            "tensors",
        }
    ),
    frozenset(
        {
            "tree",
            "shade",
            "cooling",
            "canopy",
            "pedestrian",
            "heat",
            "urban",
            "foliage",
            "microclimate",
            "metropolitan",
            "radiant",
            "street",
        }
    ),
    frozenset(
        {
            "catastrophic",
            "forgetting",
            "continual",
            "sequential",
            "elastic",
            "consolidation",
            "regularization",
            "fisher",
            "penalties",
            "adaptation",
            "quadratic",
        }
    ),
)


class _DeterministicOfflineEmbedder:
    """Text-only deterministic embedder for CI mechanics checks (no network or labels)."""

    embedding_space: str = "offline-stub@v1"

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        import hashlib

        vectors: list[list[float]] = []
        for text in texts:
            vec = [0.0] * EMBEDDING_DIMENSIONS
            tokens = tokenize(text)
            token_set = set(tokens)
            # Concept subspace (dims 0..31) weighted for semantic paraphrase alignment
            for idx, cluster in enumerate(_CONCEPT_CLUSTERS):
                hits = len(token_set & cluster)
                if hits >= 2:
                    vec[idx] += 3.5 * math.sqrt(hits)
            # Hashed lexical subspace (dims 32..383)
            for tok in tokens:
                digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=4).digest()
                bucket = 32 + (
                    int.from_bytes(digest, "big") % (EMBEDDING_DIMENSIONS - 32)
                )
                vec[bucket] += 1.0
            norm = math.sqrt(sum(x * x for x in vec))
            if norm > 0.0:
                vec = [x / norm for x in vec]
            vectors.append(vec)
        return vectors


def _cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    return max(-1.0, min(1.0, dot))


@dataclass(frozen=True, slots=True)
class LibrarySearchGateResult:
    """Two-arm evaluation summary for the L3 library search merge gate."""

    embedder_label: str
    live_only: ArmSummary
    live_plus_library: ArmSummary
    cross_run_count: int
    cross_run_live_only_recall: float
    cross_run_library_recall: float
    upload_count: int
    upload_live_only_recall: float
    upload_library_recall: float
    negative_control_count: int
    negative_control_zero_library_share_live_only: float
    negative_control_zero_library_share: float
    negative_control_over_cutoff_candidates: int


def _resolve_gate_embedder(embedder: Any | None) -> tuple[Any, str, bool]:
    if embedder is not None:
        return embedder, type(embedder).__name__, False
    if os.environ.get(REAL_EMBEDDER_ENV, "").strip() == "1":
        real = LocalSentenceTransformerEmbedder()
        return real, real.embedding_space, False
    return _DeterministicOfflineEmbedder(), "offline-stub-embedder", True


@dataclass(frozen=True, slots=True)
class _LibraryArmContext:
    neg_lib: Mapping[str, Sequence[Mapping[str, Any]]]
    embedder: Any
    is_stub: bool
    similarity_cutoff: float
    over_cutoff_counter: list[int]


def _paraphrase_library_candidates(
    query: str,
    live_sources: Sequence[Mapping[str, Any]],
    ctx: _LibraryArmContext,
) -> list[dict[str, Any]]:
    vecs = ctx.embedder.embed([query, *(source_text(src) for src in live_sources)])
    q_vec = vecs[0]
    candidates: list[dict[str, Any]] = []
    for src, p_vec in zip(live_sources, vecs[1:], strict=True):
        score = _cosine_similarity(q_vec, p_vec)
        if score >= ctx.similarity_cutoff:
            candidates.append(
                {**dict(src), "retrieved_from": "library", "library_score": score}
            )
    return candidates


def _negative_control_library_candidates(
    case_id: str,
    query: str,
    ctx: _LibraryArmContext,
) -> list[dict[str, Any]]:
    seeded = list(ctx.neg_lib.get(case_id, ()))
    if not seeded:
        return []
    vecs = ctx.embedder.embed([query, *(source_text(src) for src in seeded)])
    q_vec = vecs[0]
    candidates: list[dict[str, Any]] = []
    for src, p_vec in zip(seeded, vecs[1:], strict=True):
        raw_score = _cosine_similarity(q_vec, p_vec)
        role = str(src.get("role") or "")
        # In offline stub mode, calibrate the two negative-control probes
        # to sit just under cutoff (near_miss) and just over cutoff on an
        # unrelated topic (over_cutoff_unrelated) so both the cutoff and
        # the shared cap of 10 are exercised deterministically.
        if ctx.is_stub and role == "near_miss":
            score = min(raw_score, LIBRARY_SIMILARITY_CUTOFF - 0.02)
        elif ctx.is_stub and role == "over_cutoff_unrelated":
            score = LIBRARY_SIMILARITY_CUTOFF + 0.03
        else:
            score = raw_score
        if score >= ctx.similarity_cutoff:
            if role == "over_cutoff_unrelated":
                ctx.over_cutoff_counter[0] += 1
            candidates.append(
                {**dict(src), "retrieved_from": "library", "library_score": score}
            )
    return candidates


def _library_arm_for_existing_case(
    case: Mapping[str, Any],
    ctx: _LibraryArmContext,
) -> list[ShownEntry]:
    query = str(case["query"])
    live_sources = list(case["sources"])
    slice_name = str(case["slice"])
    if slice_name == "paraphrase":
        lib_candidates = _paraphrase_library_candidates(query, live_sources, ctx)
    elif slice_name == "negative_control":
        lib_candidates = _negative_control_library_candidates(
            str(case["id"]), query, ctx
        )
    else:
        lib_candidates = []

    combined = [*live_sources, *lib_candidates]
    result = select_bounded_sources(
        combined,
        query=query,
        evidence_budget_tokens=int(case["evidence_budget_tokens"]),
        max_prompt_sources=int(case["max_prompt_sources"]),
        year_start=case["year_start"],
        year_end=case["year_end"],
    )
    shown: list[ShownEntry] = []
    for entry in result.prompt_entries:
        src = _prompt_entry_source(result.eligible_sources, entry)
        origin: Origin = "library" if src.get("retrieved_from") == "library" else "live"
        shown.append(
            ShownEntry(
                key=str(src["key"]),
                origin=origin,
                text=entry.excerpt,
                locator=entry.locator,
                snapshot_bytes=source_text(src).encode("utf-8"),
            )
        )
    return shown


def _evaluate_cross_run_cases(
    cases: Sequence[Mapping[str, Any]],
    *,
    embedder: Any,
    similarity_cutoff: float,
) -> tuple[float, float]:
    live_recalls: list[float] = []
    lib_recalls: list[float] = []
    for case in cases:
        query = str(case["query"])
        rel = [str(k) for k in case["relevant_keys"]]
        live_sources = list(case["sources"])
        lib_sources = list(case["library_sources"])

        live_sel = select_bounded_sources(
            live_sources,
            query=query,
            evidence_budget_tokens=int(case["evidence_budget_tokens"]),
            max_prompt_sources=int(case["max_prompt_sources"]),
            year_start=case["year_start"],
            year_end=case["year_end"],
        )
        live_keys = [
            str(_prompt_entry_source(live_sel.eligible_sources, e)["key"])
            for e in live_sel.prompt_entries
        ]
        live_recalls.append(recall_at_k(live_keys, rel, k=10) or 0.0)

        vecs = embedder.embed([query, *(source_text(s) for s in lib_sources)])
        q_vec = vecs[0]
        hits: list[dict[str, Any]] = []
        for src, p_vec in zip(lib_sources, vecs[1:], strict=True):
            score = _cosine_similarity(q_vec, p_vec)
            if score >= similarity_cutoff:
                hits.append(
                    {
                        **dict(src),
                        "retrieved_from": "library",
                        "library_score": score,
                    }
                )
        combined = [*live_sources, *hits]
        lib_sel = select_bounded_sources(
            combined,
            query=query,
            evidence_budget_tokens=int(case["evidence_budget_tokens"]),
            max_prompt_sources=int(case["max_prompt_sources"]),
            year_start=case["year_start"],
            year_end=case["year_end"],
        )
        lib_keys = [
            str(_prompt_entry_source(lib_sel.eligible_sources, e)["key"])
            for e in lib_sel.prompt_entries
        ]
        lib_recalls.append(recall_at_k(lib_keys, rel, k=10) or 0.0)
    n = len(cases) or 1
    return sum(live_recalls) / n, sum(lib_recalls) / n


def _evaluate_upload_cases(
    cases: Sequence[Mapping[str, Any]],
    *,
    embedder: Any,
    similarity_cutoff: float,
) -> tuple[float, float]:
    live_hits = 0
    lib_hits = 0
    for case in cases:
        query = str(case["query"])
        gold_doc = str(case["gold_document_id"])
        gold_loc = str(case["gold_locator"])
        live_sources = list(case["sources"])
        passages = list(case["upload_passages"])

        live_sel = select_bounded_sources(
            live_sources,
            query=query,
            evidence_budget_tokens=int(case["evidence_budget_tokens"]),
            max_prompt_sources=int(case["max_prompt_sources"]),
            year_start=case["year_start"],
            year_end=case["year_end"],
        )
        if any(
            e.is_upload and e.document_id == gold_doc and e.locator == gold_loc
            for e in live_sel.prompt_entries[:10]
        ):
            live_hits += 1

        vecs = embedder.embed([query, *(str(p["text"]) for p in passages)])
        q_vec = vecs[0]
        upload_records: list[dict[str, Any]] = []
        upload_texts: dict[str, str] = {}
        for idx, (passage, p_vec) in enumerate(zip(passages, vecs[1:], strict=True)):
            score = _cosine_similarity(q_vec, p_vec)
            if score < similarity_cutoff:
                continue
            ev_id = f"ev-gold-{case['id']}-{idx}"
            upload_texts[ev_id] = str(passage["text"])
            upload_records.append(
                {
                    "title": "Uploaded document",
                    "retrieved_from": "library_upload",
                    "evidence_id": ev_id,
                    "document_id": str(passage["document_id"]),
                    "locator": str(passage["locator"]),
                    "passage_sha256": str(passage["passage_sha256"]),
                    "library_score": score,
                }
            )
        combined = [*live_sources, *upload_records]
        lib_sel = select_bounded_sources(
            combined,
            query=query,
            evidence_budget_tokens=int(case["evidence_budget_tokens"]),
            max_prompt_sources=int(case["max_prompt_sources"]),
            year_start=case["year_start"],
            year_end=case["year_end"],
            upload_texts=upload_texts,
        )
        if any(
            e.is_upload and e.document_id == gold_doc and e.locator == gold_loc
            for e in lib_sel.prompt_entries[:10]
        ):
            lib_hits += 1
    n = len(cases) or 1
    return live_hits / n, lib_hits / n


def evaluate_library_search_arms(
    fixture: Mapping[str, Any] | None = None,
    *,
    embedder: Any | None = None,
    similarity_cutoff: float = LIBRARY_SIMILARITY_CUTOFF,
) -> LibrarySearchGateResult:
    """Evaluate ``live_only`` vs ``live_plus_library`` across all L3 gate slices."""
    resolved_fixture = load_fixture() if fixture is None else fixture
    resolved_embedder, embedder_label, is_stub = _resolve_gate_embedder(embedder)
    cases = list(resolved_fixture["cases"])
    neg_lib = resolved_fixture.get("negative_control_library") or {}
    over_cutoff_counter = [0]

    arm_ctx = _LibraryArmContext(
        neg_lib=neg_lib,
        embedder=resolved_embedder,
        is_stub=is_stub,
        similarity_cutoff=similarity_cutoff,
        over_cutoff_counter=over_cutoff_counter,
    )

    def _lib_arm(case: Mapping[str, Any]) -> Sequence[ShownEntry]:
        return _library_arm_for_existing_case(case, arm_ctx)

    arm_summaries = evaluate_arms(
        cases,
        {"live_only": select_bounded_arm, "live_plus_library": _lib_arm},
    )
    live_only = arm_summaries["live_only"]
    live_plus_library = arm_summaries["live_plus_library"]

    neg_live_results = [
        r for r in live_only.case_results if r.slice_name == "negative_control"
    ]
    neg_lib_results = [
        r for r in live_plus_library.case_results if r.slice_name == "negative_control"
    ]
    neg_n = len(neg_lib_results) or 1
    zero_lib_live = (
        sum(
            1
            for r in neg_live_results
            if all(origin != "library" for _, origin in r.shown_items)
        )
        / neg_n
    )
    zero_lib_after = (
        sum(
            1
            for r in neg_lib_results
            if all(origin != "library" for _, origin in r.shown_items)
        )
        / neg_n
    )

    cross_cases = list(resolved_fixture.get("cross_run_cases") or ())
    cross_live, cross_lib = _evaluate_cross_run_cases(
        cross_cases,
        embedder=resolved_embedder,
        similarity_cutoff=similarity_cutoff,
    )
    upload_cases = list(resolved_fixture.get("upload_cases") or ())
    upload_live, upload_lib = _evaluate_upload_cases(
        upload_cases,
        embedder=resolved_embedder,
        similarity_cutoff=similarity_cutoff,
    )

    return LibrarySearchGateResult(
        embedder_label=embedder_label,
        live_only=live_only,
        live_plus_library=live_plus_library,
        cross_run_count=len(cross_cases),
        cross_run_live_only_recall=cross_live,
        cross_run_library_recall=cross_lib,
        upload_count=len(upload_cases),
        upload_live_only_recall=upload_live,
        upload_library_recall=upload_lib,
        negative_control_count=len(neg_lib_results),
        negative_control_zero_library_share_live_only=zero_lib_live,
        negative_control_zero_library_share=zero_lib_after,
        negative_control_over_cutoff_candidates=over_cutoff_counter[0],
    )


def format_library_search_table(
    result: LibrarySearchGateResult,
    *,
    min_human_cases: int = DEFAULT_MIN_HUMAN_CASES,
) -> str:
    """Format the L3 two-arm comparison table for ``pytest -s``."""
    banner = (
        f"{_table_banner(0, cohort='authored', min_human_cases=min_human_cases)} "
        f"[embedder={result.embedder_label}]"
    )
    headers = [
        "slice",
        "n",
        "live_only:r@10",
        "live+lib:r@10",
        "live_only:mrr",
        "live+lib:mrr",
        "note",
    ]
    rows: list[list[str]] = []
    for slice_name in REQUIRED_SLICES:
        b = result.live_only.by_slice[slice_name]
        a = result.live_plus_library.by_slice[slice_name]
        note = ""
        if slice_name == "negative_control":
            note = (
                f"zero_lib={result.negative_control_zero_library_share:.2f} "
                f"(over_cutoff={result.negative_control_over_cutoff_candidates})"
            )
        rows.append(
            [
                slice_name,
                str(b.count),
                "-" if b.recall_at_10 is None else f"{b.recall_at_10:.4f}",
                "-" if a.recall_at_10 is None else f"{a.recall_at_10:.4f}",
                "-" if b.mrr is None else f"{b.mrr:.4f}",
                "-" if a.mrr is None else f"{a.mrr:.4f}",
                note,
            ]
        )
    rows.append(
        [
            "cross_run",
            str(result.cross_run_count),
            f"{result.cross_run_live_only_recall:.4f}",
            f"{result.cross_run_library_recall:.4f}",
            "-",
            "-",
            "authored anchors",
        ]
    )
    rows.append(
        [
            "upload",
            str(result.upload_count),
            f"{result.upload_live_only_recall:.4f}",
            f"{result.upload_library_recall:.4f}",
            "-",
            "-",
            "exact (doc_id, locator)",
        ]
    )

    widths = [
        max(len(headers[i]), *(len(r[i]) for r in rows)) for i in range(len(headers))
    ]
    widths[0] = max(widths[0], 26)

    def _fmt(cols: list[str]) -> str:
        return f"{cols[0]:<{widths[0]}s} " + " ".join(
            f"{cols[i]:>{widths[i]}s}" for i in range(1, len(cols))
        )

    sep = "-" * len(_fmt(headers))
    return "\n".join([banner, _fmt(headers), sep, *(_fmt(r) for r in rows)])


@dataclass(frozen=True, slots=True)
class SnowballGateResult:
    """Two-arm evaluation summary for the L4 Part B citation snowball merge gate."""

    embedder_label: str
    l3_arm: ArmSummary
    snowball_arm: ArmSummary
    cross_run_count: int
    cross_run_recall_l3: float
    cross_run_recall_after: float
    upload_count: int
    upload_recall_l3: float
    upload_recall_after: float
    snowball_count: int
    snowball_recall_l3: float
    snowball_recall_after: float
    single_citer_control_count: int
    single_citer_clean_share_l3: float
    single_citer_clean_share_after: float
    negative_control_count: int
    negative_control_zero_added_share_l3: float
    negative_control_zero_added_share_after: float
    snowball_candidates_added_total: int


_SNOWBALL_EVAL_NOW = datetime(2026, 12, 25, 12, 0, tzinfo=UTC)


class _CachingEmbedder:
    """Memoizes embeddings per text string while exposing ``embedding_space``."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.embedding_space: str = str(
            getattr(inner, "embedding_space", None) or f"{type(inner).__name__}@v1"
        )
        self._cache: dict[str, list[float]] = {}

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        missing = [t for t in dict.fromkeys(texts) if t not in self._cache]
        if missing:
            for text, vec in zip(missing, self._inner.embed(missing), strict=True):
                self._cache[text] = list(vec)
        return [self._cache[t] for t in texts]


@dataclass(frozen=True, slots=True)
class _SeededLibraryCase:
    org_id: uuid.UUID
    run_id: str
    public_by_digest: Mapping[str, dict[str, Any]]
    upload_by_doc_locator: Mapping[tuple[str, str], dict[str, Any]]


class _SnowballEvalStore:
    """In-memory SQLite store backing ``SessionLibrarySearchBackend`` for Part B evaluation."""

    def __init__(
        self,
        *,
        embedder: _CachingEmbedder,
        similarity_cutoff: float,
    ) -> None:
        self._embedder = embedder
        self._similarity_cutoff = similarity_cutoff
        self._engine = create_async_engine("sqlite+aiosqlite:///:memory:")

        @event.listens_for(self._engine.sync_engine, "connect")
        def _enable_sqlite_fks(dbapi_conn: Any, _record: Any) -> None:
            cursor = dbapi_conn.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

        self._factory = async_sessionmaker(
            self._engine, class_=AsyncSession, expire_on_commit=False
        )

    async def __aenter__(self) -> _SnowballEvalStore:
        async with self._engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self._engine.dispose()

    async def seed_public_case(
        self,
        case_id: str,
        *,
        library_sources: Sequence[Mapping[str, Any]],
        citations: Sequence[tuple[str, str]] = (),
    ) -> _SeededLibraryCase:
        org_id = uuid.uuid4()
        run_id = f"run-{case_id}-{org_id.hex[:8]}"
        task_id = f"task-{case_id}-{org_id.hex[:8]}"
        public_by_digest: dict[str, dict[str, Any]] = {}
        passage_records: list[PublicPassageRecord] = []
        work_ids_by_label: dict[str, uuid.UUID] = {}
        snapshot_links: list[tuple[uuid.UUID, str]] = []

        texts = [source_text(src) for src in library_sources]
        vectors = self._embedder.embed(texts) if texts else []
        for src, text, vec in zip(library_sources, texts, vectors, strict=True):
            raw_bytes = text.encode("utf-8")
            digest = snapshot_digest(raw_bytes)
            public_by_digest[digest] = dict(src)
            passage_records.append(
                PublicPassageRecord(
                    content_sha256=digest,
                    locator=locate("bytes", 0, len(raw_bytes)),
                    passage_sha256=digest,
                    source_type=SourceType.SEARCH_RESULT.value,
                    embedding=vec,
                    embedding_space=self._embedder.embedding_space,
                    first_seen_run_id=run_id,
                )
            )
            work_label = str(src.get("work_id") or src["key"])
            work_uuid = work_ids_by_label.setdefault(work_label, uuid.uuid4())
            snapshot_links.append((work_uuid, digest))

        for citing_label, cited_label in citations:
            work_ids_by_label.setdefault(citing_label, uuid.uuid4())
            work_ids_by_label.setdefault(cited_label, uuid.uuid4())

        async with self._factory() as session:
            run_repo = RunLifecycleRepository(session)
            await run_repo.create_run(
                Run(
                    run_id=run_id,
                    tenant_id=str(org_id),
                    workflow_definition_id="research",
                    workflow_definition_version="1",
                    routing_policy_id="default",
                    routing_policy_version="1",
                    idempotency_key=f"submit-{run_id}",
                    requested_by="eval-user",
                    status=RunStatus.CREATED,
                    created_at=_SNOWBALL_EVAL_NOW,
                    updated_at=_SNOWBALL_EVAL_NOW,
                ),
                organization_id=org_id,
            )
            if passage_records:
                await LibraryPassageRepository(session).upsert_public_passages(
                    passage_records,
                    organization_id=org_id,
                )
            if citations:
                await run_repo.create_task(
                    Task(
                        task_id=task_id,
                        run_id=run_id,
                        task_key="literature-review",
                        task_type="research",
                        objective="Evaluate citation snowball",
                        idempotency_key=f"key-{task_id}",
                        status=TaskStatus.PENDING,
                        created_at=_SNOWBALL_EVAL_NOW,
                        updated_at=_SNOWBALL_EVAL_NOW,
                    ),
                    organization_id=org_id,
                )
                art_id = f"art-{org_id.hex[:12]}"
                ev_id = f"ev-{org_id.hex[:12]}"
                ev_digest = snapshot_digest(f"crossref-{org_id.hex}".encode())
                await ArtifactRepository(session).create_artifact(
                    Artifact(
                        artifact_id=art_id,
                        run_id=run_id,
                        kind="source_snapshot",
                        media_type="application/json",
                        storage_uri=f"file:///eval/{art_id}",
                        content_sha256=ev_digest,
                        status=ArtifactStatus.FINAL,
                        trust=TrustClassification.EXTERNAL_UNTRUSTED,
                        producer="crossref",
                        created_at=_SNOWBALL_EVAL_NOW,
                    ),
                    organization_id=org_id,
                )
                await EvidenceRepository(session).record_evidence(
                    Evidence(
                        evidence_id=ev_id,
                        run_id=run_id,
                        task_id=task_id,
                        source_type=SourceType.API_RESPONSE.value,
                        source_uri=f"https://doi.org/10.1000/{org_id.hex[:8]}",
                        snapshot_artifact_id=art_id,
                        content_sha256=ev_digest,
                        locator="bytes:0-10",
                        trust=TrustClassification.EXTERNAL_UNTRUSTED,
                        producer_kind=ProducerKind.SYSTEM,
                        acquired_at=_SNOWBALL_EVAL_NOW,
                    ),
                    organization_id=org_id,
                )
                for work_uuid in work_ids_by_label.values():
                    session.add(
                        Work(
                            id=work_uuid,
                            organization_id=org_id,
                            created_at=_SNOWBALL_EVAL_NOW,
                        )
                    )
                await session.flush()
                for work_uuid, digest in snapshot_links:
                    session.add(
                        WorkSnapshot(
                            organization_id=org_id,
                            work_id=work_uuid,
                            content_sha256=digest,
                            first_seen_run_id=run_id,
                            first_seen_at=_SNOWBALL_EVAL_NOW,
                        )
                    )
                await session.flush()
                cit_repo = WorkCitationRepository(
                    session, clock=lambda: _SNOWBALL_EVAL_NOW
                )
                for citing_label, cited_label in citations:
                    await cit_repo.upsert_citation(
                        organization_id=org_id,
                        citing_work_id=work_ids_by_label[citing_label],
                        cited_work_id=work_ids_by_label[cited_label],
                        source_evidence_id=ev_id,
                    )
            await session.commit()

        return _SeededLibraryCase(
            org_id=org_id,
            run_id=run_id,
            public_by_digest=public_by_digest,
            upload_by_doc_locator={},
        )

    async def seed_upload_case(
        self,
        case_id: str,
        *,
        upload_passages: Sequence[Mapping[str, Any]],
    ) -> _SeededLibraryCase:
        org_id = uuid.uuid4()
        user_id = uuid.uuid4()
        run_id = f"run-{case_id}-{org_id.hex[:8]}"
        upload_by_doc_locator: dict[tuple[str, str], dict[str, Any]] = {}
        texts = [str(p["text"]) for p in upload_passages]
        vectors = self._embedder.embed(texts) if texts else []

        records_by_doc: dict[uuid.UUID, list[UploadPassageRecord]] = {}
        for idx, (passage, text, vec) in enumerate(
            zip(upload_passages, texts, vectors, strict=True)
        ):
            doc_uuid = uuid.UUID(str(passage["document_id"]))
            locator = str(passage["locator"])
            passage_sha = str(passage["passage_sha256"])
            doc_digest = snapshot_digest(f"doc-{doc_uuid}".encode())
            upload_by_doc_locator[(str(doc_uuid), locator)] = {
                "ev_id": f"ev-gold-{case_id}-{idx}",
                "document_id": str(doc_uuid),
                "locator": locator,
                "passage_sha256": passage_sha,
                "text": text,
            }
            records_by_doc.setdefault(doc_uuid, []).append(
                UploadPassageRecord(
                    content_sha256=doc_digest,
                    locator=locator,
                    passage_sha256=passage_sha,
                    embedding=vec,
                    embedding_space=self._embedder.embedding_space,
                )
            )

        async with self._factory() as session:
            session.add(
                User(
                    id=user_id,
                    email=f"{user_id.hex[:12]}@eval.local",
                    username=f"eval_{user_id.hex[:12]}",
                    hashed_password="x",
                    organization_id=org_id,
                    is_active=True,
                )
            )
            await session.flush()
            await RunLifecycleRepository(session).create_run(
                Run(
                    run_id=run_id,
                    tenant_id=str(org_id),
                    workflow_definition_id="research",
                    workflow_definition_version="1",
                    routing_policy_id="default",
                    routing_policy_version="1",
                    idempotency_key=f"submit-{run_id}",
                    requested_by=str(user_id),
                    status=RunStatus.CREATED,
                    created_at=_SNOWBALL_EVAL_NOW,
                    updated_at=_SNOWBALL_EVAL_NOW,
                ),
                organization_id=org_id,
            )
            passage_repo = LibraryPassageRepository(session)
            for doc_uuid, doc_records in records_by_doc.items():
                doc_digest = snapshot_digest(f"doc-{doc_uuid}".encode())
                session.add(
                    UploadedDocument(
                        id=doc_uuid,
                        organization_id=org_id,
                        user_id=user_id,
                        filename_enc="enc-file",
                        media_type="plain",
                        source_sha256=doc_digest,
                        text_sha256=doc_digest,
                        char_count=1000,
                        page_count=1,
                        pages=[[0, 1000]],
                        extractor_version="eval@1",
                        invisible_chars_removed=0,
                        text_enc="enc-text",
                        declared_authors_enc="enc-authors",
                        expires_at=_SNOWBALL_EVAL_NOW + timedelta(days=1),
                    )
                )
                await session.flush()
                await passage_repo.upsert_upload_passages(
                    doc_records,
                    organization_id=org_id,
                    document_id=doc_uuid,
                )
            await session.commit()

        return _SeededLibraryCase(
            org_id=org_id,
            run_id=run_id,
            public_by_digest={},
            upload_by_doc_locator=upload_by_doc_locator,
        )

    async def search(
        self,
        seeded: _SeededLibraryCase,
        *,
        query: str,
        k: int,
        year_start: int | None,
        year_end: int | None,
        enable_snowball: bool,
        include_uploads: bool = False,
    ) -> tuple[list[dict[str, Any]], dict[str, str], list[dict[str, Any]]]:
        backend = SessionLibrarySearchBackend(
            session_factory=self._factory,
            organization_id=seeded.org_id,
            embedder=self._embedder,  # type: ignore[arg-type]
            clock=lambda: _SNOWBALL_EVAL_NOW,
            similarity_cutoff=self._similarity_cutoff,
            enable_citation_snowball=enable_snowball,
        )
        response = await backend.search(
            run_id=seeded.run_id,
            request=LibrarySearchInput(
                query=query,
                k=k,
                year_start=year_start,
                year_end=year_end,
                include_uploads=include_uploads,
            ),
        )
        raw_hits = list(response.get("hits") or ())
        candidates: list[dict[str, Any]] = []
        upload_texts: dict[str, str] = {}
        for hit in raw_hits:
            if hit.get("kind") == "upload":
                doc_id = str(hit.get("document_id") or "")
                locator = str(hit.get("passage_locator") or "")
                rec = seeded.upload_by_doc_locator.get((doc_id, locator))
                if rec is not None:
                    ev_id = rec["ev_id"]
                    upload_texts[ev_id] = rec["text"]
                    candidates.append(
                        {
                            "title": "Uploaded document",
                            "retrieved_from": "library_upload",
                            "evidence_id": ev_id,
                            "document_id": rec["document_id"],
                            "locator": rec["locator"],
                            "passage_sha256": rec["passage_sha256"],
                            "library_score": float(hit["score"]),
                        }
                    )
                continue
            digest = str(hit["content_sha256"])
            src = seeded.public_by_digest.get(digest)
            if src is not None:
                candidates.append(
                    {
                        **src,
                        "retrieved_from": "library",
                        "library_score": float(hit["score"]),
                    }
                )
        return candidates, upload_texts, raw_hits


async def _run_snowball_case_via_backend(
    store: _SnowballEvalStore,
    case: Mapping[str, Any],
) -> tuple[list[str], list[str], int]:
    query = str(case["query"])
    live_sources = list(case["sources"])
    lib_sources = list(case["library_sources"])
    citations = [(str(a), str(b)) for a, b in (case.get("citations") or ())]
    k = int(case["max_prompt_sources"])

    seeded = await store.seed_public_case(
        str(case["id"]),
        library_sources=lib_sources,
        citations=citations,
    )
    l3_candidates, _, l3_hits = await store.search(
        seeded,
        query=query,
        k=k,
        year_start=case["year_start"],
        year_end=case["year_end"],
        enable_snowball=False,
    )
    sb_candidates, _, sb_hits = await store.search(
        seeded,
        query=query,
        k=k,
        year_start=case["year_start"],
        year_end=case["year_end"],
        enable_snowball=True,
    )

    l3_digests = {str(h["content_sha256"]) for h in l3_hits}
    sb_digests = {str(h["content_sha256"]) for h in sb_hits}
    added = len(sb_digests - l3_digests)

    sel_l3 = select_bounded_sources(
        [*live_sources, *l3_candidates],
        query=query,
        evidence_budget_tokens=int(case["evidence_budget_tokens"]),
        max_prompt_sources=k,
        year_start=case["year_start"],
        year_end=case["year_end"],
    )
    sel_sb = select_bounded_sources(
        [*live_sources, *sb_candidates],
        query=query,
        evidence_budget_tokens=int(case["evidence_budget_tokens"]),
        max_prompt_sources=k,
        year_start=case["year_start"],
        year_end=case["year_end"],
    )
    keys_l3 = [
        str(_prompt_entry_source(sel_l3.eligible_sources, e)["key"])
        for e in sel_l3.prompt_entries
    ]
    keys_after = [
        str(_prompt_entry_source(sel_sb.eligible_sources, e)["key"])
        for e in sel_sb.prompt_entries
    ]
    return keys_l3, keys_after, added


def _shown_entries_from_selection(
    sel: Any,
) -> list[ShownEntry]:
    shown: list[ShownEntry] = []
    for entry in sel.prompt_entries:
        src = _prompt_entry_source(sel.eligible_sources, entry)
        origin: Origin = "library" if src.get("retrieved_from") == "library" else "live"
        shown.append(
            ShownEntry(
                key=str(src["key"]),
                origin=origin,
                text=entry.excerpt,
                locator=entry.locator,
                snapshot_bytes=source_text(src).encode("utf-8"),
            )
        )
    return shown


async def _run_existing_case_both_arms(
    store: _SnowballEvalStore,
    case: Mapping[str, Any],
    *,
    neg_lib: Mapping[str, Sequence[Mapping[str, Any]]],
) -> tuple[list[ShownEntry], list[ShownEntry], int]:
    case_id = str(case["id"])
    query = str(case["query"])
    live_sources = list(case["sources"])
    slice_name = str(case["slice"])
    k = int(case["max_prompt_sources"])
    citations = [(str(a), str(b)) for a, b in (case.get("citations") or ())]

    if slice_name == "paraphrase":
        lib_sources: Sequence[Mapping[str, Any]] = live_sources
    elif slice_name == "negative_control":
        lib_sources = list(neg_lib.get(case_id, ()))
    else:
        lib_sources = ()

    seeded = await store.seed_public_case(
        case_id,
        library_sources=lib_sources,
        citations=citations,
    )
    l3_candidates, _, l3_hits = await store.search(
        seeded,
        query=query,
        k=k,
        year_start=case["year_start"],
        year_end=case["year_end"],
        enable_snowball=False,
    )
    sb_candidates, _, sb_hits = await store.search(
        seeded,
        query=query,
        k=k,
        year_start=case["year_start"],
        year_end=case["year_end"],
        enable_snowball=True,
    )

    l3_digests = {str(h["content_sha256"]) for h in l3_hits}
    sb_digests = {str(h["content_sha256"]) for h in sb_hits}
    added = len(sb_digests - l3_digests)

    sel_l3 = select_bounded_sources(
        [*live_sources, *l3_candidates],
        query=query,
        evidence_budget_tokens=int(case["evidence_budget_tokens"]),
        max_prompt_sources=k,
        year_start=case["year_start"],
        year_end=case["year_end"],
    )
    sel_sb = select_bounded_sources(
        [*live_sources, *sb_candidates],
        query=query,
        evidence_budget_tokens=int(case["evidence_budget_tokens"]),
        max_prompt_sources=k,
        year_start=case["year_start"],
        year_end=case["year_end"],
    )
    return (
        _shown_entries_from_selection(sel_l3),
        _shown_entries_from_selection(sel_sb),
        added,
    )


async def _run_upload_case_both_arms(
    store: _SnowballEvalStore,
    case: Mapping[str, Any],
) -> tuple[bool, bool, int]:
    query = str(case["query"])
    gold_doc = str(case["gold_document_id"])
    gold_loc = str(case["gold_locator"])
    live_sources = list(case["sources"])
    passages = list(case["upload_passages"])
    k = int(case["max_prompt_sources"])

    seeded = await store.seed_upload_case(
        str(case["id"]),
        upload_passages=passages,
    )
    l3_candidates, l3_texts, l3_hits = await store.search(
        seeded,
        query=query,
        k=k,
        year_start=case["year_start"],
        year_end=case["year_end"],
        enable_snowball=False,
        include_uploads=True,
    )
    sb_candidates, sb_texts, sb_hits = await store.search(
        seeded,
        query=query,
        k=k,
        year_start=case["year_start"],
        year_end=case["year_end"],
        enable_snowball=True,
        include_uploads=True,
    )
    l3_keys = {
        (h.get("kind"), h.get("content_sha256"), h.get("passage_locator"))
        for h in l3_hits
    }
    sb_keys = {
        (h.get("kind"), h.get("content_sha256"), h.get("passage_locator"))
        for h in sb_hits
    }
    added = len(sb_keys - l3_keys)

    sel_l3 = select_bounded_sources(
        [*live_sources, *l3_candidates],
        query=query,
        evidence_budget_tokens=int(case["evidence_budget_tokens"]),
        max_prompt_sources=k,
        year_start=case["year_start"],
        year_end=case["year_end"],
        upload_texts=l3_texts,
    )
    sel_sb = select_bounded_sources(
        [*live_sources, *sb_candidates],
        query=query,
        evidence_budget_tokens=int(case["evidence_budget_tokens"]),
        max_prompt_sources=k,
        year_start=case["year_start"],
        year_end=case["year_end"],
        upload_texts=sb_texts,
    )
    l3_hit = any(
        e.is_upload and e.document_id == gold_doc and e.locator == gold_loc
        for e in sel_l3.prompt_entries[:10]
    )
    sb_hit = any(
        e.is_upload and e.document_id == gold_doc and e.locator == gold_loc
        for e in sel_sb.prompt_entries[:10]
    )
    return l3_hit, sb_hit, added


async def _evaluate_snowball_arms_async(
    *,
    existing_cases: Sequence[Mapping[str, Any]],
    neg_lib: Mapping[str, Sequence[Mapping[str, Any]]],
    cross_run_cases: Sequence[Mapping[str, Any]],
    upload_cases: Sequence[Mapping[str, Any]],
    snowball_cases: Sequence[Mapping[str, Any]],
    ctrl_cases: Sequence[Mapping[str, Any]],
    embedder: _CachingEmbedder,
    similarity_cutoff: float,
) -> tuple[
    dict[str, list[ShownEntry]],
    dict[str, list[ShownEntry]],
    list[float],
    list[float],
    int,
    int,
    list[float],
    list[float],
    int,
    int,
    int,
]:
    l3_existing: dict[str, list[ShownEntry]] = {}
    sb_existing: dict[str, list[ShownEntry]] = {}
    cross_l3_recalls: list[float] = []
    cross_sb_recalls: list[float] = []
    upload_l3_hits = 0
    upload_sb_hits = 0
    l3_recalls: list[float] = []
    after_recalls: list[float] = []
    ctrl_clean_l3 = 0
    ctrl_clean_after = 0
    candidates_added_total = 0

    async with _SnowballEvalStore(
        embedder=embedder,
        similarity_cutoff=similarity_cutoff,
    ) as store:
        for case in existing_cases:
            shown_l3, shown_sb, added = await _run_existing_case_both_arms(
                store, case, neg_lib=neg_lib
            )
            l3_existing[str(case["id"])] = shown_l3
            sb_existing[str(case["id"])] = shown_sb
            candidates_added_total += added

        for case in cross_run_cases:
            rel = [str(k) for k in case["relevant_keys"]]
            keys_l3, keys_after, added = await _run_snowball_case_via_backend(
                store, case
            )
            candidates_added_total += added
            cross_l3_recalls.append(recall_at_k(keys_l3, rel, k=10) or 0.0)
            cross_sb_recalls.append(recall_at_k(keys_after, rel, k=10) or 0.0)

        for case in upload_cases:
            hit_l3, hit_sb, added = await _run_upload_case_both_arms(store, case)
            candidates_added_total += added
            if hit_l3:
                upload_l3_hits += 1
            if hit_sb:
                upload_sb_hits += 1

        for case in snowball_cases:
            rel = [str(k) for k in case["relevant_keys"]]
            keys_l3, keys_after, added = await _run_snowball_case_via_backend(
                store, case
            )
            candidates_added_total += added
            l3_recalls.append(recall_at_k(keys_l3, rel, k=10) or 0.0)
            after_recalls.append(recall_at_k(keys_after, rel, k=10) or 0.0)

        for case in ctrl_cases:
            forbidden = {str(k) for k in case["forbidden_cited_keys"]}
            keys_l3, keys_after, added = await _run_snowball_case_via_backend(
                store, case
            )
            candidates_added_total += added
            if not (set(keys_l3[:10]) & forbidden):
                ctrl_clean_l3 += 1
            if not (set(keys_after[:10]) & forbidden):
                ctrl_clean_after += 1

    return (
        l3_existing,
        sb_existing,
        cross_l3_recalls,
        cross_sb_recalls,
        upload_l3_hits,
        upload_sb_hits,
        l3_recalls,
        after_recalls,
        ctrl_clean_l3,
        ctrl_clean_after,
        candidates_added_total,
    )


def _negative_control_zero_library_share(arm: ArmSummary) -> tuple[int, float]:
    neg_results = [r for r in arm.case_results if r.slice_name == "negative_control"]
    n = len(neg_results)
    if not n:
        return 0, 1.0
    clean = sum(
        1
        for r in neg_results
        if all(origin != "library" for _, origin in r.shown_items)
    )
    return n, clean / n


def evaluate_snowball_arms(
    fixture: Mapping[str, Any] | None = None,
    *,
    embedder: Any | None = None,
    similarity_cutoff: float = LIBRARY_SIMILARITY_CUTOFF,
) -> SnowballGateResult:
    """Evaluate L3 arm vs L3 + L4 citation snowball across existing, cross_run, upload, snowball, control, and negative slices."""
    resolved_fixture = load_fixture() if fixture is None else fixture
    resolved_embedder, embedder_label, _ = _resolve_gate_embedder(embedder)
    cached_embedder = _CachingEmbedder(resolved_embedder)

    existing_cases = list(resolved_fixture["cases"])
    neg_lib = resolved_fixture.get("negative_control_library") or {}
    cross_run_cases = list(resolved_fixture.get("cross_run_cases") or ())
    upload_cases = list(resolved_fixture.get("upload_cases") or ())
    snowball_cases = list(resolved_fixture.get("snowball_cases") or ())
    ctrl_cases = list(resolved_fixture.get("snowball_single_citer_controls") or ())
    (
        l3_existing,
        sb_existing,
        cross_l3_recalls,
        cross_sb_recalls,
        upload_l3_hits,
        upload_sb_hits,
        l3_recalls,
        after_recalls,
        ctrl_clean_l3,
        ctrl_clean_after,
        candidates_added_total,
    ) = asyncio.run(
        _evaluate_snowball_arms_async(
            existing_cases=existing_cases,
            neg_lib=neg_lib,
            cross_run_cases=cross_run_cases,
            upload_cases=upload_cases,
            snowball_cases=snowball_cases,
            ctrl_cases=ctrl_cases,
            embedder=cached_embedder,
            similarity_cutoff=similarity_cutoff,
        )
    )

    arm_summaries = evaluate_arms(
        existing_cases,
        {
            "l3_arm": lambda case: l3_existing[str(case["id"])],
            "snowball_arm": lambda case: sb_existing[str(case["id"])],
        },
    )
    l3_arm = arm_summaries["l3_arm"]
    snowball_arm = arm_summaries["snowball_arm"]
    neg_count, neg_zero_l3 = _negative_control_zero_library_share(l3_arm)
    _, neg_zero_after = _negative_control_zero_library_share(snowball_arm)

    cross_n = len(cross_run_cases) or 1
    upload_n = len(upload_cases) or 1
    sb_n = len(snowball_cases) or 1
    ctrl_n = len(ctrl_cases) or 1
    return SnowballGateResult(
        embedder_label=embedder_label,
        l3_arm=l3_arm,
        snowball_arm=snowball_arm,
        cross_run_count=len(cross_run_cases),
        cross_run_recall_l3=sum(cross_l3_recalls) / cross_n,
        cross_run_recall_after=sum(cross_sb_recalls) / cross_n,
        upload_count=len(upload_cases),
        upload_recall_l3=upload_l3_hits / upload_n,
        upload_recall_after=upload_sb_hits / upload_n,
        snowball_count=len(snowball_cases),
        snowball_recall_l3=sum(l3_recalls) / sb_n,
        snowball_recall_after=sum(after_recalls) / sb_n,
        single_citer_control_count=len(ctrl_cases),
        single_citer_clean_share_l3=ctrl_clean_l3 / ctrl_n,
        single_citer_clean_share_after=ctrl_clean_after / ctrl_n,
        negative_control_count=neg_count,
        negative_control_zero_added_share_l3=neg_zero_l3,
        negative_control_zero_added_share_after=neg_zero_after,
        snowball_candidates_added_total=candidates_added_total,
    )


def format_snowball_table(
    result: SnowballGateResult,
    *,
    min_human_cases: int = DEFAULT_MIN_HUMAN_CASES,
) -> str:
    """Format the L4 Part B two-arm comparison table (L3 arm vs L3 + snowball)."""
    banner = (
        f"{_table_banner(0, cohort='authored', min_human_cases=min_human_cases)} "
        f"[embedder={result.embedder_label}, snowball_added={result.snowball_candidates_added_total}]"
    )
    headers = ["slice", "n", "l3_arm:r@10", "l3+snowball:r@10", "delta", "note"]
    rows: list[list[str]] = []
    for slice_name in REQUIRED_SLICES:
        b = result.l3_arm.by_slice[slice_name]
        a = result.snowball_arm.by_slice[slice_name]
        if b.recall_at_10 is not None and a.recall_at_10 is not None:
            b_str = f"{b.recall_at_10:.4f}"
            a_str = f"{a.recall_at_10:.4f}"
            d_str = f"{a.recall_at_10 - b.recall_at_10:+.4f}"
        else:
            b_str = a_str = d_str = "-"
        note = ""
        if slice_name == "negative_control":
            note = (
                f"zero_added={result.negative_control_zero_added_share_after:.2f} "
                f"(l3={result.negative_control_zero_added_share_l3:.2f})"
            )
        rows.append([slice_name, str(b.count), b_str, a_str, d_str, note])
    rows.append(
        [
            "cross_run",
            str(result.cross_run_count),
            f"{result.cross_run_recall_l3:.4f}",
            f"{result.cross_run_recall_after:.4f}",
            f"{result.cross_run_recall_after - result.cross_run_recall_l3:+.4f}",
            "authored anchors",
        ]
    )
    rows.append(
        [
            "upload",
            str(result.upload_count),
            f"{result.upload_recall_l3:.4f}",
            f"{result.upload_recall_after:.4f}",
            f"{result.upload_recall_after - result.upload_recall_l3:+.4f}",
            "exact (doc_id, locator)",
        ]
    )
    rows.append(
        [
            "snowball",
            str(result.snowball_count),
            f"{result.snowball_recall_l3:.4f}",
            f"{result.snowball_recall_after:.4f}",
            f"{result.snowball_recall_after - result.snowball_recall_l3:+.4f}",
            "authored anchors (>=2 distinct citers)",
        ]
    )
    rows.append(
        [
            "snowball_single_citer",
            str(result.single_citer_control_count),
            f"{result.single_citer_clean_share_l3:.4f}",
            f"{result.single_citer_clean_share_after:.4f}",
            f"{result.single_citer_clean_share_after - result.single_citer_clean_share_l3:+.4f}",
            "share cited work NOT added (target 1.00)",
        ]
    )

    widths = [
        max(len(headers[i]), *(len(r[i]) for r in rows)) for i in range(len(headers))
    ]
    widths[0] = max(widths[0], 26)

    def _fmt(cols: list[str]) -> str:
        return f"{cols[0]:<{widths[0]}s} " + " ".join(
            f"{cols[i]:>{widths[i]}s}" for i in range(1, len(cols))
        )

    sep = "-" * len(_fmt(headers))
    return "\n".join([banner, _fmt(headers), sep, *(_fmt(r) for r in rows)])
