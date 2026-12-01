"""Reusable evaluation harness, cohort reporting, and ratchet-floor checks for retrieval fixtures."""

from __future__ import annotations

import json
import os
import sys
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NotRequired, TypedDict

from src.core.acquisition.search_result import select_bounded_sources, source_text
from tests.fixtures.retrieval_metrics import (
    ShownEntry,
    mrr,
    negative_control_clean,
    recall_at_k,
    span_survived,
)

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


class GoldCase(TypedDict):
    id: str
    category: str
    slice: str
    label_source: str
    query: str
    year_start: int | None
    year_end: int | None
    evidence_budget_tokens: int
    max_prompt_sources: int
    relevant_keys: list[str]
    answer_span: NotRequired[dict[str, str] | None]
    sources: list[dict[str, Any]]
    expected: NotRequired[dict[str, Any]]


ArmFn = Callable[[Mapping[str, Any]], list[ShownEntry]]


@dataclass(frozen=True, slots=True)
class CaseEvaluation:
    case_id: str
    slice_name: str
    ranked_keys: tuple[str, ...]
    shown_items: tuple[tuple[str, str], ...]
    recall_at_10: float | None
    mrr: float | None
    span_survived: bool | None
    neg_shown_count: int | None
    neg_shown_by_origin: tuple[tuple[str, int], ...]


@dataclass(frozen=True, slots=True)
class SliceSummary:
    slice_name: str
    count: int
    recall_at_10: float | None
    mrr: float | None
    span_survival: float | None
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


def load_fixture(path: Path = GOLD_FIXTURE_PATH) -> dict[str, Any]:
    return dict(json.loads(path.read_text(encoding="utf-8")))


def resolve_private_fixture_path(
    env: Mapping[str, str] | None = None,
) -> Path | None:
    source = os.environ if env is None else env
    raw_path = source.get(PRIVATE_FIXTURE_ENV, "").strip()
    return Path(raw_path) if raw_path else None


def _as_float(value: bool | float | None) -> float | None:
    return None if value is None else float(value)


def _mean_defined(values: Sequence[float | None]) -> float | None:
    defined = [v for v in values if v is not None]
    if not defined:
        return None
    return sum(defined) / len(defined)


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
    entries: list[ShownEntry] = []
    for entry in result.prompt_entries:
        source = result.eligible_sources[entry.relevance_rank - 1]
        entries.append(
            ShownEntry(
                key=str(source["key"]),
                origin="live",
                text=entry.excerpt,
                locator=entry.locator,
                snapshot_bytes=source_text(source).encode("utf-8"),
            )
        )
    return entries


def evaluate_case(case: Mapping[str, Any], arm: ArmFn) -> CaseEvaluation:
    shown = arm(case)
    shown_items = tuple((entry.key, entry.origin) for entry in shown)
    ranked_keys = tuple(key for key, _ in shown_items)
    relevant_keys = case["relevant_keys"]
    r10 = recall_at_k(ranked_keys, relevant_keys, k=10)
    mrr_val = mrr(ranked_keys, relevant_keys)
    span_val = span_survived(shown, case.get("answer_span"))
    if not relevant_keys:
        neg_shown: int | None = negative_control_clean(shown).shown_count
        neg_by_origin = tuple(
            sorted(Counter(origin for _, origin in shown_items).items())
        )
    else:
        neg_shown = None
        neg_by_origin = ()
    return CaseEvaluation(
        case_id=str(case["id"]),
        slice_name=str(case["slice"]),
        ranked_keys=ranked_keys,
        shown_items=shown_items,
        recall_at_10=r10,
        mrr=mrr_val,
        span_survived=span_val,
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
    )


def evaluate_arms(
    cases: Sequence[Mapping[str, Any]],
    arms: Mapping[str, ArmFn],
) -> dict[str, ArmSummary]:
    """Run one or more named arms over ``cases`` and aggregate per-slice metrics."""
    return {
        arm_name: summarize_case_evaluations(
            arm_name, tuple(evaluate_case(case, arm_fn) for case in cases)
        )
        for arm_name, arm_fn in arms.items()
    }


def _fmt_metric(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def _fmt_neg_shown(
    avg_total: float | None,
    by_origin: Sequence[tuple[str, float]],
) -> str:
    if avg_total is None:
        return "n/a"
    if not by_origin:
        return f"{avg_total:.2f}"
    breakdown = ",".join(f"{orig}:{val:.1f}" for orig, val in by_origin)
    return f"{avg_total:.2f} ({breakdown})"


def _table_banner(
    human_count: int,
    *,
    min_human_cases: int = DEFAULT_MIN_HUMAN_CASES,
    cohort: str | None = None,
) -> str:
    resolved_cohort = (
        ("human" if human_count > 0 else "authored") if cohort is None else cohort
    )
    if resolved_cohort == "authored":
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


def _format_single_arm_lines(summary: ArmSummary) -> list[str]:
    slice_names = list(summary.by_slice)
    neg_cells = {
        name: _fmt_neg_shown(
            summary.by_slice[name].avg_neg_shown,
            summary.by_slice[name].avg_neg_shown_by_origin,
        )
        for name in slice_names
    }
    neg_w = max(10, *(len(cell) for cell in neg_cells.values()))
    header = (
        f"{'slice':28s} {'n':>3s} {'recall@10':>10s} {'MRR':>8s} "
        f"{'span':>8s} {'neg_shown':>{neg_w}s}"
    )
    lines = [header, "-" * len(header)]
    for slice_name in slice_names:
        s = summary.by_slice[slice_name]
        lines.append(
            f"{slice_name:28s} {s.count:3d} {_fmt_metric(s.recall_at_10):>10s} "
            f"{_fmt_metric(s.mrr):>8s} {_fmt_metric(s.span_survival):>8s} "
            f"{neg_cells[slice_name]:>{neg_w}s}"
        )
    non_neg_count = sum(1 for c in summary.case_results if c.recall_at_10 is not None)
    lines.append("-" * len(header))
    lines.append(
        f"{'MEAN (non-negative)':28s} {non_neg_count:3d} "
        f"{_fmt_metric(summary.mean_recall_at_10):>10s} "
        f"{_fmt_metric(summary.mean_mrr):>8s} "
        f"{_fmt_metric(summary.mean_span_survival):>8s} {'n/a':>{neg_w}s}"
    )
    return lines


def _format_multi_arm_lines(summaries: Mapping[str, ArmSummary]) -> list[str]:
    arm_names = list(summaries)
    first = summaries[arm_names[0]]
    slice_names = list(first.by_slice)
    col_w = max(10, *(len(a) + 6 for a in arm_names))
    neg_cells: dict[tuple[str, str], str] = {
        (a, name): _fmt_neg_shown(
            summaries[a].by_slice[name].avg_neg_shown,
            summaries[a].by_slice[name].avg_neg_shown_by_origin,
        )
        for a in arm_names
        for name in slice_names
    }
    neg_w = max(
        col_w,
        *(len(f"{a}:neg") for a in arm_names),
        *(len(cell) for cell in neg_cells.values()),
    )
    metric_cols = " ".join(
        f"{a + ':R@10':>{col_w}s} {a + ':MRR':>{col_w}s} "
        f"{a + ':span':>{col_w}s} {a + ':neg':>{neg_w}s}"
        for a in arm_names
    )
    header = f"{'slice':28s} {'n':>3s} {metric_cols}"
    lines = [header, "-" * len(header)]
    for slice_name in slice_names:
        count = first.by_slice[slice_name].count
        vals = " ".join(
            f"{_fmt_metric(summaries[a].by_slice[slice_name].recall_at_10):>{col_w}s} "
            f"{_fmt_metric(summaries[a].by_slice[slice_name].mrr):>{col_w}s} "
            f"{_fmt_metric(summaries[a].by_slice[slice_name].span_survival):>{col_w}s} "
            f"{neg_cells[(a, slice_name)]:>{neg_w}s}"
            for a in arm_names
        )
        lines.append(f"{slice_name:28s} {count:3d} {vals}")
    non_neg_count = sum(1 for c in first.case_results if c.recall_at_10 is not None)
    mean_vals = " ".join(
        f"{_fmt_metric(summaries[a].mean_recall_at_10):>{col_w}s} "
        f"{_fmt_metric(summaries[a].mean_mrr):>{col_w}s} "
        f"{_fmt_metric(summaries[a].mean_span_survival):>{col_w}s} "
        f"{'n/a':>{neg_w}s}"
        for a in arm_names
    )
    lines.append("-" * len(header))
    lines.append(f"{'MEAN (non-negative)':28s} {non_neg_count:3d} {mean_vals}")
    return lines


def format_slice_table(
    summaries: Mapping[str, ArmSummary],
    *,
    human_count: int,
    min_human_cases: int = DEFAULT_MIN_HUMAN_CASES,
    cohort: str | None = None,
) -> str:
    """Format a per-slice comparison table for ``pytest -s`` output."""
    arm_names = list(summaries)
    body = (
        _format_single_arm_lines(summaries[arm_names[0]])
        if len(arm_names) == 1
        else _format_multi_arm_lines(summaries)
    )
    return "\n".join(
        [
            _table_banner(human_count, min_human_cases=min_human_cases, cohort=cohort),
            *body,
        ]
    )


def _check_pin(
    slice_name: str,
    metric_name: str,
    actual: float | None,
    pinned: float,
    *,
    higher_is_better: bool = True,
) -> None:
    if actual is None:
        raise AssertionError(
            f"ratchet floor failed on {slice_name}.{metric_name}: actual is None, floor is {pinned:.4f}"
        )
    actual_r = round(actual, 4)
    pinned_r = round(pinned, 4)
    if higher_is_better:
        if actual_r < pinned_r:
            raise AssertionError(
                f"ratchet floor regression on {slice_name}.{metric_name}: "
                f"{actual_r:.4f} < floor {pinned_r:.4f}"
            )
        if actual_r > pinned_r:
            raise AssertionError(
                f"ratchet floor rise on {slice_name}.{metric_name}: "
                f"{actual_r:.4f} > floor {pinned_r:.4f}; update ratchet_floor in retrieval_gold_v1.json in the same PR"
            )
    else:
        if actual_r > pinned_r:
            raise AssertionError(
                f"ratchet floor regression on {slice_name}.{metric_name}: "
                f"{actual_r:.4f} > ceiling {pinned_r:.4f}"
            )
        if actual_r < pinned_r:
            raise AssertionError(
                f"ratchet floor improvement on {slice_name}.{metric_name}: "
                f"{actual_r:.4f} < {pinned_r:.4f}; update ratchet_floor in retrieval_gold_v1.json in the same PR"
            )


def _required_pins_for_slice(summary: SliceSummary) -> tuple[str, ...]:
    required: list[str] = []
    if summary.recall_at_10 is not None:
        required.append("recall_at_10")
    if summary.mrr is not None:
        required.append("mrr")
    if summary.span_survival is not None:
        required.append("span_survival")
    if summary.avg_neg_shown is not None:
        required.append("avg_shown")
    return tuple(required)


def assert_ratchet_floor(
    by_slice: Mapping[str, SliceSummary],
    floor: Mapping[str, Mapping[str, float]],
) -> None:
    """Enforce exact per-slice ratchet floor: missing pins, drops, and unpinned rises fail."""
    metric_fields = {
        "recall_at_10": ("recall_at_10", True),
        "mrr": ("mrr", True),
        "span_survival": ("span_survival", True),
        "avg_shown": ("avg_neg_shown", False),
    }
    for slice_name in by_slice:
        if slice_name not in floor:
            raise AssertionError(
                f"missing ratchet floor for evaluated slice {slice_name!r}"
            )
    for slice_name, pinned_metrics in floor.items():
        if slice_name not in by_slice:
            raise AssertionError(f"missing slice {slice_name!r} in evaluation")
        summary = by_slice[slice_name]
        for required_key in _required_pins_for_slice(summary):
            if required_key not in pinned_metrics:
                raise AssertionError(
                    f"missing ratchet floor pin for {slice_name}.{required_key}"
                )
        for metric_key, pinned in pinned_metrics.items():
            if metric_key not in metric_fields:
                raise AssertionError(
                    f"unknown ratchet floor metric {slice_name}.{metric_key}"
                )
            attr, higher_is_better = metric_fields[metric_key]
            _check_pin(
                slice_name,
                metric_key,
                getattr(summary, attr),
                pinned,
                higher_is_better=higher_is_better,
            )


def _validate_fixture_cases(cases: Sequence[Mapping[str, Any]]) -> None:
    if not cases:
        raise AssertionError("retrieval fixture contains no cases")
    counts = Counter(str(c["id"]) for c in cases)
    duplicates = sorted(cid for cid, n in counts.items() if n > 1)
    if duplicates:
        raise AssertionError(f"duplicate case ids in fixture: {', '.join(duplicates)}")
    for case in cases:
        for field in ("id", "slice", "label_source", "sources", "relevant_keys"):
            if field not in case:
                raise AssertionError(f"case missing required field {field!r}")
        if case["label_source"] not in {"authored", "human"}:
            raise AssertionError(
                f"{case['id']}: invalid label_source {case['label_source']!r}"
            )
        pool_keys = {str(src["key"]) for src in case["sources"]}
        missing_rel = [k for k in case["relevant_keys"] if k not in pool_keys]
        if missing_rel:
            raise AssertionError(
                f"{case['id']}: relevant_keys not in pool: {', '.join(missing_rel)}"
            )


def _check_fixture_floors(
    fixture: Mapping[str, Any],
    human_summary: ArmSummary | None,
    authored_summary: ArmSummary | None,
    *,
    require_floor: bool,
) -> None:
    has_per_cohort = (
        "ratchet_floor_human" in fixture or "ratchet_floor_authored" in fixture
    )
    has_single = "ratchet_floor" in fixture

    if require_floor and not (has_single or has_per_cohort):
        raise AssertionError(
            "default retrieval gold fixture is missing required 'ratchet_floor' header"
        )
    if human_summary is not None and authored_summary is not None:
        if has_single and not has_per_cohort:
            raise AssertionError(
                "mixed fixture must pin per-cohort floors ('ratchet_floor_human' and "
                "'ratchet_floor_authored') so cohort regressions cannot cancel"
            )
        if "ratchet_floor_human" in fixture:
            assert_ratchet_floor(human_summary.by_slice, fixture["ratchet_floor_human"])
        if "ratchet_floor_authored" in fixture:
            assert_ratchet_floor(
                authored_summary.by_slice, fixture["ratchet_floor_authored"]
            )
        return

    if human_summary is not None:
        floor = fixture.get("ratchet_floor_human") or fixture.get("ratchet_floor")
        if floor is not None:
            assert_ratchet_floor(human_summary.by_slice, floor)
    elif authored_summary is not None:
        floor = fixture.get("ratchet_floor_authored") or fixture.get("ratchet_floor")
        if floor is not None:
            assert_ratchet_floor(authored_summary.by_slice, floor)


def evaluate_fixture_report(
    fixture: Mapping[str, Any],
    *,
    arm: ArmFn = select_bounded_arm,
    require_floor: bool = False,
    emit_table: bool = False,
) -> str:
    """Validate, evaluate each case once, format cohort tables, and enforce floors."""
    cases = fixture.get("cases") or []
    _validate_fixture_cases(cases)
    min_human = int(fixture.get("min_human_cases_for_claims", DEFAULT_MIN_HUMAN_CASES))

    human_cases = [c for c in cases if c["label_source"] == "human"]
    authored_cases = [c for c in cases if c["label_source"] != "human"]

    human_results = tuple(evaluate_case(c, arm) for c in human_cases)
    authored_results = tuple(evaluate_case(c, arm) for c in authored_cases)

    sections: list[str] = []
    human_summary: ArmSummary | None = None
    authored_summary: ArmSummary | None = None
    if human_results:
        human_summary = summarize_case_evaluations("base", human_results)
        human_recall_count = sum(
            1 for item in human_results if item.recall_at_10 is not None
        )
        sections.append(
            format_slice_table(
                {"base": human_summary},
                human_count=human_recall_count,
                min_human_cases=min_human,
                cohort="human",
            )
        )
    if authored_results:
        authored_summary = summarize_case_evaluations("base", authored_results)
        sections.append(
            format_slice_table(
                {"base": authored_summary},
                human_count=0,
                min_human_cases=min_human,
                cohort="authored",
            )
        )

    table = "\n\n".join(sections)
    if emit_table:
        sys.stdout.write("\n" + table + "\n")

    _check_fixture_floors(
        fixture, human_summary, authored_summary, require_floor=require_floor
    )
    return table


def run_default_report(
    fixture: Mapping[str, Any] | None = None,
    *,
    arm: ArmFn = select_bounded_arm,
    emit_table: bool = True,
) -> str:
    resolved = load_fixture() if fixture is None else fixture
    return evaluate_fixture_report(
        resolved, arm=arm, require_floor=True, emit_table=emit_table
    )


def run_private_report(
    path: Path,
    *,
    arm: ArmFn = select_bounded_arm,
    emit_table: bool = False,
) -> str:
    return evaluate_fixture_report(
        load_fixture(path), arm=arm, require_floor=False, emit_table=emit_table
    )
