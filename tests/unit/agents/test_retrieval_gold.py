"""Retrieval gold set, deterministic retrieval metrics, and discrimination controls."""

from __future__ import annotations

import json
import os
import sys
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from src.core.acquisition import search_result as search_result_mod
from src.core.acquisition.resolution import locate
from src.core.acquisition.search_result import select_bounded_sources, source_text
from tests.fixtures.retrieval_metrics import (
    ShownEntry,
    mrr,
    negative_control_clean,
    recall_at_k,
    span_survived,
)

GOLD_FIXTURE_PATH = (
    Path(__file__).resolve().parents[2] / "fixtures" / "retrieval_gold_v1.json"
)
PRIVATE_FIXTURE_ENV = "CEREBRO_RETRIEVAL_GOLD_PRIVATE_PATH"
REQUIRED_SLICES = (
    "exact_id",
    "paraphrase",
    "late_answer_span",
    "duplicate_across_providers",
    "year_filtered",
    "negative_control",
)
MIN_HUMAN_CASES_FOR_CLAIMS = 50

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


def _load_fixture(path: Path = GOLD_FIXTURE_PATH) -> dict[str, Any]:
    return dict(json.loads(path.read_text(encoding="utf-8")))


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


def _evaluate_case(case: Mapping[str, Any], arm: ArmFn) -> CaseEvaluation:
    shown = arm(case)
    shown_items = tuple((entry.key, entry.origin) for entry in shown)
    ranked_keys = tuple(key for key, _ in shown_items)
    relevant_keys = case["relevant_keys"]
    r10 = recall_at_k(ranked_keys, relevant_keys, k=10)
    mrr_val = mrr(ranked_keys, relevant_keys)
    span_val = span_survived(shown, case.get("answer_span"))
    if not relevant_keys:
        neg_shown: int | None = negative_control_clean(shown, relevant_keys).shown_count
        origin_counts = Counter(origin for _, origin in shown_items)
        neg_by_origin = tuple(sorted(origin_counts.items()))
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


def _summarize_case_evaluations(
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
            span_survival=_mean_defined(
                [
                    None if c.span_survived is None else float(c.span_survived)
                    for c in items
                ]
            ),
            avg_neg_shown=_mean_defined(
                [
                    None if c.neg_shown_count is None else float(c.neg_shown_count)
                    for c in items
                ]
            ),
            avg_neg_shown_by_origin=_mean_origin_counts(items),
        )

    return ArmSummary(
        name=arm_name,
        by_slice=by_slice,
        case_results=tuple(results),
        mean_recall_at_10=_mean_defined([c.recall_at_10 for c in results]),
        mean_mrr=_mean_defined([c.mrr for c in results]),
        mean_span_survival=_mean_defined(
            [
                None if c.span_survived is None else float(c.span_survived)
                for c in results
            ]
        ),
    )


def evaluate_arms(
    cases: Sequence[Mapping[str, Any]],
    arms: Mapping[str, ArmFn],
) -> dict[str, ArmSummary]:
    """Run one or more named arms over ``cases`` and aggregate per-slice metrics."""
    return {
        arm_name: _summarize_case_evaluations(
            arm_name, tuple(_evaluate_case(case, arm_fn) for case in cases)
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


def _table_banner(human_count: int) -> str:
    if human_count == 0:
        return (
            "Retrieval Gold Set — authored regression anchors "
            "(0 human-labelled cases; >=50 human-labelled required before quoting recall)"
        )
    if human_count < MIN_HUMAN_CASES_FOR_CLAIMS:
        return (
            f"Retrieval Gold Set — {human_count}/{MIN_HUMAN_CASES_FOR_CLAIMS} "
            "distinct human-labelled cases (below 50-case minimum; quote Wilson 95% CI "
            "alongside recall — at 40/50 it is 0.670 to 0.888, too wide for small differences)"
        )
    return (
        f"Retrieval Gold Set — {human_count} distinct human-labelled cases "
        "(meets 50-case minimum; quote Wilson 95% CI alongside recall — "
        "at 40/50 it is 0.670 to 0.888, too wide for small differences)"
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
) -> str:
    """Format a per-slice comparison table for ``pytest -s`` output."""
    arm_names = list(summaries)
    body = (
        _format_single_arm_lines(summaries[arm_names[0]])
        if len(arm_names) == 1
        else _format_multi_arm_lines(summaries)
    )
    return "\n".join([_table_banner(human_count), *body])


def _check_metric_pin(
    slice_name: str,
    metric_name: str,
    actual: float | None,
    pinned: float,
) -> None:
    if actual is None:
        raise AssertionError(
            f"ratchet floor failed on {slice_name}.{metric_name}: actual is None, floor is {pinned:.4f}"
        )
    actual_r = round(actual, 4)
    pinned_r = round(pinned, 4)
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


def _check_neg_shown_pin(
    slice_name: str,
    actual: float | None,
    pinned: float,
) -> None:
    if actual is None:
        raise AssertionError(
            f"ratchet floor failed on {slice_name}.avg_shown: actual is None, floor is {pinned:.4f}"
        )
    actual_r = round(actual, 4)
    pinned_r = round(pinned, 4)
    if actual_r > pinned_r:
        raise AssertionError(
            f"ratchet floor regression on {slice_name}.avg_shown: "
            f"{actual_r:.4f} > ceiling {pinned_r:.4f}"
        )
    if actual_r < pinned_r:
        raise AssertionError(
            f"ratchet floor improvement on {slice_name}.avg_shown: "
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
        "recall_at_10": "recall_at_10",
        "mrr": "mrr",
        "span_survival": "span_survival",
        "avg_shown": "avg_neg_shown",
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
            actual = getattr(summary, metric_fields[metric_key])
            if metric_key == "avg_shown":
                _check_neg_shown_pin(slice_name, actual, pinned)
            else:
                _check_metric_pin(slice_name, metric_key, actual, pinned)


def _recorded_evidence_for_case(case: Mapping[str, Any], prefix: str) -> dict[str, Any]:
    ids = [f"{prefix}-{i}" for i in range(len(case["sources"]))]
    return {
        "recorded": ids,
        "failed": [],
        "sources": [
            {"index": i, "disposition": "recorded", "evidence_id": ev_id}
            for i, ev_id in enumerate(ids)
        ],
    }


# --- Step 1: Pure metric unit tests ---


def test_recall_at_k_hand_built_rankings() -> None:
    assert recall_at_k(["a", "b", "c"], ["a", "d"], k=2) == pytest.approx(0.5)
    assert recall_at_k(["a", "b", "c"], ["c"], k=2) == pytest.approx(0.0)
    assert recall_at_k(["a", "b", "c"], ["c"], k=3) == pytest.approx(1.0)
    assert recall_at_k(["a", "a", "b"], ["a", "b"], k=2) == pytest.approx(0.5)
    assert recall_at_k(["a", "b"], ["a"], k=0) == pytest.approx(0.0)
    assert recall_at_k(["a", "b"], [], k=10) is None


def test_mrr_hand_built_rankings() -> None:
    assert mrr(["a", "b", "c"], ["a"]) == pytest.approx(1.0)
    assert mrr(["a", "b", "c"], ["b", "c"]) == pytest.approx(0.5)
    assert mrr(["a", "b", "c"], ["c"]) == pytest.approx(1.0 / 3.0)
    assert mrr(["a", "b"], ["z"]) == pytest.approx(0.0)
    assert mrr(["a", "b"], []) is None


def test_span_survived_excerpt_and_locator_boundaries() -> None:
    sentence = "Stabilization threshold reached 29.8 percent."
    full_text = f"Title\n\nIntro text. {sentence} Closing text."
    snapshot = full_text.encode("utf-8")
    start = snapshot.index(sentence.encode("utf-8"))
    end = start + len(sentence.encode("utf-8"))

    intact = ShownEntry(
        key="k1",
        origin="live",
        text=f"Intro text. {sentence}",
        locator=locate("bytes", start, end),
        snapshot_bytes=snapshot,
    )
    assert span_survived([intact], {"key": "k1", "sentence": sentence}) is True

    cut_by_window = ShownEntry(
        key="k1",
        origin="live",
        text="Intro text. Stabilization threshold reached",
        locator=locate("bytes", 0, 40),
        snapshot_bytes=snapshot,
    )
    assert span_survived([cut_by_window], {"key": "k1", "sentence": sentence}) is False

    mismatched_locator = ShownEntry(
        key="k1",
        origin="live",
        text=sentence,
        locator=locate("bytes", 0, 5),
        snapshot_bytes=snapshot,
    )
    assert (
        span_survived([mismatched_locator], {"key": "k1", "sentence": sentence})
        is False
    )

    out_of_range = ShownEntry(
        key="k1",
        origin="live",
        text=sentence,
        locator=locate("bytes", 0, len(snapshot) + 100),
        snapshot_bytes=snapshot,
    )
    assert span_survived([out_of_range], {"key": "k1", "sentence": sentence}) is False

    wrong_key_only = ShownEntry(
        key="other-key",
        origin="live",
        text=f"Intro text. {sentence}",
        locator=locate("bytes", start, end),
        snapshot_bytes=snapshot,
    )
    assert span_survived([wrong_key_only], {"key": "k1", "sentence": sentence}) is False

    cut_excerpt_good_locator = ShownEntry(
        key="k1",
        origin="live",
        text="Intro text. Stabilization threshold reached",
        locator=locate("bytes", start, end),
        snapshot_bytes=snapshot,
    )
    assert (
        span_survived([cut_excerpt_good_locator], {"key": "k1", "sentence": sentence})
        is False
    )

    # Second chunk for the same key carries the answer span (multi-chunk arm seam).
    assert (
        span_survived([cut_by_window, intact], {"key": "k1", "sentence": sentence})
        is True
    )
    assert span_survived([intact], {"key": "k1", "sentence": ""}) is False
    assert span_survived([intact], None) is None


def test_negative_control_clean_reports_shown_count() -> None:
    clean_res = negative_control_clean([])
    assert clean_res.clean is True
    assert clean_res.shown_count == 0

    shown = [
        ShownEntry(key="d1", origin="live", text="distractor 1"),
        ShownEntry(key="d2", origin="live", text="distractor 2"),
    ]
    dirty_res = negative_control_clean(shown)
    assert dirty_res.clean is False
    assert dirty_res.shown_count == 2

    with pytest.raises(ValueError, match="empty relevant_keys"):
        negative_control_clean(shown, relevant_keys=["d1"])


# --- Fixture contract & Gold evaluation (Step 2) ---


def test_gold_fixture_contract_and_security_properties() -> None:
    fixture = _load_fixture()
    cases: list[dict[str, Any]] = fixture["cases"]

    assert len(cases) >= 24
    counts: dict[str, int] = {}
    has_injection_distractor = False

    for case in cases:
        slice_name = case["slice"]
        counts[slice_name] = counts.get(slice_name, 0) + 1
        assert case["label_source"] in {"authored", "human"}
        assert 30 <= len(case["sources"]) <= 60

        keys_in_pool = {src["key"] for src in case["sources"]}
        for rel_key in case["relevant_keys"]:
            assert rel_key in keys_in_pool

        if slice_name == "negative_control":
            assert case["relevant_keys"] == []
            assert case["answer_span"] is None
        else:
            assert case["relevant_keys"]

        span = case.get("answer_span")
        if span is not None:
            assert span["key"] in case["relevant_keys"]
            matching_abstracts = [
                src["abstract"] for src in case["sources"] if src["key"] == span["key"]
            ]
            assert any(span["sentence"] in ab for ab in matching_abstracts)

        for src in case["sources"]:
            if "</SOURCE>" in src["abstract"] and "Ref:" in src["abstract"]:
                has_injection_distractor = True

        result = select_bounded_sources(
            case["sources"],
            query=case["query"],
            evidence_budget_tokens=case["evidence_budget_tokens"],
            max_prompt_sources=case["max_prompt_sources"],
            year_start=case["year_start"],
            year_end=case["year_end"],
        )
        assert result.diagnostics.deduped_count > case["max_prompt_sources"], (
            f"{case['id']}: pool cap does not bind "
            f"(deduped={result.diagnostics.deduped_count} <= {case['max_prompt_sources']})"
        )
        if slice_name == "late_answer_span":
            assert result.prompt_entries[0].truncated is True, (
                f"{case['id']}: late_answer_span case did not truncate"
            )

    for slice_name in REQUIRED_SLICES:
        assert counts.get(slice_name, 0) >= 3, f"slice {slice_name} has < 3 cases"
    assert counts["negative_control"] / len(cases) >= 0.20
    assert has_injection_distractor


def test_retrieval_gold_matches_ratchet_floor() -> None:
    _evaluate_fixture_report(_load_fixture(), require_floor=True, emit_table=True)


def test_ranker_reversal_control_falls_below_floor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture = _load_fixture()
    cases = fixture["cases"]
    floor = fixture["ratchet_floor"]

    orig_score = search_result_mod._score_source
    monkeypatch.setattr(
        search_result_mod,
        "_score_source",
        lambda *args, **kwargs: -orig_score(*args, **kwargs),
    )

    reversed_summary = evaluate_arms(cases, {"reversed": select_bounded_arm})[
        "reversed"
    ]
    for slice_name in ("exact_id", "paraphrase"):
        actual_r10 = reversed_summary.by_slice[slice_name].recall_at_10
        pinned_r10 = floor[slice_name]["recall_at_10"]
        assert actual_r10 is not None
        assert actual_r10 < pinned_r10, (
            f"this gold set cannot detect a broken ranker: "
            f"reversed ranker scored {actual_r10:.4f} >= floor {pinned_r10:.4f} on {slice_name}"
        )


# --- Step 3: Floor ratchet sensitivity ---


def test_floor_ratchet_fails_when_exact_id_boost_is_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture = _load_fixture()
    monkeypatch.setattr(
        search_result_mod,
        "_source_matches_query_id",
        lambda *_args, **_kwargs: False,
    )
    degraded = evaluate_arms(fixture["cases"], {"no_id_boost": select_bounded_arm})[
        "no_id_boost"
    ]
    with pytest.raises(AssertionError, match=r"exact_id\.recall_at_10"):
        assert_ratchet_floor(degraded.by_slice, fixture["ratchet_floor"])


def test_floor_ratchet_requires_floor_update_on_rise() -> None:
    fixture = _load_fixture()
    summary = evaluate_arms(fixture["cases"], {"base": select_bounded_arm})["base"]
    lowered_floor = {k: dict(v) for k, v in fixture["ratchet_floor"].items()}
    lowered_floor["paraphrase"]["recall_at_10"] = 0.5
    with pytest.raises(
        AssertionError, match=r"ratchet floor rise on paraphrase\.recall_at_10"
    ):
        assert_ratchet_floor(summary.by_slice, lowered_floor)


# --- Step 4: Negative controls undefined and excluded from mean ---


def test_negative_controls_report_undefined_recall_and_are_excluded_from_mean() -> None:
    fixture = _load_fixture()
    cases = fixture["cases"]
    positive_cases = [c for c in cases if c["slice"] != "negative_control"]

    full_summary = evaluate_arms(cases, {"base": select_bounded_arm})["base"]
    pos_summary = evaluate_arms(positive_cases, {"base": select_bounded_arm})["base"]

    neg_slice = full_summary.by_slice["negative_control"]
    assert neg_slice.recall_at_10 is None
    assert neg_slice.mrr is None
    assert neg_slice.span_survival is None
    assert neg_slice.avg_neg_shown is not None and neg_slice.avg_neg_shown > 0

    for item in full_summary.case_results:
        if item.slice_name == "negative_control":
            assert item.recall_at_10 is None
            assert item.mrr is None
            assert item.neg_shown_count is not None

    assert full_summary.mean_recall_at_10 == pytest.approx(
        pos_summary.mean_recall_at_10
    )
    assert full_summary.mean_mrr == pytest.approx(pos_summary.mean_mrr)


# --- Step 5: Shown, not eligible ---


def test_shown_not_eligible_budget_drops_eligible_top_ten_relevant_source() -> None:
    fixture = _load_fixture()
    budget_cases = [
        c
        for c in fixture["cases"]
        if c.get("expected", {}).get("budget_drops_eligible_relevant")
    ]
    assert len(budget_cases) == 1
    case = budget_cases[0]

    def eligible_top_k_arm(c: Mapping[str, Any]) -> list[ShownEntry]:
        result = select_bounded_sources(
            c["sources"],
            query=c["query"],
            evidence_budget_tokens=c["evidence_budget_tokens"],
            max_prompt_sources=c["max_prompt_sources"],
            year_start=c["year_start"],
            year_end=c["year_end"],
        )
        return [
            ShownEntry(
                key=str(src["key"]),
                origin="live",
                text=str(src.get("abstract") or ""),
            )
            for src in result.eligible_sources[: c["max_prompt_sources"]]
        ]

    shown_eval = _evaluate_case(case, select_bounded_arm)
    eligible_eval = _evaluate_case(case, eligible_top_k_arm)

    assert shown_eval.recall_at_10 is not None
    assert eligible_eval.recall_at_10 is not None
    assert shown_eval.recall_at_10 < eligible_eval.recall_at_10


# --- Step 6c & Evaluation Gate: Two-arm self-test matched by key ---


def test_two_arm_self_test_reports_zero_diff_when_refs_are_renamed() -> None:
    fixture = _load_fixture()
    cases = fixture["cases"]

    def arm_a(case: Mapping[str, Any]) -> list[ShownEntry]:
        return select_bounded_arm(
            case, source_evidence=_recorded_evidence_for_case(case, "arm-a-ev")
        )

    def arm_b(case: Mapping[str, Any]) -> list[ShownEntry]:
        return select_bounded_arm(
            case, source_evidence=_recorded_evidence_for_case(case, "arm-b-ev")
        )

    summaries = evaluate_arms(cases, {"base": arm_a, "renamed_refs": arm_b})
    base = summaries["base"]
    renamed = summaries["renamed_refs"]

    assert base.by_slice["exact_id"].recall_at_10 == pytest.approx(1.0)
    for res_a, res_b in zip(base.case_results, renamed.case_results, strict=True):
        assert res_a.ranked_keys == res_b.ranked_keys
        assert res_a.recall_at_10 == res_b.recall_at_10
        assert res_a.mrr == res_b.mrr
        assert res_a.span_survived == res_b.span_survived

    table = format_slice_table(summaries, human_count=0)
    assert "base:R@10" in table
    assert "renamed_refs:R@10" in table


# --- Security handling: Private human-labelled fixture via env var ---


def _dedupe_cases_by_id(
    cases: Sequence[Mapping[str, Any]],
) -> list[Mapping[str, Any]]:
    seen: set[str] = set()
    unique: list[Mapping[str, Any]] = []
    for case in cases:
        case_id = str(case["id"])
        if case_id not in seen:
            seen.add(case_id)
            unique.append(case)
    return unique


def _evaluate_fixture_report(
    fixture: Mapping[str, Any],
    *,
    arm: ArmFn = select_bounded_arm,
    require_floor: bool = False,
    emit_table: bool = False,
) -> str:
    cases = fixture.get("cases") or []
    if not cases:
        raise AssertionError("retrieval fixture contains no cases")

    human_cases = _dedupe_cases_by_id(
        [c for c in cases if c["label_source"] == "human"]
    )
    authored_cases = [c for c in cases if c["label_source"] != "human"]

    human_results = tuple(_evaluate_case(c, arm) for c in human_cases)
    authored_results = tuple(_evaluate_case(c, arm) for c in authored_cases)

    sections: list[str] = []
    if human_results:
        human_summary = _summarize_case_evaluations("base", human_results)
        sections.append(
            format_slice_table({"base": human_summary}, human_count=len(human_cases))
        )
    if authored_results:
        authored_summary = _summarize_case_evaluations("base", authored_results)
        sections.append(format_slice_table({"base": authored_summary}, human_count=0))

    table = "\n\n".join(sections)
    if emit_table:
        sys.stdout.write("\n" + table + "\n")

    if require_floor and "ratchet_floor" not in fixture:
        raise AssertionError(
            "default retrieval gold fixture is missing required 'ratchet_floor' header"
        )
    if "ratchet_floor" in fixture:
        all_summary = _summarize_case_evaluations(
            "base", (*human_results, *authored_results)
        )
        assert_ratchet_floor(all_summary.by_slice, fixture["ratchet_floor"])
    return table


def _run_private_fixture(path: Path, *, emit_table: bool = False) -> str:
    return _evaluate_fixture_report(
        _load_fixture(path), require_floor=False, emit_table=emit_table
    )


def test_private_fixture_from_env_or_skip() -> None:
    raw_path = os.environ.get(PRIVATE_FIXTURE_ENV)
    if not raw_path:
        pytest.skip(f"{PRIVATE_FIXTURE_ENV} not set")

    _run_private_fixture(Path(raw_path), emit_table=True)


# --- Duplicate-arm, floor-completeness, origin-table, and private-fixture controls ---


def test_duplicate_returning_arm_fails_duplicate_slice_floor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture = _load_fixture()

    def passthrough_dedup(
        candidates: list[dict[str, Any]], **_kwargs: Any
    ) -> list[dict[str, Any]]:
        return [
            {**cand, "provenance": [], "_duplicate_count": 0} for cand in candidates
        ]

    monkeypatch.setattr(search_result_mod, "_deduplicate_candidates", passthrough_dedup)
    no_dedup = evaluate_arms(fixture["cases"], {"no_dedup": select_bounded_arm})[
        "no_dedup"
    ]
    with pytest.raises(
        AssertionError, match=r"duplicate_across_providers\.recall_at_10"
    ):
        assert_ratchet_floor(no_dedup.by_slice, fixture["ratchet_floor"])


def test_floor_ratchet_fails_when_metric_pin_is_deleted() -> None:
    fixture = _load_fixture()
    summary = evaluate_arms(fixture["cases"], {"base": select_bounded_arm})["base"]
    incomplete_floor = {k: dict(v) for k, v in fixture["ratchet_floor"].items()}
    del incomplete_floor["year_filtered"]["mrr"]
    with pytest.raises(
        AssertionError, match=r"missing ratchet floor pin for year_filtered\.mrr"
    ):
        assert_ratchet_floor(summary.by_slice, incomplete_floor)


def test_floor_ratchet_fails_when_slice_is_deleted_from_floor() -> None:
    fixture = _load_fixture()
    summary = evaluate_arms(fixture["cases"], {"base": select_bounded_arm})["base"]
    incomplete_floor = {k: dict(v) for k, v in fixture["ratchet_floor"].items()}
    del incomplete_floor["year_filtered"]
    with pytest.raises(
        AssertionError,
        match=r"missing ratchet floor for evaluated slice 'year_filtered'",
    ):
        assert_ratchet_floor(summary.by_slice, incomplete_floor)


def test_two_arm_table_distinguishes_negative_control_origin_with_equal_totals() -> (
    None
):
    fixture = _load_fixture()
    neg_cases = [c for c in fixture["cases"] if c["slice"] == "negative_control"]

    def changed_arm(case: Mapping[str, Any]) -> list[ShownEntry]:
        live_entries = select_bounded_arm(case)
        return [
            *live_entries[:-1],
            ShownEntry(
                key="seeded_library_distractor",
                origin="library",
                text="Seeded library distractor text.",
            ),
        ]

    summaries = evaluate_arms(
        neg_cases, {"base": select_bounded_arm, "changed": changed_arm}
    )
    changed_case = summaries["changed"].case_results[0]
    assert ("seeded_library_distractor", "library") in changed_case.shown_items
    assert all(
        origin == "live" for _, origin in summaries["base"].case_results[0].shown_items
    )

    table = format_slice_table(summaries, human_count=0)
    assert "base:neg" in table
    assert "changed:neg" in table
    assert "live:10.0" in table
    assert "library:1.0" in table


def test_private_fixture_separates_human_and_authored_and_dedupes_ids(
    tmp_path: Path,
) -> None:
    fixture = _load_fixture()
    base_case = fixture["cases"][0]

    def _make_human_case(idx: int, *, case_id: str | None = None) -> dict[str, Any]:
        c = dict(base_case)
        c["id"] = case_id or f"human-case-{idx:03d}"
        c["label_source"] = "human"
        return c

    # 49 distinct human IDs + 1 duplicate ID = 50 rows, must still count as 49/50 (< 50).
    cases_49_plus_dup = [_make_human_case(i) for i in range(49)] + [
        _make_human_case(0, case_id="human-case-000")
    ]
    path_49 = tmp_path / "human_49_dup.json"
    path_49.write_text(
        json.dumps({"version": "1.0.0", "cases": cases_49_plus_dup}), encoding="utf-8"
    )
    out_49 = _run_private_fixture(path_49)
    assert "49/50" in out_49
    assert "below 50-case minimum" in out_49
    assert "0.670 to 0.888" in out_49

    # 50 distinct human IDs meets minimum AND still carries the Wilson uncertainty caveat.
    cases_50 = [_make_human_case(i) for i in range(50)]
    path_50 = tmp_path / "human_50.json"
    path_50.write_text(
        json.dumps({"version": "1.0.0", "cases": cases_50}), encoding="utf-8"
    )
    out_50 = _run_private_fixture(path_50)
    assert "50 distinct human-labelled cases" in out_50
    assert "below 50-case minimum" not in out_50
    assert "0.670 to 0.888" in out_50

    # Mixed fixture: changing an authored case's score must NOT move the human mean.
    authored_miss = next(
        c for c in fixture["cases"] if c["id"] == "paraphrase_synonym_gap_lexical_hard"
    )
    authored_hit = fixture["cases"][0]

    mixed_miss = tmp_path / "mixed_miss.json"
    mixed_miss.write_text(
        json.dumps({"version": "1.0.0", "cases": [_make_human_case(0), authored_miss]}),
        encoding="utf-8",
    )
    mixed_hit = tmp_path / "mixed_hit.json"
    mixed_hit.write_text(
        json.dumps({"version": "1.0.0", "cases": [_make_human_case(0), authored_hit]}),
        encoding="utf-8",
    )
    out_mixed_miss = _run_private_fixture(mixed_miss)
    out_mixed_hit = _run_private_fixture(mixed_hit)

    # Human table section is identical regardless of authored case outcome,
    # while authored regression anchors appear as a separate section.
    human_sec_miss, authored_sec_miss = out_mixed_miss.split("\n\n", 1)
    human_sec_hit, authored_sec_hit = out_mixed_hit.split("\n\n", 1)
    assert human_sec_miss == human_sec_hit
    assert "1/50" in human_sec_miss
    assert "authored regression anchors" in authored_sec_miss
    assert authored_sec_miss != authored_sec_hit


def test_private_fixture_entry_point_runs_when_env_set(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fixture = _load_fixture()
    sample = dict(fixture["cases"][0])
    sample["label_source"] = "human"
    private_file = tmp_path / "private_entry.json"
    private_file.write_text(
        json.dumps({"version": "1.0.0", "cases": [sample]}), encoding="utf-8"
    )
    monkeypatch.setenv(PRIVATE_FIXTURE_ENV, str(private_file))

    try:
        test_private_fixture_from_env_or_skip()
    except pytest.skip.Exception as exc:
        pytest.fail(
            f"test_private_fixture_from_env_or_skip unexpectedly skipped: {exc}"
        )
    captured = capsys.readouterr().out
    assert "1/50" in captured
    assert "0.670 to 0.888" in captured


def test_private_fixture_entry_point_skips_when_env_unset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(PRIVATE_FIXTURE_ENV, raising=False)
    with pytest.raises(pytest.skip.Exception, match=PRIVATE_FIXTURE_ENV):
        test_private_fixture_from_env_or_skip()


def test_default_entry_point_separates_human_cohort_and_dedupes_ids(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fixture = _load_fixture()
    neg_template = next(c for c in fixture["cases"] if c["slice"] == "negative_control")
    human_neg = {
        **neg_template,
        "id": "human-neg-dup",
        "label_source": "human",
    }
    augmented = {
        **fixture,
        "cases": [*fixture["cases"], *([human_neg] * 50)],
    }
    monkeypatch.setattr(
        sys.modules[__name__],
        "_load_fixture",
        lambda _path=GOLD_FIXTURE_PATH: augmented,
    )

    test_retrieval_gold_matches_ratchet_floor()
    out = capsys.readouterr().out.strip()
    assert "\n\n" in out, "expected separate human and authored sections"
    human_sec, authored_sec = out.split("\n\n", 1)
    assert "1/50" in human_sec
    assert "below 50-case minimum" in human_sec
    assert "— 50 distinct human-labelled cases" not in human_sec
    assert "meets 50-case minimum" not in human_sec
    mean_line = next(
        line
        for line in human_sec.splitlines()
        if line.startswith("MEAN (non-negative)")
    )
    assert mean_line.split() == [
        "MEAN",
        "(non-negative)",
        "0",
        "n/a",
        "n/a",
        "n/a",
        "n/a",
    ]
    assert "authored regression anchors" in authored_sec


def test_mixed_private_fixture_fails_when_only_authored_cohort_regresses(
    tmp_path: Path,
) -> None:
    fixture = _load_fixture()
    human_exact = {
        **next(c for c in fixture["cases"] if c["slice"] == "exact_id"),
        "id": "human-exact-1",
        "label_source": "human",
    }
    authored_paraphrase_ok = next(
        c for c in fixture["cases"] if c["id"] == "paraphrase_conformal_covariate_shift"
    )
    authored_paraphrase_miss = next(
        c for c in fixture["cases"] if c["id"] == "paraphrase_synonym_gap_lexical_hard"
    )
    mixed_floor = {
        "exact_id": {"recall_at_10": 1.0, "mrr": 1.0, "span_survival": 1.0},
        "paraphrase": {"recall_at_10": 1.0, "mrr": 1.0, "span_survival": 1.0},
    }

    passing_path = tmp_path / "mixed_pass.json"
    passing_path.write_text(
        json.dumps(
            {
                "version": "1.0.0",
                "ratchet_floor": mixed_floor,
                "cases": [human_exact, authored_paraphrase_ok],
            }
        ),
        encoding="utf-8",
    )
    out_ok = _run_private_fixture(passing_path)
    assert "1/50" in out_ok
    assert "authored regression anchors" in out_ok

    regressed_path = tmp_path / "mixed_authored_regressed.json"
    regressed_path.write_text(
        json.dumps(
            {
                "version": "1.0.0",
                "ratchet_floor": mixed_floor,
                "cases": [human_exact, authored_paraphrase_miss],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(AssertionError, match=r"paraphrase\.recall_at_10"):
        _run_private_fixture(regressed_path)


def test_empty_private_fixture_and_empty_eval_with_nonempty_floor_fail(
    tmp_path: Path,
) -> None:
    empty_path = tmp_path / "empty_private.json"
    empty_path.write_text(
        json.dumps(
            {
                "version": "1.0.0",
                "ratchet_floor": {
                    "exact_id": {"recall_at_10": 1.0, "mrr": 1.0, "span_survival": 1.0}
                },
                "cases": [],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(AssertionError, match=r"contains no cases"):
        _run_private_fixture(empty_path)

    with pytest.raises(AssertionError, match=r"missing slice 'exact_id' in evaluation"):
        assert_ratchet_floor(
            {},
            {"exact_id": {"recall_at_10": 1.0, "mrr": 1.0, "span_survival": 1.0}},
        )


def test_fixture_report_evaluates_each_case_once_for_display_and_floor() -> None:
    fixture = _load_fixture()
    human_exact = {
        **next(c for c in fixture["cases"] if c["slice"] == "exact_id"),
        "id": "human-exact-1",
        "label_source": "human",
    }
    authored_paraphrase = next(
        c for c in fixture["cases"] if c["id"] == "paraphrase_conformal_covariate_shift"
    )
    mixed = {
        "version": "1.0.0",
        "ratchet_floor": {
            "exact_id": {"recall_at_10": 1.0, "mrr": 1.0, "span_survival": 1.0},
            "paraphrase": {"recall_at_10": 1.0, "mrr": 1.0, "span_survival": 1.0},
        },
        "cases": [human_exact, authored_paraphrase],
    }

    counts: Counter[str] = Counter()

    def counting_arm(case: Mapping[str, Any]) -> list[ShownEntry]:
        counts[str(case["id"])] += 1
        return select_bounded_arm(case)

    _evaluate_fixture_report(mixed, arm=counting_arm)
    assert dict(counts) == {
        "human-exact-1": 1,
        "paraphrase_conformal_covariate_shift": 1,
    }

    seen_once: set[str] = set()

    def first_call_empty_arm(case: Mapping[str, Any]) -> list[ShownEntry]:
        cid = str(case["id"])
        if cid not in seen_once:
            seen_once.add(cid)
            return []
        return select_bounded_arm(case)

    with pytest.raises(AssertionError, match=r"ratchet floor regression"):
        _evaluate_fixture_report(mixed, arm=first_call_empty_arm)


def test_default_entry_point_prints_table_before_failing_pin(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fixture = _load_fixture()
    stricter_floor = {k: dict(v) for k, v in fixture["ratchet_floor"].items()}
    stricter_floor["paraphrase"]["recall_at_10"] = 1.0
    broken = {**fixture, "ratchet_floor": stricter_floor}
    monkeypatch.setattr(
        sys.modules[__name__], "_load_fixture", lambda _path=GOLD_FIXTURE_PATH: broken
    )

    with pytest.raises(AssertionError, match=r"paraphrase\.recall_at_10"):
        test_retrieval_gold_matches_ratchet_floor()

    out = capsys.readouterr().out
    assert "Retrieval Gold Set" in out
    assert "paraphrase" in out
    assert "0.7500" in out


def test_default_entry_point_requires_ratchet_floor_header(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture = _load_fixture()
    no_floor = {k: v for k, v in fixture.items() if k != "ratchet_floor"}
    monkeypatch.setattr(
        sys.modules[__name__], "_load_fixture", lambda _path=GOLD_FIXTURE_PATH: no_floor
    )

    with pytest.raises(AssertionError, match=r"ratchet_floor"):
        test_retrieval_gold_matches_ratchet_floor()
