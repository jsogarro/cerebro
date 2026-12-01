"""Retrieval gold set, deterministic retrieval metrics, and discrimination controls."""

from __future__ import annotations

import json
import os
import sys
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
    recall_at_10: float | None
    mrr: float | None
    span_survived: bool | None
    neg_shown_count: int | None


@dataclass(frozen=True, slots=True)
class SliceSummary:
    slice_name: str
    count: int
    recall_at_10: float | None
    mrr: float | None
    span_survival: float | None
    avg_neg_shown: float | None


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
    ranked_keys = tuple(entry.key for entry in shown)
    relevant_keys = case["relevant_keys"]
    r10 = recall_at_k(ranked_keys, relevant_keys, k=10)
    mrr_val = mrr(ranked_keys, relevant_keys)
    span_val = span_survived(shown, case.get("answer_span"))
    neg_shown = (
        negative_control_clean(shown, relevant_keys).shown_count
        if not relevant_keys
        else None
    )
    return CaseEvaluation(
        case_id=str(case["id"]),
        slice_name=str(case["slice"]),
        ranked_keys=ranked_keys,
        recall_at_10=r10,
        mrr=mrr_val,
        span_survived=span_val,
        neg_shown_count=neg_shown,
    )


def evaluate_arms(
    cases: Sequence[Mapping[str, Any]],
    arms: Mapping[str, ArmFn],
) -> dict[str, ArmSummary]:
    """Run one or more named arms over ``cases`` and aggregate per-slice metrics."""
    summaries: dict[str, ArmSummary] = {}
    for arm_name, arm_fn in arms.items():
        results = tuple(_evaluate_case(case, arm_fn) for case in cases)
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
            )

        summaries[arm_name] = ArmSummary(
            name=arm_name,
            by_slice=by_slice,
            case_results=results,
            mean_recall_at_10=_mean_defined([c.recall_at_10 for c in results]),
            mean_mrr=_mean_defined([c.mrr for c in results]),
            mean_span_survival=_mean_defined(
                [
                    None if c.span_survived is None else float(c.span_survived)
                    for c in results
                ]
            ),
        )
    return summaries


def _fmt_metric(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def format_slice_table(
    summaries: Mapping[str, ArmSummary],
    *,
    human_count: int,
) -> str:
    """Format a per-slice comparison table for ``pytest -s`` output."""
    arm_names = list(summaries)
    if human_count == 0:
        banner = (
            "Retrieval Gold Set — authored regression anchors "
            "(0 human-labelled cases; >=50 human-labelled required before quoting recall)"
        )
    elif human_count < MIN_HUMAN_CASES_FOR_CLAIMS:
        banner = (
            f"Retrieval Gold Set — {human_count}/{MIN_HUMAN_CASES_FOR_CLAIMS} "
            "human-labelled cases (below 50-case minimum; at 40/50 Wilson 95% CI "
            "is 0.670 to 0.888, too wide for small differences)"
        )
    else:
        banner = f"Retrieval Gold Set — {human_count} human-labelled cases"

    first = summaries[arm_names[0]]
    slice_names = list(first.by_slice)
    single = len(arm_names) == 1

    if single:
        header = (
            f"{'slice':28s} {'n':>3s} {'recall@10':>10s} {'MRR':>8s} "
            f"{'span':>8s} {'neg_shown':>10s}"
        )
    else:
        col_w = max(10, *(len(a) + 6 for a in arm_names))
        metric_cols = " ".join(
            f"{a + ':R@10':>{col_w}s} {a + ':MRR':>{col_w}s} {a + ':span':>{col_w}s}"
            for a in arm_names
        )
        header = f"{'slice':28s} {'n':>3s} {metric_cols}"

    lines = [banner, header, "-" * len(header)]
    for slice_name in slice_names:
        count = first.by_slice[slice_name].count
        if single:
            s = first.by_slice[slice_name]
            lines.append(
                f"{slice_name:28s} {count:3d} {_fmt_metric(s.recall_at_10):>10s} "
                f"{_fmt_metric(s.mrr):>8s} {_fmt_metric(s.span_survival):>8s} "
                f"{_fmt_metric(s.avg_neg_shown):>10s}"
            )
        else:
            vals = " ".join(
                f"{_fmt_metric(summaries[a].by_slice[slice_name].recall_at_10):>{col_w}s} "
                f"{_fmt_metric(summaries[a].by_slice[slice_name].mrr):>{col_w}s} "
                f"{_fmt_metric(summaries[a].by_slice[slice_name].span_survival):>{col_w}s}"
                for a in arm_names
            )
            lines.append(f"{slice_name:28s} {count:3d} {vals}")

    non_neg_count = sum(1 for c in first.case_results if c.recall_at_10 is not None)
    lines.append("-" * len(header))
    if single:
        lines.append(
            f"{'MEAN (non-negative)':28s} {non_neg_count:3d} "
            f"{_fmt_metric(first.mean_recall_at_10):>10s} "
            f"{_fmt_metric(first.mean_mrr):>8s} "
            f"{_fmt_metric(first.mean_span_survival):>8s} {'n/a':>10s}"
        )
    else:
        mean_vals = " ".join(
            f"{_fmt_metric(summaries[a].mean_recall_at_10):>{col_w}s} "
            f"{_fmt_metric(summaries[a].mean_mrr):>{col_w}s} "
            f"{_fmt_metric(summaries[a].mean_span_survival):>{col_w}s}"
            for a in arm_names
        )
        lines.append(f"{'MEAN (non-negative)':28s} {non_neg_count:3d} {mean_vals}")
    return "\n".join(lines)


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


def assert_ratchet_floor(
    by_slice: Mapping[str, SliceSummary],
    floor: Mapping[str, Mapping[str, float]],
) -> None:
    """Enforce exact per-slice ratchet floor: drops fail, rises require updating the floor."""
    metric_fields = {
        "recall_at_10": "recall_at_10",
        "mrr": "mrr",
        "span_survival": "span_survival",
        "avg_shown": "avg_neg_shown",
    }
    for slice_name, pinned_metrics in floor.items():
        assert slice_name in by_slice, f"missing slice {slice_name!r} in evaluation"
        summary = by_slice[slice_name]
        for metric_key, pinned in pinned_metrics.items():
            attr = metric_fields[metric_key]
            actual = getattr(summary, attr)
            if metric_key == "avg_shown":
                # For negative controls, showing MORE sources is a regression; showing fewer is a rise to pin.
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
    fixture = _load_fixture()
    cases = fixture["cases"]
    human_count = sum(1 for c in cases if c["label_source"] == "human")

    summaries = evaluate_arms(cases, {"base": select_bounded_arm})
    sys.stdout.write(
        "\n" + format_slice_table(summaries, human_count=human_count) + "\n"
    )

    assert_ratchet_floor(summaries["base"].by_slice, fixture["ratchet_floor"])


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


def _run_private_fixture(path: Path) -> str:
    fixture = _load_fixture(path)
    cases = fixture["cases"]
    human_count = sum(1 for c in cases if c["label_source"] == "human")
    summaries = evaluate_arms(cases, {"base": select_bounded_arm})
    table = format_slice_table(summaries, human_count=human_count)
    if "ratchet_floor" in fixture:
        assert_ratchet_floor(summaries["base"].by_slice, fixture["ratchet_floor"])
    return table


def test_private_fixture_from_env_or_skip() -> None:
    raw_path = os.environ.get(PRIVATE_FIXTURE_ENV)
    if not raw_path:
        pytest.skip(f"{PRIVATE_FIXTURE_ENV} not set")

    sys.stdout.write("\n" + _run_private_fixture(Path(raw_path)) + "\n")


def test_private_fixture_loader_warns_below_fifty_human_cases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = _load_fixture()
    sample = dict(fixture["cases"][0])
    sample["label_source"] = "human"
    private_file = tmp_path / "private_gold.json"
    private_file.write_text(
        json.dumps({"version": "1.0.0", "cases": [sample]}), encoding="utf-8"
    )
    monkeypatch.setenv(PRIVATE_FIXTURE_ENV, str(private_file))

    table = _run_private_fixture(Path(os.environ[PRIVATE_FIXTURE_ENV]))
    assert "1/50 human-labelled cases" in table
    assert "0.670 to 0.888" in table
