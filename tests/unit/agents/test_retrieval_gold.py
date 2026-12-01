"""Tests for authored regression anchors (no human labels yet) and retrieval metrics."""

from __future__ import annotations

import copy
import json
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from src.core.acquisition import search_result as search_result_mod
from src.core.acquisition.resolution import locate
from src.core.acquisition.search_result import _tokenize, select_bounded_sources
from tests.fixtures.retrieval_harness import (
    DEFAULT_MIN_HUMAN_CASES,
    PRIVATE_FIXTURE_ENV,
    REQUIRED_SLICES,
    assert_ratchet_floor,
    evaluate_arms,
    evaluate_case,
    evaluate_fixture_report,
    format_slice_table,
    load_fixture,
    resolve_private_fixture_path,
    run_default_report,
    run_private_report,
    select_bounded_arm,
)
from tests.fixtures.retrieval_metrics import (
    ShownEntry,
    mrr,
    negative_control_clean,
    recall_at_k,
    span_survived,
)

_FIXTURE_CASES = load_fixture()["cases"]
_SPAN_SENTENCE = "Stabilization threshold reached 29.8 percent."
_SPAN_FULL_TEXT = f"Title\n\nIntro text. {_SPAN_SENTENCE} Closing text."
_SPAN_SNAPSHOT = _SPAN_FULL_TEXT.encode("utf-8")
_SPAN_START = _SPAN_SNAPSHOT.index(_SPAN_SENTENCE.encode("utf-8"))
_SPAN_END = _SPAN_START + len(_SPAN_SENTENCE.encode("utf-8"))
_SPAN_LOCATOR = locate("bytes", _SPAN_START, _SPAN_END)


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


def _invoke_private_fixture_entry(env: Mapping[str, str] | None = None) -> str:
    path = resolve_private_fixture_path(env)
    if path is None:
        pytest.skip(f"{PRIVATE_FIXTURE_ENV} not set")
    return run_private_report(path, emit_table=True)


# --- Metric unit tests ---


def test_recall_at_k_hand_built_rankings() -> None:
    assert recall_at_k(["a", "b", "c"], ["a", "d"], k=2) == pytest.approx(0.5)
    assert recall_at_k(["a", "b", "c"], ["c"], k=2) == pytest.approx(0.0)
    assert recall_at_k(["a", "b", "c"], ["c"], k=3) == pytest.approx(1.0)
    assert recall_at_k(["a", "a", "b"], ["a", "b"], k=2) == pytest.approx(0.5)
    assert recall_at_k(["a", "b"], ["a"], k=0) == pytest.approx(0.0)
    assert recall_at_k(["a", "b"], ["a"], k=-1) == pytest.approx(0.0)
    assert recall_at_k(["a", "b"], ["a", "b"], k=10) == pytest.approx(1.0)
    assert recall_at_k(["a", "b"], [], k=10) is None


def test_mrr_hand_built_rankings() -> None:
    assert mrr(["a", "b", "c"], ["a"]) == pytest.approx(1.0)
    assert mrr(["a", "b", "c"], ["b", "c"]) == pytest.approx(0.5)
    assert mrr(["a", "b", "c"], ["c"]) == pytest.approx(1.0 / 3.0)
    assert mrr(["a", "b"], ["z"]) == pytest.approx(0.0)
    assert mrr(["a", "b"], []) is None


@pytest.mark.parametrize(
    ("entries", "answer_span", "expected"),
    [
        pytest.param(
            [
                ShownEntry(
                    key="k1",
                    origin="live",
                    text=f"Intro text. {_SPAN_SENTENCE}",
                    locator=_SPAN_LOCATOR,
                    snapshot_bytes=_SPAN_SNAPSHOT,
                )
            ],
            {"key": "k1", "sentence": _SPAN_SENTENCE},
            True,
            id="shown_intact_and_resolved",
        ),
        pytest.param(
            [
                ShownEntry(
                    key="other-key",
                    origin="live",
                    text=f"Intro text. {_SPAN_SENTENCE}",
                    locator=_SPAN_LOCATOR,
                    snapshot_bytes=_SPAN_SNAPSHOT,
                )
            ],
            {"key": "k1", "sentence": _SPAN_SENTENCE},
            None,
            id="key_not_shown_returns_none",
        ),
        pytest.param(
            [
                ShownEntry(
                    key="k1",
                    origin="live",
                    text="Intro text. Stabilization threshold reached",
                    locator=locate("bytes", 0, 40),
                    snapshot_bytes=_SPAN_SNAPSHOT,
                )
            ],
            {"key": "k1", "sentence": _SPAN_SENTENCE},
            False,
            id="cut_by_excerpt_and_locator",
        ),
        pytest.param(
            [
                ShownEntry(
                    key="k1",
                    origin="live",
                    text="Intro text. Stabilization threshold reached",
                    locator=_SPAN_LOCATOR,
                    snapshot_bytes=_SPAN_SNAPSHOT,
                )
            ],
            {"key": "k1", "sentence": _SPAN_SENTENCE},
            False,
            id="cut_excerpt_with_valid_locator",
        ),
        pytest.param(
            [
                ShownEntry(
                    key="k1",
                    origin="live",
                    text=_SPAN_SENTENCE,
                    locator=locate("bytes", 0, 5),
                    snapshot_bytes=_SPAN_SNAPSHOT,
                )
            ],
            {"key": "k1", "sentence": _SPAN_SENTENCE},
            False,
            id="locator_resolves_wrong_bytes",
        ),
        pytest.param(
            [
                ShownEntry(
                    key="k1",
                    origin="live",
                    text=_SPAN_SENTENCE,
                    locator=locate("bytes", 0, len(_SPAN_SNAPSHOT) + 100),
                    snapshot_bytes=_SPAN_SNAPSHOT,
                )
            ],
            {"key": "k1", "sentence": _SPAN_SENTENCE},
            False,
            id="locator_out_of_range",
        ),
        pytest.param(
            [
                ShownEntry(
                    key="k1",
                    origin="live",
                    text=_SPAN_SENTENCE,
                    locator=None,
                    snapshot_bytes=_SPAN_SNAPSHOT,
                )
            ],
            {"key": "k1", "sentence": _SPAN_SENTENCE},
            False,
            id="locator_is_none",
        ),
        pytest.param(
            [
                ShownEntry(
                    key="k1",
                    origin="live",
                    text=_SPAN_SENTENCE,
                    locator=_SPAN_LOCATOR,
                    snapshot_bytes=None,
                )
            ],
            {"key": "k1", "sentence": _SPAN_SENTENCE},
            False,
            id="snapshot_bytes_is_none",
        ),
        pytest.param(
            [
                ShownEntry(
                    key="k1",
                    origin="live",
                    text=_SPAN_SENTENCE,
                    locator="not-a-valid-locator",
                    snapshot_bytes=_SPAN_SNAPSHOT,
                )
            ],
            {"key": "k1", "sentence": _SPAN_SENTENCE},
            False,
            id="invalid_locator_error",
        ),
        pytest.param(
            [
                ShownEntry(
                    key="k1",
                    origin="live",
                    text=_SPAN_SENTENCE,
                    locator=locate("bytes", 0, 2),
                    snapshot_bytes=b"\xff\xfe",
                )
            ],
            {"key": "k1", "sentence": _SPAN_SENTENCE},
            False,
            id="unicode_decode_error",
        ),
        pytest.param(
            [
                ShownEntry(
                    key="k1",
                    origin="live",
                    text="Intro text. Stabilization threshold reached",
                    locator=locate("bytes", 0, 40),
                    snapshot_bytes=_SPAN_SNAPSHOT,
                ),
                ShownEntry(
                    key="k1",
                    origin="live",
                    text=f"Intro text. {_SPAN_SENTENCE}",
                    locator=_SPAN_LOCATOR,
                    snapshot_bytes=_SPAN_SNAPSHOT,
                ),
            ],
            {"key": "k1", "sentence": _SPAN_SENTENCE},
            True,
            id="second_chunk_for_same_key_carries_span",
        ),
        pytest.param(
            [
                ShownEntry(
                    key="k1",
                    origin="live",
                    text=_SPAN_SENTENCE,
                    locator=_SPAN_LOCATOR,
                    snapshot_bytes=_SPAN_SNAPSHOT,
                )
            ],
            {"key": "k1", "sentence": ""},
            False,
            id="empty_sentence_rejected",
        ),
        pytest.param(
            [
                ShownEntry(
                    key="k1",
                    origin="live",
                    text=_SPAN_SENTENCE,
                    locator=_SPAN_LOCATOR,
                    snapshot_bytes=_SPAN_SNAPSHOT,
                )
            ],
            None,
            None,
            id="answer_span_none",
        ),
    ],
)
def test_span_survived_cases(
    entries: list[ShownEntry],
    answer_span: dict[str, str] | None,
    expected: bool | None,
) -> None:
    assert span_survived(entries, answer_span) is expected


def test_span_survival_mean_excludes_not_shown_cases() -> None:
    fixture = load_fixture()
    case_a = fixture["cases"][0]
    case_b = fixture["cases"][1]

    def show_only_first(case: Mapping[str, Any]) -> list[ShownEntry]:
        if case["id"] == case_a["id"]:
            return select_bounded_arm(case)
        return []

    summary = evaluate_arms([case_a, case_b], {"arm": show_only_first})["arm"]
    assert summary.case_results[0].span_survived is True
    assert summary.case_results[1].span_survived is None
    assert summary.mean_span_survival == pytest.approx(1.0)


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


# --- Fixture contract tests ---


@pytest.mark.parametrize("case", _FIXTURE_CASES, ids=lambda c: str(c["id"]))
def test_gold_case_contract(case: Mapping[str, Any]) -> None:
    slice_name = case["slice"]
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

    if slice_name == "paraphrase":
        query_terms = set(_tokenize(case["query"]))
        for src in case["sources"]:
            if src["key"] in case["relevant_keys"]:
                source_terms = set(_tokenize(f"{src['title']} {src['abstract']}"))
                shared = query_terms & source_terms
                assert len(shared) <= 1, (
                    f"{case['id']}: paraphrase target shares {len(shared)} query terms "
                    f"{sorted(shared)}, expected <= 1"
                )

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


def test_gold_dataset_contract() -> None:
    fixture = load_fixture()
    cases = fixture["cases"]

    assert fixture["min_human_cases_for_claims"] == DEFAULT_MIN_HUMAN_CASES
    assert len(cases) >= 24
    counts = Counter(c["slice"] for c in cases)
    for slice_name in REQUIRED_SLICES:
        assert counts[slice_name] >= 3, f"slice {slice_name} has < 3 cases"
    assert counts["negative_control"] / len(cases) >= 0.20
    assert any(
        "</SOURCE>" in src["abstract"] and "Ref:" in src["abstract"]
        for case in cases
        for src in case["sources"]
    )


# --- Gold evaluation & discrimination controls ---


def test_retrieval_gold_matches_ratchet_floor() -> None:
    run_default_report(emit_table=True)


def test_ranker_reversal_control_falls_below_floor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture = load_fixture()
    cases = fixture["cases"]
    floor = fixture["ratchet_floor"]

    orig_score = search_result_mod._score_source
    call_count = 0

    def negated_score(*args: Any, **kwargs: Any) -> float:
        nonlocal call_count
        call_count += 1
        return -orig_score(*args, **kwargs)

    monkeypatch.setattr(search_result_mod, "_score_source", negated_score)

    reversed_summary = evaluate_arms(cases, {"reversed": select_bounded_arm})[
        "reversed"
    ]
    assert call_count > 0
    for slice_name in ("exact_id", "paraphrase"):
        actual_r10 = reversed_summary.by_slice[slice_name].recall_at_10
        pinned_r10 = floor[slice_name]["recall_at_10"]
        assert actual_r10 is not None
        assert actual_r10 < pinned_r10, (
            f"this gold set cannot detect a broken ranker: "
            f"reversed ranker scored {actual_r10:.4f} >= floor {pinned_r10:.4f} on {slice_name}"
        )


def test_position_only_arm_falls_below_floor() -> None:
    fixture = load_fixture()
    cases = fixture["cases"]
    floor = fixture["ratchet_floor"]

    def first_10_arm(case: Mapping[str, Any]) -> list[ShownEntry]:
        return [
            ShownEntry(key=str(src["key"]), origin="live", text=str(src["abstract"]))
            for src in case["sources"][: case["max_prompt_sources"]]
        ]

    def last_10_arm(case: Mapping[str, Any]) -> list[ShownEntry]:
        return [
            ShownEntry(key=str(src["key"]), origin="live", text=str(src["abstract"]))
            for src in case["sources"][-case["max_prompt_sources"] :]
        ]

    summaries = evaluate_arms(cases, {"first10": first_10_arm, "last10": last_10_arm})
    for arm_name, summary in summaries.items():
        for slice_name, pins in floor.items():
            if slice_name == "negative_control":
                continue
            actual_r10 = summary.by_slice[slice_name].recall_at_10
            pinned_r10 = pins["recall_at_10"]
            assert actual_r10 is not None
            assert actual_r10 < pinned_r10, (
                f"position-only arm {arm_name!r} scored {actual_r10:.4f} >= "
                f"floor {pinned_r10:.4f} on {slice_name}"
            )


# --- Ratchet floor sensitivity & completeness ---


def test_floor_ratchet_fails_when_exact_id_boost_is_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture = load_fixture()
    calls = 0

    def drop_id_boost(*_args: Any, **_kwargs: Any) -> bool:
        nonlocal calls
        calls += 1
        return False

    monkeypatch.setattr(search_result_mod, "_source_matches_query_id", drop_id_boost)
    degraded = evaluate_arms(fixture["cases"], {"no_id_boost": select_bounded_arm})[
        "no_id_boost"
    ]
    assert calls > 0
    with pytest.raises(AssertionError, match=r"exact_id\.recall_at_10"):
        assert_ratchet_floor(degraded.by_slice, fixture["ratchet_floor"])


def test_floor_ratchet_requires_floor_update_on_rise() -> None:
    fixture = load_fixture()
    summary = evaluate_arms(fixture["cases"], {"base": select_bounded_arm})["base"]
    lowered_floor = copy.deepcopy(fixture["ratchet_floor"])
    lowered_floor["paraphrase"]["recall_at_10"] = 0.25
    with pytest.raises(
        AssertionError, match=r"ratchet floor rise on paraphrase\.recall_at_10"
    ):
        assert_ratchet_floor(summary.by_slice, lowered_floor)


def test_floor_ratchet_requires_floor_update_on_neg_shown_improvement() -> None:
    fixture = load_fixture()
    summary = evaluate_arms(fixture["cases"], {"base": select_bounded_arm})["base"]
    higher_ceiling = copy.deepcopy(fixture["ratchet_floor"])
    higher_ceiling["negative_control"]["avg_shown"] = 12.0
    with pytest.raises(
        AssertionError,
        match=r"ratchet floor improvement on negative_control\.avg_shown",
    ):
        assert_ratchet_floor(summary.by_slice, higher_ceiling)


def test_floor_ratchet_fails_when_metric_pin_is_deleted() -> None:
    fixture = load_fixture()
    summary = evaluate_arms(fixture["cases"], {"base": select_bounded_arm})["base"]
    incomplete_floor = copy.deepcopy(fixture["ratchet_floor"])
    del incomplete_floor["year_filtered"]["mrr"]
    with pytest.raises(
        AssertionError, match=r"missing ratchet floor pin for year_filtered\.mrr"
    ):
        assert_ratchet_floor(summary.by_slice, incomplete_floor)


def test_floor_ratchet_fails_when_slice_is_deleted_from_floor() -> None:
    fixture = load_fixture()
    summary = evaluate_arms(fixture["cases"], {"base": select_bounded_arm})["base"]
    incomplete_floor = copy.deepcopy(fixture["ratchet_floor"])
    del incomplete_floor["year_filtered"]
    with pytest.raises(
        AssertionError,
        match=r"missing ratchet floor for evaluated slice 'year_filtered'",
    ):
        assert_ratchet_floor(summary.by_slice, incomplete_floor)


def test_floor_ratchet_rejects_unknown_metric_key() -> None:
    fixture = load_fixture()
    summary = evaluate_arms(fixture["cases"], {"base": select_bounded_arm})["base"]
    typo_floor = copy.deepcopy(fixture["ratchet_floor"])
    typo_floor["year_filtered"]["recal_at_10"] = 1.0
    with pytest.raises(
        AssertionError,
        match=r"unknown ratchet floor metric year_filtered\.recal_at_10",
    ):
        assert_ratchet_floor(summary.by_slice, typo_floor)


def test_duplicate_returning_arm_fails_duplicate_slice_floor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture = load_fixture()
    calls = 0

    def passthrough_dedup(
        candidates: list[dict[str, Any]], **_kwargs: Any
    ) -> list[dict[str, Any]]:
        nonlocal calls
        calls += 1
        return [
            {**cand, "provenance": [], "_duplicate_count": 0} for cand in candidates
        ]

    monkeypatch.setattr(search_result_mod, "_deduplicate_candidates", passthrough_dedup)
    no_dedup = evaluate_arms(fixture["cases"], {"no_dedup": select_bounded_arm})[
        "no_dedup"
    ]
    assert calls > 0
    with pytest.raises(
        AssertionError, match=r"duplicate_across_providers\.recall_at_10"
    ):
        assert_ratchet_floor(no_dedup.by_slice, fixture["ratchet_floor"])


# --- Negative controls, shown-not-eligible, and multi-arm seams ---


def test_negative_controls_report_undefined_recall_and_are_excluded_from_mean() -> None:
    fixture = load_fixture()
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


def test_shown_not_eligible_budget_drops_eligible_top_ten_relevant_source() -> None:
    fixture = load_fixture()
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

    shown_eval = evaluate_case(case, select_bounded_arm)
    eligible_eval = evaluate_case(case, eligible_top_k_arm)

    assert shown_eval.recall_at_10 is not None
    assert eligible_eval.recall_at_10 is not None
    assert shown_eval.recall_at_10 < eligible_eval.recall_at_10


def test_two_arm_self_test_reports_zero_diff_when_refs_are_renamed() -> None:
    fixture = load_fixture()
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


def test_two_arm_table_distinguishes_negative_control_origin_with_equal_totals() -> (
    None
):
    fixture = load_fixture()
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


# --- Cohort reporting, duplicate-ID rejection, per-cohort floors, and private fixture hook ---


def test_private_fixture_from_env_or_skip() -> None:
    _invoke_private_fixture_entry()


def test_private_fixture_entry_runs_when_env_set(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fixture = load_fixture()
    sample = {**fixture["cases"][0], "label_source": "human"}
    private_file = tmp_path / "private_entry.json"
    private_file.write_text(
        json.dumps({"version": "1.0.0", "cases": [sample]}), encoding="utf-8"
    )

    try:
        _invoke_private_fixture_entry({PRIVATE_FIXTURE_ENV: str(private_file)})
    except pytest.skip.Exception as exc:
        pytest.fail(f"_invoke_private_fixture_entry unexpectedly skipped: {exc}")

    captured = capsys.readouterr().out
    assert "1/50" in captured
    assert "example: at 40/50" in captured
    assert "0.670 to 0.888" in captured


def test_private_fixture_entry_skips_when_env_unset() -> None:
    assert resolve_private_fixture_path({}) is None
    with pytest.raises(pytest.skip.Exception, match=PRIVATE_FIXTURE_ENV):
        _invoke_private_fixture_entry({})


def test_duplicate_case_ids_are_rejected_in_human_and_authored_cohorts() -> None:
    fixture = load_fixture()
    base_case = fixture["cases"][0]

    dup_human = [
        {**base_case, "id": "dup-human-id", "label_source": "human"},
        {**base_case, "id": "dup-human-id", "label_source": "human"},
    ]
    with pytest.raises(AssertionError, match=r"duplicate case ids.*dup-human-id"):
        evaluate_fixture_report({"version": "1.0.0", "cases": dup_human})

    dup_authored = [
        {**base_case, "id": "dup-authored-id", "label_source": "authored"},
        {**base_case, "id": "dup-authored-id", "label_source": "authored"},
    ]
    with pytest.raises(AssertionError, match=r"duplicate case ids.*dup-authored-id"):
        evaluate_fixture_report({"version": "1.0.0", "cases": dup_authored})


def test_fifty_case_threshold_counts_only_recall_defined_human_cases(
    tmp_path: Path,
) -> None:
    fixture = load_fixture()
    pos_template = next(c for c in fixture["cases"] if c["slice"] == "exact_id")
    neg_template = next(c for c in fixture["cases"] if c["slice"] == "negative_control")

    # 50 human cases of which 10 are negative controls -> 40/50 (below minimum).
    cases_40_pos_10_neg = [
        {**pos_template, "id": f"human-pos-{i:03d}", "label_source": "human"}
        for i in range(40)
    ] + [
        {**neg_template, "id": f"human-neg-{i:03d}", "label_source": "human"}
        for i in range(10)
    ]
    path_40 = tmp_path / "human_40_pos_10_neg.json"
    path_40.write_text(
        json.dumps({"version": "1.0.0", "cases": cases_40_pos_10_neg}),
        encoding="utf-8",
    )
    out_40 = run_private_report(path_40)
    assert "40/50" in out_40
    assert "below 50-case minimum" in out_40
    assert "example: at 40/50" in out_40

    # 50 recall-defined human cases -> minimum reached, still requires quoting interval.
    cases_50_pos = [
        {**pos_template, "id": f"human-pos-{i:03d}", "label_source": "human"}
        for i in range(50)
    ]
    path_50 = tmp_path / "human_50_pos.json"
    path_50.write_text(
        json.dumps({"version": "1.0.0", "cases": cases_50_pos}), encoding="utf-8"
    )
    out_50 = run_private_report(path_50)
    assert "50 human-labelled recall-defined cases" in out_50
    assert "minimum reached; quote the interval with any figure" in out_50
    assert "meets 50-case minimum" not in out_50
    assert "example: at 40/50" in out_50


def test_default_report_separates_human_and_authored_cohorts(
    capsys: pytest.CaptureFixture[str],
) -> None:
    fixture = load_fixture()
    neg_template = next(c for c in fixture["cases"] if c["slice"] == "negative_control")
    human_neg = {**neg_template, "id": "human-neg-1", "label_source": "human"}
    mixed = {
        "version": "1.0.0",
        "min_human_cases_for_claims": fixture["min_human_cases_for_claims"],
        "ratchet_floor_human": {"negative_control": {"avg_shown": 10.0}},
        "ratchet_floor_authored": copy.deepcopy(fixture["ratchet_floor"]),
        "cases": [*fixture["cases"], human_neg],
    }

    run_default_report(mixed, emit_table=True)
    out = capsys.readouterr().out.strip()
    assert "\n\n" in out
    human_sec, authored_sec = out.split("\n\n", 1)
    assert "0/50" in human_sec
    assert "below 50-case minimum" in human_sec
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


def test_mixed_per_cohort_floor_catches_canceling_human_drop_and_authored_rise() -> (
    None
):
    fixture = load_fixture()
    hit_case = next(c for c in fixture["cases"] if c["slice"] == "exact_id")
    miss_case = next(
        c for c in fixture["cases"] if c["id"] == "paraphrase_synonym_gap_lexical_hard"
    )
    # Human drops from 1.0 -> 0.0 on exact_id while authored rises from 0.0 -> 1.0 on exact_id;
    # a pooled average would stay at 0.5000, but per-cohort floors must fail.
    human_miss = {
        **miss_case,
        "id": "human-drop",
        "slice": "exact_id",
        "label_source": "human",
    }
    authored_hit = {
        **hit_case,
        "id": "authored-rise",
        "slice": "exact_id",
        "label_source": "authored",
    }

    mixed_with_per_cohort = {
        "version": "1.0.0",
        "ratchet_floor_human": {"exact_id": {"recall_at_10": 1.0, "mrr": 1.0}},
        "ratchet_floor_authored": {
            "exact_id": {"recall_at_10": 0.0, "mrr": 0.0, "span_survival": 0.0}
        },
        "cases": [human_miss, authored_hit],
    }
    with pytest.raises(
        AssertionError, match=r"ratchet floor regression on exact_id\.recall_at_10"
    ):
        evaluate_fixture_report(mixed_with_per_cohort)

    # A flat pooled floor on a mixed fixture is also rejected.
    mixed_with_flat_floor = {
        "version": "1.0.0",
        "ratchet_floor": {
            "exact_id": {"recall_at_10": 0.5, "mrr": 0.5, "span_survival": 1.0}
        },
        "cases": [human_miss, authored_hit],
    }
    with pytest.raises(
        AssertionError, match=r"mixed fixture must pin per-cohort floors"
    ):
        evaluate_fixture_report(mixed_with_flat_floor)


def test_fixture_report_evaluates_each_case_once_for_display_and_floor() -> None:
    fixture = load_fixture()
    human_exact = {
        **next(c for c in fixture["cases"] if c["slice"] == "exact_id"),
        "id": "human-exact-1",
        "label_source": "human",
    }
    authored_year = next(c for c in fixture["cases"] if c["slice"] == "year_filtered")
    mixed = {
        "version": "1.0.0",
        "ratchet_floor_human": {
            "exact_id": {"recall_at_10": 1.0, "mrr": 1.0, "span_survival": 1.0}
        },
        "ratchet_floor_authored": {
            "year_filtered": {"recall_at_10": 1.0, "mrr": 1.0, "span_survival": 1.0}
        },
        "cases": [human_exact, authored_year],
    }

    counts: Counter[str] = Counter()

    def counting_arm(case: Mapping[str, Any]) -> list[ShownEntry]:
        counts[str(case["id"])] += 1
        return select_bounded_arm(case)

    evaluate_fixture_report(mixed, arm=counting_arm)
    assert dict(counts) == {
        "human-exact-1": 1,
        str(authored_year["id"]): 1,
    }

    seen_once: set[str] = set()

    def first_call_empty_arm(case: Mapping[str, Any]) -> list[ShownEntry]:
        cid = str(case["id"])
        if cid not in seen_once:
            seen_once.add(cid)
            return []
        return select_bounded_arm(case)

    with pytest.raises(AssertionError, match=r"ratchet floor regression"):
        evaluate_fixture_report(mixed, arm=first_call_empty_arm)


def test_default_report_prints_table_before_failing_pin(
    capsys: pytest.CaptureFixture[str],
) -> None:
    fixture = load_fixture()
    stricter_floor = copy.deepcopy(fixture["ratchet_floor"])
    stricter_floor["late_answer_span"]["recall_at_10"] = 1.0
    broken = {**fixture, "ratchet_floor": stricter_floor}

    with pytest.raises(AssertionError, match=r"late_answer_span\.recall_at_10"):
        run_default_report(broken, emit_table=True)

    out = capsys.readouterr().out
    assert "Retrieval Gold Set" in out
    late_row = next(
        line for line in out.splitlines() if line.startswith("late_answer_span")
    )
    cols = late_row.split()
    assert cols[0] == "late_answer_span"
    assert cols[1] == "4"
    assert cols[2] == "0.8750"


def test_default_report_requires_ratchet_floor_header(
    capsys: pytest.CaptureFixture[str],
) -> None:
    fixture = load_fixture()
    no_floor = {k: v for k, v in fixture.items() if k != "ratchet_floor"}

    with pytest.raises(AssertionError, match=r"ratchet_floor"):
        run_default_report(no_floor, emit_table=True)
    # Captured so `pytest -s` only prints the baseline table once.
    assert "Retrieval Gold Set" in capsys.readouterr().out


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
        run_private_report(empty_path)

    with pytest.raises(AssertionError, match=r"missing slice 'exact_id' in evaluation"):
        assert_ratchet_floor(
            {},
            {"exact_id": {"recall_at_10": 1.0, "mrr": 1.0, "span_survival": 1.0}},
        )
