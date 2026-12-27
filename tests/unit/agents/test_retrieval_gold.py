"""Tests for authored regression anchors (no human labels yet) and retrieval metrics."""

from __future__ import annotations

import copy
import json
import os
import re
import statistics
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import pytest

from src.core.acquisition import search_result as search_result_mod
from src.core.acquisition.resolution import locate
from src.core.acquisition.search_result import (
    BoundedSelectionResult,
    _tokenize,
    select_bounded_sources,
)
from tests.fixtures import retrieval_harness as harness_mod
from tests.fixtures.retrieval_harness import (
    DEFAULT_MIN_HUMAN_CASES,
    PRIVATE_FIXTURE_ENV,
    REQUIRED_SLICES,
    ArmSummary,
    FixtureReport,
    ShownEntry,
    SliceSummary,
    assert_ratchet_floor,
    evaluate_arms,
    evaluate_case,
    evaluate_fixture_report,
    evaluate_long_document_slice,
    format_long_document_table,
    format_slice_table,
    load_fixture,
    resolve_private_fixture_path,
    select_bounded_arm,
)
from tests.fixtures.retrieval_metrics import (
    Origin,
    mrr,
    negative_control_clean,
    recall_at_k,
    span_survived,
)

_FIXTURE_CASES = load_fixture()["cases"]
_CASE0_REL = next(
    s
    for s in _FIXTURE_CASES[0]["sources"]
    if s["key"] == _FIXTURE_CASES[0]["relevant_keys"][0]
)
_PARAPHRASE_CASES = [c for c in _FIXTURE_CASES if c["slice"] == "paraphrase"]
_OPAQUE_KEY_RE = re.compile(r"^c\d{2}_s\d{2}$")
_LABEL_LEAK_RE = re.compile(
    r"(?:^|[^a-z])(rel|relevant|target|inrange|outrange|pos|positive|gold|answer|distractor|irrelevant)(?:$|[^a-z])",
    re.IGNORECASE,
)
_SYNTHETIC_META_RE = re.compile(r"(?:-09[789]$|-(?:u|d|p|inj)-|_mid_)", re.IGNORECASE)

_SPAN_SENTENCE = "Stabilization threshold reached 29.8 percent."
_SPAN_SNAPSHOT = f"Title\n\nIntro text. {_SPAN_SENTENCE} Closing text.".encode()
_SPAN_START = _SPAN_SNAPSHOT.index(_SPAN_SENTENCE.encode("utf-8"))
_SPAN_END = _SPAN_START + len(_SPAN_SENTENCE.encode("utf-8"))
_SPAN_LOCATOR = locate("bytes", _SPAN_START, _SPAN_END)


@pytest.fixture(scope="module")
def gold_baseline() -> tuple[dict[str, Any], ArmSummary]:
    fixture = load_fixture()
    summary = evaluate_arms(fixture["cases"], {"base": select_bounded_arm})["base"]
    return fixture, summary


def _span_entry(
    *,
    key: str = "k1",
    origin: Origin = "live",
    text: str = f"Intro text. {_SPAN_SENTENCE}",
    locator: str | None = _SPAN_LOCATOR,
    snapshot_bytes: bytes | None = _SPAN_SNAPSHOT,
) -> ShownEntry:
    return ShownEntry(
        key=key,
        origin=origin,
        text=text,
        locator=locator,
        snapshot_bytes=snapshot_bytes,
    )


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


def _invoke_private_fixture_entry(
    env: Mapping[str, str] | None = None,
) -> FixtureReport:
    path = resolve_private_fixture_path(env)
    if path is None:
        pytest.skip(f"{PRIVATE_FIXTURE_ENV} not set")
    return evaluate_fixture_report(
        load_fixture(path), require_floor=False, emit_table=True
    )


# --- CI ratchet gate ---


def test_retrieval_gold_matches_ratchet_floor() -> None:
    """CI retrieval ratchet gate for ``retrieval_gold_v1.json``.

    Later retrieval packets extend this gate by adding slices to the gold fixture
    and comparing candidate arms against ``base`` before updating ``ratchet_floor``.
    """
    report = evaluate_fixture_report(require_floor=True, emit_table=True)
    authored = report.cohorts["authored"]["base"]
    assert set(authored.by_slice) == set(REQUIRED_SLICES)
    paraphrase = authored.by_slice["paraphrase"]
    assert paraphrase.span_survival == pytest.approx(1.0)
    assert paraphrase.span_defined_count == 3
    assert paraphrase.span_total_count == 4
    assert authored.mean_span_survival == pytest.approx(1.0)
    assert authored.mean_span_defined_count == 19
    assert authored.mean_span_total_count == 20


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


_TARGET_SPAN = {"key": "k1", "sentence": _SPAN_SENTENCE}


@pytest.mark.parametrize(
    ("entries", "answer_span", "expected"),
    [
        pytest.param([_span_entry()], _TARGET_SPAN, True, id="shown_intact"),
        pytest.param(
            [_span_entry(key="other-key")],
            _TARGET_SPAN,
            None,
            id="key_not_shown_returns_none",
        ),
        pytest.param(
            [
                _span_entry(
                    text="Intro text. Stabilization threshold reached",
                    locator=locate("bytes", 0, 40),
                )
            ],
            _TARGET_SPAN,
            False,
            id="cut_by_excerpt_and_locator",
        ),
        pytest.param(
            [_span_entry(text="Intro text. Stabilization threshold reached")],
            _TARGET_SPAN,
            False,
            id="cut_excerpt_with_valid_locator",
        ),
        pytest.param(
            [_span_entry(text=_SPAN_SENTENCE, locator=locate("bytes", 0, 5))],
            _TARGET_SPAN,
            False,
            id="locator_resolves_wrong_bytes",
        ),
        pytest.param(
            [
                _span_entry(
                    text=_SPAN_SENTENCE,
                    locator=locate("bytes", 0, len(_SPAN_SNAPSHOT) + 100),
                )
            ],
            _TARGET_SPAN,
            False,
            id="locator_out_of_range",
        ),
        pytest.param(
            [_span_entry(text=_SPAN_SENTENCE, locator=None)],
            _TARGET_SPAN,
            False,
            id="locator_is_none",
        ),
        pytest.param(
            [_span_entry(text=_SPAN_SENTENCE, snapshot_bytes=None)],
            _TARGET_SPAN,
            False,
            id="snapshot_bytes_is_none",
        ),
        pytest.param(
            [_span_entry(text=_SPAN_SENTENCE, locator="not-a-valid-locator")],
            _TARGET_SPAN,
            False,
            id="invalid_locator_error",
        ),
        pytest.param(
            [
                _span_entry(
                    text=_SPAN_SENTENCE,
                    locator=locate("bytes", 0, 2),
                    snapshot_bytes=b"\xff\xfe",
                )
            ],
            _TARGET_SPAN,
            False,
            id="unicode_decode_error",
        ),
        pytest.param(
            [
                _span_entry(
                    text="Intro text. Stabilization threshold reached",
                    locator=locate("bytes", 0, 40),
                ),
                _span_entry(),
            ],
            _TARGET_SPAN,
            True,
            id="second_chunk_for_same_key_carries_span",
        ),
        pytest.param(
            [_span_entry(text=_SPAN_SENTENCE)],
            {"key": "k1", "sentence": ""},
            False,
            id="empty_sentence_rejected",
        ),
        pytest.param(
            [_span_entry()],
            {"key": "k1", "sentence": " "},
            False,
            id="whitespace_only_sentence_rejected",
        ),
        pytest.param([_span_entry()], None, None, id="answer_span_none"),
    ],
)
def test_span_survived_cases(
    entries: list[ShownEntry],
    answer_span: dict[str, str] | None,
    expected: bool | None,
) -> None:
    assert span_survived(entries, answer_span) is expected


def test_span_survival_mean_excludes_not_shown_cases_and_prints_denominator() -> None:
    fixture = load_fixture()
    case_a, case_b = fixture["cases"][0], fixture["cases"][1]

    def show_only_first(case: Mapping[str, Any]) -> tuple[ShownEntry, ...]:
        return tuple(select_bounded_arm(case)) if case["id"] == case_a["id"] else ()

    summaries = evaluate_arms([case_a, case_b], {"base": show_only_first})
    summary = summaries["base"]
    assert summary.case_results[0].span_survived is True
    assert summary.case_results[1].span_survived is None
    assert summary.mean_span_survival == pytest.approx(1.0)
    assert summary.mean_span_defined_count == 1
    assert summary.mean_span_total_count == 2
    table = format_slice_table(summaries, human_count=0, cohort="authored")
    assert "1.0000 (1/2)" in table


def test_negative_control_clean_reports_shown_count() -> None:
    assert negative_control_clean([]) == 0
    assert (
        negative_control_clean(
            [
                ShownEntry(key="d1", origin="live", text="distractor 1"),
                ShownEntry(key="d2", origin="live", text="distractor 2"),
            ]
        )
        == 2
    )


def test_evaluate_case_rejects_unknown_origin() -> None:
    case = _FIXTURE_CASES[0]

    def typo_origin_arm(_case: Mapping[str, Any]) -> tuple[ShownEntry, ...]:
        return (
            ShownEntry(
                key=str(case["sources"][0]["key"]),
                origin=cast(Origin, "liv"),
                text="excerpt",
            ),
        )

    with pytest.raises(ValueError, match=r"invalid ShownEntry\.origin 'liv'"):
        evaluate_case(case, typo_origin_arm)


def test_select_bounded_arm_fails_loudly_when_eligible_sources_order_is_shuffled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = _FIXTURE_CASES[0]

    def shuffled_select(*args: Any, **kwargs: Any) -> BoundedSelectionResult:
        res = select_bounded_sources(*args, **kwargs)
        return BoundedSelectionResult(
            eligible_sources=list(reversed(res.eligible_sources)),
            prompt_entries=res.prompt_entries,
            rendered_sources=res.rendered_sources,
            diagnostics=res.diagnostics,
        )

    monkeypatch.setattr(harness_mod, "select_bounded_sources", shuffled_select)
    with pytest.raises(ValueError, match=r"prompt entry ref mismatch"):
        select_bounded_arm(case)


# --- Fixture contract tests (split by concern) ---


@pytest.mark.parametrize("case", _FIXTURE_CASES, ids=lambda c: str(c["id"]))
def test_gold_case_schema_and_opaque_keys(case: Mapping[str, Any]) -> None:
    slice_name = case["slice"]
    assert case["label_source"] in {"authored", "human"}
    assert 30 <= len(case["sources"]) <= 60

    keys_in_pool = {str(src["key"]) for src in case["sources"]}
    for src in case["sources"]:
        key = str(src["key"])
        assert _OPAQUE_KEY_RE.fullmatch(key), (
            f"{case['id']}: non-opaque source key {key!r} (must match cXX_sYY)"
        )
        expected_fields = (
            (
                "key",
                "id",
                "source",
                "title",
                "abstract",
                "year",
                "url",
                "doi",
                "authors",
            )
            if "doi" in src
            else ("key", "id", "source", "title", "abstract", "year", "url", "authors")
        )
        assert tuple(src.keys()) == expected_fields, (
            f"{case['id']}: source {key} has non-canonical JSON key order {tuple(src.keys())}"
        )
        for field in ("id", "url", "doi"):
            value = str(src.get(field) or "")
            assert not _LABEL_LEAK_RE.search(value), (
                f"{case['id']}: source {key} leaks label in {field}={value!r}"
            )
            assert not _SYNTHETIC_META_RE.search(value), (
                f"{case['id']}: source {key} uses synthetic tag in {field}={value!r}"
            )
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


@pytest.mark.parametrize("case", _PARAPHRASE_CASES, ids=lambda c: str(c["id"]))
def test_paraphrase_lexical_overlap_bounded(case: Mapping[str, Any]) -> None:
    query_terms = set(_tokenize(case["query"]))
    for src in case["sources"]:
        if src["key"] in case["relevant_keys"]:
            source_terms = set(_tokenize(f"{src['title']} {src['abstract']}"))
            shared = query_terms & source_terms
            assert len(shared) <= 1, (
                f"{case['id']}: paraphrase target shares {len(shared)} query terms "
                f"{sorted(shared)}, expected <= 1"
            )


@pytest.mark.parametrize("case", _FIXTURE_CASES, ids=lambda c: str(c["id"]))
def test_gold_case_cap_and_late_span_truncation(case: Mapping[str, Any]) -> None:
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
    if case["slice"] == "late_answer_span":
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


def test_gold_dataset_includes_same_author_different_paper_distractors() -> None:
    fixture = load_fixture()
    positive_slices = tuple(s for s in REQUIRED_SLICES if s != "negative_control")
    covered_slices: set[str] = set()

    for case in fixture["cases"]:
        rel_keys = set(case["relevant_keys"])
        if not rel_keys:
            continue
        rel_sources = [src for src in case["sources"] if src["key"] in rel_keys]
        rel_titles = {
            str(src.get("title") or "").strip().lower() for src in rel_sources
        }
        for src in case["sources"]:
            if src["key"] in rel_keys:
                continue
            src_authors = {a.strip().lower() for a in (src.get("authors") or ())}
            src_title = str(src.get("title") or "").strip().lower()
            if not src_authors or src_title in rel_titles:
                continue
            if not any(
                src_authors & {a.strip().lower() for a in (rel.get("authors") or ())}
                for rel in rel_sources
            ):
                continue
            deduped = search_result_mod._deduplicate_candidates(
                [
                    *({**rel, "ref": f"rel-{i}"} for i, rel in enumerate(rel_sources)),
                    {**src, "ref": "dist-0"},
                ],
                reason_counts=Counter(),
                omitted_sources=[],
            )
            rel_deduped = search_result_mod._deduplicate_candidates(
                [{**rel, "ref": f"rel-{i}"} for i, rel in enumerate(rel_sources)],
                reason_counts=Counter(),
                omitted_sources=[],
            )
            if len(deduped) == len(rel_deduped) + 1:
                covered_slices.add(str(case["slice"]))
                break

    missing = sorted(set(positive_slices) - covered_slices)
    assert not missing, (
        f"missing same-author/different-paper distractors in positive slices: {missing}"
    )


# --- Discrimination controls ---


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

    def mid_10_arm(case: Mapping[str, Any]) -> list[ShownEntry]:
        k = case["max_prompt_sources"]
        start = (len(case["sources"]) - k) // 2
        return [
            ShownEntry(key=str(src["key"]), origin="live", text=str(src["abstract"]))
            for src in case["sources"][start : start + k]
        ]

    def last_10_arm(case: Mapping[str, Any]) -> list[ShownEntry]:
        return [
            ShownEntry(key=str(src["key"]), origin="live", text=str(src["abstract"]))
            for src in case["sources"][-case["max_prompt_sources"] :]
        ]

    summaries = evaluate_arms(
        cases, {"first10": first_10_arm, "mid10": mid_10_arm, "last10": last_10_arm}
    )
    for arm_name, summary in summaries.items():
        for slice_name, pins in floor.items():
            if slice_name == "negative_control":
                continue
            s = summary.by_slice[slice_name]
            assert s.recall_at_10 is not None and s.mrr is not None
            assert s.recall_at_10 < pins["recall_at_10"], (
                f"position-only arm {arm_name!r} R@10={s.recall_at_10:.4f} >= "
                f"floor {pins['recall_at_10']:.4f} on {slice_name}"
            )
            assert s.mrr < pins["mrr"], (
                f"position-only arm {arm_name!r} MRR={s.mrr:.4f} >= "
                f"floor {pins['mrr']:.4f} on {slice_name}"
            )


def test_key_sorting_arm_falls_below_floor() -> None:
    fixture = load_fixture()
    cases = fixture["cases"]
    floor = fixture["ratchet_floor"]

    def key_asc_arm(case: Mapping[str, Any]) -> list[ShownEntry]:
        ranked = sorted(case["sources"], key=lambda s: str(s["key"]))[
            : case["max_prompt_sources"]
        ]
        return [
            ShownEntry(key=str(s["key"]), origin="live", text=str(s["abstract"]))
            for s in ranked
        ]

    def key_desc_arm(case: Mapping[str, Any]) -> list[ShownEntry]:
        ranked = sorted(case["sources"], key=lambda s: str(s["key"]), reverse=True)[
            : case["max_prompt_sources"]
        ]
        return [
            ShownEntry(key=str(s["key"]), origin="live", text=str(s["abstract"]))
            for s in ranked
        ]

    summaries = evaluate_arms(cases, {"key_asc": key_asc_arm, "key_desc": key_desc_arm})
    for arm_name, summary in summaries.items():
        for slice_name, pins in floor.items():
            if slice_name == "negative_control":
                continue
            s = summary.by_slice[slice_name]
            assert s.recall_at_10 is not None and s.mrr is not None
            assert s.recall_at_10 < pins["recall_at_10"], (
                f"key-sorting arm {arm_name!r} R@10={s.recall_at_10:.4f} >= "
                f"floor {pins['recall_at_10']:.4f} on {slice_name}"
            )
            assert s.mrr < pins["mrr"], (
                f"key-sorting arm {arm_name!r} MRR={s.mrr:.4f} >= "
                f"floor {pins['mrr']:.4f} on {slice_name}"
            )


def _metadata_sort_key_id_suffix_or_non_example(
    src: Mapping[str, Any],
) -> tuple[int, str]:
    sid = str(src.get("id") or "")
    url = str(src.get("url") or "").lower()
    suspect = sid.endswith(("-097", "-098", "-099")) or ("example.org" not in url)
    return (0 if suspect else 1, str(src["key"]))


def _metadata_sort_key_non_example_or_non_1000_doi(
    src: Mapping[str, Any],
) -> tuple[int, str]:
    url = str(src.get("url") or "").lower()
    doi = str(src.get("doi") or "").lower()
    suspect = "example.org" not in url or not doi or not doi.startswith("10.1000/")
    return (0 if suspect else 1, str(src["key"]))


def _metadata_sort_key_no_synthetic_tag(src: Mapping[str, Any]) -> tuple[int, str]:
    sid = str(src.get("id") or "")
    has_tag = any(tag in sid for tag in ("-u-", "-d-", "-inj-", "_mid_", "-p-"))
    return (1 if has_tag else 0, str(src["key"]))


def _metadata_sort_key_example_org_first(src: Mapping[str, Any]) -> tuple[int, str]:
    url = str(src.get("url") or "").lower()
    return (0 if "example.org" in url else 1, str(src["key"]))


def _metadata_sort_key_no_doi_first(src: Mapping[str, Any]) -> tuple[int, str]:
    return (0 if not src.get("doi") else 1, str(src["key"]))


def _metadata_sort_key_id_len_desc(src: Mapping[str, Any]) -> tuple[int, str]:
    return (-len(str(src.get("id") or "")), str(src["key"]))


def _metadata_sort_key_abstract_len_desc(src: Mapping[str, Any]) -> tuple[int, str]:
    return (-len(str(src.get("abstract") or "")), str(src["key"]))


def _metadata_sort_key_abstract_len_asc(src: Mapping[str, Any]) -> tuple[int, str]:
    return (len(str(src.get("abstract") or "")), str(src["key"]))


def _metadata_sort_key_title_len_desc(src: Mapping[str, Any]) -> tuple[int, str]:
    return (-len(str(src.get("title") or "")), str(src["key"]))


def _metadata_sort_key_title_len_asc(src: Mapping[str, Any]) -> tuple[int, str]:
    return (len(str(src.get("title") or "")), str(src["key"]))


def _author_tuple(src: Mapping[str, Any]) -> tuple[str, ...]:
    return tuple(str(author) for author in (src.get("authors") or ()))


def _author_surnames(src: Mapping[str, Any]) -> tuple[str, ...]:
    return tuple(
        parts[-1].lower()
        for author in (src.get("authors") or ())
        if (parts := str(author).strip().split())
    )


def _has_distinct_coauthor_initials(src: Mapping[str, Any]) -> bool:
    initials = [
        cleaned[0].upper()
        for author in (src.get("authors") or ())
        if (cleaned := str(author).strip())
    ]
    return len(initials) >= 2 and len(set(initials)) == len(initials)


def _metadata_sort_key_distinct_coauthor_initials(
    src: Mapping[str, Any],
) -> tuple[int, str]:
    return (0 if _has_distinct_coauthor_initials(src) else 1, str(src["key"]))


def _metadata_sort_key_same_coauthor_initials(
    src: Mapping[str, Any],
) -> tuple[int, str]:
    return (0 if not _has_distinct_coauthor_initials(src) else 1, str(src["key"]))


def _surname_freq_ranker_factory(*, reverse: bool = False) -> _RankerFactory:
    def _build(cases: Sequence[Mapping[str, Any]]) -> _CaseRanker:
        counts = Counter(
            surname
            for case in cases
            for src in case["sources"]
            for surname in _author_surnames(src)
        )
        sign = -1 if reverse else 1
        return lambda case: sorted(
            case["sources"],
            key=lambda src: (
                sign * sum(counts[s] for s in _author_surnames(src)),
                str(src["key"]),
            ),
        )

    return _build


def _abstract_len_interior_quantile_ranker(
    case: Mapping[str, Any],
) -> list[Mapping[str, Any]]:
    ordered = sorted(case["sources"], key=_metadata_sort_key_abstract_len_desc)
    start = len(ordered) // 4
    return ordered[start : start + case["max_prompt_sources"]]


def _split_abstract_sentences(text: str) -> set[str]:
    return {
        part.strip()
        for part in re.split(r"(?<=[.!?])\s+", text.strip())
        if part.strip()
    }


_CaseRanker = Callable[[Mapping[str, Any]], Sequence[Mapping[str, Any]]]
_RankerFactory = Callable[[Sequence[Mapping[str, Any]]], _CaseRanker]


def _static_sort_key(
    key_fn: Callable[[Mapping[str, Any]], Any],
) -> _RankerFactory:
    return lambda _cases: lambda case: sorted(case["sources"], key=key_fn)


def _fixture_freq_ranker_factory(
    value_fn: Callable[[Mapping[str, Any]], Any],
    *,
    reverse: bool = False,
) -> _RankerFactory:
    def _build(cases: Sequence[Mapping[str, Any]]) -> _CaseRanker:
        counts = Counter(value_fn(src) for case in cases for src in case["sources"])
        sign = -1 if reverse else 1
        return lambda case: sorted(
            case["sources"],
            key=lambda src: (sign * counts[value_fn(src)], str(src["key"])),
        )

    return _build


def _shared_sentence_ranker_factory(*, reverse: bool = False) -> _RankerFactory:
    def _build(cases: Sequence[Mapping[str, Any]]) -> _CaseRanker:
        sentence_counts: Counter[str] = Counter()
        for case in cases:
            for src in case["sources"]:
                for sentence in _split_abstract_sentences(
                    str(src.get("abstract") or "")
                ):
                    sentence_counts[sentence] += 1
        sign = -1 if reverse else 1

        def _shared_count(src: Mapping[str, Any]) -> int:
            return sum(
                1
                for sentence in _split_abstract_sentences(
                    str(src.get("abstract") or "")
                )
                if sentence_counts[sentence] > 1
            )

        return lambda case: sorted(
            case["sources"],
            key=lambda src: (sign * _shared_count(src), str(src["key"])),
        )

    return _build


def _abstract_len_center_dist_ranker_factory(
    center_fn: Callable[[Sequence[int]], float],
) -> _RankerFactory:
    def _rank(case: Mapping[str, Any]) -> list[Mapping[str, Any]]:
        lengths = [len(str(src.get("abstract") or "")) for src in case["sources"]]
        center = center_fn(lengths)
        return sorted(
            case["sources"],
            key=lambda src: (
                abs(len(str(src.get("abstract") or "")) - center),
                str(src["key"]),
            ),
        )

    return lambda _cases: _rank


@pytest.mark.parametrize(
    ("arm_name", "ranker_factory"),
    [
        pytest.param(
            "id_suffix_or_non_example",
            _static_sort_key(_metadata_sort_key_id_suffix_or_non_example),
            id="id_suffix_or_non_example",
        ),
        pytest.param(
            "non_example_or_non_1000_doi",
            _static_sort_key(_metadata_sort_key_non_example_or_non_1000_doi),
            id="non_example_or_non_1000_doi",
        ),
        pytest.param(
            "no_synthetic_id_tag",
            _static_sort_key(_metadata_sort_key_no_synthetic_tag),
            id="no_synthetic_id_tag",
        ),
        pytest.param(
            "example_org_first",
            _static_sort_key(_metadata_sort_key_example_org_first),
            id="example_org_first",
        ),
        pytest.param(
            "no_doi_first",
            _static_sort_key(_metadata_sort_key_no_doi_first),
            id="no_doi_first",
        ),
        pytest.param(
            "id_len_desc",
            _static_sort_key(_metadata_sort_key_id_len_desc),
            id="id_len_desc",
        ),
        pytest.param(
            "author_freq_asc",
            _fixture_freq_ranker_factory(_author_tuple, reverse=False),
            id="author_freq_asc",
        ),
        pytest.param(
            "author_freq_desc",
            _fixture_freq_ranker_factory(_author_tuple, reverse=True),
            id="author_freq_desc",
        ),
        pytest.param(
            "surname_freq_asc",
            _surname_freq_ranker_factory(reverse=False),
            id="surname_freq_asc",
        ),
        pytest.param(
            "surname_freq_desc",
            _surname_freq_ranker_factory(reverse=True),
            id="surname_freq_desc",
        ),
        pytest.param(
            "distinct_coauthor_initials",
            _static_sort_key(_metadata_sort_key_distinct_coauthor_initials),
            id="distinct_coauthor_initials",
        ),
        pytest.param(
            "same_coauthor_initials",
            _static_sort_key(_metadata_sort_key_same_coauthor_initials),
            id="same_coauthor_initials",
        ),
        pytest.param(
            "title_freq_asc",
            _fixture_freq_ranker_factory(
                lambda src: str(src.get("title") or ""), reverse=False
            ),
            id="title_freq_asc",
        ),
        pytest.param(
            "title_freq_desc",
            _fixture_freq_ranker_factory(
                lambda src: str(src.get("title") or ""), reverse=True
            ),
            id="title_freq_desc",
        ),
        pytest.param(
            "title_len_desc",
            _static_sort_key(_metadata_sort_key_title_len_desc),
            id="title_len_desc",
        ),
        pytest.param(
            "title_len_asc",
            _static_sort_key(_metadata_sort_key_title_len_asc),
            id="title_len_asc",
        ),
        pytest.param(
            "abstract_len_desc",
            _static_sort_key(_metadata_sort_key_abstract_len_desc),
            id="abstract_len_desc",
        ),
        pytest.param(
            "abstract_len_asc",
            _static_sort_key(_metadata_sort_key_abstract_len_asc),
            id="abstract_len_asc",
        ),
        pytest.param(
            "abstract_len_mean_dist",
            _abstract_len_center_dist_ranker_factory(statistics.mean),
            id="abstract_len_mean_dist",
        ),
        pytest.param(
            "abstract_len_median_dist",
            _abstract_len_center_dist_ranker_factory(statistics.median),
            id="abstract_len_median_dist",
        ),
        pytest.param(
            "abstract_len_interior_quantile",
            lambda _cases: _abstract_len_interior_quantile_ranker,
            id="abstract_len_interior_quantile",
        ),
        pytest.param(
            "shared_sentence_asc",
            _shared_sentence_ranker_factory(reverse=False),
            id="shared_sentence_asc",
        ),
        pytest.param(
            "shared_sentence_desc",
            _shared_sentence_ranker_factory(reverse=True),
            id="shared_sentence_desc",
        ),
    ],
)
def test_query_blind_metadata_arms_fall_below_floor(
    arm_name: str,
    ranker_factory: _RankerFactory,
) -> None:
    fixture = load_fixture()
    floor = fixture["ratchet_floor"]
    rank_case = ranker_factory(fixture["cases"])

    def metadata_arm(case: Mapping[str, Any]) -> list[ShownEntry]:
        ranked = rank_case(case)[: case["max_prompt_sources"]]
        return [
            ShownEntry(key=str(s["key"]), origin="live", text=str(s["abstract"]))
            for s in ranked
        ]

    summary = evaluate_arms(fixture["cases"], {arm_name: metadata_arm})[arm_name]
    for slice_name, pins in floor.items():
        if slice_name == "negative_control":
            continue
        s = summary.by_slice[slice_name]
        assert s.recall_at_10 is not None and s.mrr is not None
        assert s.recall_at_10 < pins["recall_at_10"], (
            f"query-blind metadata arm {arm_name!r} R@10={s.recall_at_10:.4f} >= "
            f"floor {pins['recall_at_10']:.4f} on {slice_name}"
        )
        assert s.mrr < pins["mrr"], (
            f"query-blind metadata arm {arm_name!r} MRR={s.mrr:.4f} >= "
            f"floor {pins['mrr']:.4f} on {slice_name}"
        )


def test_abstract_length_ranks_vary_and_fixed_rank_windows_fall_below_floor() -> None:
    fixture = load_fixture()
    cases = fixture["cases"]
    floor = fixture["ratchet_floor"]

    positive_cases = [c for c in cases if c["relevant_keys"]]
    longest_rel_ranks: list[int] = []
    for case in positive_cases:
        rel_keys = set(case["relevant_keys"])
        ordered = sorted(case["sources"], key=_metadata_sort_key_abstract_len_desc)
        rank = next(
            idx for idx, src in enumerate(ordered, start=1) if src["key"] in rel_keys
        )
        longest_rel_ranks.append(rank)

    rank_counts = Counter(longest_rel_ranks)
    most_common_rank, most_common_count = rank_counts.most_common(1)[0]
    assert most_common_count <= 3, (
        f"relevant abstract length clusters at rank {most_common_rank} "
        f"({most_common_count}/{len(positive_cases)} positive cases)"
    )
    assert len(rank_counts) >= 10, (
        f"expected >= 10 distinct relevant abstract length ranks across positive cases, "
        f"got {len(rank_counts)} ({sorted(longest_rel_ranks)})"
    )

    min_pool = min(len(c["sources"]) for c in positive_cases)
    max_k = max(int(c["max_prompt_sources"]) for c in positive_cases)
    for offset in range(min_pool - max_k + 1):

        def _window_arm(
            case: Mapping[str, Any], *, start: int = offset
        ) -> list[ShownEntry]:
            ordered = sorted(case["sources"], key=_metadata_sort_key_abstract_len_desc)
            window = ordered[start : start + case["max_prompt_sources"]]
            return [
                ShownEntry(key=str(s["key"]), origin="live", text=str(s["abstract"]))
                for s in window
            ]

        summary = evaluate_arms(cases, {f"abs_rank_{offset}": _window_arm})[
            f"abs_rank_{offset}"
        ]
        for slice_name, pins in floor.items():
            if slice_name == "negative_control":
                continue
            s = summary.by_slice[slice_name]
            assert s.recall_at_10 is not None and s.mrr is not None
            assert s.recall_at_10 < pins["recall_at_10"], (
                f"fixed-rank abstract length window offset={offset} "
                f"R@10={s.recall_at_10:.4f} >= floor {pins['recall_at_10']:.4f} on {slice_name}"
            )
            if pins["mrr"] > 0.25:
                assert s.mrr < pins["mrr"], (
                    f"fixed-rank abstract length window offset={offset} "
                    f"MRR={s.mrr:.4f} >= floor {pins['mrr']:.4f} on {slice_name}"
                )


def test_late_answer_span_cases_include_trailing_context() -> None:
    late_cases = [c for c in _FIXTURE_CASES if c["slice"] == "late_answer_span"]
    non_terminal = 0
    for case in late_cases:
        span = case["answer_span"]
        assert span is not None
        for src in case["sources"]:
            if src["key"] == span["key"]:
                ab = str(src["abstract"])
                pos = ab.find(span["sentence"])
                assert pos >= 0
                trailing = len(ab) - (pos + len(span["sentence"]))
                if trailing >= 300:
                    non_terminal += 1
    assert non_terminal >= 2, (
        f"expected >= 2 late_answer_span cases with >= 300 chars of trailing text, got {non_terminal}"
    )


@pytest.mark.parametrize("mode", ["head_only", "tail_only"])
def test_head_and_tail_only_excerpt_mutants_fail_late_span_floor(
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    calls = 0

    def mutant_excerpt(
        abstract: str,
        *,
        max_chars: int,
        **_kwargs: Any,
    ) -> tuple[int, int]:
        nonlocal calls
        calls += 1
        if len(abstract) <= max_chars:
            return (0, len(abstract))
        if mode == "head_only":
            return (0, max_chars)
        return (len(abstract) - max_chars, len(abstract))

    monkeypatch.setattr(search_result_mod, "_extract_bounded_excerpt", mutant_excerpt)
    with pytest.raises(
        AssertionError,
        match=r"ratchet floor regression on late_answer_span\.span_survival",
    ):
        evaluate_fixture_report(require_floor=True)
    assert calls > 0


def test_year_filter_removal_fails_floor() -> None:
    fixture = load_fixture()

    def no_year_filter_arm(case: Mapping[str, Any]) -> list[ShownEntry]:
        return select_bounded_arm({**case, "year_start": None, "year_end": None})

    degraded = evaluate_arms(fixture["cases"], {"no_year": no_year_filter_arm})[
        "no_year"
    ]
    assert degraded.by_slice["year_filtered"].mrr is not None
    assert degraded.by_slice["year_filtered"].mrr < 0.5
    with pytest.raises(AssertionError, match=r"year_filtered\.mrr"):
        assert_ratchet_floor(degraded.by_slice, fixture["ratchet_floor"])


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


def _mutate_rise(
    by_slice: Mapping[str, SliceSummary],
    floor: dict[str, dict[str, float]],
) -> tuple[Mapping[str, SliceSummary], dict[str, dict[str, float]]]:
    floor["paraphrase"]["recall_at_10"] = 0.25
    return by_slice, floor


def _mutate_neg_shown_improvement(
    by_slice: Mapping[str, SliceSummary],
    floor: dict[str, dict[str, float]],
) -> tuple[Mapping[str, SliceSummary], dict[str, dict[str, float]]]:
    floor["negative_control"]["avg_shown"] = 12.0
    return by_slice, floor


def _mutate_delete_metric_pin(
    by_slice: Mapping[str, SliceSummary],
    floor: dict[str, dict[str, float]],
) -> tuple[Mapping[str, SliceSummary], dict[str, dict[str, float]]]:
    del floor["year_filtered"]["mrr"]
    return by_slice, floor


def _mutate_delete_slice(
    by_slice: Mapping[str, SliceSummary],
    floor: dict[str, dict[str, float]],
) -> tuple[Mapping[str, SliceSummary], dict[str, dict[str, float]]]:
    del floor["year_filtered"]
    return by_slice, floor


def _mutate_unknown_metric_key(
    by_slice: Mapping[str, SliceSummary],
    floor: dict[str, dict[str, float]],
) -> tuple[Mapping[str, SliceSummary], dict[str, dict[str, float]]]:
    floor["year_filtered"]["recal_at_10"] = 1.0
    return by_slice, floor


def _mutate_actual_is_none(
    _by_slice: Mapping[str, SliceSummary],
    _floor: dict[str, dict[str, float]],
) -> tuple[Mapping[str, SliceSummary], dict[str, dict[str, float]]]:
    summary = SliceSummary(
        slice_name="paraphrase",
        count=1,
        recall_at_10=0.0,
        mrr=0.0,
        span_survival=None,
        span_defined_count=0,
        span_total_count=1,
        avg_neg_shown=None,
        avg_neg_shown_by_origin=(),
    )
    return (
        {"paraphrase": summary},
        {"paraphrase": {"recall_at_10": 0.0, "mrr": 0.0, "span_survival": 1.0}},
    )


@pytest.mark.parametrize(
    ("mutator", "expected_match"),
    [
        pytest.param(
            _mutate_rise,
            r"ratchet floor rise on paraphrase\.recall_at_10",
            id="rise_requires_floor_update",
        ),
        pytest.param(
            _mutate_neg_shown_improvement,
            r"ratchet floor improvement on negative_control\.avg_shown",
            id="neg_shown_improvement_requires_floor_update",
        ),
        pytest.param(
            _mutate_delete_metric_pin,
            r"missing ratchet floor pin for year_filtered\.mrr",
            id="deleted_metric_pin",
        ),
        pytest.param(
            _mutate_delete_slice,
            r"missing ratchet floor for evaluated slice 'year_filtered'",
            id="deleted_slice",
        ),
        pytest.param(
            _mutate_unknown_metric_key,
            r"unknown ratchet floor metric year_filtered\.recal_at_10",
            id="unknown_metric_key",
        ),
        pytest.param(
            _mutate_actual_is_none,
            r"ratchet floor failed on paraphrase\.span_survival: actual is None",
            id="pinned_metric_actual_is_none",
        ),
    ],
)
def test_floor_ratchet_mutations(
    gold_baseline: tuple[dict[str, Any], ArmSummary],
    mutator: Callable[
        [Mapping[str, SliceSummary], dict[str, dict[str, float]]],
        tuple[Mapping[str, SliceSummary], dict[str, dict[str, float]]],
    ],
    expected_match: str,
) -> None:
    fixture, summary = gold_baseline
    by_slice, mutated_floor = mutator(
        summary.by_slice, copy.deepcopy(fixture["ratchet_floor"])
    )
    with pytest.raises(AssertionError, match=expected_match):
        assert_ratchet_floor(by_slice, mutated_floor)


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


def test_negative_controls_report_undefined_recall_and_are_excluded_from_mean(
    gold_baseline: tuple[dict[str, Any], ArmSummary],
) -> None:
    fixture, full_summary = gold_baseline
    positive_cases = [c for c in fixture["cases"] if c["slice"] != "negative_control"]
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
    base, renamed = summaries["base"], summaries["renamed_refs"]

    assert base.by_slice["exact_id"].recall_at_10 == pytest.approx(1.0)
    for res_a, res_b in zip(base.case_results, renamed.case_results, strict=True):
        assert res_a.shown_items == res_b.shown_items
        assert res_a.recall_at_10 == res_b.recall_at_10
        assert res_a.mrr == res_b.mrr
        assert res_a.span_survived == res_b.span_survived

    table = format_slice_table(summaries, human_count=0, cohort="authored")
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

    table = format_slice_table(summaries, human_count=0, cohort="authored")
    assert "base:neg" in table
    assert "changed:neg" in table
    assert "live:10.0" in table
    assert "library:1.0" in table


def test_evaluate_fixture_report_accepts_multiple_arms_and_checks_base_floor() -> None:
    fixture = load_fixture()

    def empty_changed_arm(_case: Mapping[str, Any]) -> tuple[ShownEntry, ...]:
        return ()

    report = evaluate_fixture_report(
        fixture,
        arms={"base": select_bounded_arm, "changed": empty_changed_arm},
        require_floor=True,
    )
    assert "base:R@10" in report.table
    assert "changed:R@10" in report.table
    assert "changed:neg" in report.table
    assert report.cohorts["authored"]["changed"].mean_recall_at_10 == pytest.approx(0.0)


def test_empty_arms_raises_value_error() -> None:
    fixture = load_fixture()
    with pytest.raises(ValueError, match=r"arms must not be empty"):
        evaluate_fixture_report(fixture, arms={})
    with pytest.raises(ValueError, match=r"arms must not be empty"):
        evaluate_arms(fixture["cases"][:1], {})


# --- Cohort reporting, per-case contract validation, and per-cohort floors ---


@pytest.mark.skipif(
    not os.environ.get(PRIVATE_FIXTURE_ENV, "").strip(),
    reason=(
        f"Live entry point for private human fixtures; set {PRIVATE_FIXTURE_ENV} "
        "to evaluate an external gold file (decision paths are covered by "
        "test_private_fixture_entry_*)."
    ),
)
def test_private_fixture_from_env_or_skip() -> None:
    """Live pytest entry point that reads ``os.environ[CEREBRO_RETRIEVAL_GOLD_PRIVATE_PATH]``."""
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


def test_duplicate_case_ids_and_missing_id_are_rejected() -> None:
    fixture = load_fixture()
    base_case = fixture["cases"][0]

    no_id = {k: v for k, v in base_case.items() if k != "id"}
    with pytest.raises(ValueError, match=r"case missing required field 'id'"):
        evaluate_fixture_report({"version": "1.0.0", "cases": [no_id]})

    dup_human = [
        {**base_case, "id": "dup-human-id", "label_source": "human"},
        {**base_case, "id": "dup-human-id", "label_source": "human"},
    ]
    with pytest.raises(ValueError, match=r"duplicate case ids.*dup-human-id"):
        evaluate_fixture_report({"version": "1.0.0", "cases": dup_human})

    dup_authored = [
        {**base_case, "id": "dup-authored-id", "label_source": "authored"},
        {**base_case, "id": "dup-authored-id", "label_source": "authored"},
    ]
    with pytest.raises(ValueError, match=r"duplicate case ids.*dup-authored-id"):
        evaluate_fixture_report({"version": "1.0.0", "cases": dup_authored})


@pytest.mark.parametrize(
    ("patch", "expected_match"),
    [
        pytest.param(
            {"query": "   "},
            r"query must be a non-empty string",
            id="blank_query",
        ),
        pytest.param(
            {"year_start": 2025, "year_end": 2020},
            r"year_start.*>.*year_end",
            id="inverted_year_range",
        ),
        pytest.param(
            {"evidence_budget_tokens": 0},
            r"evidence_budget_tokens must be a positive integer",
            id="non_positive_budget",
        ),
        pytest.param(
            {"max_prompt_sources": 0},
            r"max_prompt_sources must be a positive integer",
            id="non_positive_max_prompt_sources",
        ),
        pytest.param(
            {"answer_span": {"key": "not_in_pool", "sentence": "anything"}},
            r"answer_span\.key 'not_in_pool' not in relevant_keys",
            id="answer_span_key_not_in_relevant_keys",
        ),
        pytest.param(
            {
                "answer_span": {
                    "key": _FIXTURE_CASES[0]["relevant_keys"][0],
                    "sentence": "sentence absent from source",
                }
            },
            r"answer_span\.sentence not found in source abstract",
            id="answer_span_sentence_missing_from_source",
        ),
        pytest.param(
            {"slice": "negative_control"},
            r"negative_control must have empty relevant_keys",
            id="negative_control_with_relevant_keys",
        ),
        pytest.param(
            {"slice": "negative_control", "relevant_keys": []},
            r"negative_control must have answer_span=None",
            id="negative_control_with_answer_span",
        ),
        pytest.param(
            {"relevant_keys": [], "answer_span": None},
            r"must have non-empty relevant_keys",
            id="positive_slice_with_empty_relevant_keys",
        ),
        pytest.param(
            {
                "sources": [
                    {
                        k: v
                        for k, v in _FIXTURE_CASES[0]["sources"][0].items()
                        if k != "key"
                    }
                ]
            },
            r"source\[0\] missing non-empty 'key'",
            id="source_missing_key",
        ),
        pytest.param(
            {"sources": [{**_FIXTURE_CASES[0]["sources"][0], "key": "   "}]},
            r"source\[0\] missing non-empty 'key'",
            id="source_blank_key",
        ),
        pytest.param(
            {
                "answer_span": {
                    "key": _FIXTURE_CASES[0]["relevant_keys"][0],
                    "sentence": "   ",
                }
            },
            r"answer_span\.sentence must be a non-empty string",
            id="answer_span_whitespace_sentence",
        ),
        pytest.param(
            {
                "answer_span": {
                    "key": _FIXTURE_CASES[0]["relevant_keys"][0],
                    "sentence": next(
                        s["title"]
                        for s in _FIXTURE_CASES[0]["sources"]
                        if s["key"] == _FIXTURE_CASES[0]["relevant_keys"][0]
                    ),
                }
            },
            r"answer_span\.sentence not found in source abstract",
            id="answer_span_title_only_rejected",
        ),
        pytest.param(
            {
                "answer_span": {
                    "key": _FIXTURE_CASES[0]["relevant_keys"][0],
                    "sentence": 1200,
                }
            },
            r"answer_span\.sentence must be a non-empty string",
            id="answer_span_non_string_sentence",
        ),
        pytest.param(
            {
                "answer_span": {
                    "key": 123,
                    "sentence": _FIXTURE_CASES[0]["answer_span"]["sentence"],
                }
            },
            r"answer_span\.key must be a non-empty string",
            id="answer_span_non_string_key",
        ),
        pytest.param(
            {
                "slice": "negative_control",
                "relevant_keys": [],
                "answer_span": None,
                "sources": [],
            },
            r"human-bad-1: sources must be a non-empty sequence",
            id="negative_control_with_empty_sources",
        ),
        pytest.param(
            {"sources": "not-a-list"},
            r"human-bad-1: sources must be a non-empty sequence",
            id="non_sequence_sources",
        ),
        pytest.param(
            {"sources": None},
            r"human-bad-1: sources must be a non-empty sequence",
            id="null_sources",
        ),
        pytest.param(
            {"relevant_keys": _FIXTURE_CASES[0]["relevant_keys"][0]},
            r"human-bad-1: relevant_keys must be a sequence of non-empty strings",
            id="string_relevant_keys",
        ),
        pytest.param(
            {"relevant_keys": None},
            r"human-bad-1: relevant_keys must be a sequence of non-empty strings",
            id="null_relevant_keys",
        ),
        pytest.param(
            {"relevant_keys": [123]},
            r"human-bad-1: relevant_keys must be a sequence of non-empty strings",
            id="non_string_element_in_relevant_keys",
        ),
        pytest.param(
            {"relevant_keys": ["   "]},
            r"human-bad-1: relevant_keys must be a sequence of non-empty strings",
            id="blank_element_in_relevant_keys",
        ),
        pytest.param(
            {"slice": "   "},
            r"human-bad-1: slice must be a non-empty string",
            id="blank_slice",
        ),
        pytest.param(
            {"slice": None},
            r"human-bad-1: slice must be a non-empty string",
            id="null_slice",
        ),
        pytest.param(
            {"label_source": []},
            r"human-bad-1: invalid label_source \[\]",
            id="list_label_source",
        ),
        pytest.param(
            {"label_source": {}},
            r"human-bad-1: invalid label_source \{\}",
            id="dict_label_source",
        ),
        pytest.param(
            {"label_source": 123},
            r"human-bad-1: invalid label_source 123",
            id="int_label_source",
        ),
        pytest.param(
            {"sources": [{**_FIXTURE_CASES[0]["sources"][0], "authors": "J. Doe"}]},
            r"human-bad-1: source\[0\] 'authors' must be a sequence of non-empty strings",
            id="string_authors",
        ),
        pytest.param(
            {
                "sources": [
                    {**_FIXTURE_CASES[0]["sources"][0], "authors": {"first": "J. Doe"}}
                ]
            },
            r"human-bad-1: source\[0\] 'authors' must be a sequence of non-empty strings",
            id="mapping_authors",
        ),
        pytest.param(
            {"sources": [{**_FIXTURE_CASES[0]["sources"][0], "authors": 42}]},
            r"human-bad-1: source\[0\] 'authors' must be a sequence of non-empty strings",
            id="scalar_int_authors",
        ),
        pytest.param(
            {
                "sources": [
                    {**_FIXTURE_CASES[0]["sources"][0], "authors": ["J. Doe", None]}
                ]
            },
            r"human-bad-1: source\[0\] 'authors' must be a sequence of non-empty strings",
            id="null_element_in_authors",
        ),
        pytest.param(
            {"sources": [{**_FIXTURE_CASES[0]["sources"][0], "authors": ["   "]}]},
            r"human-bad-1: source\[0\] 'authors' must be a sequence of non-empty strings",
            id="blank_element_in_authors",
        ),
        pytest.param(
            {
                "sources": [
                    _FIXTURE_CASES[0]["sources"][0],
                    _FIXTURE_CASES[0]["sources"][0],
                ]
            },
            r"human-bad-1: duplicate source key",
            id="duplicate_source_key_identical",
        ),
        pytest.param(
            {
                "sources": [
                    _FIXTURE_CASES[0]["sources"][0],
                    {
                        **_FIXTURE_CASES[0]["sources"][1],
                        "key": _FIXTURE_CASES[0]["sources"][0]["key"],
                    },
                ]
            },
            r"human-bad-1: duplicate source key",
            id="duplicate_source_key_distinct_papers",
        ),
        pytest.param(
            {
                "sources": [
                    _CASE0_REL,
                    {**_CASE0_REL, "id": f"{_CASE0_REL['id']} "},
                ]
            },
            r"human-bad-1: duplicate source key",
            id="duplicate_source_key_trailing_space_provider_id",
        ),
        pytest.param(
            {
                "sources": [
                    _CASE0_REL,
                    {
                        **_CASE0_REL,
                        "id": str(_CASE0_REL["id"]).upper(),
                        "source": f" {str(_CASE0_REL['source']).upper()} ",
                    },
                ]
            },
            r"human-bad-1: duplicate source key",
            id="duplicate_source_key_case_whitespace_provider_identity",
        ),
        pytest.param(
            {
                "sources": [
                    _CASE0_REL,
                    {**_CASE0_REL, "key": f"{_CASE0_REL['key']} "},
                ]
            },
            r"human-bad-1: duplicate source key",
            id="duplicate_source_key_whitespace_varied_key",
        ),
        pytest.param(
            {
                "sources": [
                    _CASE0_REL,
                    {**_CASE0_REL, "key": str(_CASE0_REL["key"]).upper()},
                ]
            },
            r"human-bad-1: duplicate source key",
            id="duplicate_source_key_case_varied_key",
        ),
        pytest.param(
            {
                "sources": [
                    _CASE0_REL,
                    {**_CASE0_REL, "id": ""},
                ]
            },
            r"human-bad-1: duplicate source key",
            id="duplicate_source_key_idless_same_provider_doi_url",
        ),
        pytest.param(
            {
                "sources": [
                    _CASE0_REL,
                    {**_CASE0_REL, "id": None, "source": ""},
                ]
            },
            r"human-bad-1: duplicate source key",
            id="duplicate_source_key_idless_providerless_doi_url",
        ),
        pytest.param(
            {
                "sources": [
                    {**_CASE0_REL, "id": ""},
                    {**_CASE0_REL, "id": " ", "source": "openalex"},
                ]
            },
            r"human-bad-1: duplicate source key",
            id="duplicate_source_key_both_idless_cross_provider_doi_url",
        ),
        pytest.param(
            {
                "sources": [
                    _CASE0_REL,
                    {
                        **_CASE0_REL,
                        "key": f"{_CASE0_REL['key']} ",
                        "id": "W99999999",
                        "source": "openalex",
                    },
                ]
            },
            r"human-bad-1: duplicate source key",
            id="duplicate_source_key_whitespace_varied_cross_provider_mirror",
        ),
    ],
)
def test_human_fixture_enforces_full_per_case_contract(
    patch: dict[str, Any],
    expected_match: str,
) -> None:
    human_case = {
        **_FIXTURE_CASES[0],
        "id": "human-bad-1",
        "label_source": "human",
        **patch,
    }
    with pytest.raises(ValueError, match=expected_match):
        evaluate_fixture_report({"version": "1.0.0", "cases": [human_case]})


def test_fifty_case_threshold_counts_only_recall_defined_human_cases(
    tmp_path: Path,
) -> None:
    fixture = load_fixture()
    pos_template = next(c for c in fixture["cases"] if c["slice"] == "exact_id")
    neg_template = next(c for c in fixture["cases"] if c["slice"] == "negative_control")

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
    out_40 = evaluate_fixture_report(load_fixture(path_40)).table
    assert "40/50" in out_40
    assert "below 50-case minimum" in out_40
    assert "example: at 40/50" in out_40

    cases_50_pos = [
        {**pos_template, "id": f"human-pos-{i:03d}", "label_source": "human"}
        for i in range(50)
    ]
    path_50 = tmp_path / "human_50_pos.json"
    path_50.write_text(
        json.dumps({"version": "1.0.0", "cases": cases_50_pos}), encoding="utf-8"
    )
    out_50 = evaluate_fixture_report(load_fixture(path_50)).table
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

    evaluate_fixture_report(mixed, require_floor=True, emit_table=True)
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


def test_orphaned_and_partial_per_cohort_floors_are_rejected() -> None:
    fixture = load_fixture()
    human_case = {**fixture["cases"][0], "id": "h1", "label_source": "human"}
    authored_case = {**fixture["cases"][1], "id": "a1", "label_source": "authored"}
    exact_floor = {"exact_id": {"recall_at_10": 1.0, "mrr": 1.0, "span_survival": 1.0}}

    # Deleting every human case while leaving ratchet_floor_human pinned must fail.
    orphaned_human_floor = {
        "version": "1.0.0",
        "ratchet_floor_human": exact_floor,
        "ratchet_floor_authored": exact_floor,
        "cases": [authored_case],
    }
    for require_floor in (True, False):
        with pytest.raises(
            ValueError, match=r"ratchet_floor_human.*human cohort with no cases"
        ):
            evaluate_fixture_report(orphaned_human_floor, require_floor=require_floor)

    # Human-only fixture with an orphaned ratchet_floor_authored must fail.
    orphaned_authored_floor = {
        "version": "1.0.0",
        "ratchet_floor_authored": exact_floor,
        "cases": [human_case],
    }
    with pytest.raises(
        ValueError, match=r"ratchet_floor_authored.*authored cohort with no cases"
    ):
        evaluate_fixture_report(orphaned_authored_floor, require_floor=True)

    # Mixed fixture pinning only one cohort must fail even when require_floor=False.
    mixed_only_human_floor = {
        "version": "1.0.0",
        "ratchet_floor_human": exact_floor,
        "cases": [human_case, authored_case],
    }
    for require_floor in (True, False):
        with pytest.raises(
            ValueError, match=r"ratchet_floor_authored.*authored cohort"
        ):
            evaluate_fixture_report(mixed_only_human_floor, require_floor=require_floor)

    mixed_only_authored_floor = {
        "version": "1.0.0",
        "ratchet_floor_authored": exact_floor,
        "cases": [human_case, authored_case],
    }
    with pytest.raises(ValueError, match=r"ratchet_floor_human.*human cohort"):
        evaluate_fixture_report(mixed_only_authored_floor, require_floor=False)

    # Single-cohort fixture combining flat and per-cohort floors must fail loudly.
    ambiguous_single_cohort_floor = {
        "version": "1.0.0",
        "ratchet_floor": exact_floor,
        "ratchet_floor_authored": exact_floor,
        "cases": [authored_case],
    }
    with pytest.raises(
        ValueError, match=r"cannot specify both 'ratchet_floor' and per-cohort floors"
    ):
        evaluate_fixture_report(ambiguous_single_cohort_floor, require_floor=False)


def test_mixed_per_cohort_floor_catches_canceling_cohort_changes_both_directions() -> (
    None
):
    fixture = load_fixture()
    hit_case = next(c for c in fixture["cases"] if c["slice"] == "exact_id")
    miss_case = next(
        c for c in fixture["cases"] if c["id"] == "paraphrase_synonym_gap_lexical_hard"
    )

    # Direction A: human drops (1.0 -> 0.0) while authored rises (0.0 -> 1.0).
    human_drop_fixture = {
        "version": "1.0.0",
        "ratchet_floor_human": {"exact_id": {"recall_at_10": 1.0, "mrr": 1.0}},
        "ratchet_floor_authored": {
            "exact_id": {"recall_at_10": 0.0, "mrr": 0.0, "span_survival": 0.0}
        },
        "cases": [
            {
                **miss_case,
                "id": "human-drop",
                "slice": "exact_id",
                "label_source": "human",
            },
            {
                **hit_case,
                "id": "authored-rise",
                "slice": "exact_id",
                "label_source": "authored",
            },
        ],
    }
    with pytest.raises(
        AssertionError, match=r"ratchet floor regression on exact_id\.recall_at_10"
    ):
        evaluate_fixture_report(human_drop_fixture)

    # Direction B: human passes (1.0 == 1.0) while authored drops (1.0 -> 0.0).
    authored_drop_fixture = {
        "version": "1.0.0",
        "ratchet_floor_human": {
            "exact_id": {"recall_at_10": 1.0, "mrr": 1.0, "span_survival": 1.0}
        },
        "ratchet_floor_authored": {"exact_id": {"recall_at_10": 1.0, "mrr": 1.0}},
        "cases": [
            {
                **hit_case,
                "id": "human-pass",
                "slice": "exact_id",
                "label_source": "human",
            },
            {
                **miss_case,
                "id": "authored-drop",
                "slice": "exact_id",
                "label_source": "authored",
            },
        ],
    }
    with pytest.raises(
        AssertionError, match=r"ratchet floor regression on exact_id\.recall_at_10"
    ):
        evaluate_fixture_report(authored_drop_fixture)

    # Flat pooled floor on a mixed fixture is rejected.
    mixed_flat_floor = {
        "version": "1.0.0",
        "ratchet_floor": {
            "exact_id": {"recall_at_10": 0.5, "mrr": 0.5, "span_survival": 1.0}
        },
        "cases": human_drop_fixture["cases"],
    }
    with pytest.raises(ValueError, match=r"mixed fixture must pin per-cohort floors"):
        evaluate_fixture_report(mixed_flat_floor)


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

    evaluate_fixture_report(mixed, arms={"base": counting_arm})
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
        evaluate_fixture_report(mixed, arms={"base": first_call_empty_arm})


def test_default_report_prints_table_before_failing_pin(
    capsys: pytest.CaptureFixture[str],
) -> None:
    fixture = load_fixture()
    stricter_floor = copy.deepcopy(fixture["ratchet_floor"])
    stricter_floor["late_answer_span"]["recall_at_10"] = 1.0
    broken = {**fixture, "ratchet_floor": stricter_floor}

    with pytest.raises(AssertionError, match=r"late_answer_span\.recall_at_10"):
        evaluate_fixture_report(broken, require_floor=True, emit_table=True)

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

    with pytest.raises(
        ValueError, match=r"missing required floor 'ratchet_floor' for authored cohort"
    ):
        evaluate_fixture_report(no_floor, require_floor=True, emit_table=True)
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
    with pytest.raises(ValueError, match=r"contains no cases"):
        evaluate_fixture_report(load_fixture(empty_path))

    with pytest.raises(AssertionError, match=r"missing slice 'exact_id' in evaluation"):
        assert_ratchet_floor(
            {},
            {"exact_id": {"recall_at_10": 1.0, "mrr": 1.0, "span_survival": 1.0}},
        )


@pytest.mark.parametrize("bad_id", ["", "   ", None, 123])
def test_malformed_case_ids_are_rejected(bad_id: Any) -> None:
    bad_case = {**_FIXTURE_CASES[0], "id": bad_id}
    with pytest.raises(ValueError, match=r"case id must be a non-empty string"):
        evaluate_fixture_report({"version": "1.0.0", "cases": [bad_case]})


@pytest.mark.parametrize("bad_min", [1, 0, -5, 49, True, None, "50", 50.5])
def test_min_human_cases_below_floor_or_invalid_is_rejected(bad_min: Any) -> None:
    human_case = {**_FIXTURE_CASES[0], "id": "h-min-1", "label_source": "human"}
    with pytest.raises(ValueError, match=r"min_human_cases.*>= 50"):
        evaluate_fixture_report(
            {
                "version": "1.0.0",
                "min_human_cases_for_claims": bad_min,
                "cases": [human_case],
            }
        )
    summaries = evaluate_arms([human_case], {"base": select_bounded_arm})
    with pytest.raises(ValueError, match=r"min_human_cases.*>= 50"):
        format_slice_table(
            summaries,
            human_count=1,
            cohort="human",
            min_human_cases=bad_min,
        )


def test_min_human_cases_above_floor_is_honored() -> None:
    human_case = {**_FIXTURE_CASES[0], "id": "h-min-60", "label_source": "human"}
    report = evaluate_fixture_report(
        {
            "version": "1.0.0",
            "min_human_cases_for_claims": 60,
            "cases": [human_case],
        }
    )
    assert "1/60" in report.table
    assert "below 60-case minimum" in report.table


@pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity"])
def test_load_fixture_rejects_non_finite_json_constants(
    tmp_path: Path,
    token: str,
) -> None:
    bad_json = tmp_path / f"bad_{token}.json"
    bad_json.write_text(
        '{"version": "1.0.0", "ratchet_floor": {"exact_id": {"recall_at_10": '
        + token
        + '}}, "cases": []}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=r"non-finite JSON constant"):
        load_fixture(bad_json)


@pytest.mark.parametrize("token", ["1e400", "-1e400"])
def test_load_fixture_rejects_overflowing_json_floats(
    tmp_path: Path,
    token: str,
) -> None:
    bad_json = tmp_path / f"overflow_{token}.json"
    bad_json.write_text(
        '{"version": "1.0.0", "ratchet_floor": {"exact_id": {"recall_at_10": '
        + token
        + '}}, "cases": []}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=r"non-finite JSON float"):
        load_fixture(bad_json)


@pytest.mark.parametrize(
    "bad_pin",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        pytest.param(10**400, id="huge_int"),
        pytest.param(-(10**400), id="neg_huge_int"),
        True,
        None,
        "1.0",
    ],
)
def test_assert_ratchet_floor_rejects_non_finite_or_non_numeric_pins(
    bad_pin: Any,
) -> None:
    zero_summary = SliceSummary(
        slice_name="exact_id",
        count=1,
        recall_at_10=0.0,
        mrr=0.0,
        span_survival=0.0,
        span_defined_count=1,
        span_total_count=1,
        avg_neg_shown=None,
        avg_neg_shown_by_origin=(),
    )
    with pytest.raises(ValueError, match=r"ratchet floor pin.*finite number"):
        assert_ratchet_floor(
            {"exact_id": zero_summary},
            {"exact_id": {"recall_at_10": bad_pin, "mrr": 0.0, "span_survival": 0.0}},
        )


def test_assert_ratchet_floor_rejects_non_finite_actual_and_non_mapping_slice() -> None:
    nan_summary = SliceSummary(
        slice_name="exact_id",
        count=1,
        recall_at_10=float("nan"),
        mrr=0.0,
        span_survival=0.0,
        span_defined_count=1,
        span_total_count=1,
        avg_neg_shown=None,
        avg_neg_shown_by_origin=(),
    )
    with pytest.raises(ValueError, match=r"measured value.*finite number"):
        assert_ratchet_floor(
            {"exact_id": nan_summary},
            {"exact_id": {"recall_at_10": 0.0, "mrr": 0.0, "span_survival": 0.0}},
        )
    with pytest.raises(
        ValueError, match=r"ratchet floor for slice 'exact_id' must be a mapping"
    ):
        assert_ratchet_floor({"exact_id": nan_summary}, cast(Any, {"exact_id": None}))


@pytest.mark.parametrize(
    "floor_key",
    ["ratchet_floor", "ratchet_floor_authored", "ratchet_floor_human"],
)
@pytest.mark.parametrize("bad_floor", [None, [], "bad"])
def test_null_or_non_mapping_ratchet_floor_is_rejected_even_when_optional(
    floor_key: str,
    bad_floor: Any,
) -> None:
    cohort = "human" if floor_key == "ratchet_floor_human" else "authored"
    case = {**_FIXTURE_CASES[0], "id": f"case-{cohort}", "label_source": cohort}
    with pytest.raises(ValueError, match=rf"{floor_key}.*must be a mapping"):
        evaluate_fixture_report(
            {"version": "1.0.0", floor_key: bad_floor, "cases": [case]},
            require_floor=False,
        )


# --- R4 long_document slice evaluation gate ---


def test_long_document_slice_three_arms_meet_r4_gate() -> None:
    """R4 evaluation gate: 3-arm comparison on >=15 long-document authored cases."""
    import sys

    fixture = load_fixture()
    cases = fixture["long_document_cases"]
    assert len(cases) >= 15

    two_sentence_far_apart = 0
    for case in cases:
        assert case["slice"] == "long_document"
        assert case["label_source"] == "authored"
        abstract = str(case["abstract"])
        full_text = "\n".join(case["pages"])
        gold = list(case["gold_sentences"])
        assert 1 <= len(gold) <= 2
        for sentence in gold:
            assert sentence not in abstract, (
                f"{case['id']}: gold sentence must not appear in abstract"
            )
            assert sentence in full_text, (
                f"{case['id']}: gold sentence missing from document pages"
            )
        if len(gold) == 2:
            pos0 = full_text.index(gold[0])
            pos1 = full_text.index(gold[1])
            assert abs(pos1 - pos0) > int(case["token_budget"]) * 3, (
                f"{case['id']}: two gold sentences are not far apart"
            )
            two_sentence_far_apart += 1
    assert two_sentence_far_apart >= 5

    summaries = evaluate_long_document_slice(cases)
    table = format_long_document_table(
        summaries, min_human_cases=fixture["min_human_cases_for_claims"]
    )
    sys.stdout.write("\n" + table + "\n")

    assert summaries["abstract_only"].span_survival == pytest.approx(0.0)
    assert summaries["select_passages"].span_survival >= 0.80
    assert (
        summaries["select_passages"].span_survival
        >= summaries["single_excerpt"].span_survival + 0.20
    )


# --- L3 library search two-arm evaluation gate ---


def test_library_search_two_arms_meet_l3_gate() -> None:
    """L3 evaluation gate: live_only vs live_plus_library across existing, cross_run, upload, and negative_control slices."""
    import sys

    from tests.fixtures.retrieval_harness import (
        evaluate_library_search_arms,
        format_library_search_table,
    )

    fixture = load_fixture()
    cross_run_cases = fixture["cross_run_cases"]
    upload_cases = fixture["upload_cases"]
    neg_lib = fixture["negative_control_library"]

    assert len(cross_run_cases) >= 10
    for case in cross_run_cases:
        assert case["slice"] == "cross_run"
        assert case["label_source"] == "authored"
        live_keys = {str(s["key"]) for s in case["sources"]}
        lib_keys = {str(s["key"]) for s in case["library_sources"]}
        for rel_key in case["relevant_keys"]:
            assert rel_key in lib_keys
            assert rel_key not in live_keys

    assert len(upload_cases) >= 5
    for case in upload_cases:
        assert case["slice"] == "upload"
        assert case["label_source"] == "authored"
        gold_doc = str(case["gold_document_id"])
        gold_loc = str(case["gold_locator"])
        assert any(
            str(p["document_id"]) == gold_doc and str(p["locator"]) == gold_loc
            for p in case["upload_passages"]
        )

    neg_ids = {
        str(c["id"]) for c in fixture["cases"] if c["slice"] == "negative_control"
    }
    assert neg_ids.issubset(set(neg_lib))

    result = evaluate_library_search_arms(fixture)
    table = format_library_search_table(
        result, min_human_cases=fixture["min_human_cases_for_claims"]
    )
    sys.stdout.write("\n" + table + "\n")

    floor = fixture["ratchet_floor"]
    for slice_name in REQUIRED_SLICES:
        base_s = result.live_only.by_slice[slice_name]
        lib_s = result.live_plus_library.by_slice[slice_name]
        pinned = floor[slice_name]
        if "recall_at_10" in pinned:
            assert base_s.recall_at_10 is not None
            assert lib_s.recall_at_10 is not None
            assert lib_s.recall_at_10 >= pinned["recall_at_10"] - 1e-4
        if "mrr" in pinned:
            assert base_s.mrr is not None
            assert lib_s.mrr is not None
            assert lib_s.mrr >= pinned["mrr"] - 1e-4

    # exact_id unchanged
    assert result.live_plus_library.by_slice["exact_id"].recall_at_10 == pytest.approx(
        result.live_only.by_slice["exact_id"].recall_at_10
    )
    # paraphrase improves by >= 0.10 absolute
    base_para = result.live_only.by_slice["paraphrase"].recall_at_10
    lib_para = result.live_plus_library.by_slice["paraphrase"].recall_at_10
    assert base_para is not None and lib_para is not None
    assert lib_para >= base_para + 0.10

    # cross_run: 0 -> >= 0.80
    assert result.cross_run_live_only_recall == pytest.approx(0.0)
    assert result.cross_run_library_recall >= 0.80

    # upload: 0 -> >= 0.80 (matched by exact document_id + locator)
    assert result.upload_live_only_recall == pytest.approx(0.0)
    assert result.upload_library_recall >= 0.80

    # negative_control: share with zero library sources shown >= 0.80
    assert result.negative_control_zero_library_share_live_only == pytest.approx(1.0)
    assert result.negative_control_zero_library_share >= 0.80


def test_library_search_removing_cutoff_fails_negative_control_gate() -> None:
    """Mutation (i): removing the similarity cutoff causes negative_control to fail."""
    from tests.fixtures.retrieval_harness import evaluate_library_search_arms

    fixture = load_fixture()
    no_cutoff = evaluate_library_search_arms(fixture, similarity_cutoff=0.0)
    assert no_cutoff.negative_control_zero_library_share < 0.80


# --- L4 Part B citation snowball evaluation gate ---


def test_citation_snowball_two_arms_meet_l4_part_b_gate() -> None:
    """L4 Part B evaluation gate: L3 arm vs L3 + citation snowball across existing, snowball, single-citer control, and negative_control slices."""
    import sys

    from tests.fixtures.retrieval_harness import (
        evaluate_snowball_arms,
        format_snowball_table,
    )

    fixture = load_fixture()
    snowball_cases = fixture["snowball_cases"]
    single_citer_controls = fixture["snowball_single_citer_controls"]

    assert len(snowball_cases) >= 10
    for case in snowball_cases:
        assert case["slice"] == "snowball"
        assert case["label_source"] == "authored"
        live_keys = {str(s["key"]) for s in case["sources"]}
        lib_keys = {str(s["key"]) for s in case["library_sources"]}
        for rel_key in case["relevant_keys"]:
            assert rel_key in lib_keys
            assert rel_key not in live_keys

    assert len(single_citer_controls) >= 5
    for case in single_citer_controls:
        assert case["slice"] == "snowball_single_citer"
        assert case["label_source"] == "authored"
        assert len(case["forbidden_cited_keys"]) >= 1

    result = evaluate_snowball_arms(fixture)
    table = format_snowball_table(
        result, min_human_cases=fixture["min_human_cases_for_claims"]
    )
    sys.stdout.write("\n" + table + "\n")
    assert "snowball" in table
    assert "cross_run" in table
    assert "upload" in table

    # No existing slice lower than L3 arm.
    for slice_name in REQUIRED_SLICES:
        l3_s = result.l3_arm.by_slice[slice_name]
        sb_s = result.snowball_arm.by_slice[slice_name]
        if l3_s.recall_at_10 is not None:
            assert sb_s.recall_at_10 is not None
            assert sb_s.recall_at_10 >= l3_s.recall_at_10 - 1e-4

    # cross_run and upload slices evaluated through both arms with no recall drop.
    assert result.cross_run_count >= 10
    assert result.cross_run_recall_after >= result.cross_run_recall_l3 - 1e-4
    assert result.upload_count >= 5
    assert result.upload_recall_after >= result.upload_recall_l3 - 1e-4

    # snowball recall@10 gain >= 0.20 absolute over L3 arm.
    assert result.snowball_recall_after >= result.snowball_recall_l3 + 0.20

    # Single-citer controls: share with cited work not added == 1.0 in both arms.
    assert result.single_citer_clean_share_l3 == pytest.approx(1.0)
    assert result.single_citer_clean_share_after == pytest.approx(1.0)

    # negative_control: share with zero added candidates not lower than L3 arm.
    assert (
        result.negative_control_zero_added_share_after
        >= result.negative_control_zero_added_share_l3 - 1e-4
    )


def test_citation_snowball_disabling_production_lookup_fails_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stubbing ``LibraryPassageRepository.search_citation_snowball`` to [] must fail the Part B gate."""
    from src.repositories.library_passage_repository import LibraryPassageRepository
    from tests.fixtures.retrieval_harness import evaluate_snowball_arms

    calls = 0

    async def _empty_snowball(self: Any, *args: Any, **kwargs: Any) -> list[Any]:
        nonlocal calls
        calls += 1
        return []

    monkeypatch.setattr(
        LibraryPassageRepository, "search_citation_snowball", _empty_snowball
    )
    result = evaluate_snowball_arms(load_fixture())
    assert calls > 0
    assert result.snowball_candidates_added_total == 0
    assert result.snowball_recall_after < result.snowball_recall_l3 + 0.20


def test_citation_snowball_regression_on_existing_and_negative_slices_detected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A broken snowball lookup that displaces paraphrase hits or injects negative-control hits must change the snowball arm."""
    from sqlalchemy import select

    from src.models.db.library_passage import LibraryPassage
    from src.repositories.library_passage_repository import (
        LibraryPassageRepository,
        NearestPassageHit,
    )
    from tests.fixtures.retrieval_harness import evaluate_snowball_arms

    async def _poison_snowball(
        self: LibraryPassageRepository,
        *,
        top_hits: Any,
        organization_id: Any,
        embedding_space: str,
        options: Any = None,
        **_kwargs: Any,
    ) -> list[NearestPassageHit]:
        top_digests = {h.content_sha256 for h in top_hits}
        rows = (
            await self.session.execute(
                select(LibraryPassage.content_sha256, LibraryPassage.locator).where(
                    LibraryPassage.organization_id == organization_id,
                    LibraryPassage.embedding_space == embedding_space,
                    LibraryPassage.document_id.is_(None),
                )
            )
        ).all()
        limit = options.max_candidates if options is not None else 10
        return [
            NearestPassageHit(
                kind="public",
                content_sha256=str(digest),
                passage_locator=str(locator),
                score=0.99,
            )
            for digest, locator in rows
            if str(digest) not in top_digests
        ][:limit]

    monkeypatch.setattr(
        LibraryPassageRepository, "search_citation_snowball", _poison_snowball
    )
    fixture = copy.deepcopy(load_fixture())
    # Keep only unrelated negative-control entries so L3 drops them under the
    # shared cap (zero_added_l3 == 1.0), while a broken snowball returning 0.99
    # forces one into the shown set (zero_added_after < 1.0).
    for cid, entries in fixture["negative_control_library"].items():
        unrelated = [e for e in entries if e.get("role") == "over_cutoff_unrelated"]
        if unrelated:
            clone = dict(unrelated[0])
            clone["key"] = f"{clone['key']}_snowball_injected"
            clone["title"] = "Orthogonal pottery catalog"
            clone["abstract"] = "Zebra origami ceramics quartz."
            fixture["negative_control_library"][cid] = [*unrelated, clone]

    result = evaluate_snowball_arms(fixture, similarity_cutoff=0.05)
    l3_para = result.l3_arm.by_slice["paraphrase"].recall_at_10
    sb_para = result.snowball_arm.by_slice["paraphrase"].recall_at_10
    assert l3_para is not None and sb_para is not None
    assert sb_para < l3_para
    assert result.negative_control_zero_added_share_l3 == pytest.approx(1.0)
    assert (
        result.negative_control_zero_added_share_after
        < result.negative_control_zero_added_share_l3
    )


def test_citation_snowball_single_citer_control_fails_on_admitted_but_not_displayed_candidate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Single-citer controls must catch a 1-citer candidate admitted by search even when dropped by the prompt budget."""
    from dataclasses import replace

    from src.repositories.library_passage_repository import (
        LibraryPassageRepository,
        SnowballSearchOptions,
    )
    from tests.fixtures.retrieval_harness import evaluate_snowball_arms

    orig_snowball = LibraryPassageRepository.search_citation_snowball

    async def _one_citer_low_score(
        self: LibraryPassageRepository,
        *args: Any,
        options: SnowballSearchOptions | None = None,
        **kwargs: Any,
    ) -> list[Any]:
        max_c = options.max_candidates if options is not None else 10
        hits = await orig_snowball(
            self,
            *args,
            options=SnowballSearchOptions(min_citing_works=1, max_candidates=max_c),
            **kwargs,
        )
        return [replace(h, score=0.01) for h in hits]

    monkeypatch.setattr(
        LibraryPassageRepository, "search_citation_snowball", _one_citer_low_score
    )
    fixture = copy.deepcopy(load_fixture())
    # Tight prompt budget drops the low-score admitted 1-citer candidate before display.
    for case in fixture["snowball_single_citer_controls"]:
        case["evidence_budget_tokens"] = 120
    result = evaluate_snowball_arms(fixture)
    assert result.single_citer_clean_share_after < 1.0
