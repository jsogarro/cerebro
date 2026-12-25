"""Unit tests for promoted search helpers and deterministic passage selection (R4)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from src.core.acquisition.passages import (
    ReadPassage,
    SelectedPassage,
    passage_windows,
    select_passages,
)
from src.core.acquisition.pdf_text import PageSpan
from src.core.acquisition.resolution import locate, resolve
from src.core.acquisition.search_result import (
    _idf_weights,
    _score_span,
    _tokenize,
    idf_weights,
    score_span,
    select_bounded_sources,
    tokenize,
)
from src.core.budget import estimate_prompt_tokens
from src.core.contracts.redaction import snapshot_digest

FIXTURES_PATH = (
    Path(__file__).resolve().parents[3]
    / "fixtures"
    / "literature_retrieval_fixtures.json"
)


def _windows_from_pages(
    pages: list[str],
    *,
    max_chars: int = 300,
    overlap_chars: int = 0,
) -> tuple[bytes, tuple[PageSpan, ...], list[ReadPassage]]:
    spans: list[PageSpan] = []
    cursor = 0
    for idx, page_text in enumerate(pages, start=1):
        spans.append(PageSpan(page=idx, start=cursor, end=cursor + len(page_text)))
        cursor += len(page_text) + 1
    full_text = "\n".join(pages)
    raw_bytes = full_text.encode("utf-8")
    raw_windows = passage_windows(
        full_text, pages=spans, max_chars=max_chars, overlap_chars=overlap_chars
    )
    read_passages: list[ReadPassage] = []
    for win in raw_windows:
        b_start = len(full_text[: win.start].encode("utf-8"))
        b_end = len(full_text[: win.end].encode("utf-8"))
        loc = locate("bytes", b_start, b_end)
        read_passages.append(
            ReadPassage(
                locator=loc,
                passage_sha256=snapshot_digest(raw_bytes[b_start:b_end]),
                text=win.text,
                page=win.page,
            )
        )
    return raw_bytes, tuple(spans), read_passages


# Change 1: promoted helpers are exact aliases with byte-identical selector output
def test_promoted_scoring_helpers_are_exact_aliases_and_selector_is_byte_identical() -> (
    None
):
    assert tokenize is _tokenize
    assert idf_weights is _idf_weights
    assert score_span is _score_span

    cases: list[dict[str, Any]] = json.loads(FIXTURES_PATH.read_text(encoding="utf-8"))[
        "cases"
    ]
    for case in cases:
        first = select_bounded_sources(
            case["sources"],
            query=case["query"],
            evidence_budget_tokens=case["evidence_budget_tokens"],
            max_prompt_sources=case["max_prompt_sources"],
            year_start=case["year_start"],
            year_end=case["year_end"],
        )
        second = select_bounded_sources(
            case["sources"],
            query=case["query"],
            evidence_budget_tokens=case["evidence_budget_tokens"],
            max_prompt_sources=case["max_prompt_sources"],
            year_start=case["year_start"],
            year_end=case["year_end"],
        )
        assert first.rendered_sources.encode("utf-8") == second.rendered_sources.encode(
            "utf-8"
        )
        assert [e.rendered_block for e in first.prompt_entries] == [
            e.rendered_block for e in second.prompt_entries
        ]


# Step 2 + Mutation (f): two separated spans + IDF beats early-page common-word stuffing
def test_select_passages_picks_two_separated_spans_and_prefers_rare_idf_terms() -> None:
    pages: list[str] = []
    for page_num in range(1, 31):
        if page_num == 5:
            pages.append(
                "Experimental calibration confirmed niobium-tantalum resonator "
                "quality factor Q=4.8e6 under 15 mK thermal shielding."
            )
        elif page_num == 25:
            pages.append(
                "Long-term flux-noise drift remained below 0.19 micro-phi0 "
                "using sapphire substrate passivation."
            )
        elif page_num <= 4:
            # Early pages stuff common query terms heavily; IDF must down-weight them.
            pages.append(
                "Performance performance measurement study study analysis analysis "
                "performance study measurement analysis across baseline trials. "
                "Performance study measurement analysis repeated across setups."
            )
        else:
            pages.append(
                f"Page {page_num} describes routine performance study measurement "
                "analysis and standard laboratory calibration logs."
            )

    raw_bytes, _spans, windows = _windows_from_pages(pages, max_chars=260)
    query = (
        "performance study measurement analysis niobium-tantalum resonator "
        "sapphire substrate passivation"
    )
    selected = select_passages(query, windows, k=3, token_budget=250)

    assert 2 <= len(selected) <= 3
    assert all(isinstance(p, SelectedPassage) for p in selected)
    combined = "\n".join(p.text for p in selected)
    assert "niobium-tantalum resonator" in combined
    assert "sapphire substrate passivation" in combined
    # Returned in document order (page 5 before page 25).
    pages_returned = [p.page for p in selected]
    assert pages_returned == sorted(p for p in pages_returned if p is not None)
    assert pages_returned.index(5) < pages_returned.index(25)
    # Every selected locator resolves and matches its digest.
    for passage in selected:
        resolved = resolve(passage.locator, raw_bytes)
        assert hashlib.sha256(resolved).hexdigest() == passage.passage_sha256
        assert passage.text in resolved.decode("utf-8")


# Step 3: page boundaries are respected
def test_select_passages_never_crosses_page_boundary() -> None:
    page1 = "Page one alpha measurement sentence. Page one beta tail."
    page2 = "Page two gamma measurement sentence. Page two delta tail."
    page3 = "Page three epsilon measurement sentence. Page three zeta tail."
    raw_bytes, spans, windows = _windows_from_pages(
        [page1, page2, page3], max_chars=200
    )

    selected = select_passages(
        "alpha beta gamma delta epsilon zeta", windows, k=3, token_budget=400
    )

    assert len(selected) == 3
    full_text = raw_bytes.decode("utf-8")
    page_byte_bounds = {
        span.page: (
            len(full_text[: span.start].encode("utf-8")),
            len(full_text[: span.end].encode("utf-8")),
        )
        for span in spans
    }
    for passage in selected:
        assert passage.page in page_byte_bounds
        resolved = resolve(passage.locator, raw_bytes).decode("utf-8")
        # Text cannot contain content from two different pages.
        p_start, p_end = page_byte_bounds[passage.page]
        page_slice = raw_bytes[p_start:p_end].decode("utf-8")
        assert resolved in page_slice


# Step 4: token budget strictly enforced
def test_select_passages_respects_token_budget_and_k() -> None:
    pages = [
        f"Page {i} reports distinct cryogenic thermal measurement value {i * 17}."
        for i in range(1, 15)
    ]
    _raw_bytes, _spans, windows = _windows_from_pages(pages, max_chars=180)
    budget = 65

    selected = select_passages(
        "cryogenic thermal measurement", windows, k=3, token_budget=budget
    )

    assert 1 <= len(selected) <= 3
    total_tokens = sum(estimate_prompt_tokens(p.text) for p in selected)
    assert total_tokens <= budget


# Step 5: determinism including tie-breaking by document position
def test_select_passages_is_deterministic_and_breaks_ties_by_position() -> None:
    pages = [
        "Identical cryogenic calibration metric alpha.",
        "Identical cryogenic calibration metric alpha.",
        "Identical cryogenic calibration metric alpha.",
        "Identical cryogenic calibration metric alpha.",
    ]
    _raw_bytes, _spans, windows = _windows_from_pages(pages, max_chars=120)

    first = select_passages("cryogenic calibration", windows, k=2, token_budget=500)
    second = select_passages("cryogenic calibration", windows, k=2, token_budget=500)

    assert first == second
    assert [p.page for p in first] == [1, 2]
    assert first[0].score == pytest.approx(first[1].score)


# Step 8: empty and tiny inputs
def test_select_passages_handles_empty_query_one_sentence_no_boundary_and_empty_windows() -> (
    None
):
    assert select_passages("anything", [], k=3, token_budget=500) == []

    # One-sentence document
    _raw, _spans, one_win = _windows_from_pages(["Single sentence result."])
    res_one = select_passages("result", one_win, k=3, token_budget=500)
    assert len(res_one) == 1
    assert res_one[0].text == "Single sentence result."

    # Empty query picks earliest windows within k & budget
    _raw2, _spans2, multi = _windows_from_pages(
        ["First page text.", "Second page text.", "Third page text."]
    )
    res_empty_q = select_passages("", multi, k=2, token_budget=500)
    assert [p.page for p in res_empty_q] == [1, 2]
    assert all(p.score == 0.0 for p in res_empty_q)

    # Text with no sentence boundary
    no_punct = " ".join(f"token{i}" for i in range(120))
    _raw3, _spans3, no_bound_wins = _windows_from_pages([no_punct], max_chars=150)
    assert len(no_bound_wins) >= 3
    res_no_bound = select_passages(
        "token95 token96", no_bound_wins, k=2, token_budget=300
    )
    assert res_no_bound
    assert any("token95" in p.text for p in res_no_bound)

    # Zero budget or zero k returns empty
    assert select_passages("result", one_win, k=0, token_budget=500) == []
    assert select_passages("result", one_win, k=3, token_budget=0) == []
