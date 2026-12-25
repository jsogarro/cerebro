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
    estimate_dense_tokens,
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


# Literal rendered abstract blocks taken directly from origin/main for every
# fixture case in literature_retrieval_fixtures.json (fit-whole & truncated).
_EXPECTED_MAIN_RENDERED: dict[str, str] = {
    "exact_id_doi_lookup": (
        '<SOURCE index="1">\n'
        "Title: Electrolyte Additive Screening\n"
        "Year: 2024\n"
        "Ref: doi:10.1038/s41586-024-07777-x\n"
        "Locator: bytes:0-127\n"
        "Digest: sha256:4f0d292655881ea8bfa4d8babc1749a99f9ef37ae135e9698a11a2e01a53179e\n"
        "Abstract: Experimental cell longevity benchmark showing 4100 cycles before 80 percent capacity retention.\n"
        "</SOURCE>\n\n"
        '<SOURCE index="2">\n'
        "Title: Battery Degradation Survey Across Cathode Chemistries\n"
        "Year: 2024\n"
        "Ref: doi:10.48550/arxiv.2401.99999\n"
        "Locator: bytes:0-156\n"
        "Digest: sha256:ffd2b9cfa2cda5f26fe65c731b6f3c9883149020d2ad5037530b232ff2f66196\n"
        "Abstract: A broad overview of lithium battery degradation across multiple cathode materials and thermal cycles.\n"
        "</SOURCE>"
    ),
    "conceptual_query_reranks_over_provider_order": (
        '<SOURCE index="1">\n'
        "Title: Weighted Conformal Prediction Under Covariate Shift\n"
        "Year: 2024\n"
        "Ref: doi:10.1000/conformal-1\n"
        "Locator: bytes:0-179\n"
        "Digest: sha256:e7d801a14c5612a8982c01870bc76f919b99ac78d95f03bd4724aa45d4a4bd29\n"
        "Abstract: Likelihood-ratio weighting restores finite-sample marginal coverage guarantees for conformal prediction under covariate shift.\n"
        "</SOURCE>\n\n"
        '<SOURCE index="2">\n'
        "Title: Clinical Prediction Intervals\n"
        "Year: 2023\n"
        "Ref: doi:10.1000/partial-1\n"
        "Locator: bytes:0-101\n"
        "Digest: sha256:a6039412c5e549a700ad95c698d16d9d56b94bbf2bfabc03abb46d2fc5462d76\n"
        "Abstract: Prediction calibration in hospital triage cohorts with seasonal drift.\n"
        "</SOURCE>\n\n"
        '<SOURCE index="3">\n'
        "Title: General Neural Optimization Tricks\n"
        "Year: 2024\n"
        "Ref: doi:10.1000/unrelated-1\n"
        "Locator: bytes:0-121\n"
        "Digest: sha256:2eb9321d83fa78a65cb64d83a052482135be96691664005a818b94a4f09378c3\n"
        "Abstract: We review momentum schedules and learning rate warmup for image classification tasks.\n"
        "</SOURCE>"
    ),
    "cross_provider_duplicates_collapsed_with_provenance": (
        '<SOURCE index="1">\n'
        "Title: Graph Neural Networks for Inflation Forecasting\n"
        "Year: 2024\n"
        "Ref: doi:10.1000/gnn.inflation\n"
        "Locator: bytes:0-156\n"
        "Digest: sha256:375ca4fb7eb9e3bd23d66c7566b4602aa1c99ae84d1cb244195ab19642783625\n"
        "Abstract: Graph neural networks reduce core inflation forecasting RMSE by 18.4 percent over autoregressive baselines.\n"
        "</SOURCE>\n\n"
        '<SOURCE index="2">\n'
        "Title: Supply Chain Price Dynamics\n"
        "Year: 2023\n"
        "Ref: url-sha256:85c7c864393c2f00\n"
        "Locator: bytes:0-98\n"
        "Digest: sha256:99486582eeb5affd0a758dcad19f3d0ef308995f35b6d2e147ea653b9576ff07\n"
        "Abstract: Empirical study of regional price transmission across logistics hubs.\n"
        "</SOURCE>"
    ),
    "late_answer_span_survives_under_tight_budget": (
        '<SOURCE index="1">\n'
        "Title: Long-Term Durability in Silicon-Perovskite Modules\n"
        "Year: 2024\n"
        "Ref: doi:10.1000/perovskite-late\n"
        "Locator: bytes:439-587\n"
        "Digest: sha256:0450113587208b626c5cc83cd65216c77f5b210352364cb48b914ab31ef46c3a\n"
        "Abstract: After 1200 hours of damp-heat exposure, the perovskite tandem efficiency stabilization threshold reached 29.8 percent using fluorinated passivators.\n"
        "</SOURCE>"
    ),
    "year_constraints_filter_out_of_range_and_unknown_year": (
        '<SOURCE index="1">\n'
        "Title: Genome-Wide Prime Editing Off-Target Detection\n"
        "Year: 2023\n"
        "Ref: doi:10.1000/crispr-2023\n"
        "Locator: bytes:0-151\n"
        "Digest: sha256:53428dea98826a88cf127b058aae8605cac2e443d6f329a92b04a3599c54fe74\n"
        "Abstract: Sensitive genome-wide CRISPR prime editing off-target detection with 0.02 percent false discovery rate.\n"
        "</SOURCE>"
    ),
}


# Change 1: promoted helpers are exact aliases and abstract-only output matches main byte-for-byte
def test_promoted_scoring_helpers_are_exact_aliases_and_selector_is_byte_identical() -> (
    None
):
    assert tokenize is _tokenize
    assert idf_weights is _idf_weights
    assert score_span is _score_span

    cases: list[dict[str, Any]] = json.loads(FIXTURES_PATH.read_text(encoding="utf-8"))[
        "cases"
    ]
    assert {str(case["id"]) for case in cases} == set(_EXPECTED_MAIN_RENDERED)
    for case in cases:
        result = select_bounded_sources(
            case["sources"],
            query=case["query"],
            evidence_budget_tokens=case["evidence_budget_tokens"],
            max_prompt_sources=case["max_prompt_sources"],
            year_start=case["year_start"],
            year_end=case["year_end"],
        )
        expected = _EXPECTED_MAIN_RENDERED[str(case["id"])]
        assert result.rendered_sources.encode("utf-8") == expected.encode("utf-8")
        assert "\n\n".join(e.rendered_block for e in result.prompt_entries) == expected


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


def test_estimate_dense_tokens_prices_dense_notation_higher_than_prose() -> None:
    assert estimate_dense_tokens("") == 0
    prose = "The experimental study evaluated retrieval accuracy across twelve scientific domains."
    dense = "Eq.(7): F1=0.847±0.012, n=1,428, p<1e-4, arXiv:2401.08912v2, MMLU=86.3% [12,17]."
    assert len(dense) <= len(prose)
    assert estimate_dense_tokens(dense) > estimate_dense_tokens(prose)

    _raw, _spans, wins = _windows_from_pages([dense, prose], max_chars=200)
    tight_budget = estimate_dense_tokens(prose)
    selected = select_passages(
        "retrieval accuracy F1 MMLU",
        wins,
        k=2,
        token_budget=tight_budget,
        token_counter=estimate_dense_tokens,
    )
    assert [p.text for p in selected] == [prose]
