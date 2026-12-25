"""Deterministic deduplication, ranking, and bounded excerpt selection tests."""

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from src.core.acquisition.resolution import resolve
from src.core.acquisition.search_result import (
    SelectionReason,
    canonical_doi,
    canonical_url,
    select_bounded_sources,
    source_text,
)
from src.core.budget import BudgetLedger, estimate_prompt_tokens
from src.core.contracts import ExecutionBudget

FIXTURES_PATH = (
    Path(__file__).resolve().parents[2]
    / "fixtures"
    / "literature_retrieval_fixtures.json"
)


def _load_cases() -> list[dict[str, Any]]:
    data = json.loads(FIXTURES_PATH.read_text(encoding="utf-8"))
    return list(data["cases"])


def test_canonical_doi_and_url_normalization() -> None:
    assert canonical_doi("10.1000/ABC-1") == "10.1000/abc-1"
    assert canonical_doi("https://doi.org/10.1000/ABC-1") == "10.1000/abc-1"
    assert canonical_doi("http://dx.doi.org/10.1000/ABC-1") == "10.1000/abc-1"
    assert canonical_doi("doi:10.1000/ABC-1") == "10.1000/abc-1"
    assert canonical_doi("not-a-doi") is None

    assert (
        canonical_url("http://ArXiv.org/abs/2401.00001/#top")
        == "https://arxiv.org/abs/2401.00001"
    )
    assert canonical_url("https://user:secret@example.org/p") is None


def test_duplicate_doi_collapses_once_and_retains_provenance() -> None:
    sources = [
        {
            "id": "2401.00001",
            "source": "arxiv",
            "title": "Inflation GNNs",
            "abstract": "Brief.",
            "url": "https://arxiv.org/abs/2401.00001",
            "doi": "10.1000/XYZ",
        },
        {
            "id": "s2-1",
            "source": "semantic_scholar",
            "title": "Inflation GNNs",
            "abstract": (
                "Detailed abstract explaining how graph neural networks cut "
                "inflation forecast error by 14 percent."
            ),
            "url": "https://www.semanticscholar.org/paper/s2-1",
            "doi": "https://doi.org/10.1000/xyz",
        },
    ]

    result = select_bounded_sources(
        sources,
        query="inflation forecast error",
        evidence_budget_tokens=4000,
    )

    assert len(result.eligible_sources) == 1
    assert len(result.prompt_entries) == 1
    canonical = result.eligible_sources[0]
    assert canonical["ref"] == "doi:10.1000/xyz"
    assert "14 percent" in canonical["abstract"]
    providers = [entry.get("provider") for entry in canonical["provenance"]]
    assert set(providers) == {"arxiv", "semantic_scholar"}
    assert result.diagnostics.reason_counts[SelectionReason.DUPLICATE_DOI] == 1
    assert result.diagnostics.omitted_count == 1
    assert result.diagnostics.omitted_sources == (
        {
            "ref": "doi:10.1000/xyz",
            "provider": "arxiv",
            "reason": SelectionReason.DUPLICATE_DOI.value,
        },
    )


def test_select_bounded_sources_preserves_trailing_slash_and_non_ascii_doi_distinctions() -> (
    None
):
    from src.agents.integrations.mcp_tool_specs import doi_lookup_key

    assert canonical_doi("10.1234/item") == doi_lookup_key("10.1234/item")
    assert canonical_doi("10.1234/item/") == doi_lookup_key("10.1234/item/")
    assert canonical_doi("10.1234/item") != canonical_doi("10.1234/item/")
    assert canonical_doi("10.1234/ITEM/") == canonical_doi("10.1234/item/")

    assert canonical_doi("10.1234/Étem") == doi_lookup_key("10.1234/Étem")
    assert canonical_doi("10.1234/étem") == doi_lookup_key("10.1234/étem")
    assert canonical_doi("10.1234/Étem") != canonical_doi("10.1234/étem")
    assert canonical_doi("10.1234/\u212a") != canonical_doi("10.1234/k")

    trailing_slash_pair = [
        {
            "title": "Paper one about x",
            "abstract": "Detailed abstract about x.",
            "url": "https://a.example/1",
            "doi": "10.1234/item",
        },
        {
            "title": "Paper two about y",
            "abstract": "Detailed abstract about y.",
            "url": "https://b.example/2",
            "doi": "10.1234/item/",
        },
    ]
    slash_result = select_bounded_sources(
        trailing_slash_pair,
        query="x y",
        evidence_budget_tokens=4000,
    )
    assert len(slash_result.eligible_sources) == 2
    assert (
        slash_result.diagnostics.reason_counts.get(SelectionReason.DUPLICATE_DOI, 0)
        == 0
    )

    non_ascii_pair = [
        {
            "title": "Paper one about Étem",
            "abstract": "Detailed abstract about uppercase accented suffix.",
            "url": "https://a.example/3",
            "doi": "10.1234/Étem",
        },
        {
            "title": "Paper two about étem",
            "abstract": "Detailed abstract about lowercase accented suffix.",
            "url": "https://b.example/4",
            "doi": "10.1234/étem",
        },
    ]
    unicode_result = select_bounded_sources(
        non_ascii_pair,
        query="Étem étem",
        evidence_budget_tokens=4000,
    )
    assert len(unicode_result.eligible_sources) == 2
    assert (
        unicode_result.diagnostics.reason_counts.get(SelectionReason.DUPLICATE_DOI, 0)
        == 0
    )


def test_select_bounded_sources_ranks_exact_non_ascii_doi_provider_id_match_only() -> (
    None
):
    from src.core.acquisition.search_result import canonical_provider_id

    sources = [
        {
            "id": "10.1234/Étem",
            "source": "crossref",
            "title": "Study Alpha",
            "abstract": "First study with uppercase accented DOI suffix.",
            "url": "https://a.example/upper",
            "doi": "10.1234/Étem",
        },
        {
            "id": "10.1234/étem",
            "source": "crossref",
            "title": "Study Beta",
            "abstract": "Second study with lowercase accented DOI suffix.",
            "url": "https://b.example/lower",
            "doi": "10.1234/étem",
        },
    ]

    result = select_bounded_sources(
        sources,
        query="10.1234/étem",
        evidence_budget_tokens=4000,
    )

    assert len(result.eligible_sources) == 2
    assert [entry.ref for entry in result.prompt_entries] == [
        "doi:10.1234/étem",
        "doi:10.1234/Étem",
    ]
    assert result.prompt_entries[0].query_score == 1.0
    assert result.prompt_entries[1].query_score < 1.0

    assert canonical_provider_id(
        {"source": "crossref", "id": "10.1234/Étem"}
    ) != canonical_provider_id({"source": "crossref", "id": "10.1234/étem"})
    assert canonical_provider_id(
        {"source": "crossref", "id": "10.1234/ITEM"}
    ) == canonical_provider_id({"source": "crossref", "id": "10.1234/item"})

    ascii_pid_only = [
        {
            "id": "10.1234/ITEM",
            "source": "crossref",
            "title": "ASCII DOI Provider ID",
            "abstract": "Record carrying a DOI only in the provider id field.",
            "url": "https://a.example/ascii",
        }
    ]
    ascii_result = select_bounded_sources(
        ascii_pid_only,
        query="10.1234/item",
        evidence_budget_tokens=4000,
    )
    assert ascii_result.prompt_entries[0].query_score == 1.0


def test_duplicate_swap_records_displaced_loser_not_winner_in_omitted_sources() -> None:
    sources = [
        {
            "id": "2401.00001",
            "source": "arxiv",
            "title": "Inflation GNNs",
            "abstract": "Brief.",
            "url": "https://arxiv.org/abs/2401.00001",
            "doi": "10.1000/XYZ",
        },
        {
            "id": "s2-1",
            "source": "semantic_scholar",
            "title": "Inflation GNNs",
            "abstract": (
                "Detailed abstract explaining how graph neural networks cut "
                "inflation forecast error by 14 percent."
            ),
            "url": "https://www.semanticscholar.org/paper/s2-1",
            "doi": "https://doi.org/10.1000/xyz",
        },
    ]
    source_evidence = {
        "recorded": ["ev-1", "ev-2"],
        "failed": [],
        "sources": [
            {"index": 0, "disposition": "recorded", "evidence_id": "ev-1"},
            {"index": 1, "disposition": "recorded", "evidence_id": "ev-2"},
        ],
    }

    result = select_bounded_sources(
        sources,
        query="inflation forecast error",
        evidence_budget_tokens=4000,
        source_evidence=source_evidence,
    )

    assert [e.ref for e in result.prompt_entries] == ["ev-2"]
    assert [s["ref"] for s in result.diagnostics.sources] == ["ev-2"]
    assert result.diagnostics.omitted_sources == (
        {
            "ref": "ev-1",
            "provider": "arxiv",
            "reason": SelectionReason.DUPLICATE_DOI.value,
        },
    )


def test_distinct_dois_with_shared_url_are_never_merged() -> None:
    sources = [
        {
            "title": "Paper One",
            "abstract": "First study on solar cells.",
            "url": "https://journal.example.org/issue/1",
            "doi": "10.1000/paper-1",
        },
        {
            "title": "Paper Two",
            "abstract": "Second study on solar cells.",
            "url": "https://journal.example.org/issue/1",
            "doi": "10.1000/paper-2",
        },
    ]

    result = select_bounded_sources(
        sources, query="solar cells", evidence_budget_tokens=4000
    )

    assert len(result.eligible_sources) == 2


def test_answer_span_after_char_200_survives_with_resolvable_locator_and_digest() -> (
    None
):
    filler = "Introductory context about unrelated benchmark setup. " * 12
    assert len(filler) > 400
    answer = "Our cryogenic qubit coherence reached 942 microseconds at 12 mK."
    source = {
        "title": "Superconducting Qubit Coherence",
        "abstract": f"{filler}{answer} Further closing remarks follow.",
        "url": "https://arxiv.org/abs/2406.00001",
        "doi": "10.1000/qubit-942",
    }

    result = select_bounded_sources(
        [source],
        query="cryogenic qubit coherence microseconds",
        evidence_budget_tokens=120,
    )

    assert len(result.prompt_entries) == 1
    entry = result.prompt_entries[0]
    assert entry.truncated is True
    assert answer in entry.excerpt
    assert entry.locator is not None
    snapshot_bytes = source_text(source).encode("utf-8")
    resolved_bytes = resolve(entry.locator, snapshot_bytes)
    assert resolved_bytes.decode("utf-8") == entry.excerpt
    assert entry.excerpt_sha256 == hashlib.sha256(resolved_bytes).hexdigest()
    assert estimate_prompt_tokens(entry.rendered_block) <= 120
    assert result.diagnostics.truncated_count == 1
    assert result.diagnostics.reason_counts[SelectionReason.EXCERPT_TRUNCATED] == 1


@pytest.mark.parametrize(
    ("query_suffix", "intro_sentence"),
    [
        (
            "2024",
            "In 2024, researchers reviewed many standard lab protocols across campuses. ",
        ),
        (
            "COVID-19",
            "Following COVID-19 supply disruptions, labs audited routine logistics. ",
        ),
        (
            "GPT-4",
            "Earlier GPT-4 benchmarks focused on general text summarization tasks. ",
        ),
    ],
    ids=["year", "covid-19", "gpt-4"],
)
def test_year_and_alphanumeric_terms_do_not_displace_late_answer_span(
    query_suffix: str, intro_sentence: str
) -> None:
    filler = intro_sentence + (
        "Introductory context about unrelated benchmark setup. " * 10
    )
    assert len(filler) > 400
    answer = "Cryogenic qubit coherence reached 942 microseconds at 12 mK."
    source = {
        "title": "Superconducting Qubit Coherence",
        "abstract": f"{filler}{answer} Further closing remarks follow.",
        "url": "https://arxiv.org/abs/2406.00001",
        "doi": "10.1000/qubit-942",
    }

    result = select_bounded_sources(
        [source],
        query=f"cryogenic qubit coherence microseconds {query_suffix}",
        evidence_budget_tokens=120,
    )

    assert len(result.prompt_entries) == 1
    entry = result.prompt_entries[0]
    assert entry.truncated is True
    assert answer in entry.excerpt


def test_real_identifier_in_multiple_sentences_prefers_higher_term_overlap_span() -> (
    None
):
    intro = "Study 2406.00001 outlines laboratory infrastructure across three sites. "
    filler = "Introductory context about unrelated benchmark setup. " * 10
    answer = (
        "Study 2406.00001 measured cryogenic qubit coherence of 942 microseconds "
        "at 12 mK."
    )
    source = {
        "id": "2406.00001",
        "source": "arxiv",
        "title": "Superconducting Qubit Coherence",
        "abstract": f"{intro}{filler}{answer} Closing remarks follow.",
        "url": "https://arxiv.org/abs/2406.00001",
    }

    result = select_bounded_sources(
        [source],
        query="2406.00001 cryogenic qubit coherence microseconds",
        evidence_budget_tokens=120,
    )

    assert len(result.prompt_entries) == 1
    assert answer in result.prompt_entries[0].excerpt


def test_source_cap_and_context_budget_omissions_are_recorded_explicitly() -> None:
    sources = [
        {
            "title": f"Paper {i} on plasma confinement",
            "abstract": (
                f"Paper {i} studies tokamak plasma confinement stability "
                + ("filler text " * 40)
            ),
            "doi": f"10.1000/plasma-{i}",
        }
        for i in range(12)
    ]

    capped = select_bounded_sources(
        sources,
        query="tokamak plasma confinement",
        evidence_budget_tokens=50_000,
        max_prompt_sources=10,
    )
    assert len(capped.eligible_sources) == 12
    assert len(capped.prompt_entries) == 10
    assert capped.diagnostics.reason_counts[SelectionReason.SOURCE_CAP] == 2

    tight = select_bounded_sources(
        sources,
        query="tokamak plasma confinement",
        evidence_budget_tokens=180,
        max_prompt_sources=10,
    )
    assert 1 <= len(tight.prompt_entries) < 10
    assert tight.diagnostics.reason_counts[SelectionReason.CONTEXT_BUDGET] > 0
    assert tight.diagnostics.evidence_tokens_used <= 180


def test_budget_ledger_reports_remaining_tokens() -> None:
    from decimal import Decimal

    ledger = BudgetLedger(
        ExecutionBudget(
            max_cost_usd=Decimal("1.00"),
            max_total_tokens=5000,
            max_tool_invocations=5,
            max_parallel_tasks=1,
            max_attempts_per_task=1,
            task_timeout_seconds=30,
        )
    )
    assert ledger.remaining_tokens == 5000
    reservation = ledger.reserve_call(estimated_tokens=1200)
    assert ledger.remaining_tokens == 3800
    ledger.release(reservation)
    assert ledger.remaining_tokens == 5000


@pytest.mark.parametrize("case", _load_cases(), ids=lambda c: c["id"])
def test_retrieval_only_fixture_case(case: dict[str, Any]) -> None:
    """Measure retrieval recall, ranking, and answer-span survival without an LLM."""
    result = select_bounded_sources(
        case["sources"],
        query=case["query"],
        evidence_budget_tokens=case["evidence_budget_tokens"],
        max_prompt_sources=case["max_prompt_sources"],
        year_start=case["year_start"],
        year_end=case["year_end"],
    )
    expected = case["expected"]

    assert result.diagnostics.deduped_count == expected["deduped_count"]
    assert result.diagnostics.selected_count == expected["selected_count"]
    assert result.prompt_entries[0].ref == expected["top_ref"]

    combined_excerpts = "\n".join(entry.excerpt for entry in result.prompt_entries)
    for span in expected["must_survive_spans"]:
        assert span in combined_excerpts

    if "duplicate_count" in expected:
        dup_reasons = (
            SelectionReason.DUPLICATE_DOI,
            SelectionReason.DUPLICATE_PROVIDER_ID,
            SelectionReason.DUPLICATE_URL,
        )
        observed_dups = sum(
            result.diagnostics.reason_counts.get(reason, 0) for reason in dup_reasons
        )
        assert observed_dups == expected["duplicate_count"]

    if "truncated_count" in expected:
        assert result.diagnostics.truncated_count == expected["truncated_count"]

    for reason_name, expected_count in expected.get("omitted_reasons", {}).items():
        assert result.diagnostics.reason_counts.get(reason_name, 0) == expected_count
