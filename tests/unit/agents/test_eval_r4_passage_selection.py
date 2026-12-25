"""Tests for scripts/eval_r4_passage_selection.py evaluation logic."""

from __future__ import annotations

from scripts import eval_r4_passage_selection as eval_mod


def _ft_pair(
    idx: int,
    *,
    fulltext_sources: int = 2,
    passages_shown: int = 4,
    before_tokens: int = 500,
    after_tokens: int = 480,
) -> eval_mod.PairedQueryResult:
    before = eval_mod.ArmMetrics(
        sources_shown=3,
        fulltext_sources=0,
        passages_shown=0,
        findings_returned=2,
        findings_grounded=2,
        input_tokens=before_tokens,
        status="success",
        reason=None,
    )
    after = eval_mod.ArmMetrics(
        sources_shown=3,
        fulltext_sources=fulltext_sources,
        passages_shown=passages_shown,
        findings_returned=2,
        findings_grounded=2,
        input_tokens=after_tokens,
        status="success",
        reason=None,
    )
    return eval_mod.PairedQueryResult(
        query=f"query-{idx}",
        fulltext_acquired=fulltext_sources,
        before=before,
        after=after,
    )


def _no_sources_pair(idx: int) -> eval_mod.PairedQueryResult:
    empty = eval_mod.ArmMetrics(
        sources_shown=0,
        fulltext_sources=0,
        passages_shown=0,
        findings_returned=0,
        findings_grounded=0,
        input_tokens=0,
        status="failed",
        reason="no_sources_retrieved",
    )
    return eval_mod.PairedQueryResult(
        query=f"empty-{idx}",
        fulltext_acquired=0,
        before=empty,
        after=empty,
    )


def test_live_gate_requires_ten_fulltext_shown_pairs_and_counts_no_sources_separately() -> (
    None
):
    one_ft_nine_empty = [_ft_pair(1), *(_no_sources_pair(i) for i in range(2, 11))]
    passed, summary = eval_mod._evaluate_gate(one_ft_nine_empty, live=True)
    assert passed is False
    assert summary["gate_passed"] is False
    assert summary["fulltext_pairs_shown"] == 1
    assert summary["no_sources_pairs"] == 9

    nine_ft_one_abstract = [
        *(_ft_pair(i) for i in range(1, 10)),
        _ft_pair(10, fulltext_sources=0, passages_shown=0),
    ]
    passed_nine, summary_nine = eval_mod._evaluate_gate(nine_ft_one_abstract, live=True)
    assert passed_nine is False
    assert summary_nine["fulltext_pairs_shown"] == 9
    assert summary_nine["no_sources_pairs"] == 0

    ten_ft_two_empty = [
        *(_ft_pair(i) for i in range(1, 11)),
        _no_sources_pair(11),
        _no_sources_pair(12),
    ]
    passed_ten, summary_ten = eval_mod._evaluate_gate(ten_ft_two_empty, live=True)
    assert passed_ten is True
    assert summary_ten["fulltext_pairs_shown"] == 10
    assert summary_ten["no_sources_pairs"] == 2
    table = eval_mod._format_table(
        ten_ft_two_empty,
        summary_ten,
        provider="openrouter",
        model="deepseek/deepseek-chat",
        cost_usd=None,
    )
    assert "fulltext_pairs_shown=10" in table
    assert "no_sources_pairs=2" in table
