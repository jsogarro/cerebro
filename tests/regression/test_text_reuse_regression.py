"""Regression set for the verbatim text-reuse matcher (packet 09a, section A1).

Expected matches come from the generator's truth in ``_reuse_synth``, never from
running the matcher. Wherever the generator and the matcher disagree, the matcher
is the suspect. The report-wording and semantic-plumbing cases need packets 07
and 06 and are not here.
"""

from __future__ import annotations

import asyncio
import collections
import re
import time
import unicodedata

import pytest

from src.services.text_reuse.types import (
    DECLARED_AUTHOR_NOTE,
    MIN_MATCH_TOKENS,
    Attribution,
    ReuseBudget,
)
from src.services.text_reuse.verbatim import find_verbatim_reuse
from tests.regression._reuse_synth import (
    Case,
    Expected,
    all_cases,
    timing_inputs,
)

CASES = all_cases()
EXPECTED_COUNTS = {
    "exact": 120,
    "light_case": 10,
    "light_curly_quotes": 10,
    "light_hyphenation": 10,
    "light_double_space": 10,
    "near_miss": 16,
    "substitution": 9,
    "two_candidates": 10,
    "overlapping": 10,
    "reference_list": 10,
    "appendix": 10,
    "quoted_and_cited": 40,
    "cited_unquoted": 20,
    "quoted_uncited": 10,
    "unattributed_numeric": 10,
    "own_upload": 10,
    "declared_author": 10,
}


def _keys(text: str) -> list[str]:
    out = []
    unmarked = re.sub(r"(?m)^\s*>[ \t]?", "", text.replace("-\n", ""))
    for tok in unmarked.split():
        lo, hi = 0, len(tok)
        while lo < hi and unicodedata.category(tok[lo]).startswith("P"):
            lo += 1
        while hi > lo and unicodedata.category(tok[hi - 1]).startswith("P"):
            hi -= 1
        if lo < hi:
            out.append(tok[lo:hi].casefold())
    return out


def _oracle_runs(doc: str, cand: str) -> list[int]:
    """Independent maximal-common-run finder, used only to validate the generator."""
    dk, ck = _keys(doc), _keys(cand)
    at = collections.defaultdict(list)
    for j, k in enumerate(ck):
        at[k].append(j)
    runs = []
    for i, k in enumerate(dk):
        for j in at.get(k, ()):
            if i and j and dk[i - 1] == ck[j - 1]:
                continue
            n = 1
            while i + n < len(dk) and j + n < len(ck) and dk[i + n] == ck[j + n]:
                n += 1
            runs.append(n)
    return [n for n in runs if n >= MIN_MATCH_TOKENS]


def _trim(text: str, span: tuple[int, int]) -> tuple[int, int]:
    lo, hi = span
    while lo < hi and not text[lo].isalnum():
        lo += 1
    while hi > lo and not text[hi - 1].isalnum():
        hi -= 1
    return lo, hi


def _run(case: Case):
    return find_verbatim_reuse(
        case.document,
        case.candidates,
        declared_authors=case.declared_authors,
        budget=ReuseBudget(),
    )


def test_generator_is_deterministic():
    assert repr(all_cases()) == repr(all_cases())
    assert repr(all_cases(1)) != repr(all_cases(2))


def test_case_counts_match_the_plan():
    got = collections.Counter(c.cls for c in CASES)
    assert dict(got) == EXPECTED_COUNTS


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.name)
def test_generator_truth_is_self_consistent(case: Case):
    by_id = {c.source_id: c for c in case.candidates}
    for e in case.expected:
        doc = _keys(case.document[slice(*e.doc_span)])
        src = _keys(by_id[e.source_id].text[slice(*e.src_span)])
        assert doc == src
        assert len(doc) == e.tokens
    runs = sorted(
        n for c in case.candidates for n in _oracle_runs(case.document, c.text)
    )
    assert tuple(runs) == case.oracle_runs


def _check(case: Case, e: Expected, m) -> None:
    ctx = f"{case.name} {e.source_id}"
    assert m.candidate_source_id == e.source_id, ctx
    assert _trim(case.document, (m.doc_start, m.doc_end)) == e.doc_span, ctx
    src = next(c for c in case.candidates if c.source_id == e.source_id).text
    assert _trim(src, (m.src_start, m.src_end)) == e.src_span, ctx
    assert m.tokens == e.tokens, ctx
    assert m.attribution == Attribution(e.attribution), ctx
    if e.kind is not None:
        assert m.kind == e.kind, ctx
    assert e.normalizations <= m.normalizations_applied, ctx
    assert m.from_user_upload is e.from_user_upload, ctx
    assert m.declared_author_overlap is e.declared_author_overlap, ctx
    assert m.section == "body", ctx


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.name)
def test_matcher_agrees_with_generator_truth(case: Case):
    result = _run(case)
    assert result.skipped == ()
    got = sorted(result.matches, key=lambda m: (m.candidate_source_id, m.doc_start))
    want = sorted(case.expected, key=lambda e: (e.source_id, e.doc_span))
    assert len(got) == len(want), (case.name, len(got), len(want))
    for e, m in zip(want, got, strict=True):
        _check(case, e, m)
    excluded = sum(r.tokens for r in result.excluded_regions)
    if case.excluded_min == 0:
        assert result.excluded_regions == (), case.name
    elif case.excluded_min is not None:
        assert excluded >= case.excluded_min, case.name


def test_declared_author_note_is_a_constant_for_the_report():
    assert isinstance(DECLARED_AUTHOR_NOTE, str) and DECLARED_AUTHOR_NOTE


def test_large_document_finishes_within_the_documented_budget_off_loop():
    doc, cands, passage = timing_inputs()
    assert len(doc) == pytest.approx(1_000_000, abs=1)
    budget = ReuseBudget()

    async def go():
        return await asyncio.to_thread(
            find_verbatim_reuse, doc, cands, declared_authors=(), budget=budget
        )

    t0 = time.monotonic()
    result = asyncio.run(go())
    assert time.monotonic() - t0 < budget.deadline_s
    assert result.skipped == ()
    assert [m.candidate_source_id for m in result.matches] == ["W8"]
    assert result.matches[0].tokens == len(passage.split())
