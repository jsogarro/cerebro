"""Revision-guard regression set (packet 09a, section R).

Expectations live in tests/fixtures/revision_guards/*.jsonl, written by
scripts/eval_build_revision_guard_set.py from the plan's rules. These tests run
10a's public guard API over them and never derive an expectation from its output.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
from collections import Counter, defaultdict
from pathlib import Path

import pytest

from src.agents.critique.model import ModelReply
from src.core.acquisition.pdf_text import ExtractedText, PageSpan
from src.services.revision.core import EligibleFinding, propose_revision
from src.services.revision.guards import Edit, check_edit, check_overlap

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures" / "revision_guards"
_spec = importlib.util.spec_from_file_location(
    "eval_build_revision_guard_set",
    ROOT / "scripts" / "eval_build_revision_guard_set.py",
)
assert _spec and _spec.loader
builder = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(builder)

SETS = {
    p.stem: [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines()]
    for p in sorted(FIXTURES.glob("*.jsonl"))
}
EDIT_CASES = [c for rows in SETS.values() for c in rows if c["kind"] == "check_edit"]
GUARD_OF = {v: k for k, v in builder.CODES.items()}
MODELLED = {"G0", "G2", "G3", "G4", "G5", "G6", "G9", "G10"}


def test_committed_fixtures_are_what_the_generator_writes():
    fresh = builder.build()
    assert set(fresh) == set(SETS)
    for name, rows in fresh.items():
        assert json.loads(json.dumps(rows, ensure_ascii=False)) == SETS[name], name


def test_set_sizes_meet_the_plan():
    sizes = {n: len(r) for n, r in SETS.items()}
    assert sizes["new_support"] >= 300
    assert sizes["moved"] == 60
    assert sizes["finding_named"] == 40
    assert sizes["polarity"] == 60
    assert sizes["must_pass"] == 100
    assert sizes["window"] == 50
    assert sizes["size"] == 5
    kinds = Counter(c["kind"] for c in SETS["window"])
    assert kinds["propose"] == 20 and kinds["check_overlap"] == 20


def test_every_format_appears_at_least_three_times():
    per_format = Counter((c["format_class"], c["format"]) for c in SETS["new_support"])
    assert min(per_format.values()) >= 3
    declared = {(cls, f) for cls, fmts in builder.FORMAT_CLASSES.items() for f in fmts}
    assert set(per_format) == declared


@pytest.mark.parametrize("case", EDIT_CASES, ids=lambda c: c["id"])
def test_generator_model_agrees_with_declared_truth(case):
    """The generator's own rule model must agree with what each case was built to trip."""
    trips = builder.model_trips(
        case["window"],
        case["replacement"],
        tuple(case["finding_span"]),
        case["category"],
    )
    if case["expected"] is None:
        assert trips == set(), case["id"]
        return
    declared = set(case["trips"]) & MODELLED
    assert declared <= trips, (case["id"], declared, trips)
    earliest = min(trips, key=builder.ORDER.index)
    assert builder.code_of(earliest) == case["expected"], (case["id"], trips)


@pytest.mark.parametrize("case", EDIT_CASES, ids=lambda c: c["id"])
def test_guards_give_the_expected_first_failure(case):
    result = check_edit(
        case["window"],
        case["replacement"],
        finding_span=tuple(case["finding_span"]),
        category=case["category"],
        delimiter=case["delimiter"],
    )
    assert result.first_failure == case["expected"], case["id"]


class _Stub:
    model_id = "stub"
    temperature = 0.2

    def __init__(self, reply: ModelReply):
        self.reply = reply
        self.prompts: list[str] = []

    async def complete(self, prompt: str) -> ModelReply:
        self.prompts.append(prompt)
        return self.reply


def _reply(body: dict) -> ModelReply:
    return ModelReply(json.dumps(body), "STOP", 5, 5)


def _propose(case):
    doc = case["document"]
    sha = "a" * 64
    extracted = ExtractedText(doc, (PageSpan(1, 0, len(doc)),), sha, sha)
    findings = [
        EligibleFinding(
            id=f["id"],
            kind="critique",
            role="claims_evidence",
            start=f["start"],
            end=f["end"],
            severity=f["severity"],
            problem="Needs a change.",
            fix="Change it.",
        )
        for f in case["findings"]
    ]
    if "replace" in case:
        s0, s1 = case["sentence"]
        old, new = case["replace"]
        gen = _Stub(
            _reply(
                {
                    "action": "edit",
                    "replacement": doc[s0:s1].replace(old, new, 1),
                    "note": "n",
                    "complete": True,
                }
            )
        )
    else:
        gen = _Stub(_reply({"action": "flag", "note": "n", "complete": True}))
    ver = _Stub(ModelReply("VERDICT: PASS\nISSUES: None", "STOP", 1, 1))
    result = asyncio.run(propose_revision(extracted, findings, model=gen, verifier=ver))
    return result, gen


@pytest.mark.parametrize(
    "case", [c for c in SETS["window"] if c["kind"] == "propose"], ids=lambda c: c["id"]
)
def test_window_rules_through_propose_revision(case):
    result, gen = _propose(case)
    by_id = {i.finding_id: i for i in result.items}
    for want in case["expect"]:
        item = by_id[want["finding"]]
        assert item.outcome.value == want["outcome"], case["id"]
        assert (item.reason.value if item.reason else None) == want["reason"], case[
            "id"
        ]
    if "generator_calls" in case:
        assert len(gen.prompts) == case["generator_calls"], case["id"]
    if "sentence" in case:
        (edit,) = result.edits
        assert [edit.start, edit.end] == case["sentence"], case["id"]
        t0, t1 = case["token"]
        assert not (edit.start < t0 < edit.end < t1 or t0 < edit.start < t1 < edit.end)


@pytest.mark.parametrize(
    "case",
    [c for c in SETS["window"] if c["kind"] == "check_overlap"],
    ids=lambda c: c["id"],
)
def test_check_overlap_flags_the_later_overlapping_edit(case):
    edits = [Edit(i, s, e, "x") for i, s, e in case["edits"]]
    assert check_overlap(edits) == case["expect"], case["id"]


def coverage_table() -> dict[str, tuple[int, int]]:
    """Per class: formats, cases; the guards rejecting all of them is the assertion above."""
    formats: dict[str, set[str]] = defaultdict(set)
    cases: Counter[str] = Counter()
    for c in SETS["new_support"]:
        formats[c["format_class"]].add(c["format"])
        cases[c["format_class"]] += 1
    return {k: (len(formats[k]), cases[k]) for k in formats}


def test_coverage_table_names_every_class():
    assert set(coverage_table()) == set(builder.FORMAT_CLASSES)
