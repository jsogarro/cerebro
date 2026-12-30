"""Focused unit tests for the offline G07 claim-support evaluator core."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any

import pytest

from src.core.claims.materiality import (
    MATERIALITY_POLICY_ID,
    STRUCTURED_FINDINGS_POLICY_ID,
)
from src.core.claims.resolution import ClaimSupportResolver
from src.core.contracts import (
    AbsentEvidenceReason,
    ClaimSupport,
    ClaimSupportStatus,
    ProducerKind,
    PromptBinding,
)
from src.evals.judges import (
    EVALUATOR_ID,
    GATE_POSITIVE_STATUSES,
    MAX_EXCERPT_CHARS,
    AtomJudgement,
    ClaimJudgeRequest,
    ClaimSupportEvaluator,
    EvidenceExcerpt,
    JudgeCallResult,
    JudgeOutput,
    aggregate_atoms,
)

NOW = datetime(2026, 12, 29, 22, 0, tzinfo=UTC)
BINDING = PromptBinding.for_rendered(
    prompt_id="claim_support",
    prompt_version="1",
    template_source="Evaluate claim against excerpts.",
    rendered_text="Evaluate claim against E1.",
)
CLAIM_1 = "Slow-wave sleep stabilizes hippocampal memory traces across nights."
CLAIM_2 = "REM sleep integrates emotional memories into cortical networks."
UNGROUNDED = "Ungrounded statement with no source reference attached."


def _excerpt(eid: str, text: str = "Verified source excerpt text.") -> EvidenceExcerpt:
    return EvidenceExcerpt(
        evidence_id=eid,
        content_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
        locator=f"bytes:0-{len(text)}",
        text=text,
    )


def _report(
    findings: list[tuple[str, list[str]]] | None = None,
    *,
    recorded: list[str] | None = None,
    ungrounded: list[str] | None = None,
    worker_overrides: dict[str, Any] | None = None,
) -> str:
    pairs = findings or [(CLAIM_1, ["ev-1"]), (CLAIM_2, ["ev-2"])]
    worker: dict[str, Any] = {
        "analysis_status": "grounded",
        "evidence_status": "recorded",
        "key_findings": [text for text, _ in pairs],
        "finding_sources": [
            {"finding": text, "refs": list(eids), "evidence_ids": list(eids)}
            for text, eids in pairs
        ],
        "ungrounded_findings": [
            {"finding": text, "reason": "missing_ref"} for text in (ungrounded or [])
        ],
        "source_evidence": {
            "recorded": recorded
            if recorded is not None
            else sorted({eid for _, eids in pairs for eid in eids})
        },
    }
    if worker_overrides:
        worker.update(worker_overrides)
    return json.dumps(
        {"worker-1": worker}, ensure_ascii=False, separators=(",", ":"), sort_keys=True
    )


class _ScriptedJudge:
    def __init__(self, replies: Mapping[str, JudgeCallResult]) -> None:
        self._replies = dict(replies)
        self.requests: list[ClaimJudgeRequest] = []

    async def judge(self, request: ClaimJudgeRequest) -> JudgeCallResult:
        self.requests.append(request)
        return self._replies[request.claim_text]


def _call_result(
    atoms: tuple[AtomJudgement, ...],
    verdict: str,
    *,
    binding: PromptBinding | None = BINDING,
) -> JudgeCallResult:
    return JudgeCallResult(
        output=JudgeOutput(
            rationale="Atom-level evidence check complete.",
            atoms=atoms,
            verdict=verdict,  # type: ignore[arg-type]
        ),
        prompt_binding=binding,
    )


@pytest.mark.parametrize(
    ("atoms", "top_verdict", "expected_status", "expected_eids", "expected_reason"),
    [
        (
            (
                AtomJudgement(
                    atom="a1",
                    verdict="supported",
                    evidence_labels=("E1",),
                    rationale="Supported by E1.",
                ),
                AtomJudgement(
                    atom="a2",
                    verdict="supported",
                    evidence_labels=("E2",),
                    rationale="Supported by E2.",
                ),
            ),
            "pass",
            ClaimSupportStatus.SUPPORTED,
            ("ev-1", "ev-2"),
            None,
        ),
        (
            (
                AtomJudgement(
                    atom="a1",
                    verdict="contradicted",
                    evidence_labels=("E1",),
                    rationale="Directly refuted by E1.",
                ),
            ),
            "fail",
            ClaimSupportStatus.UNSUPPORTED,
            ("ev-1",),
            None,
        ),
        (
            (
                AtomJudgement(
                    atom="a1",
                    verdict="supported",
                    evidence_labels=("E1",),
                    rationale="Supported by E1.",
                ),
                AtomJudgement(
                    atom="a2",
                    verdict="not_found",
                    evidence_labels=(),
                    rationale="Not mentioned.",
                ),
            ),
            "fail",
            ClaimSupportStatus.PARTIALLY_SUPPORTED,
            ("ev-1",),
            None,
        ),
        (
            (
                AtomJudgement(
                    atom="a1",
                    verdict="supported",
                    evidence_labels=("E1",),
                    rationale="Supported by E1.",
                ),
                AtomJudgement(
                    atom="a2",
                    verdict="contradicted",
                    evidence_labels=("E2",),
                    rationale="Contradicted by E2.",
                ),
            ),
            "fail",
            ClaimSupportStatus.DISPUTED,
            ("ev-1", "ev-2"),
            None,
        ),
        (
            (
                AtomJudgement(
                    atom="a1",
                    verdict="supported",
                    evidence_labels=("E1",),
                    rationale="Supported by E1.",
                ),
                AtomJudgement(
                    atom="a2",
                    verdict="contradicted",
                    evidence_labels=("E1",),
                    rationale="Refuted by same E1.",
                ),
            ),
            "fail",
            ClaimSupportStatus.UNSUPPORTED,
            ("ev-1",),
            None,
        ),
        (
            (
                AtomJudgement(
                    atom="a1",
                    verdict="not_found",
                    evidence_labels=(),
                    rationale="No excerpt covers a1.",
                ),
            ),
            "fail",
            ClaimSupportStatus.UNSUPPORTED,
            (),
            AbsentEvidenceReason.NO_SOURCE_FOUND,
        ),
    ],
    ids=[
        "all-supported",
        "contradicted-only-is-unsupported-with-evidence",
        "supported-plus-not-found-is-partial",
        "different-excerpts-support-and-contradict-is-disputed",
        "same-single-excerpt-contradiction-is-unsupported",
        "all-not-found-is-unsupported-no-source-found",
    ],
)
def test_aggregate_atoms_follows_g07_df_and_contract_rules(
    atoms: tuple[AtomJudgement, ...],
    top_verdict: str,
    expected_status: ClaimSupportStatus,
    expected_eids: tuple[str, ...],
    expected_reason: AbsentEvidenceReason | None,
) -> None:
    assert frozenset({ClaimSupportStatus.SUPPORTED}) == GATE_POSITIVE_STATUSES
    output = JudgeOutput(
        rationale="Checked atoms.",
        atoms=atoms,
        verdict=top_verdict,  # type: ignore[arg-type]
    )
    status, eids, reason = aggregate_atoms(output, {"E1": "ev-1", "E2": "ev-2"})

    assert (status, eids, reason) == (expected_status, expected_eids, expected_reason)
    support = ClaimSupport(
        claim_support_id="cs-1",
        run_id="run-1",
        artifact_id="art-1",
        claim_id="char:0-10",
        claim_text=CLAIM_1,
        status=status,
        evidence_ids=eids,
        absent_evidence_reason=reason,
        evaluator_id=EVALUATOR_ID,
        evaluator_version="1.0",
        producer_kind=ProducerKind.MODEL_TURN,
        prompt_binding=BINDING,
        explanation=output.rationale,
        evaluated_at=NOW,
    )
    assert support.status is expected_status


@pytest.mark.asyncio
async def test_evaluator_judges_only_referenced_excerpts_clips_and_resolves() -> None:
    long_text = "A" * (MAX_EXCERPT_CHARS + 400)
    source = _report(
        [(CLAIM_1, ["ev-1"]), (CLAIM_2, ["ev-2"])],
        ungrounded=[UNGROUNDED],
    )
    judge = _ScriptedJudge(
        {
            CLAIM_1: _call_result(
                (
                    AtomJudgement(
                        atom="a1",
                        verdict="supported",
                        evidence_labels=("E1",),
                        rationale="Supported.",
                    ),
                ),
                "pass",
            ),
            CLAIM_2: _call_result(
                (
                    AtomJudgement(
                        atom="a1",
                        verdict="not_found",
                        evidence_labels=(),
                        rationale="Missing.",
                    ),
                ),
                "fail",
            ),
        }
    )
    evaluator = ClaimSupportEvaluator(judge)
    evaluation = await evaluator.evaluate(
        artifact_id="art-1",
        artifact_kind="research_report",
        source=source,
        excerpts={
            "ev-1": _excerpt("ev-1", long_text),
            "ev-2": _excerpt("ev-2", "REM excerpt."),
            "ev-unrelated": _excerpt("ev-unrelated", "Never send to judge."),
        },
        evaluated_at=NOW,
    )

    assert evaluation.inventory.policy_id == STRUCTURED_FINDINGS_POLICY_ID
    assert len(judge.requests) == 2
    assert list(judge.requests[0].labeled_excerpts) == ["E1"]
    assert judge.requests[0].labeled_excerpts["E1"].evidence_id == "ev-1"
    assert len(judge.requests[0].labeled_excerpts["E1"].text) == MAX_EXCERPT_CHARS
    assert judge.requests[1].labeled_excerpts["E1"].evidence_id == "ev-2"

    assert len(evaluation.verdicts) == 2
    assert all(v.evaluator_id == EVALUATOR_ID for v in evaluation.verdicts)
    assert all(v.producer_kind is ProducerKind.MODEL_TURN for v in evaluation.verdicts)
    assert all(v.prompt_binding == BINDING for v in evaluation.verdicts)
    assert [a.error_code for a in evaluation.abstentions] == ["ungrounded_finding"]

    seq = 0

    def next_id() -> str:
        nonlocal seq
        seq += 1
        return f"art-1:judge-{seq}"

    resolution = ClaimSupportResolver(id_factory=next_id).resolve(
        inventory=evaluation.inventory,
        run_id="run-1",
        verdicts=evaluation.verdicts,
        resolved_at=NOW,
    )
    by_text = {s.claim_text: s for s in resolution.supports}
    assert by_text[CLAIM_1].status is ClaimSupportStatus.SUPPORTED
    assert by_text[CLAIM_1].evidence_ids == ("ev-1",)
    assert by_text[CLAIM_2].status is ClaimSupportStatus.UNSUPPORTED
    assert (
        by_text[CLAIM_2].absent_evidence_reason is AbsentEvidenceReason.NO_SOURCE_FOUND
    )
    assert by_text[UNGROUNDED].status is ClaimSupportStatus.UNSUPPORTED
    assert (
        by_text[UNGROUNDED].absent_evidence_reason is AbsentEvidenceReason.NOT_ATTEMPTED
    )


@pytest.mark.asyncio
async def test_substring_claim_still_goes_to_judge_never_lexical_shortcut() -> None:
    claim = "Revenue doubled across five quarterly cohorts."
    source = _report([(claim, ["ev-1"])])
    judge = _ScriptedJudge(
        {
            claim: _call_result(
                (
                    AtomJudgement(
                        atom="a1",
                        verdict="contradicted",
                        evidence_labels=("E1",),
                        rationale="Excerpt explicitly negates the claim.",
                    ),
                ),
                "fail",
            )
        }
    )
    evaluation = await ClaimSupportEvaluator(judge).evaluate(
        artifact_id="art-lex",
        artifact_kind="research_report",
        source=source,
        excerpts={"ev-1": _excerpt("ev-1", f"The claim that {claim} is false.")},
        evaluated_at=NOW,
    )

    assert len(judge.requests) == 1
    (verdict,) = evaluation.verdicts
    assert verdict.status is ClaimSupportStatus.UNSUPPORTED
    assert verdict.evidence_ids == ("ev-1",)
    assert verdict.absent_evidence_reason is None
    assert verdict.producer_kind is ProducerKind.MODEL_TURN


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reply", "expected_code"),
    [
        (
            _call_result(
                (
                    AtomJudgement(
                        atom="a1",
                        verdict="supported",
                        evidence_labels=("E9",),
                        rationale="Out of range label.",
                    ),
                ),
                "pass",
            ),
            "judge_output_unparseable",
        ),
        (
            _call_result(
                (
                    AtomJudgement(
                        atom="a1",
                        verdict="supported",
                        evidence_labels=(),
                        rationale="Missing label on supported atom.",
                    ),
                ),
                "pass",
            ),
            "judge_output_unparseable",
        ),
        (
            _call_result(
                (
                    AtomJudgement(
                        atom="a1",
                        verdict="not_found",
                        evidence_labels=(),
                        rationale="Not found.",
                    ),
                ),
                "pass",
            ),
            "verdict_atom_mismatch",
        ),
        (
            _call_result(
                (
                    AtomJudgement(
                        atom="a1",
                        verdict="supported",
                        evidence_labels=("E1",),
                        rationale="Supported.",
                    ),
                ),
                "fail",
            ),
            "verdict_atom_mismatch",
        ),
        (
            _call_result(
                (
                    AtomJudgement(
                        atom="a1",
                        verdict="not_found",
                        evidence_labels=(),
                        rationale="Cannot decide.",
                    ),
                ),
                "abstain",
            ),
            "judge_abstained",
        ),
        (
            JudgeCallResult(output=None, error_code="judge_output_truncated"),
            "judge_output_truncated",
        ),
        (
            _call_result(
                (
                    AtomJudgement(
                        atom="a1",
                        verdict="supported",
                        evidence_labels=("E1",),
                        rationale="No prompt binding.",
                    ),
                ),
                "pass",
                binding=None,
            ),
            "missing_prompt_binding",
        ),
    ],
    ids=[
        "unknown-label",
        "missing-label-on-supported-atom",
        "pass-with-not-found-atom",
        "fail-with-all-supported-atoms",
        "explicit-abstain",
        "null-output-truncated",
        "missing-prompt-binding",
    ],
)
async def test_invalid_labels_mismatches_and_abstentions_emit_no_verdict(
    reply: JudgeCallResult, expected_code: str
) -> None:
    source = _report([(CLAIM_1, ["ev-1"])])
    judge = _ScriptedJudge({CLAIM_1: reply})
    evaluation = await ClaimSupportEvaluator(judge).evaluate(
        artifact_id="art-bad",
        artifact_kind="research_report",
        source=source,
        excerpts={"ev-1": _excerpt("ev-1")},
        evaluated_at=NOW,
    )

    assert evaluation.verdicts == ()
    assert [a.error_code for a in evaluation.abstentions] == [expected_code]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("recorded", "excerpts", "expected_code"),
    [
        (["ev-1"], {}, "snapshot_integrity_failed"),
        (
            ["ev-1"],
            {"ev-1": _excerpt("ev-wrong")},
            "evidence_reference_mismatch",
        ),
        (
            ["ev-other"],
            {"ev-1": _excerpt("ev-1")},
            "evidence_reference_mismatch",
        ),
    ],
    ids=["unavailable-excerpt", "mismatched-excerpt-id", "unrecorded-evidence-id"],
)
async def test_unavailable_or_mismatched_references_abstain_with_zero_judge_calls(
    recorded: list[str],
    excerpts: Mapping[str, EvidenceExcerpt],
    expected_code: str,
) -> None:
    source = _report([(CLAIM_1, ["ev-1"])], recorded=recorded)
    judge = _ScriptedJudge({})
    evaluation = await ClaimSupportEvaluator(judge).evaluate(
        artifact_id="art-ref",
        artifact_kind="research_report",
        source=source,
        excerpts=excerpts,
        evaluated_at=NOW,
    )

    assert judge.requests == []
    assert evaluation.verdicts == ()
    assert [a.error_code for a in evaluation.abstentions] == [expected_code]


@pytest.mark.asyncio
async def test_fallback_legacy_inventory_is_never_promoted_or_judged() -> None:
    judge = _ScriptedJudge({})
    evaluation = await ClaimSupportEvaluator(judge).evaluate(
        artifact_id="art-legacy",
        artifact_kind="research_report",
        source="Plain legacy prose report without grounded worker structure.",
        excerpts={"ev-1": _excerpt("ev-1")},
        evaluated_at=NOW,
    )

    assert evaluation.inventory.policy_id == MATERIALITY_POLICY_ID
    assert judge.requests == []
    assert evaluation.verdicts == ()
    assert [a.error_code for a in evaluation.abstentions] == [
        "unsupported_inventory_policy"
    ]


@pytest.mark.asyncio
async def test_escaped_finding_is_passed_to_judge_as_decoded_prose() -> None:
    prose = 'The "active consolidation" model\nimproves overnight recall.'
    source = _report([(prose, ["ev-1"])])
    assert r"\"active consolidation\"" in source
    assert r"\n" in source

    judge = _ScriptedJudge(
        {
            prose: _call_result(
                (
                    AtomJudgement(
                        atom="a1",
                        verdict="supported",
                        evidence_labels=("E1",),
                        rationale="Supported.",
                    ),
                ),
                "pass",
            )
        }
    )
    evaluation = await ClaimSupportEvaluator(judge).evaluate(
        artifact_id="art-esc",
        artifact_kind="research_report",
        source=source,
        excerpts={"ev-1": _excerpt("ev-1", prose)},
        evaluated_at=NOW,
    )

    assert len(judge.requests) == 1
    assert judge.requests[0].claim_text == prose
    assert r"\"" not in judge.requests[0].claim_text
    assert len(evaluation.verdicts) == 1
    (claim,) = evaluation.inventory.claims
    assert source[claim.span[0] : claim.span[1]] == claim.text
