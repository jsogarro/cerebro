"""Offline G07 claim-support evaluator core over grounded worker-1 findings."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Final, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

from src.core.claims.materiality import (
    STRUCTURED_FINDINGS_POLICY_ID,
    ClaimInventory,
    MaterialClaim,
    StructuredFinding,
    build_structured_finding_inventory,
    extract_grounded_findings,
)
from src.core.claims.resolution import ClaimVerdict
from src.core.contracts import (
    AbsentEvidenceReason,
    ClaimSupportStatus,
    ProducerKind,
    PromptBinding,
)

__all__ = [
    "EVALUATOR_ID",
    "EVALUATOR_VERSION",
    "GATE_POSITIVE_STATUSES",
    "MAX_EXCERPT_CHARS",
    "AtomJudgement",
    "AtomVerdict",
    "ClaimAbstention",
    "ClaimJudge",
    "ClaimJudgeRequest",
    "ClaimSupportEvaluation",
    "ClaimSupportEvaluator",
    "EvidenceExcerpt",
    "InvalidJudgeOutputError",
    "JudgeCallResult",
    "JudgeOutput",
    "TopLevelVerdict",
    "VerdictAtomMismatchError",
    "aggregate_atoms",
]

EVALUATOR_ID: Final[str] = "claim-support-judge"
EVALUATOR_VERSION: Final[str] = "1.0"
GATE_POSITIVE_STATUSES: Final[frozenset[ClaimSupportStatus]] = frozenset(
    {ClaimSupportStatus.SUPPORTED}
)
MAX_EXCERPT_CHARS: Final[int] = 1_600

AtomVerdict = Literal["supported", "contradicted", "not_found"]
TopLevelVerdict = Literal["pass", "fail", "abstain"]

_ATOM_STATUS_RULES: Final[
    dict[
        tuple[bool, bool, bool, bool],
        tuple[ClaimSupportStatus, str, AbsentEvidenceReason | None],
    ]
] = {
    (True, False, False, False): (ClaimSupportStatus.SUPPORTED, "supported", None),
    (True, False, True, False): (
        ClaimSupportStatus.PARTIALLY_SUPPORTED,
        "supported",
        None,
    ),
    (True, True, False, True): (ClaimSupportStatus.DISPUTED, "both", None),
    (True, True, False, False): (
        ClaimSupportStatus.UNSUPPORTED,
        "contradicted",
        None,
    ),
    (False, True, False, False): (
        ClaimSupportStatus.UNSUPPORTED,
        "contradicted",
        None,
    ),
    (False, False, True, False): (
        ClaimSupportStatus.UNSUPPORTED,
        "none",
        AbsentEvidenceReason.NO_SOURCE_FOUND,
    ),
}


class InvalidJudgeOutputError(ValueError):
    """Raised when judge output cites invalid or missing evidence labels."""


class VerdictAtomMismatchError(ValueError):
    """Raised when top-level judge verdict disagrees with aggregated atoms."""


@dataclass(frozen=True, slots=True)
class EvidenceExcerpt:
    evidence_id: str
    content_sha256: str
    locator: str
    text: str


class AtomJudgement(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    atom: str = Field(min_length=1)
    verdict: AtomVerdict
    evidence_labels: tuple[str, ...] = ()
    rationale: str = Field(min_length=1)


class JudgeOutput(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    rationale: str = Field(min_length=1)
    atoms: tuple[AtomJudgement, ...] = Field(min_length=1)
    verdict: TopLevelVerdict


@dataclass(frozen=True, slots=True)
class JudgeCallResult:
    output: JudgeOutput | None
    prompt_binding: PromptBinding | None = None
    error_code: str | None = None


@dataclass(frozen=True, slots=True)
class ClaimJudgeRequest:
    claim_id: str
    claim_text: str
    labeled_excerpts: Mapping[str, EvidenceExcerpt]


class ClaimJudge(Protocol):
    async def judge(self, request: ClaimJudgeRequest) -> JudgeCallResult: ...


@dataclass(frozen=True, slots=True)
class ClaimAbstention:
    claim_id: str
    error_code: str
    detail: str = ""


@dataclass(frozen=True, slots=True)
class ClaimSupportEvaluation:
    inventory: ClaimInventory
    verdicts: tuple[ClaimVerdict, ...]
    abstentions: tuple[ClaimAbstention, ...]


def aggregate_atoms(
    output: JudgeOutput, labels: Mapping[str, str]
) -> tuple[ClaimSupportStatus, tuple[str, ...], AbsentEvidenceReason | None]:
    """Validate bounded excerpt labels and aggregate atom verdicts per G07 D-F."""
    supported_eids: set[str] = set()
    contradicted_eids: set[str] = set()
    has_not_found = False

    for atom in output.atoms:
        for label in atom.evidence_labels:
            if label not in labels:
                raise InvalidJudgeOutputError("unknown_evidence_label")
        if atom.verdict in {"supported", "contradicted"} and not atom.evidence_labels:
            raise InvalidJudgeOutputError("missing_evidence_label")
        resolved = {labels[label] for label in atom.evidence_labels}
        if atom.verdict == "supported":
            supported_eids.update(resolved)
        elif atom.verdict == "contradicted":
            contradicted_eids.update(resolved)
        else:
            has_not_found = True

    has_supported = bool(supported_eids)
    has_contradicted = bool(contradicted_eids)
    key = (
        has_supported,
        has_contradicted,
        has_not_found and not has_contradicted,
        has_supported and has_contradicted and supported_eids != contradicted_eids,
    )
    status, selector, absent_reason = _ATOM_STATUS_RULES[key]
    if (output.verdict == "pass" and status not in GATE_POSITIVE_STATUSES) or (
        output.verdict == "fail" and status in GATE_POSITIVE_STATUSES
    ):
        raise VerdictAtomMismatchError("verdict_atom_mismatch")
    if output.verdict == "abstain":
        raise VerdictAtomMismatchError("judge_abstained")

    selected: dict[str, set[str]] = {
        "supported": supported_eids,
        "contradicted": contradicted_eids,
        "both": supported_eids | contradicted_eids,
        "none": set(),
    }
    return status, tuple(sorted(selected[selector])), absent_reason


def _prepare_labeled_excerpts(
    referenced_ids: tuple[str, ...],
    recorded_ids: frozenset[str],
    excerpts: Mapping[str, EvidenceExcerpt],
    *,
    max_chars: int,
) -> tuple[dict[str, EvidenceExcerpt] | None, str, str]:
    resolved: list[EvidenceExcerpt] = []
    for eid in referenced_ids:
        if eid not in recorded_ids:
            return None, "evidence_reference_mismatch", f"unrecorded evidence {eid!r}"
        excerpt = excerpts.get(eid)
        if excerpt is None:
            return None, "snapshot_integrity_failed", f"unavailable excerpt {eid!r}"
        if excerpt.evidence_id != eid:
            return (
                None,
                "evidence_reference_mismatch",
                f"excerpt id {excerpt.evidence_id!r} != {eid!r}",
            )
        if (
            not excerpt.content_sha256.strip()
            or not excerpt.locator.strip()
            or not excerpt.text.strip()
        ):
            return None, "snapshot_integrity_failed", f"incomplete excerpt {eid!r}"
        resolved.append(excerpt)

    ordered = sorted(
        resolved, key=lambda ex: (ex.content_sha256, ex.locator, ex.evidence_id)
    )
    labeled = {
        f"E{idx}": EvidenceExcerpt(
            evidence_id=ex.evidence_id,
            content_sha256=ex.content_sha256,
            locator=ex.locator,
            text=ex.text[:max_chars],
        )
        for idx, ex in enumerate(ordered, start=1)
    }
    return labeled, "", ""


class ClaimSupportEvaluator:
    """Evaluate structured grounded findings against their referenced verified excerpts."""

    def __init__(
        self,
        judge: ClaimJudge,
        *,
        evaluator_id: str = EVALUATOR_ID,
        evaluator_version: str = EVALUATOR_VERSION,
        max_excerpt_chars: int = MAX_EXCERPT_CHARS,
    ) -> None:
        self._judge = judge
        self._evaluator_id = evaluator_id
        self._evaluator_version = evaluator_version
        self._max_excerpt_chars = max_excerpt_chars

    async def _evaluate_claim(
        self,
        claim: MaterialClaim,
        finding: StructuredFinding | None,
        recorded_ids: frozenset[str],
        excerpts: Mapping[str, EvidenceExcerpt],
        evaluated_at: datetime,
    ) -> ClaimVerdict | ClaimAbstention:
        if finding is None or finding.evidence_ids is None:
            return ClaimAbstention(
                claim_id=claim.claim_id, error_code="ungrounded_finding"
            )
        labeled, err_code, detail = _prepare_labeled_excerpts(
            finding.evidence_ids,
            recorded_ids,
            excerpts,
            max_chars=self._max_excerpt_chars,
        )
        if labeled is None:
            return ClaimAbstention(
                claim_id=claim.claim_id, error_code=err_code, detail=detail
            )

        call_result = await self._judge.judge(
            ClaimJudgeRequest(
                claim_id=claim.claim_id,
                claim_text=finding.prose_text,
                labeled_excerpts=labeled,
            )
        )
        return self._to_outcome(claim.claim_id, call_result, labeled, evaluated_at)

    def _to_outcome(
        self,
        claim_id: str,
        call_result: JudgeCallResult,
        labeled: Mapping[str, EvidenceExcerpt],
        evaluated_at: datetime,
    ) -> ClaimVerdict | ClaimAbstention:
        if call_result.output is None:
            return ClaimAbstention(
                claim_id=claim_id,
                error_code=call_result.error_code or "judge_output_unparseable",
            )
        if call_result.output.verdict == "abstain":
            return ClaimAbstention(
                claim_id=claim_id,
                error_code=call_result.error_code or "judge_abstained",
            )
        if call_result.prompt_binding is None:
            return ClaimAbstention(
                claim_id=claim_id, error_code="missing_prompt_binding"
            )

        label_to_eid = {label: ex.evidence_id for label, ex in labeled.items()}
        try:
            status, evidence_ids, absent_reason = aggregate_atoms(
                call_result.output, label_to_eid
            )
        except InvalidJudgeOutputError as exc:
            return ClaimAbstention(
                claim_id=claim_id,
                error_code="judge_output_unparseable",
                detail=str(exc),
            )
        except VerdictAtomMismatchError:
            return ClaimAbstention(
                claim_id=claim_id, error_code="verdict_atom_mismatch"
            )

        return ClaimVerdict(
            claim_id=claim_id,
            status=status,
            explanation=call_result.output.rationale,
            evaluator_id=self._evaluator_id,
            evaluator_version=self._evaluator_version,
            producer_kind=ProducerKind.MODEL_TURN,
            evaluated_at=evaluated_at,
            prompt_binding=call_result.prompt_binding,
            evidence_ids=evidence_ids,
            absent_evidence_reason=absent_reason,
        )

    async def evaluate(
        self,
        *,
        artifact_id: str,
        artifact_kind: str,
        source: str,
        excerpts: Mapping[str, EvidenceExcerpt],
        evaluated_at: datetime,
    ) -> ClaimSupportEvaluation:
        inventory = build_structured_finding_inventory(
            artifact_id=artifact_id, artifact_kind=artifact_kind, source=source
        )
        extracted = extract_grounded_findings(source)
        if inventory.policy_id != STRUCTURED_FINDINGS_POLICY_ID or extracted is None:
            return ClaimSupportEvaluation(
                inventory=inventory,
                verdicts=(),
                abstentions=tuple(
                    ClaimAbstention(
                        claim_id=claim.claim_id,
                        error_code="unsupported_inventory_policy",
                        detail=f"policy {inventory.policy_id!r} is not structured findings",
                    )
                    for claim in inventory.claims
                ),
            )

        by_span = {finding.span: finding for finding in extracted.findings}
        verdicts: list[ClaimVerdict] = []
        abstentions: list[ClaimAbstention] = []
        for claim in inventory.claims:
            outcome = await self._evaluate_claim(
                claim,
                by_span.get(claim.span),
                extracted.recorded_evidence_ids,
                excerpts,
                evaluated_at,
            )
            if isinstance(outcome, ClaimVerdict):
                verdicts.append(outcome)
            else:
                abstentions.append(outcome)

        return ClaimSupportEvaluation(
            inventory=inventory,
            verdicts=tuple(verdicts),
            abstentions=tuple(abstentions),
        )
