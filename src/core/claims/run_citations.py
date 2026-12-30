"""Bind a finished run's report claims to citations over that run's own evidence.

The binder wants draft prose and character spans; the stored report is
canonical JSON whose offsets mean nothing in prose. So the draft is rebuilt
from the inventory's own claim texts, one per paragraph, and each claim's span
in that draft is recorded here. A citation therefore always names a claim and
evidence the run stored, and a report can render nothing else.

Metadata comes only from what the caller supplies for an evidence id (the
binder refuses anything it cannot trace); with none, every citation stays
``incomplete`` and says which field is missing.
"""

import hashlib
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC
from typing import Any, Final

from sqlalchemy.ext.asyncio import AsyncSession

from src.core.claims.citation_binding import bind_citations
from src.core.claims.materiality import (
    STRUCTURED_FINDINGS_POLICY_ID,
    build_inventory,
    build_structured_finding_inventory,
    extract_grounded_findings,
)
from src.core.claims.resolution import RESOLVER_EVALUATOR_ID
from src.core.contracts import (
    AbsentEvidenceReason,
    ArtifactStatus,
    ClaimSupport,
    ClaimSupportStatus,
    Evidence,
    ProducerKind,
    PromptBinding,
    TrustClassification,
)
from src.core.contracts.citation import (
    CitationBindingResult,
    CitationRecord,
    CitationStatus,
    ClaimSpan,
    MetadataCandidate,
)
from src.models.db.claim_support import AgentClaimSupport
from src.models.db.evidence import AgentEvidence
from src.repositories.artifact_repository import ArtifactRepository
from src.repositories.claim_support_repository import ClaimSupportRepository
from src.repositories.evidence_repository import EvidenceRepository

REPORT_KIND: Final = "research_report"
_CONTENT_KEY: Final = "content"
_MINTED = frozenset({CitationStatus.MINTED, CitationStatus.MINTED_PARTIAL})
_STRUCTURED_JUDGE_EVALUATOR_ID: Final = "claim-support-judge"

MetadataSource = Callable[
    [Mapping[str, str]], Mapping[str, Sequence[MetadataCandidate]]
]
"""Maps ``{evidence_id: content_sha256}`` to the metadata offered for each."""


@dataclass(frozen=True)
class BoundEvidence:
    evidence_id: str
    content_sha256: str
    locator: str
    source_uri: str
    title: str | None = None
    doi: str | None = None


@dataclass(frozen=True)
class BoundClaim:
    claim_id: str
    text: str
    support_status: str | None = None
    explanation: str | None = None
    evidence_ids: tuple[str, ...] = ()
    source_evidence_ids: tuple[str, ...] = ()
    ungrounded: bool = False


@dataclass(frozen=True)
class RunCitations:
    artifact_id: str
    result: CitationBindingResult
    evidence: Mapping[str, BoundEvidence]
    claims: tuple[BoundClaim, ...] = ()
    retrieved_evidence_ids: tuple[str, ...] = ()
    evidence_paper_ids: Mapping[str, str] = field(default_factory=dict)

    @property
    def minted(self) -> tuple[CitationRecord, ...]:
        return tuple(r for r in self.result.records if r.status in _MINTED)


def _artifact_bibliography(
    row: AgentEvidence,
    run_artifacts: Mapping[str, object],
    *,
    run_id: str,
) -> tuple[str | None, str | None]:
    if not _has_valid_snapshot_artifact(row, run_artifacts, run_id=run_id):
        return None, None
    snap = run_artifacts.get(row.snapshot_artifact_id)
    meta = getattr(snap, "metadata_", None)
    if not isinstance(meta, Mapping):
        return None, None
    raw_bib = meta.get("bibliography")
    bib: Mapping[str, Any] = raw_bib if isinstance(raw_bib, Mapping) else {}
    raw_title = bib.get("title") or meta.get("title")
    title = (
        raw_title.strip() if isinstance(raw_title, str) and raw_title.strip() else None
    )
    raw_doi = bib.get("doi") or meta.get("doi")
    doi = raw_doi.strip() if isinstance(raw_doi, str) and raw_doi.strip() else None
    return title, doi


def _is_judge_abstained_row(row: AgentClaimSupport) -> bool:
    return (
        row.evaluator_id == RESOLVER_EVALUATOR_ID
        and row.producer_kind == ProducerKind.SYSTEM.value
        and row.status == ClaimSupportStatus.UNSUPPORTED.value
        and row.absent_evidence_reason == AbsentEvidenceReason.NOT_ATTEMPTED.value
        and not row.evidence_ids
        and isinstance(row.explanation, str)
        and (
            row.explanation == "judge_abstained"
            or row.explanation.startswith("judge_abstained:")
        )
    )


def _is_explicit_negative_row(row: AgentClaimSupport) -> bool:
    if row.status != ClaimSupportStatus.UNSUPPORTED.value:
        return False
    if _is_judge_abstained_row(row):
        return False
    is_fill_in = (
        row.evaluator_id == RESOLVER_EVALUATOR_ID
        and row.producer_kind == ProducerKind.SYSTEM.value
        and row.absent_evidence_reason == AbsentEvidenceReason.NOT_ATTEMPTED.value
        and not row.evidence_ids
    )
    return not is_fill_in


def _distinct_retrieved_evidence_ids(
    extracted: Any,
    evidence: Mapping[str, Evidence],
    support_rows: Mapping[str, AgentClaimSupport] | None,
) -> tuple[str, ...]:
    ft_map = dict(extracted.full_text_search_pairs)
    search_ids = extracted.recorded_evidence_ids - frozenset(ft_map)
    cited_eids = {
        eid for row in (support_rows or {}).values() for eid in (row.evidence_ids or ())
    }
    paper_ids = {eid for eid in search_ids if eid in evidence}
    for ft_eid, search_eid in ft_map.items():
        if ft_eid not in evidence:
            continue
        if ft_eid in cited_eids:
            paper_ids.discard(search_eid)
            paper_ids.add(ft_eid)
        elif search_eid not in paper_ids:
            paper_ids.add(ft_eid)
    return tuple(sorted(paper_ids))


def _extract_structured_claims(
    artifact: Any,
    *,
    public_text: str,
    support_rows: Mapping[str, AgentClaimSupport] | None,
    abstained_claim_ids: frozenset[str],
    evidence: Mapping[str, Evidence],
) -> tuple[tuple[BoundClaim, ...], tuple[str, ...], dict[str, str]]:
    extracted = extract_grounded_findings(public_text)
    if extracted is None:
        return (), (), {}
    structured_inv = build_structured_finding_inventory(
        artifact_id=artifact.artifact_id,
        artifact_kind=artifact.kind,
        source=public_text,
    )
    if structured_inv.policy_id != STRUCTURED_FINDINGS_POLICY_ID:
        return (), (), {}
    by_span = {finding.span: finding for finding in extracted.findings}
    claims: list[BoundClaim] = []
    for claim in structured_inv.claims:
        finding = by_span.get(claim.span)
        prose = finding.prose_text if finding is not None else claim.text
        ungrounded = finding.evidence_ids is None if finding is not None else False
        row = support_rows.get(claim.claim_id) if support_rows is not None else None
        source_eids = tuple(
            eid
            for eid in (
                finding.evidence_ids
                if finding is not None and finding.evidence_ids is not None
                else ()
            )
            if eid in evidence
        )
        if ungrounded:
            status: str | None = None
        elif row is not None:
            status = row.status
        elif claim.claim_id in abstained_claim_ids:
            status = "abstained"
        else:
            status = None
        claims.append(
            BoundClaim(
                claim_id=claim.claim_id,
                text=prose,
                support_status=status,
                explanation=row.explanation if row is not None else None,
                evidence_ids=tuple(row.evidence_ids) if row is not None else (),
                source_evidence_ids=source_eids,
                ungrounded=ungrounded,
            )
        )
    retrieved_ids = _distinct_retrieved_evidence_ids(extracted, evidence, support_rows)
    return tuple(claims), retrieved_ids, dict(extracted.full_text_search_pairs)


async def bind_run_citations(
    session: AsyncSession,
    *,
    run_id: str,
    organization_id: uuid.UUID | str,
    artifact_id: str | None = None,
    metadata_source: MetadataSource | None = None,
) -> RunCitations | None:
    """Return the run's citations, or ``None`` when it has no verifiable report."""
    artifacts = ArtifactRepository(session)
    if artifact_id is None:
        reports = [
            a
            for a in await artifacts.list_artifacts_for_run(
                run_id, organization_id=organization_id
            )
            if a.kind == REPORT_KIND
        ]
        if not reports:
            return None
        artifact_id = reports[-1].artifact_id
    artifact = await artifacts.get_artifact(
        artifact_id, organization_id=organization_id
    )
    text = (artifact.metadata_ or {}).get(_CONTENT_KEY) if artifact else None
    if (
        artifact is None
        or artifact.run_id != run_id
        or artifact.status == ArtifactStatus.INVALIDATED.value
        or not isinstance(text, str)
        or hashlib.sha256(text.encode("utf-8")).hexdigest() != artifact.content_sha256
    ):
        return None

    from src.api.services.run_read_service import (
        match_claim_rows_to_public_inventory,
        public_report_text,
    )

    public_text = public_report_text(text)
    artifact_support_rows = [
        row
        for row in await ClaimSupportRepository(session).list_claim_supports_for_run(
            run_id, organization_id=organization_id, latest_per_claim=True
        )
        if row.artifact_id == artifact_id
    ]
    evidence_rows = await EvidenceRepository(session).list_evidence_for_run(
        run_id, organization_id=organization_id
    )
    structured_judged_rows = [
        row for row in artifact_support_rows if _is_dedicated_structured_judged_row(row)
    ]
    abstained_rows = [
        row for row in artifact_support_rows if _is_judge_abstained_row(row)
    ]
    explicit_neg_rows = [
        row for row in artifact_support_rows if _is_explicit_negative_row(row)
    ]
    structured_inventory = (
        build_structured_finding_inventory(
            artifact_id=artifact_id,
            artifact_kind=artifact.kind,
            source=public_text,
        )
        if (structured_judged_rows or abstained_rows or explicit_neg_rows)
        else None
    )
    run_artifacts = {
        a.artifact_id: a
        for a in await artifacts.list_artifacts_for_run(
            run_id, organization_id=organization_id
        )
    }
    use_structured = False
    if (
        structured_inventory is not None
        and structured_inventory.policy_id == STRUCTURED_FINDINGS_POLICY_ID
    ):
        use_structured = True
        inventory = structured_inventory
        matched_neg = (
            match_claim_rows_to_public_inventory(
                explicit_neg_rows,
                public_inventory=inventory,
                original_text=text,
                public_text=public_text,
            )
            if explicit_neg_rows
            else {}
        )
        matched_judged = (
            match_claim_rows_to_public_inventory(
                structured_judged_rows,
                public_inventory=inventory,
                original_text=text,
                public_text=public_text,
            )
            if structured_judged_rows
            else {}
        )
        support_rows = {**matched_judged, **matched_neg}
        evidence = {
            row.evidence_id: evidence_from_row(row)
            for row in evidence_rows
            if _has_valid_snapshot_artifact(row, run_artifacts, run_id=run_id)
        }
    else:
        inventory = build_inventory(
            artifact_id=artifact_id,
            artifact_kind=artifact.kind,
            source=public_text,
        )
        support_rows = match_claim_rows_to_public_inventory(
            artifact_support_rows,
            public_inventory=inventory,
            original_text=text,
            public_text=public_text,
        )
        evidence = {row.evidence_id: evidence_from_row(row) for row in evidence_rows}

    abstained_claim_ids: frozenset[str] = frozenset()
    if use_structured and abstained_rows:
        matched_abstained = match_claim_rows_to_public_inventory(
            abstained_rows,
            public_inventory=inventory,
            original_text=text,
            public_text=public_text,
        )
        abstained_claim_ids = frozenset(matched_abstained)

    bound_claims, retrieved_ids, paper_map = _extract_structured_claims(
        artifact,
        public_text=public_text,
        support_rows=support_rows if use_structured else None,
        abstained_claim_ids=abstained_claim_ids,
        evidence=evidence,
    )

    draft: list[str] = []
    spans: list[ClaimSpan] = []
    support: dict[str, ClaimSupport] = {}
    cursor = 0
    for claim in inventory.claims:
        row = support_rows.get(claim.claim_id)
        spans.append(
            ClaimSpan(
                claim_id=claim.claim_id,
                start=cursor,
                end=cursor + len(claim.text),
                evidence_ids=tuple(row.evidence_ids) if row else (),
            )
        )
        if row is not None:
            support[claim.claim_id] = _support(row, claim_id=claim.claim_id)
        draft.append(claim.text)
        cursor += len(claim.text) + 2

    digests = {eid: e.content_sha256 for eid, e in evidence.items()}
    result = bind_citations(
        "\n\n".join(draft),
        spans,
        evidence=evidence,
        support=support,
        metadata=metadata_source(digests) if metadata_source else {},
    )
    bound_evidence: dict[str, BoundEvidence] = {}
    for row in evidence_rows:
        ev_title, ev_doi = _artifact_bibliography(row, run_artifacts, run_id=run_id)
        bound_evidence[row.evidence_id] = BoundEvidence(
            row.evidence_id,
            row.content_sha256,
            row.locator,
            row.source_uri,
            title=ev_title,
            doi=ev_doi,
        )
    return RunCitations(
        artifact_id=artifact_id,
        result=result,
        evidence=bound_evidence,
        claims=bound_claims,
        retrieved_evidence_ids=retrieved_ids,
        evidence_paper_ids=paper_map,
    )


def _is_dedicated_structured_judged_row(row: AgentClaimSupport) -> bool:
    return (
        row.evaluator_id == _STRUCTURED_JUDGE_EVALUATOR_ID
        and row.producer_kind == ProducerKind.MODEL_TURN.value
        and _binding(row) is not None
    )


def _has_valid_snapshot_artifact(
    row: AgentEvidence,
    run_artifacts: Mapping[str, object],
    *,
    run_id: str,
) -> bool:
    snap = run_artifacts.get(row.snapshot_artifact_id)
    if snap is None:
        return False
    return (
        getattr(snap, "run_id", None) == run_id
        and getattr(snap, "content_sha256", None) == row.content_sha256
        and getattr(snap, "status", None) != ArtifactStatus.INVALIDATED.value
    )


def _binding(row: AgentEvidence | AgentClaimSupport) -> PromptBinding | None:
    if (
        row.prompt_id is None
        or row.prompt_version is None
        or row.template_sha256 is None
        or row.rendered_sha256 is None
    ):
        return None
    return PromptBinding(
        prompt_id=row.prompt_id,
        prompt_version=row.prompt_version,
        template_sha256=row.template_sha256,
        rendered_sha256=row.rendered_sha256,
    )


def evidence_from_row(row: AgentEvidence) -> Evidence:
    acquired_at = (
        row.acquired_at
        if row.acquired_at.tzinfo is not None
        else row.acquired_at.replace(tzinfo=UTC)
    )
    return Evidence(
        evidence_id=row.evidence_id,
        run_id=row.run_id,
        task_id=row.task_id,
        source_type=row.source_type,
        source_uri=row.source_uri,
        snapshot_artifact_id=row.snapshot_artifact_id,
        content_sha256=row.content_sha256,
        locator=row.locator,
        trust=TrustClassification(row.trust),
        producer_kind=ProducerKind(row.producer_kind),
        prompt_binding=_binding(row),
        producer_tool_invocation_id=row.producer_tool_invocation_id,
        parent_evidence_ids=tuple(row.parent_evidence_ids or ()),
        acquired_at=acquired_at,
    )


def _support(row: AgentClaimSupport, *, claim_id: str | None = None) -> ClaimSupport:
    evaluated_at = (
        row.evaluated_at
        if row.evaluated_at.tzinfo is not None
        else row.evaluated_at.replace(tzinfo=UTC)
    )
    return ClaimSupport(
        claim_support_id=row.claim_support_id,
        run_id=row.run_id,
        artifact_id=row.artifact_id,
        claim_id=claim_id if claim_id is not None else row.claim_id,
        claim_text=row.claim_text,
        status=ClaimSupportStatus(row.status),
        evidence_ids=tuple(row.evidence_ids or ()),
        absent_evidence_reason=(
            AbsentEvidenceReason(row.absent_evidence_reason)
            if row.absent_evidence_reason
            else None
        ),
        evaluator_id=row.evaluator_id,
        evaluator_version=row.evaluator_version,
        producer_kind=ProducerKind(row.producer_kind),
        prompt_binding=_binding(row),
        explanation=row.explanation,
        evaluated_at=evaluated_at,
    )
