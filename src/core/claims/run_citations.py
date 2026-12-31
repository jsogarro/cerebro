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
from src.core.claims.research_report import (
    decode_research_report_artifact,
    match_v2_claim_rows,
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
from src.core.contracts.locators import canonical_span
from src.models.db.claim_support import AgentClaimSupport
from src.models.db.evidence import AgentEvidence
from src.repositories.artifact_repository import ArtifactRepository
from src.repositories.claim_support_repository import ClaimSupportRepository
from src.repositories.evidence_repository import EvidenceRepository
from src.repositories.run_config_snapshot_repository import (
    RunConfigSnapshotRepository,
)

REPORT_KIND: Final = "research_report"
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


def _is_not_attempted_fill_in_row(row: AgentClaimSupport) -> bool:
    return (
        row.evaluator_id == RESOLVER_EVALUATOR_ID
        and row.producer_kind == ProducerKind.SYSTEM.value
        and row.status == ClaimSupportStatus.UNSUPPORTED.value
        and row.absent_evidence_reason == AbsentEvidenceReason.NOT_ATTEMPTED.value
        and not row.evidence_ids
        and not _is_judge_abstained_row(row)
    )


def _is_explicit_negative_row(row: AgentClaimSupport) -> bool:
    if row.status != ClaimSupportStatus.UNSUPPORTED.value:
        return False
    if _is_judge_abstained_row(row):
        return False
    return not _is_not_attempted_fill_in_row(row)


def _distinct_paper_evidence_ids(
    *,
    recorded_evidence_ids: frozenset[str],
    ft_map: Mapping[str, str],
    evidence: Mapping[str, Evidence],
    support_rows: Mapping[str, AgentClaimSupport] | None,
) -> tuple[str, ...]:
    search_ids = recorded_evidence_ids - frozenset(ft_map)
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


def _distinct_retrieved_evidence_ids(
    extracted: Any,
    evidence: Mapping[str, Evidence],
    support_rows: Mapping[str, AgentClaimSupport] | None,
) -> tuple[str, ...]:
    return _distinct_paper_evidence_ids(
        recorded_evidence_ids=extracted.recorded_evidence_ids,
        ft_map=dict(extracted.full_text_search_pairs),
        evidence=evidence,
        support_rows=support_rows,
    )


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


def _resolve_legacy_binding(
    *,
    artifact: Any,
    raw_text: str,
    artifact_support_rows: Sequence[AgentClaimSupport],
    evidence_rows: Sequence[AgentEvidence],
    run_artifacts: Mapping[str, object],
) -> tuple[
    Any,
    dict[str, AgentClaimSupport],
    dict[str, Evidence],
    tuple[BoundClaim, ...],
    tuple[str, ...],
    dict[str, str],
]:
    from src.api.services.run_read_service import (
        match_claim_rows_to_public_inventory,
        public_report_text,
    )

    public_text = public_report_text(raw_text)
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
            artifact_id=artifact.artifact_id,
            artifact_kind=artifact.kind,
            source=public_text,
        )
        if (structured_judged_rows or abstained_rows or explicit_neg_rows)
        else None
    )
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
                original_text=raw_text,
                public_text=public_text,
            )
            if explicit_neg_rows
            else {}
        )
        matched_judged = (
            match_claim_rows_to_public_inventory(
                structured_judged_rows,
                public_inventory=inventory,
                original_text=raw_text,
                public_text=public_text,
            )
            if structured_judged_rows
            else {}
        )
        support_rows = {**matched_judged, **matched_neg}
        evidence = {
            row.evidence_id: evidence_from_row(row)
            for row in evidence_rows
            if _has_valid_snapshot_artifact(row, run_artifacts, run_id=artifact.run_id)
        }
        abstained_claim_ids = (
            frozenset(
                match_claim_rows_to_public_inventory(
                    abstained_rows,
                    public_inventory=inventory,
                    original_text=raw_text,
                    public_text=public_text,
                )
            )
            if abstained_rows
            else frozenset()
        )
    else:
        use_structured = False
        inventory = build_inventory(
            artifact_id=artifact.artifact_id,
            artifact_kind=artifact.kind,
            source=public_text,
        )
        support_rows = match_claim_rows_to_public_inventory(
            artifact_support_rows,
            public_inventory=inventory,
            original_text=raw_text,
            public_text=public_text,
        )
        evidence = {row.evidence_id: evidence_from_row(row) for row in evidence_rows}
        abstained_claim_ids = frozenset()

    bound_claims, retrieved_ids, paper_map = _extract_structured_claims(
        artifact,
        public_text=public_text,
        support_rows=support_rows if use_structured else None,
        abstained_claim_ids=abstained_claim_ids,
        evidence=evidence,
    )
    return inventory, support_rows, evidence, bound_claims, retrieved_ids, paper_map


def _v2_worker_payload(decoded: Any) -> Mapping[str, Any]:
    parsed = getattr(decoded, "parsed", None)
    report = getattr(decoded, "report", None)
    if not isinstance(parsed, Mapping) or report is None:
        return {}
    if report.worker_id is None:
        return parsed
    worker = parsed.get(report.worker_id)
    return worker if isinstance(worker, Mapping) else {}


def _v2_finding_source_eids(
    finding: Any, evidence: Mapping[str, Evidence]
) -> tuple[str, ...]:
    ordered: dict[str, None] = {}
    for eid in finding.evidence_ids:
        if eid in evidence:
            ordered[eid] = None
    for binding in finding.passage_bindings:
        if binding.evidence_id is not None and binding.evidence_id in evidence:
            ordered[binding.evidence_id] = None
    return tuple(ordered)


def _v2_evidence_grouping(
    worker_payload: Mapping[str, Any],
    *,
    evidence: Mapping[str, Evidence],
    support_rows: Mapping[str, AgentClaimSupport],
) -> tuple[tuple[str, ...], dict[str, str]]:
    source_evidence = worker_payload.get("source_evidence")
    raw_recorded = (
        source_evidence.get("recorded")
        if isinstance(source_evidence, Mapping)
        else None
    )
    recorded_search_ids = (
        frozenset(eid for eid in raw_recorded if isinstance(eid, str) and eid.strip())
        if isinstance(raw_recorded, list)
        else frozenset()
    )
    known_search_ids = recorded_search_ids or frozenset(evidence)
    ft_map: dict[str, str] = {}
    raw_full_text = worker_payload.get("full_text")
    if isinstance(raw_full_text, list):
        for item in raw_full_text:
            if not isinstance(item, Mapping) or item.get("status") != "acquired":
                continue
            search_eid = item.get("search_evidence_id")
            ft_eid = item.get("evidence_id")
            if (
                isinstance(search_eid, str)
                and search_eid in known_search_ids
                and isinstance(ft_eid, str)
                and ft_eid.strip()
                and ft_eid != search_eid
            ):
                ft_map[ft_eid] = search_eid
    recorded_ids = (
        recorded_search_ids | frozenset(ft_map)
        if recorded_search_ids
        else frozenset(evidence)
    )
    retrieved_ids = _distinct_paper_evidence_ids(
        recorded_evidence_ids=recorded_ids,
        ft_map=ft_map,
        evidence=evidence,
        support_rows=support_rows,
    )
    return retrieved_ids, ft_map


def _v2_finding_bound_claims(
    finding: Any,
    *,
    support_rows: Mapping[str, AgentClaimSupport],
    evidence: Mapping[str, Evidence],
) -> list[BoundClaim]:
    source_eids = _v2_finding_source_eids(finding, evidence)
    if not finding.claims:
        return [
            BoundClaim(
                claim_id=finding.finding_id,
                text=finding.text,
                support_status=None,
                explanation=None,
                evidence_ids=(),
                source_evidence_ids=source_eids,
                ungrounded=not finding.evidence_ids,
            )
        ]
    ordered: list[tuple[tuple[int, int], BoundClaim]] = []
    for claim in finding.claims:
        row = support_rows.get(claim.claim_id)
        if row is None or _is_not_attempted_fill_in_row(row):
            status: str | None = None
            explanation: str | None = None
            ev_ids: tuple[str, ...] = ()
        elif _is_judge_abstained_row(row):
            status = "abstained"
            explanation = None
            ev_ids = ()
        else:
            status = row.status
            explanation = row.explanation
            ev_ids = tuple(row.evidence_ids or ())
        ordered.append(
            (
                claim.span,
                BoundClaim(
                    claim_id=claim.claim_id,
                    text=claim.text,
                    support_status=status,
                    explanation=explanation,
                    evidence_ids=ev_ids,
                    source_evidence_ids=source_eids,
                    ungrounded=status is None and not finding.evidence_ids,
                ),
            )
        )
    for exclusion in finding.exclusions:
        if not exclusion.text.strip():
            continue
        ordered.append(
            (
                exclusion.span,
                BoundClaim(
                    claim_id=canonical_span(
                        "char", exclusion.span[0], exclusion.span[1]
                    ),
                    text=exclusion.text,
                    support_status=None,
                    explanation=None,
                    evidence_ids=(),
                    source_evidence_ids=source_eids,
                    ungrounded=not finding.evidence_ids,
                ),
            )
        )
    ordered.sort(key=lambda item: item[0])
    return [bound for _, bound in ordered]


def _v2_bound_claims(
    artifact: Any,
    *,
    report: Any,
    worker_payload: Mapping[str, Any],
    support_rows: Mapping[str, AgentClaimSupport],
    evidence: Mapping[str, Evidence],
) -> tuple[BoundClaim, ...]:
    claims: list[BoundClaim] = []
    for finding in report.findings:
        claims.extend(
            _v2_finding_bound_claims(
                finding,
                support_rows=support_rows,
                evidence=evidence,
            )
        )
    raw_ungrounded = worker_payload.get("ungrounded_findings")
    if isinstance(raw_ungrounded, list):
        for idx, item in enumerate(raw_ungrounded):
            if not isinstance(item, Mapping):
                continue
            raw_text = item.get("finding")
            if isinstance(raw_text, str) and raw_text.strip():
                claims.append(
                    BoundClaim(
                        claim_id=f"{artifact.artifact_id}#ungrounded:{idx}",
                        text=raw_text.strip(),
                        support_status=None,
                        explanation=None,
                        evidence_ids=(),
                        source_evidence_ids=(),
                        ungrounded=True,
                    )
                )
    return tuple(claims)


def _resolve_v2_binding(
    *,
    artifact: Any,
    decoded: Any,
    artifact_support_rows: Sequence[AgentClaimSupport],
    evidence_rows: Sequence[AgentEvidence],
    run_artifacts: Mapping[str, object],
) -> tuple[
    Any,
    dict[str, AgentClaimSupport],
    dict[str, Evidence],
    tuple[BoundClaim, ...],
    tuple[str, ...],
    dict[str, str],
]:
    report = decoded.report
    inventory = report.inventory
    support_rows = match_v2_claim_rows(artifact_support_rows, report=report)
    evidence = {
        row.evidence_id: evidence_from_row(row)
        for row in evidence_rows
        if _has_valid_snapshot_artifact(row, run_artifacts, run_id=artifact.run_id)
    }
    worker_payload = _v2_worker_payload(decoded)
    bound_claims = _v2_bound_claims(
        artifact,
        report=report,
        worker_payload=worker_payload,
        support_rows=support_rows,
        evidence=evidence,
    )
    retrieved_ids, paper_map = _v2_evidence_grouping(
        worker_payload,
        evidence=evidence,
        support_rows=support_rows,
    )
    return inventory, support_rows, evidence, bound_claims, retrieved_ids, paper_map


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
    if artifact is None or artifact.run_id != run_id:
        return None

    snapshot = await RunConfigSnapshotRepository(session).get_by_run(
        run_id, organization_id=organization_id
    )
    decoded = decode_research_report_artifact(
        artifact,
        pinned_versions=snapshot.pinned_versions if snapshot is not None else None,
    )
    if not decoded.is_available:
        return None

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
    run_artifacts = {
        a.artifact_id: a
        for a in await artifacts.list_artifacts_for_run(
            run_id, organization_id=organization_id
        )
    }

    if decoded.status == "v2" and decoded.report is not None:
        (
            inventory,
            support_rows,
            evidence,
            bound_claims,
            retrieved_ids,
            paper_map,
        ) = _resolve_v2_binding(
            artifact=artifact,
            decoded=decoded,
            artifact_support_rows=artifact_support_rows,
            evidence_rows=evidence_rows,
            run_artifacts=run_artifacts,
        )
    elif decoded.raw_text is not None:
        (
            inventory,
            support_rows,
            evidence,
            bound_claims,
            retrieved_ids,
            paper_map,
        ) = _resolve_legacy_binding(
            artifact=artifact,
            raw_text=decoded.raw_text,
            artifact_support_rows=artifact_support_rows,
            evidence_rows=evidence_rows,
            run_artifacts=run_artifacts,
        )
    else:
        return None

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
    for evidence_row in evidence_rows:
        ev_title, ev_doi = _artifact_bibliography(
            evidence_row, run_artifacts, run_id=run_id
        )
        bound_evidence[evidence_row.evidence_id] = BoundEvidence(
            evidence_row.evidence_id,
            evidence_row.content_sha256,
            evidence_row.locator,
            evidence_row.source_uri,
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
