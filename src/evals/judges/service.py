"""Narrow opt-in service connecting ClaimSupportEvaluator to run evidence and persistence."""

from __future__ import annotations

import hashlib
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

from sqlalchemy.ext.asyncio import AsyncSession

from src.api.services.evidence_service import (
    EvidenceNotFoundError,
    RunNotFoundError,
    read_run_evidence_excerpt,
)
from src.api.services.run_read_service import (
    match_claim_rows_to_public_inventory,
    public_report_text,
)
from src.core.claims.materiality import (
    STRUCTURED_FINDINGS_POLICY_ID,
    extract_grounded_findings,
)
from src.core.claims.recording import ClaimSupportRecorder
from src.core.claims.resolution import (
    RESOLVER_EVALUATOR_ID,
    RESOLVER_EVALUATOR_VERSION,
    ClaimSupportResolver,
    ClaimVerdict,
)
from src.core.claims.run_citations import REPORT_KIND
from src.core.contracts import (
    AbsentEvidenceReason,
    ArtifactStatus,
    ClaimSupportStatus,
    ProducerKind,
    PromptBinding,
)
from src.evals.judges.claim_support import (
    EVALUATOR_ID,
    EVALUATOR_VERSION,
    ClaimAbstention,
    ClaimSupportEvaluator,
    EvidenceExcerpt,
)
from src.models.db.claim_support import AgentClaimSupport
from src.repositories.artifact_repository import ArtifactRepository
from src.repositories.claim_support_repository import ClaimSupportRepository
from src.repositories.tenant_scope import (
    get_run_organization_id,
    normalize_organization_id,
)

__all__ = [
    "StructuredClaimSupportRunOutcome",
    "StructuredClaimSupportService",
]

_CONTENT_KEY: Final[str] = "content"


@dataclass(frozen=True, slots=True)
class StructuredClaimSupportRunOutcome:
    run_id: str
    artifact_id: str | None
    judged_count: int
    recorded_count: int
    abstentions: tuple[ClaimAbstention, ...]
    skipped_reason: str | None = None


@dataclass(frozen=True, slots=True)
class _PreparedRun:
    run_id: str
    organization_id: uuid.UUID
    artifact_id: str
    report_sha256: str
    original_text: str
    public_text: str
    excerpts: dict[str, EvidenceExcerpt]


def _is_explicit_negative(row: AgentClaimSupport) -> bool:
    if row.status != ClaimSupportStatus.UNSUPPORTED.value:
        return False
    is_fill_in = (
        row.evaluator_id == RESOLVER_EVALUATOR_ID
        and row.producer_kind == ProducerKind.SYSTEM.value
        and row.absent_evidence_reason == AbsentEvidenceReason.NOT_ATTEMPTED.value
        and not row.evidence_ids
    )
    return not is_fill_in


def _build_abstained_verdicts(
    abstentions: tuple[ClaimAbstention, ...],
    claims_by_id: dict[str, Any],
    covered_ids: set[str],
    evaluated_at: datetime,
) -> tuple[ClaimVerdict, ...]:
    return tuple(
        ClaimVerdict(
            claim_id=item.claim_id,
            status=ClaimSupportStatus.UNSUPPORTED,
            explanation=(
                "judge_abstained" + (f": {item.detail}" if item.detail else "")
            ),
            evaluator_id=RESOLVER_EVALUATOR_ID,
            evaluator_version=RESOLVER_EVALUATOR_VERSION,
            producer_kind=ProducerKind.SYSTEM,
            evaluated_at=evaluated_at,
            prompt_binding=None,
            evidence_ids=(),
            absent_evidence_reason=AbsentEvidenceReason.NOT_ATTEMPTED,
        )
        for item in abstentions
        if item.error_code == "judge_abstained"
        and item.claim_id in claims_by_id
        and item.claim_id not in covered_ids
    )


def _evaluated_evidence_ids(
    *,
    public_text: str,
    inventory: Any,
    persisted_claim_ids: set[str],
    prepared_excerpts: dict[str, EvidenceExcerpt],
    fresh_verdicts: tuple[ClaimVerdict, ...],
) -> set[str]:
    to_check = {eid for v in fresh_verdicts for eid in v.evidence_ids}
    extracted = extract_grounded_findings(public_text)
    if extracted is None:
        return to_check
    claim_id_by_span = {claim.span: claim.claim_id for claim in inventory.claims}
    for finding in extracted.findings:
        if claim_id_by_span.get(finding.span) not in persisted_claim_ids:
            continue
        for eid in finding.evidence_ids or ():
            if eid in prepared_excerpts:
                to_check.add(eid)
    return to_check


def _verdict_from_negative_row(
    row: AgentClaimSupport, *, claim_id: str | None = None
) -> ClaimVerdict:
    binding = (
        PromptBinding(
            prompt_id=row.prompt_id,
            prompt_version=row.prompt_version,
            template_sha256=row.template_sha256,
            rendered_sha256=row.rendered_sha256,
        )
        if (
            row.prompt_id is not None
            and row.prompt_version is not None
            and row.template_sha256 is not None
            and row.rendered_sha256 is not None
        )
        else None
    )
    evaluated_at = (
        row.evaluated_at
        if row.evaluated_at.tzinfo is not None
        else row.evaluated_at.replace(tzinfo=UTC)
    )
    return ClaimVerdict(
        claim_id=claim_id or row.claim_id,
        status=ClaimSupportStatus.UNSUPPORTED,
        explanation=row.explanation,
        evaluator_id=row.evaluator_id,
        evaluator_version=row.evaluator_version,
        producer_kind=ProducerKind(row.producer_kind),
        evaluated_at=evaluated_at,
        prompt_binding=binding,
        evidence_ids=tuple(row.evidence_ids or ()),
        absent_evidence_reason=(
            AbsentEvidenceReason(row.absent_evidence_reason)
            if row.absent_evidence_reason
            else None
        ),
    )


async def _load_verified_report(
    session: AsyncSession,
    *,
    run_id: str,
    organization_id: uuid.UUID,
    artifact_id: str | None,
) -> tuple[str | None, str | None, str | None, str | None]:
    """Return ``(artifact_id, content_sha256, text, skip_reason)``."""
    artifacts = ArtifactRepository(session)
    resolved_id = artifact_id
    if resolved_id is None:
        reports = [
            a
            for a in await artifacts.list_artifacts_for_run(
                run_id, organization_id=organization_id
            )
            if a.kind == REPORT_KIND
        ]
        if not reports:
            return None, None, None, "no_final_report"
        resolved_id = reports[-1].artifact_id

    artifact = await artifacts.get_artifact(
        resolved_id, organization_id=organization_id
    )
    text = (artifact.metadata_ or {}).get(_CONTENT_KEY) if artifact else None
    if (
        artifact is None
        or artifact.run_id != run_id
        or artifact.kind != REPORT_KIND
        or artifact.status == ArtifactStatus.INVALIDATED.value
        or not isinstance(text, str)
        or hashlib.sha256(text.encode("utf-8")).hexdigest() != artifact.content_sha256
    ):
        return resolved_id, None, None, "final_report_unverifiable"
    return resolved_id, artifact.content_sha256, text, None


class StructuredClaimSupportService:
    """Three-phase opt-in claim-support evaluator over run-owned verified evidence."""

    def __init__(
        self,
        *,
        session_factory: Callable[[], Any],
        evaluator: ClaimSupportEvaluator,
        snapshot_root: Path | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._session_factory = session_factory
        self._evaluator = evaluator
        self._snapshot_root = snapshot_root
        self._clock = clock or (lambda: datetime.now(UTC))

    async def _phase1_prepare(
        self,
        *,
        run_id: str,
        organization_id: uuid.UUID,
        artifact_id: str | None,
    ) -> tuple[_PreparedRun | None, str | None, str | None]:
        async with self._session_factory() as session:
            run_org = await get_run_organization_id(session, run_id)
            if run_org is None or run_org != organization_id:
                raise RunNotFoundError("Run not found")

            resolved_id, sha, text, skip_reason = await _load_verified_report(
                session,
                run_id=run_id,
                organization_id=organization_id,
                artifact_id=artifact_id,
            )
            if (
                skip_reason is not None
                or resolved_id is None
                or sha is None
                or text is None
            ):
                return None, resolved_id, skip_reason or "final_report_unverifiable"

            public_text = public_report_text(text)
            extracted = extract_grounded_findings(public_text)
            if extracted is None:
                return None, resolved_id, "unsupported_report_shape"

            referenced = sorted(
                {
                    eid
                    for finding in extracted.findings
                    if finding.evidence_ids
                    for eid in finding.evidence_ids
                    if eid in extracted.recorded_evidence_ids
                }
            )
            excerpts: dict[str, EvidenceExcerpt] = {}
            for eid in referenced:
                try:
                    loaded = await read_run_evidence_excerpt(
                        session,
                        run_id,
                        eid,
                        organization_id=str(organization_id),
                        snapshot_root=self._snapshot_root,
                    )
                except EvidenceNotFoundError:
                    continue
                if loaded.availability == "available" and loaded.excerpt is not None:
                    excerpts[eid] = EvidenceExcerpt(
                        evidence_id=loaded.evidence_id,
                        content_sha256=loaded.content_sha256,
                        locator=loaded.locator,
                        text=loaded.excerpt,
                    )

            return (
                _PreparedRun(
                    run_id=run_id,
                    organization_id=organization_id,
                    artifact_id=resolved_id,
                    report_sha256=sha,
                    original_text=text,
                    public_text=public_text,
                    excerpts=excerpts,
                ),
                resolved_id,
                None,
            )

    async def _revalidate_evidence(
        self,
        session: AsyncSession,
        *,
        run_id: str,
        organization_id: uuid.UUID,
        cited_ids: set[str],
        prepared_excerpts: dict[str, EvidenceExcerpt],
    ) -> bool:
        for eid in sorted(cited_ids):
            expected = prepared_excerpts.get(eid)
            if expected is None:
                return False
            try:
                current = await read_run_evidence_excerpt(
                    session,
                    run_id,
                    eid,
                    organization_id=str(organization_id),
                    snapshot_root=self._snapshot_root,
                )
            except (RunNotFoundError, EvidenceNotFoundError):
                return False
            if (
                current.availability != "available"
                or current.content_sha256 != expected.content_sha256
                or current.locator != expected.locator
                or current.excerpt != expected.text
            ):
                return False
        return True

    async def _phase3_persist(
        self,
        *,
        prepared: _PreparedRun,
        evaluation: Any,
        evaluated_at: datetime,
        pass_key: str,
    ) -> StructuredClaimSupportRunOutcome:
        run_id = prepared.run_id
        organization_id = prepared.organization_id
        async with self._session_factory() as session:
            run_org = await get_run_organization_id(session, run_id)
            if run_org is None or run_org != organization_id:
                raise RunNotFoundError("Run not found")

            _, re_sha, re_text, re_skip = await _load_verified_report(
                session,
                run_id=run_id,
                organization_id=organization_id,
                artifact_id=prepared.artifact_id,
            )
            if (
                re_skip is not None
                or re_sha != prepared.report_sha256
                or re_text != prepared.original_text
            ):
                return StructuredClaimSupportRunOutcome(
                    run_id=run_id,
                    artifact_id=prepared.artifact_id,
                    judged_count=0,
                    recorded_count=0,
                    abstentions=evaluation.abstentions,
                    skipped_reason="report_revalidation_failed",
                )

            claims_by_id = {c.claim_id: c for c in evaluation.inventory.claims}
            claim_repo = ClaimSupportRepository(session)
            latest_rows = await claim_repo.list_claim_supports_for_run(
                run_id, organization_id=organization_id, latest_per_claim=True
            )
            explicit_neg_rows = [
                row
                for row in latest_rows
                if row.artifact_id == prepared.artifact_id
                and _is_explicit_negative(row)
            ]
            explicit_neg_by_id = (
                match_claim_rows_to_public_inventory(
                    explicit_neg_rows,
                    public_inventory=evaluation.inventory,
                    original_text=prepared.original_text,
                    public_text=prepared.public_text,
                )
                if explicit_neg_rows
                else {}
            )

            fresh_verdicts = tuple(
                v for v in evaluation.verdicts if v.claim_id not in explicit_neg_by_id
            )
            covered_ids = {v.claim_id for v in fresh_verdicts} | set(explicit_neg_by_id)
            abstained_verdicts = _build_abstained_verdicts(
                evaluation.abstentions, claims_by_id, covered_ids, evaluated_at
            )
            if not fresh_verdicts and not abstained_verdicts:
                return StructuredClaimSupportRunOutcome(
                    run_id=run_id,
                    artifact_id=prepared.artifact_id,
                    judged_count=0,
                    recorded_count=0,
                    abstentions=evaluation.abstentions,
                )

            persisted_claim_ids = {v.claim_id for v in fresh_verdicts} | {
                v.claim_id for v in abstained_verdicts
            }
            cited_ids = _evaluated_evidence_ids(
                public_text=prepared.public_text,
                inventory=evaluation.inventory,
                persisted_claim_ids=persisted_claim_ids,
                prepared_excerpts=prepared.excerpts,
                fresh_verdicts=fresh_verdicts,
            )
            if not await self._revalidate_evidence(
                session,
                run_id=run_id,
                organization_id=organization_id,
                cited_ids=cited_ids,
                prepared_excerpts=prepared.excerpts,
            ):
                return StructuredClaimSupportRunOutcome(
                    run_id=run_id,
                    artifact_id=prepared.artifact_id,
                    judged_count=0,
                    recorded_count=0,
                    abstentions=evaluation.abstentions,
                    skipped_reason="evidence_revalidation_failed",
                )

            preserved_neg = tuple(
                _verdict_from_negative_row(row, claim_id=pub_id)
                for pub_id, row in explicit_neg_by_id.items()
            )
            seq = 0

            def next_id() -> str:
                nonlocal seq
                seq += 1
                return (
                    f"{prepared.artifact_id}:{EVALUATOR_ID}:"
                    f"{EVALUATOR_VERSION}:{pass_key}:support-{seq}"
                )

            resolution = ClaimSupportResolver(id_factory=next_id).resolve(
                inventory=evaluation.inventory,
                run_id=run_id,
                verdicts=(*fresh_verdicts, *preserved_neg, *abstained_verdicts),
                resolved_at=evaluated_at,
            )
            rows = await ClaimSupportRecorder(claim_repo).record(
                resolution, organization_id=organization_id
            )
            await session.commit()
            return StructuredClaimSupportRunOutcome(
                run_id=run_id,
                artifact_id=prepared.artifact_id,
                judged_count=len(fresh_verdicts),
                recorded_count=len(rows),
                abstentions=evaluation.abstentions,
            )

    async def evaluate_run(
        self,
        run_id: str,
        *,
        organization_id: uuid.UUID | str,
        artifact_id: str | None = None,
        pass_key: str | None = None,
    ) -> StructuredClaimSupportRunOutcome:
        """Run three-phase evaluation without holding DB transactions during judge calls."""
        normalized_org = normalize_organization_id(organization_id)
        prepared, resolved_id, skip_reason = await self._phase1_prepare(
            run_id=run_id,
            organization_id=normalized_org,
            artifact_id=artifact_id,
        )
        if prepared is None:
            return StructuredClaimSupportRunOutcome(
                run_id=run_id,
                artifact_id=resolved_id,
                judged_count=0,
                recorded_count=0,
                abstentions=(),
                skipped_reason=skip_reason,
            )

        evaluated_at = self._clock()
        evaluation = await self._evaluator.evaluate(
            artifact_id=prepared.artifact_id,
            artifact_kind=REPORT_KIND,
            source=prepared.public_text,
            excerpts=prepared.excerpts,
            evaluated_at=evaluated_at,
        )
        if evaluation.inventory.policy_id != STRUCTURED_FINDINGS_POLICY_ID:
            return StructuredClaimSupportRunOutcome(
                run_id=run_id,
                artifact_id=prepared.artifact_id,
                judged_count=0,
                recorded_count=0,
                abstentions=evaluation.abstentions,
                skipped_reason="unsupported_report_shape",
            )
        has_explicit_abstention = any(
            item.error_code == "judge_abstained" for item in evaluation.abstentions
        )
        if not evaluation.verdicts and not has_explicit_abstention:
            return StructuredClaimSupportRunOutcome(
                run_id=run_id,
                artifact_id=prepared.artifact_id,
                judged_count=0,
                recorded_count=0,
                abstentions=evaluation.abstentions,
            )

        return await self._phase3_persist(
            prepared=prepared,
            evaluation=evaluation,
            evaluated_at=evaluated_at,
            pass_key=pass_key or uuid.uuid4().hex[:12],
        )
