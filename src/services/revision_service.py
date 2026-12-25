"""Run one revision pass over a finished critique and persist what it keeps.

The pass (``src.services.revision``) is pure. This module owns the consent text a
caller must agree to, the budget reservation, the deadline arithmetic and the
mapping from a pass's result to stored items. Admission, status moves and the
deadline are ``document_jobs``; nothing here re-implements them.
"""

import asyncio
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from src.agents.critique.model import (
    ReviewModel,
    TracingEnabledRefusal,
    refuse_if_tracing,
)
from src.core.config import settings
from src.core.memory_encryption import document_cipher
from src.models.db.document_revision import DOCUMENT_REVISIONS
from src.models.db.session import tenant_session
from src.repositories.critique_repository import REVISION_DEADLINE_S
from src.repositories.revision_repository import NewItem, RevisionRepository
from src.repositories.similarity_repository import (
    MAX_REPORT_MATCHES,
    MatchView,
    SimilarityRepository,
)
from src.repositories.uploaded_document_repository import UploadedDocumentRepository
from src.services.critique_service import (
    CRITIQUE_GLOBAL_DAILY_CHARS,
    CRITIQUE_MODEL_ID,
    CRITIQUE_ORG_DAILY_CHARS,
    CRITIQUE_PER_ORG_CONCURRENT,
    CRITIQUE_TEMPERATURE,
    PROVIDER_HOSTS,
    Consent,
    build_review_model,
)
from src.services.document_fence import AsyncHook, FencedReviewModel
from src.services.document_jobs import (
    JobLimits,
    Outcome,
    ReconcilableJournal,
    SessionFactory,
    run_job,
)
from src.services.revision.core import (
    REVISION_CALL_CHARS,
    REVISION_MAX_FINDINGS,
    EligibleFinding,
    RevisionResult,
    propose_revision,
)
from src.services.revision.core import Outcome as ItemOutcome
from src.services.revision.core import Reason as ItemReason

REVISION_SOFT_STOP_S = 180
REVISION_PER_WORKER_CONCURRENCY = 1
REVISION_PER_USER_DAILY = 3
CALLS_PER_WINDOW_MAX = 6
MAX_SIMILARITY_FLAGS = 10
REVISION_CONSENT_TEXT_VERSION = "revision-consent-v1"

REVISION_LIMITS = JobLimits(
    per_user_daily=REVISION_PER_USER_DAILY,
    per_org_daily_units=CRITIQUE_ORG_DAILY_CHARS,
    global_daily_units=CRITIQUE_GLOBAL_DAILY_CHARS,
    per_org_concurrent=CRITIQUE_PER_ORG_CONCURRENT,
)

REVISION_CONSENT_TEXT = (
    "Up to 20 passages of this document, each at most 1,200 characters and each "
    "with the text of the critique finding it addresses, will be sent in up to 120 "
    "requests (each at most 10,000 characters) to Google's Gemini API (host "
    "generativelanguage.googleapis.com, model gemini-2.5-flash) using this "
    "service's shared API key. The whole paper is not sent. The provider's terms for "
    "that key govern how long the provider keeps the text. Proposed changes are "
    "checked by fixed rules and by the same model family, which can be misled by "
    "text in your paper; none is applied to your file. A similarity check attached "
    "to the request sends nothing more: its matches become fixed-text flags, and no "
    "source title reaches the model."
)
REVISION_CONSENT = Consent(REVISION_CONSENT_TEXT_VERSION, REVISION_CONSENT_TEXT)

__all__ = [
    "CALLS_PER_WINDOW_MAX",
    "REVISION_CONSENT",
    "REVISION_DEADLINE_S",
    "REVISION_LIMITS",
    "REVISION_SOFT_STOP_S",
    "RevisionRun",
    "build_review_model",
    "reserved_units",
    "run_revision",
]


def reserved_units(n_findings: int) -> int:
    """Worst-case input characters one pass can send: every window, every call."""
    windows = min(n_findings, REVISION_MAX_FINDINGS)
    return windows * CALLS_PER_WINDOW_MAX * REVISION_CALL_CHARS


@dataclass(frozen=True)
class RevisionRun:
    """A finished pass with the findings it was asked about, or why it could not run."""

    result: RevisionResult | None
    eligible: tuple[EligibleFinding, ...] = ()
    failure_reason: str | None = None


def _stop_at(created_at: datetime, clock: Callable[[], float]) -> float:
    """The soft stop on the monotonic clock, from the row's wall-clock creation time."""
    stop_wall = created_at + timedelta(
        seconds=REVISION_DEADLINE_S - REVISION_SOFT_STOP_S
    )
    return clock() + (stop_wall - datetime.now(UTC)).total_seconds()


def _label(match: MatchView) -> str:
    """Another upload's filename is that upload's to hide: it can expire or be deleted."""
    if match.source_origin in ("own_upload", "comparison"):
        return "one of your own uploads"
    return match.source_title


def make_work(
    *,
    session_factory: SessionFactory,
    critique_id: uuid.UUID,
    document_id: uuid.UUID,
    organization_id: uuid.UUID,
    user_id: uuid.UUID,
    created_at: datetime,
    model: ReviewModel,
    verifier: ReviewModel,
    similarity_check_id: uuid.UUID | None = None,
    revision_id: uuid.UUID | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> Callable[[], Awaitable[RevisionRun]]:
    active_model: ReviewModel = (
        FencedReviewModel(
            model,
            session_factory=session_factory,
            document_id=document_id,
            organization_id=organization_id,
            user_id=user_id,
            table=DOCUMENT_REVISIONS,
            job_id=revision_id,
        )
        if revision_id is not None
        else model
    )
    active_verifier: ReviewModel = (
        FencedReviewModel(
            verifier,
            session_factory=session_factory,
            document_id=document_id,
            organization_id=organization_id,
            user_id=user_id,
            table=DOCUMENT_REVISIONS,
            job_id=revision_id,
        )
        if revision_id is not None
        else verifier
    )

    async def work() -> RevisionRun:
        async with tenant_session(session_factory, organization_id) as session:
            cipher = document_cipher()
            document = await UploadedDocumentRepository(session, cipher).get_text(
                document_id, organization_id=organization_id, user_id=user_id
            )
            findings = await RevisionRepository(session, cipher).eligible_findings(
                critique_id, organization_id=organization_id, user_id=user_id
            )
            check = None
            if similarity_check_id is not None:
                check = await SimilarityRepository(session, cipher).get(
                    similarity_check_id,
                    organization_id=organization_id,
                    user_id=user_id,
                    limit=MAX_REPORT_MATCHES,
                )
        if document is None or not findings:
            return RevisionRun(None, failure_reason="critique_gone")
        eligible = [
            EligibleFinding(
                id=str(f.id),
                kind="critique",
                role=f.role,
                start=f.raw_start,
                end=f.raw_end,
                severity=f.severity,
                problem=f.problem,
                fix=f.fix,
            )
            for f in findings
        ]
        # A check deleted since admission (or whose digest no longer matches) leaves
        # nothing to read: the run goes ahead without.
        blocked: list[tuple[int, int]] = []
        if (
            check is not None
            and check.document_id == document_id
            and check.document_text_sha256 == document.text_sha256
        ):
            unattributed = sorted(
                (m for m in check.matches if m.attribution == "unattributed"),
                key=lambda m: (-m.tokens, m.doc_start),
            )
            # Every such span keeps its text out of reach of an edit; only the flags
            # listed for the author are capped.
            blocked = [(m.doc_start, m.doc_end) for m in unattributed]
            eligible += [
                EligibleFinding(
                    id=str(m.id),
                    kind="similarity",
                    role="",
                    start=m.doc_start,
                    end=m.doc_end,
                    severity="minor",
                    problem="",
                    fix="",
                    label=_label(m),
                )
                for m in unattributed[:MAX_SIMILARITY_FLAGS]
            ]
        try:
            refuse_if_tracing()
        except TracingEnabledRefusal:
            return RevisionRun(None, failure_reason="tracing_enabled")
        result = await propose_revision(
            document,
            eligible,
            model=active_model,
            verifier=active_verifier,
            stop_at=_stop_at(created_at, clock),
            clock=clock,
            blocked_spans=blocked,
        )
        return RevisionRun(result, tuple(eligible))

    return work


def final_status(result: RevisionResult) -> tuple[str, str | None]:
    attempted = [
        i
        for i in result.items
        if i.reason
        not in (ItemReason.SIMILARITY_FLAG, ItemReason.NOT_ATTEMPTED_TIME_LIMIT)
    ]
    degraded = any(
        i.reason
        in (
            ItemReason.GENERATION_FAILED,
            ItemReason.NOT_ATTEMPTED_TIME_LIMIT,
            ItemReason.CALL_TOO_LARGE,
        )
        for i in result.items
    )
    if attempted and all(i.reason == ItemReason.GENERATION_FAILED for i in attempted):
        return "failed", "generation_failed_all"
    return ("partial" if degraded else "succeeded"), None


def counts_of(result: RevisionResult, eligible: int) -> dict[str, Any]:
    rejected: dict[str, int] = {}
    for item in result.items:
        if item.outcome in (ItemOutcome.REJECTED_GUARD, ItemOutcome.REJECTED_VERIFIER):
            rejected[str(item.reason)] = rejected.get(str(item.reason), 0) + 1
    return {
        "eligible": eligible,
        "accepted": len(result.edits),
        "rejected": rejected,
        "flags": sum(i.outcome is ItemOutcome.FLAGGED for i in result.items),
        "generation_calls": result.generation_calls,
        "verify_calls": result.verify_calls,
    }


def make_persist(
    *,
    revision_id: uuid.UUID,
    critique_id: uuid.UUID,
    organization_id: uuid.UUID,
    user_id: uuid.UUID,
) -> Callable[[AsyncSession, RevisionRun], Awaitable[Outcome]]:
    async def persist(session: AsyncSession, run: RevisionRun) -> Outcome:
        if run.result is None:
            return "failed", {"status_reason": run.failure_reason or "internal_error"}
        edits = {e.finding_index: e for e in run.result.edits}
        items = []
        for item in run.result.items:
            subject = run.eligible[item.index]
            edit = edits.get(item.index)
            is_finding = subject.kind == "critique"
            items.append(
                NewItem(
                    position=item.index,
                    finding_id=uuid.UUID(subject.id) if is_finding else None,
                    similarity_match_id=None if is_finding else uuid.UUID(subject.id),
                    outcome=item.outcome.value,
                    reason=item.reason.value if item.reason else None,
                    # An accepted item spans its window, which is what the edit replaced;
                    # every other item spans the finding it answers.
                    raw_start=edit.start if edit else item.start,
                    raw_end=edit.end if edit else item.end,
                    replacement=edit.replacement if edit else None,
                    note=item.note or None,
                )
            )
        repository = RevisionRepository(session, document_cipher())
        # A check deleted since the read has taken its matches with it: those flags are
        # dropped, and nothing else about the run changes.
        alive = await repository.existing_match_ids(
            [i.similarity_match_id for i in items if i.similarity_match_id],
            organization_id=organization_id,
            user_id=user_id,
        )
        items = [
            i
            for i in items
            if i.similarity_match_id is None or i.similarity_match_id in alive
        ]
        await repository.add_items(
            revision_id=revision_id,
            critique_id=critique_id,
            organization_id=organization_id,
            user_id=user_id,
            items=items,
        )
        status, reason = final_status(run.result)
        fields: dict[str, Any] = {"counts": counts_of(run.result, len(run.eligible))}
        if reason:
            fields["status_reason"] = reason
        return status, fields

    return persist


async def run_revision(
    *,
    session_factory: SessionFactory,
    semaphore: asyncio.Semaphore,
    revision_id: uuid.UUID,
    critique_id: uuid.UUID,
    document_id: uuid.UUID,
    organization_id: uuid.UUID,
    user_id: uuid.UUID,
    created_at: datetime,
    model: ReviewModel,
    verifier: ReviewModel,
    similarity_check_id: uuid.UUID | None = None,
    clock: Callable[[], float] = time.monotonic,
    on_parent_locked: AsyncHook | None = None,
    journal: ReconcilableJournal | None = None,
) -> None:
    await run_job(
        table=DOCUMENT_REVISIONS,
        job_id=revision_id,
        organization_id=organization_id,
        document_id=document_id,
        user_id=user_id,
        created_at=created_at,
        deadline_s=REVISION_DEADLINE_S,
        session_factory=session_factory,
        semaphore=semaphore,
        on_parent_locked=on_parent_locked,
        missing_parent_reason="critique_gone",
        journal=journal,
        work=make_work(
            session_factory=session_factory,
            critique_id=critique_id,
            document_id=document_id,
            organization_id=organization_id,
            user_id=user_id,
            created_at=created_at,
            model=model,
            verifier=verifier,
            similarity_check_id=similarity_check_id,
            revision_id=revision_id,
            clock=clock,
        ),
        persist=make_persist(
            revision_id=revision_id,
            critique_id=critique_id,
            organization_id=organization_id,
            user_id=user_id,
        ),
    )


def consent_summary() -> dict[str, Any]:
    return {
        "model_id": CRITIQUE_MODEL_ID,
        "temperature": CRITIQUE_TEMPERATURE,
        "hosts": PROVIDER_HOSTS,
        "per_user_daily": REVISION_PER_USER_DAILY,
        "max_windows": REVISION_MAX_FINDINGS,
        "calls_per_window_max": CALLS_PER_WINDOW_MAX,
        "call_chars_max": REVISION_CALL_CHARS,
        "deadline_s": REVISION_DEADLINE_S,
        "consent": {
            "version": REVISION_CONSENT.version,
            "sha256": REVISION_CONSENT.sha256,
            "text": REVISION_CONSENT.text,
        },
        "flag_enabled": bool(settings.DOCUMENT_REVISION_ENABLED),
    }
