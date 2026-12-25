"""Start, read, download and delete revision passes over a caller's finished critique.

A request body carries consent fields only, so the 422 handler's echo of the input
cannot repeat a manuscript. Every read is owner-scoped and a miss is always 404,
nested parents first. Downloads are plain text with a server-chosen filename.
"""

import asyncio
import uuid
from collections.abc import Callable
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Query, Request, Response, status
from pydantic import BaseModel, Field, StrictBool
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from src.agents.critique.model import GeminiReviewModel, ReviewModel
from src.api.routes.critiques import (
    NO_STORE,
    _cipher,
    _completed_check,
    _error,
    _missing,
    _owned_document,
    _queue_slot,
    _terms_verified,
    get_job_session_factory,
)
from src.core.config import settings
from src.middleware.tenant_context import (
    TenantContext,
    get_tenant_context,
    owner_ids,
)
from src.models.db.document_revision import DOCUMENT_REVISIONS
from src.models.db.job_constants import ACTIVE_STATUSES
from src.models.db.session import SessionDep
from src.repositories.critique_repository import CritiqueRepository, active_model_jobs
from src.repositories.model_call_reservation_repository import (
    ModelCallReservationRepository,
)
from src.repositories.revision_repository import (
    ItemView,
    RevisionRepository,
    RevisionView,
)
from src.repositories.uploaded_document_repository import UploadedDocumentRepository
from src.services import critique_service
from src.services import revision_service as service
from src.services.document_fence import is_fence_intact
from src.services.document_jobs import (
    MODEL_ADMIT_LOCK,
    MODEL_JOB_KINDS,
    QuotaExceeded,
    admit,
    cancel_all,
)
from src.services.revision.core import Outcome, Reason, RevisionItem, RevisionResult
from src.services.revision.guards import Edit
from src.services.revision.render import render_revised, render_tracked

router = APIRouter(tags=["revisions"])

ModelsFactory = Callable[[], tuple[ReviewModel, ReviewModel]]
MAX_LIST = 20


class RevisionConsent(BaseModel):
    model_id: str = Field(max_length=100)
    hosts: list[Annotated[str, Field(max_length=253)]] = Field(max_length=5)
    consent_text_version: str = Field(max_length=50)
    includes_similarity_check: StrictBool
    acknowledged: StrictBool


class RevisionRequest(BaseModel):
    consent: RevisionConsent
    similarity_check_id: uuid.UUID | None = None


class RevisionAccepted(BaseModel):
    id: uuid.UUID
    status: str


class ItemOut(BaseModel):
    finding_id: uuid.UUID | None
    similarity_match_id: uuid.UUID | None
    outcome: str
    reason: str | None
    raw_start: int = Field(
        description=(
            "Offset into the document text. For an accepted item this starts the "
            "sentence window the replacement stands in for; for any other item it "
            "starts the finding's quote."
        )
    )
    raw_end: int = Field(description="End of the span that raw_start begins.")
    replacement: str | None = Field(
        description=(
            "The proposed text, present only for accepted items. Untrusted: render it "
            "as plain text."
        )
    )
    note: str | None

    @classmethod
    def of(cls, item: ItemView) -> "ItemOut":
        return cls(
            finding_id=item.finding_id,
            similarity_match_id=item.similarity_match_id,
            outcome=item.outcome,
            reason=item.reason,
            raw_start=item.raw_start,
            raw_end=item.raw_end,
            replacement=item.replacement if item.outcome == "accepted" else None,
            note=item.note,
        )


class RevisionSummaryOut(BaseModel):
    id: uuid.UUID
    critique_id: uuid.UUID
    status: str
    status_reason: str | None
    model_id: str
    temperature: float
    counts: dict[str, Any]
    similarity_check_id: uuid.UUID | None
    created_at: str
    started_at: str | None
    completed_at: str | None

    @classmethod
    def summary_of(cls, view: RevisionView) -> dict[str, Any]:
        return {
            "id": view.id,
            "critique_id": view.critique_id,
            "status": view.status,
            "status_reason": view.status_reason,
            "model_id": view.model_id,
            "temperature": view.temperature,
            "counts": view.counts,
            "similarity_check_id": view.similarity_check_id,
            "created_at": view.created_at.isoformat(),
            "started_at": view.started_at.isoformat() if view.started_at else None,
            "completed_at": view.completed_at.isoformat()
            if view.completed_at
            else None,
        }

    @classmethod
    def of(cls, view: RevisionView) -> "RevisionSummaryOut":
        return cls(**cls.summary_of(view))


class RevisionOut(RevisionSummaryOut):
    items: list[ItemOut]

    @classmethod
    def of(cls, view: RevisionView) -> "RevisionOut":  # type: ignore[override]
        return cls(**cls.summary_of(view), items=[ItemOut.of(i) for i in view.items])


def get_revision_models() -> ModelsFactory:
    """A factory, so the checks that must precede provider setup run first."""

    def build() -> tuple[ReviewModel, ReviewModel]:
        return service.build_review_model(), service.build_review_model()

    return build


async def _enabled(
    response: Response, _: TenantContext = Depends(get_tenant_context)
) -> None:
    """Runs after authentication and before the body is parsed, so a dark feature is a 404."""
    if not settings.DOCUMENT_REVISION_ENABLED:
        raise _missing()
    response.headers["Cache-Control"] = NO_STORE


def _repository(session: AsyncSession) -> RevisionRepository:
    return RevisionRepository(session, _cipher())


async def _owned_revision(
    revision_id: uuid.UUID, session: AsyncSession, tenant: TenantContext
) -> RevisionView:
    ids = owner_ids(tenant)
    view = await _repository(session).get(
        revision_id, organization_id=ids.organization_id, user_id=ids.user_id
    )
    if view is None:
        raise _missing()
    # A revision is readable only while its document is: an expired one reads as missing.
    await _owned_document(session, view.document_id, ids)
    return view


def _require_consent(consent: RevisionConsent, *, includes_check: bool) -> None:
    """The consent must echo what the server will do; the 409 says what that is."""
    if (
        consent.model_id != critique_service.CRITIQUE_MODEL_ID
        or consent.hosts != critique_service.PROVIDER_HOSTS
        or consent.consent_text_version != service.REVISION_CONSENT.version
        or consent.includes_similarity_check != includes_check
    ):
        raise _error(
            status.HTTP_409_CONFLICT,
            "consent_mismatch",
            {
                "model_id": critique_service.CRITIQUE_MODEL_ID,
                "hosts": critique_service.PROVIDER_HOSTS,
                "consent_text_versions": [service.REVISION_CONSENT.version],
                "includes_similarity_check": includes_check,
            },
        )
    if not consent.acknowledged:
        raise _error(status.HTTP_422_UNPROCESSABLE_CONTENT, "consent_not_acknowledged")


@router.post(
    "/critiques/{critique_id}/revisions",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=RevisionAccepted,
    dependencies=[Depends(_enabled)],
)
async def start_revision(
    critique_id: uuid.UUID,
    body: RevisionRequest,
    request: Request,
    session: AsyncSession = SessionDep,
    tenant: TenantContext = Depends(get_tenant_context),
    models_factory: ModelsFactory = Depends(get_revision_models),
    session_factory: Callable[[], AsyncSession] = Depends(get_job_session_factory),
) -> RevisionAccepted:
    ids = owner_ids(tenant)
    if not _terms_verified():
        raise _error(status.HTTP_409_CONFLICT, "provider_terms_unverified")
    if not settings.GEMINI_API_KEY:
        raise _error(status.HTTP_503_SERVICE_UNAVAILABLE, "provider_not_configured")
    critique = await CritiqueRepository(session, _cipher()).get(
        critique_id, organization_id=ids.organization_id, user_id=ids.user_id
    )
    if critique is None:
        raise _missing()
    document = await _owned_document(session, critique.document_id, ids)
    if critique.status not in ("succeeded", "partial"):
        raise _error(status.HTTP_409_CONFLICT, "critique_not_finished")
    check = await _completed_check(session, body.similarity_check_id, document, ids)
    _require_consent(body.consent, includes_check=check is not None)

    repository = _repository(session)
    n_findings = await repository.count_findings(
        critique_id, organization_id=ids.organization_id, user_id=ids.user_id
    )
    if n_findings == 0:
        raise _error(status.HTTP_409_CONFLICT, "no_findings_to_revise")

    state = request.app.state
    with _queue_slot(state):
        # Built before anything is reserved, so a setup failure leaves no row and no spent quota.
        model, verifier = models_factory()
        for candidate in (model, verifier):
            if (
                isinstance(candidate, GeminiReviewModel)
                and candidate.model_id != body.consent.model_id
            ):
                raise _error(
                    status.HTTP_503_SERVICE_UNAVAILABLE, "provider_model_mismatch"
                )
        units = service.reserved_units(n_findings)
        try:
            ledger_id = await admit(
                session,
                kind="revision",
                organization_id=ids.organization_id,
                user_id=ids.user_id,
                units=units,
                limits=service.REVISION_LIMITS,
                count_active=active_model_jobs,
                lock=MODEL_ADMIT_LOCK,
                budget_kinds=MODEL_JOB_KINDS,
            )
        except QuotaExceeded as exc:
            raise _error(status.HTTP_429_TOO_MANY_REQUESTS, exc.code) from None
        check_id = check.id if check else None
        try:
            row = await repository.create(
                critique_id=critique_id,
                organization_id=ids.organization_id,
                user_id=ids.user_id,
                model_id=critique_service.CRITIQUE_MODEL_ID,
                temperature=critique_service.CRITIQUE_TEMPERATURE,
                consent_text_version=service.REVISION_CONSENT.version,
                consent_text_sha256=service.REVISION_CONSENT.sha256,
                reserved_units=units,
                captured_deletion_generation=document.deletion_generation,
                ledger_id=ledger_id,
                similarity_check_id=check_id,
            )
        except IntegrityError:
            # The critique or the check was deleted after validation; the ledger row
            # rolls back with this request, so nothing is reserved.
            raise _missing() from None
        revision_id, created_at = row.id, row.created_at
        journal = ModelCallReservationRepository(
            session_factory,
            organization_id=ids.organization_id,
            owner=critique_service.make_document_job_owner(
                "revision",
                revision_id,
                reserved_units=row.reserved_units,
                model_id=row.model_id,
            ),
        )
        if isinstance(model, GeminiReviewModel) or isinstance(
            verifier, GeminiReviewModel
        ):
            max_output_tokens = max(
                m.max_output_tokens
                for m in (model, verifier)
                if isinstance(m, GeminiReviewModel)
            )
            govern = critique_service.make_document_job_governor(
                journal=journal,
                model_id=row.model_id,
                max_output_tokens=max_output_tokens,
                fence_check=lambda: is_fence_intact(
                    session_factory,
                    document_id=critique.document_id,
                    organization_id=ids.organization_id,
                    user_id=ids.user_id,
                    table=DOCUMENT_REVISIONS,
                    job_id=revision_id,
                ),
            )
            if isinstance(model, GeminiReviewModel):
                model = model.governed(govern)
            if isinstance(verifier, GeminiReviewModel):
                verifier = verifier.governed(govern)

        def schedule() -> None:
            task = asyncio.create_task(
                service.run_revision(
                    session_factory=session_factory,
                    semaphore=state.revision_semaphore,
                    revision_id=revision_id,
                    critique_id=critique_id,
                    document_id=critique.document_id,
                    organization_id=ids.organization_id,
                    user_id=ids.user_id,
                    created_at=created_at,
                    model=model,
                    verifier=verifier,
                    similarity_check_id=check_id,
                    journal=journal,
                ),
                name=f"revision:{critique_id}:{revision_id}",
            )
            state.document_jobs.add(task)
            task.add_done_callback(state.document_jobs.discard)

        # The task must find the committed row, so it is scheduled when the commit finishes;
        # a callback on the shielded commit, so a disconnecting client cannot strand a row.
        commit = asyncio.ensure_future(session.commit())
        commit.add_done_callback(
            lambda done: None if done.cancelled() or done.exception() else schedule()
        )
        await asyncio.shield(commit)
    return RevisionAccepted(id=revision_id, status="queued")


@router.get(
    "/critiques/{critique_id}/revisions",
    response_model=list[RevisionSummaryOut],
    dependencies=[Depends(_enabled)],
)
async def list_revisions(
    critique_id: uuid.UUID,
    limit: Annotated[int, Query(ge=1, le=MAX_LIST)] = MAX_LIST,
    session: AsyncSession = SessionDep,
    tenant: TenantContext = Depends(get_tenant_context),
) -> list[RevisionSummaryOut]:
    ids = owner_ids(tenant)
    critique = await CritiqueRepository(session, _cipher()).get(
        critique_id, organization_id=ids.organization_id, user_id=ids.user_id
    )
    if critique is None:
        raise _missing()
    await _owned_document(session, critique.document_id, ids)
    rows = await _repository(session).list_for_critique(
        critique_id,
        organization_id=ids.organization_id,
        user_id=ids.user_id,
        limit=limit,
    )
    return [RevisionSummaryOut.of(v) for v in rows]


@router.get(
    "/revisions/{revision_id}",
    response_model=RevisionOut,
    dependencies=[Depends(_enabled)],
)
async def get_revision(
    revision_id: uuid.UUID,
    session: AsyncSession = SessionDep,
    tenant: TenantContext = Depends(get_tenant_context),
) -> RevisionOut:
    return RevisionOut.of(await _owned_revision(revision_id, session, tenant))


def _as_result(view: RevisionView) -> RevisionResult:
    """Rebuild the pass's result from stored items, for rendering."""
    items, edits = [], []
    for item in view.items:
        items.append(
            RevisionItem(
                index=item.position,
                finding_id=str(item.finding_id or item.similarity_match_id),
                outcome=Outcome(item.outcome),
                reason=Reason(item.reason) if item.reason else None,
                note=item.note or "",
                start=item.raw_start,
                end=item.raw_end,
            )
        )
        if item.outcome == "accepted" and item.replacement is not None:
            edits.append(
                Edit(item.position, item.raw_start, item.raw_end, item.replacement)
            )
    return RevisionResult(tuple(items), tuple(edits), view.status == "partial")


async def _download(
    revision_id: uuid.UUID,
    session: AsyncSession,
    tenant: TenantContext,
    suffix: str,
    render: Callable[[str, RevisionResult], str],
) -> Response:
    view = await _owned_revision(revision_id, session, tenant)
    if view.status in ACTIVE_STATUSES:
        raise _error(status.HTTP_409_CONFLICT, "not_finished")
    if view.status == "failed":
        # No item was stored, so the "revised" text would be the original, unchanged.
        raise _error(status.HTTP_409_CONFLICT, "no_result")
    if suffix == "revised" and not any(i.outcome == "accepted" for i in view.items):
        # Nothing was changed, so this would be the original again, served as a result.
        raise _error(status.HTTP_409_CONFLICT, "no_changes")
    ids = owner_ids(tenant)
    document = await UploadedDocumentRepository(session, _cipher()).get_text(
        view.document_id, organization_id=ids.organization_id, user_id=ids.user_id
    )
    if document is None:
        raise _missing()
    body = await asyncio.to_thread(render, document.text, _as_result(view))
    return Response(
        body,
        media_type="text/plain; charset=utf-8",
        headers={
            "Content-Disposition": (
                f'attachment; filename="revision-{revision_id}-{suffix}.txt"'
            ),
            "Cache-Control": NO_STORE,
            "X-Content-Type-Options": "nosniff",
        },
    )


@router.get("/revisions/{revision_id}/tracked", dependencies=[Depends(_enabled)])
async def get_tracked(
    revision_id: uuid.UUID,
    session: AsyncSession = SessionDep,
    tenant: TenantContext = Depends(get_tenant_context),
) -> Response:
    return await _download(revision_id, session, tenant, "tracked", render_tracked)


@router.get("/revisions/{revision_id}/revised", dependencies=[Depends(_enabled)])
async def get_revised(
    revision_id: uuid.UUID,
    session: AsyncSession = SessionDep,
    tenant: TenantContext = Depends(get_tenant_context),
) -> Response:
    return await _download(revision_id, session, tenant, "revised", render_revised)


@router.delete(
    "/revisions/{revision_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(_enabled)],
)
async def delete_revision(
    revision_id: uuid.UUID,
    request: Request,
    session: AsyncSession = SessionDep,
    tenant: TenantContext = Depends(get_tenant_context),
) -> Response:
    ids = owner_ids(tenant)
    if not await _repository(session).delete(
        revision_id, organization_id=ids.organization_id, user_id=ids.user_id
    ):
        raise _missing()
    await session.commit()
    # Stop the model calls too; the quota stays spent.
    running = {
        task
        for task in request.app.state.document_jobs
        if task.get_name().endswith(f":{revision_id}")
        and task.get_name().startswith("revision:")
    }
    await cancel_all(running)
    return Response(
        status_code=status.HTTP_204_NO_CONTENT, headers={"Cache-Control": NO_STORE}
    )
