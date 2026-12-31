"""HTTP surface for durable runs: launch, cancellation, and tenant-scoped reads.

Mounted next to ``run_stream`` (``/runs/{id}/events``, the live SSE feed);
``event-history`` is the same durable events as paginated JSON.
"""

import uuid
from collections.abc import Awaitable, Callable
from typing import Annotated, Any, TypeVar
from uuid import UUID

from fastapi import (
    APIRouter,
    Depends,
    Header,
    HTTPException,
    Query,
    Request,
    Response,
    status,
)
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.ext.asyncio import AsyncSession
from structlog import get_logger

from src.api.services.direct_execution_service import (
    DirectExecutionService,
    get_application_direct_execution_service,
)
from src.api.services.launch_errors import raise_launch_http_error, refuse_dry_run
from src.api.services.run_read_service import (
    MAX_PAGE,
    ArtifactView,
    Collection,
    EvaluationCollection,
    EventPage,
    InvalidCursorError,
    RunDetail,
    RunNotFoundError,
    RunPage,
    RunReadService,
    TaskView,
)
from src.api.services.workflow_launch_service import (
    BudgetHint,
    WorkflowIdempotencyConflictError,
    WorkflowLaunchRequest,
    WorkflowLaunchService,
    get_application_workflow_launch_service,
)
from src.core.claims.run_provenance import ProvenanceTooLargeError
from src.core.contracts.states import RunStatus
from src.middleware.tenant_context import TenantContext, get_tenant_context
from src.models.db.session import (
    SessionDep,
    begin_repeatable_read_tenant_transaction,
)
from src.models.research_project import ResearchProject, ResearchQuery
from src.repositories.research_repository import ResearchRepository

logger = get_logger()
router = APIRouter(prefix="/runs")

_T = TypeVar("_T")
Limit = Annotated[int | None, Query(ge=1, le=MAX_PAGE)]
_IDEMPOTENCY_KEY_HEADER = Header(default=None, alias="Idempotency-Key")


class CreateRunRequest(BaseModel):
    """Neutral run launch payload; forged identity or authority fields are rejected."""

    model_config = ConfigDict(extra="forbid")

    workflow_id: str = Field(..., min_length=1, max_length=255)
    workflow_version: str | None = Field(default=None, min_length=1, max_length=100)
    objective: str = Field(..., min_length=1, max_length=10_000)
    inputs: dict[str, object] = Field(default_factory=dict)
    dry_run: bool = False
    mode: str | None = None
    budget: BudgetHint | None = None
    provider_policy_id: str | None = None
    parent_run_id: str | None = None
    project_id: UUID | None = None


class RunLaunchResponse(RunDetail):
    """Persisted run projection returned by ``POST /api/v1/runs``."""

    replayed: bool
    correlation_id: str
    catalog_hash: str


def _correlation_id(request: Request) -> str:
    for header in ("X-Correlation-ID", "X-Request-ID"):
        raw = request.headers.get(header)
        if raw and raw.strip() and len(raw.strip()) <= 128:
            return raw.strip()
    return str(uuid.uuid4())


def _service(
    tenant_context: TenantContext = Depends(get_tenant_context),
    session: AsyncSession = SessionDep,
) -> RunReadService:
    return RunReadService(session, tenant_context.organization_id)


async def _provenance_service(
    tenant_context: Annotated[TenantContext, Depends(get_tenant_context)],
    session: AsyncSession = SessionDep,
) -> RunReadService:
    opened_snapshot = await begin_repeatable_read_tenant_transaction(
        session, tenant_context.organization_id
    )
    return RunReadService(
        session,
        tenant_context.organization_id,
        release_provenance_snapshot=opened_snapshot,
    )


async def _read(
    call: Callable[[], Awaitable[_T]],
    *,
    headers: dict[str, str] | None = None,
) -> _T:
    try:
        return await call()
    except RunNotFoundError as error:
        raise HTTPException(
            status.HTTP_404_NOT_FOUND, "Run not found", headers=headers
        ) from error
    except InvalidCursorError as error:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST, "Invalid cursor", headers=headers
        ) from error


async def _release_read_transaction(session: AsyncSession) -> None:
    """End an open read-only request transaction so its pooled connection is freed before launch."""
    if not isinstance(session, AsyncSession):
        return
    if not session.in_transaction() or session.in_nested_transaction():
        return
    if session.new or session.dirty or session.deleted:
        return
    await session.rollback()


@router.post(
    "",
    response_model=RunLaunchResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_run(
    payload: CreateRunRequest,
    http_request: Request,
    tenant_context: TenantContext = Depends(get_tenant_context),
    session: AsyncSession = SessionDep,
    launch_service: WorkflowLaunchService = Depends(
        get_application_workflow_launch_service
    ),
    idempotency_key: str | None = _IDEMPOTENCY_KEY_HEADER,
) -> RunLaunchResponse:
    """Admit and start a governed workflow run through ``WorkflowLaunchService``."""
    try:
        refuse_dry_run(payload.dry_run)
        resolved_idem_key = (
            idempotency_key if isinstance(idempotency_key, str) else None
        )
        project: ResearchProject | None = None
        if payload.project_id is not None:
            db_project = await ResearchRepository(session).get_for_user(
                payload.project_id,
                user_id=tenant_context.user_id,
                organization_id=tenant_context.organization_id,
            )
            if db_project is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail={
                        "code": "PROJECT_NOT_FOUND",
                        "message": "Project was not found",
                    },
                )
            domains = [str(d) for d in (db_project.domains or []) if str(d).strip()]
            project = ResearchProject(
                id=db_project.id,
                title=db_project.title,
                query=ResearchQuery(
                    text=payload.objective.strip() or db_project.title,
                    domains=domains or ["research"],
                ),
                user_id=tenant_context.user_id,
            )

        launch_request = WorkflowLaunchRequest(
            workflow_id=payload.workflow_id,
            workflow_version=payload.workflow_version,
            objective=payload.objective,
            inputs=payload.inputs,
            dry_run=payload.dry_run,
            mode=payload.mode,
            budget=payload.budget,
            provider_policy_id=payload.provider_policy_id,
            parent_run_id=payload.parent_run_id,
        )
        # End the request read transaction opened by get_tenant_context (and any
        # project_id authorization read) before entering launch() so the pooled
        # connection is returned and does not starve WorkflowLaunchService's own
        # sessions. scope_to_organization's after_begin hook re-applies RLS on
        # the subsequent RunReadService transaction.
        await _release_read_transaction(session)

        launch_result = await launch_service.launch(
            launch_request,
            tenant_context=tenant_context,
            idempotency_key=resolved_idem_key,
            project=project,
        )
        if payload.project_id is not None and launch_result.project_id != str(
            payload.project_id
        ):
            raise WorkflowIdempotencyConflictError()

        summary = await RunReadService(session, tenant_context.organization_id).get_run(
            launch_result.run_id
        )
        return RunLaunchResponse(
            **summary.model_dump(),
            replayed=launch_result.replayed,
            correlation_id=_correlation_id(http_request),
            catalog_hash=launch_result.catalog_hash,
        )
    except Exception as exc:
        raise_launch_http_error(exc, operation="create_run", log=logger)


@router.get("", response_model=RunPage)
async def list_runs(
    limit: Limit = None,
    cursor: str | None = None,
    workflow_id: str | None = None,
    run_status: Annotated[RunStatus | None, Query(alias="status")] = None,
    service: RunReadService = Depends(_service),
) -> RunPage:
    return await _read(
        lambda: service.list_runs(
            limit=limit,
            cursor=cursor,
            workflow_id=workflow_id,
            status=run_status.value if run_status else None,
        )
    )


@router.get("/{run_id}", response_model=RunDetail)
async def get_run(
    run_id: str, service: RunReadService = Depends(_service)
) -> RunDetail:
    return await _read(lambda: service.get_run(run_id))


@router.post("/{run_id}/cancel", response_model=RunDetail)
async def cancel_run(
    run_id: str,
    tenant_context: TenantContext = Depends(get_tenant_context),
    session: AsyncSession = SessionDep,
    execution_service: DirectExecutionService = Depends(
        get_application_direct_execution_service
    ),
) -> RunDetail:
    """Idempotently request cancellation of a tenant-scoped run."""
    try:
        found = await execution_service.cancel_run(
            run_id, organization_id=tenant_context.organization_id
        )
        if found is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Run not found")
        return await _read(
            lambda: RunReadService(session, tenant_context.organization_id).get_run(
                run_id
            )
        )
    except Exception as exc:
        raise_launch_http_error(exc, operation="cancel_run", log=logger)


@router.get("/{run_id}/tasks", response_model=Collection[TaskView])
async def run_tasks(
    run_id: str, limit: Limit = None, service: RunReadService = Depends(_service)
) -> Collection[TaskView]:
    return await _read(lambda: service.tasks(run_id, limit=limit))


@router.get("/{run_id}/artifacts", response_model=Collection[ArtifactView])
async def run_artifacts(
    run_id: str, limit: Limit = None, service: RunReadService = Depends(_service)
) -> Collection[ArtifactView]:
    return await _read(lambda: service.artifacts(run_id, limit=limit))


@router.get("/{run_id}/evaluations", response_model=EvaluationCollection)
async def run_evaluations(
    run_id: str, limit: Limit = None, service: RunReadService = Depends(_service)
) -> EvaluationCollection:
    return await _read(lambda: service.evaluations(run_id, limit=limit))


@router.get("/{run_id}/event-history", response_model=EventPage)
async def run_event_history(
    run_id: str,
    limit: Limit = None,
    cursor: str | None = None,
    service: RunReadService = Depends(_service),
) -> EventPage:
    return await _read(
        lambda: service.event_history(run_id, limit=limit, cursor=cursor)
    )


@router.get("/{run_id}/provenance")
async def run_provenance(
    run_id: str,
    response: Response,
    service: Annotated[RunReadService, Depends(_provenance_service)],
) -> dict[str, Any]:
    no_store = {"Cache-Control": "no-store"}
    response.headers.update(no_store)
    try:
        return await _read(lambda: service.provenance(run_id), headers=no_store)
    except ProvenanceTooLargeError as error:
        raise HTTPException(
            413,
            detail={
                "code": "PROVENANCE_TOO_LARGE",
                "message": str(error),
                "details": {
                    "limit": error.limit,
                    "total_nodes": error.total_nodes,
                    "counts": error.counts,
                },
            },
            headers=no_store,
        ) from error
