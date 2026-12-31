"""
Research API endpoints for Research Platform.
"""

import hashlib
import hmac
import json
from typing import Any
from uuid import UUID

from fastapi import APIRouter, Body, Depends, Header, HTTPException, Query
from fastapi import status as http_status
from fastapi.encoders import jsonable_encoder
from pydantic import BaseModel, Field
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession
from structlog import get_logger

from src.api.services.direct_execution_service import (
    DirectExecutionService,
    get_application_direct_execution_service,
    get_direct_execution_service,
)
from src.api.services.execution_authority_resolver import tenant_owns_authority
from src.api.services.launch_errors import raise_launch_http_error, refuse_dry_run
from src.api.services.run_read_service import RunReadService, public_report_content
from src.api.services.workflow_catalog import DEFAULT_RESEARCH_WORKFLOW_ID
from src.api.services.workflow_launch_service import (
    BudgetHint,
    WorkflowIdempotencyConflictError,
    WorkflowLaunchRejectedError,
    WorkflowLaunchRequest,
    WorkflowLaunchService,
    get_optional_workflow_launch_service,
)
from src.middleware.tenant_context import TenantContext, get_tenant_context
from src.models.db.research_project import ProjectStatus
from src.models.db.session import SessionDep, scope_to_organization
from src.models.execution_authority import ExecutionAuthorityReference
from src.models.research_project import (
    ResearchProgress,
    ResearchProject,
    ResearchQuery,
    ResearchScope,
    ResearchStatus,
)
from src.qa.legacy_annotation import annotate_legacy_results
from src.repositories.research_repository import ResearchRepository
from src.repositories.run_lifecycle_repository import RunLifecycleRepository

logger = get_logger()
router = APIRouter(prefix="/research")
_EXECUTION_SERVICE_DEPENDENCY = Depends(get_application_direct_execution_service)
_WORKFLOW_LAUNCH_SERVICE_DEPENDENCY = Depends(get_optional_workflow_launch_service)
_IDEMPOTENCY_KEY_HEADER = Header(default=None, alias="Idempotency-Key")


def _resolved_execution_service(
    service: DirectExecutionService,
) -> DirectExecutionService:
    """Preserve direct-call compatibility while HTTP uses app-owned state."""

    if service is _EXECUTION_SERVICE_DEPENDENCY:
        return get_direct_execution_service()
    return service


def _resolved_workflow_launch_service(
    service: WorkflowLaunchService | None,
) -> WorkflowLaunchService | None:
    if service is _WORKFLOW_LAUNCH_SERVICE_DEPENDENCY:
        return None
    return service


def _resolved_header(value: str | None) -> str | None:
    return value if isinstance(value, str) else None


def _to_research_status(status: ProjectStatus) -> ResearchStatus:
    """Map the DB status to the API status.

    ``ProjectStatus.DRAFT`` has no matching ``ResearchStatus`` member — a
    draft project is reported as ``PENDING``.
    """

    if status == ProjectStatus.DRAFT:
        return ResearchStatus.PENDING
    return ResearchStatus(status.value)


def _initial_project_metadata(
    creation_mode: str, scope: ResearchScope | None
) -> dict[str, Any]:
    metadata: dict[str, Any] = {"creation_mode": creation_mode}
    if scope is not None:
        metadata["scope"] = scope.model_dump(mode="json")
    return metadata


def _persisted_scope(metadata: dict[str, Any]) -> ResearchScope | None:
    raw = metadata.get("scope")
    if not isinstance(raw, dict):
        return None
    try:
        return ResearchScope.model_validate(raw)
    except ValueError:
        return None


def _db_project_to_response(
    db_project: Any,
    *,
    scope: ResearchScope | None = None,
    replayed: bool | None = None,
) -> ResearchProject:
    query_data = (
        json.loads(db_project.query)
        if isinstance(db_project.query, str)
        else db_project.query
    )
    metadata = dict(getattr(db_project, "project_metadata", None) or {})
    if replayed is not None:
        metadata["replayed"] = replayed
    resolved_scope = scope if scope is not None else _persisted_scope(metadata)
    return ResearchProject(
        id=db_project.id,
        title=db_project.title,
        query=ResearchQuery(**query_data),
        user_id=str(db_project.user_id),
        scope=resolved_scope,
        status=_to_research_status(db_project.status),
        created_at=db_project.created_at,
        updated_at=db_project.updated_at,
        metadata=metadata,
    )


def _canonical_parent(parent_run_id: str | None) -> str | None:
    if parent_run_id is None:
        return None
    stripped = parent_run_id.strip()
    return stripped or None


def _project_creation_key(idempotency_key: str) -> str:
    return f"create-project:{idempotency_key.strip()}"


def _compute_project_creation_digest(
    request: "CreateResearchProjectRequest",
    *,
    requester: str,
    wants_start: bool,
) -> str:
    """Hash normalized caller-supplied creation/launch fields without IDs or timestamps."""
    payload = {
        "requester": requester,
        "title": request.title.strip(),
        "query": request.query.model_dump(mode="json"),
        "scope": request.scope.model_dump(mode="json") if request.scope else None,
        "wants_start": wants_start,
        "workflow_id": (
            request.workflow_id
            or (
                DEFAULT_RESEARCH_WORKFLOW_ID
                if wants_start and request.authority_reference is None
                else None
            )
        ),
        "workflow_version": request.workflow_version,
        "dry_run": request.dry_run,
        "mode": request.mode,
        "budget": request.budget.model_dump(mode="json") if request.budget else None,
        "provider_policy_id": request.provider_policy_id,
        "parent_run_id": _canonical_parent(request.parent_run_id),
        "authority_reference": (
            request.authority_reference.model_dump(mode="json")
            if request.authority_reference
            else None
        ),
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, default=str, allow_nan=False).encode(
            "utf-8"
        )
    ).hexdigest()


def _verify_existing_project_digest(existing: Any, expected_digest: str) -> None:
    stored = getattr(existing, "creation_request_digest", None)
    if not isinstance(stored, str) or not hmac.compare_digest(stored, expected_digest):
        raise WorkflowIdempotencyConflictError(
            "idempotency key was already used for a different project creation request"
        )


async def _safe_rollback(repo: ResearchRepository) -> None:
    session = getattr(repo, "session", None)
    if session is not None and hasattr(session, "rollback"):
        await session.rollback()


async def _safe_commit(repo: ResearchRepository) -> None:
    session = getattr(repo, "session", None)
    if session is not None and hasattr(session, "commit"):
        await session.commit()


def _restore_tenant_scope(repo: ResearchRepository, organization_id: str) -> None:
    session = getattr(repo, "session", None)
    if session is not None and hasattr(session, "sync_session"):
        scope_to_organization(session, organization_id)


async def get_research_repo(
    session: AsyncSession = SessionDep,
) -> ResearchRepository:
    """Get research repository dependency."""
    return ResearchRepository(session)


class CreateResearchProjectRequest(BaseModel):
    """Request model for creating a research project.

    Defaults to explicit draft creation (one ``DRAFT`` project, zero runs).
    Pass ``auto_start=True`` (or ``start=True``, ``workflow_id``, or
    ``authority_reference``) for atomic create-and-start.
    """

    title: str = Field(..., min_length=1, max_length=200)
    query: ResearchQuery
    user_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=255,
        json_schema_extra={"deprecated": True},
        description="Deprecated; owner always comes from the authenticated token and must match if supplied.",
    )
    scope: ResearchScope | None = None
    authority_reference: ExecutionAuthorityReference | None = None
    auto_start: bool = Field(
        default=False,
        description="Admit and start a workflow run in the same transaction as project creation.",
    )
    start: bool = Field(
        default=False,
        description="Alias for auto_start.",
    )
    workflow_id: str | None = Field(default=None, min_length=1, max_length=255)
    workflow_version: str | None = Field(default=None, min_length=1, max_length=100)
    dry_run: bool = False
    mode: str | None = None
    budget: BudgetHint | None = None
    provider_policy_id: str | None = None
    parent_run_id: str | None = None


class StartResearchProjectRequest(BaseModel):
    """Request model for starting a run against an existing research project."""

    workflow_id: str | None = Field(default=None, min_length=1, max_length=255)
    workflow_version: str | None = Field(default=None, min_length=1, max_length=100)
    dry_run: bool = False
    mode: str | None = None
    budget: BudgetHint | None = None
    provider_policy_id: str | None = None
    parent_run_id: str | None = None
    authority_reference: ExecutionAuthorityReference | None = None


@router.post(
    "/projects",
    response_model=ResearchProject,
    status_code=http_status.HTTP_201_CREATED,
)
async def create_research_project(
    request: CreateResearchProjectRequest,
    repo: ResearchRepository = Depends(get_research_repo),
    tenant_context: TenantContext = Depends(get_tenant_context),
    execution_service: DirectExecutionService = _EXECUTION_SERVICE_DEPENDENCY,
    workflow_launch_service: WorkflowLaunchService | None = (
        _WORKFLOW_LAUNCH_SERVICE_DEPENDENCY
    ),
    idempotency_key: str | None = _IDEMPOTENCY_KEY_HEADER,
) -> ResearchProject:
    """Create a research project in explicit draft mode or atomic create-and-start mode."""
    try:
        refuse_dry_run(request.dry_run)
        if request.user_id is not None and request.user_id != tenant_context.user_id:
            raise HTTPException(
                status_code=http_status.HTTP_403_FORBIDDEN,
                detail="Cannot create a project for another user",
            )

        wants_start = bool(
            request.auto_start
            or request.start
            or request.workflow_id is not None
            or request.authority_reference is not None
        )
        raw_idem_key = _resolved_header(idempotency_key)
        clean_idem_key = raw_idem_key.strip() if raw_idem_key else None
        creation_key = _project_creation_key(clean_idem_key) if clean_idem_key else None
        creation_digest = (
            _compute_project_creation_digest(
                request,
                requester=tenant_context.user_id,
                wants_start=wants_start,
            )
            if creation_key is not None
            else None
        )

        # 1. Explicit draft creation (default): one idempotent DRAFT project, zero runs.
        if not wants_start:
            has_launch_options = any(
                getattr(request, field_name) is not None
                for field_name in (
                    "workflow_version",
                    "mode",
                    "budget",
                    "provider_policy_id",
                    "parent_run_id",
                )
            )
            if has_launch_options:
                raise WorkflowLaunchRejectedError(
                    "LAUNCH_OPTIONS_REQUIRE_START",
                    422,
                    "launch-only options require auto_start, start, workflow_id, or authority_reference",
                )

            if creation_key is not None and hasattr(
                repo, "get_by_creation_idempotency_key"
            ):
                existing = await repo.get_by_creation_idempotency_key(
                    creation_key, organization_id=tenant_context.organization_id
                )
                if existing is not None:
                    assert creation_digest is not None
                    _verify_existing_project_digest(existing, creation_digest)
                    return _db_project_to_response(
                        existing, scope=request.scope, replayed=True
                    )

            create_kwargs: dict[str, Any] = {
                "title": request.title,
                "query": json.dumps(request.query.model_dump()),
                "user_id": tenant_context.user_id,
                "organization_id": tenant_context.organization_id,
                "domains": request.scope.domains if request.scope else [],
                "status": ProjectStatus.DRAFT,
                "project_metadata": _initial_project_metadata("draft", request.scope),
            }
            if creation_key is not None:
                create_kwargs["creation_idempotency_key"] = creation_key
                create_kwargs["creation_request_digest"] = creation_digest

            try:
                db_project = await repo.create(**create_kwargs)
                await _safe_commit(repo)
            except IntegrityError as exc:
                await _safe_rollback(repo)
                _restore_tenant_scope(repo, tenant_context.organization_id)
                if creation_key is not None and hasattr(
                    repo, "get_by_creation_idempotency_key"
                ):
                    winner = await repo.get_by_creation_idempotency_key(
                        creation_key, organization_id=tenant_context.organization_id
                    )
                    if winner is not None:
                        assert creation_digest is not None
                        _verify_existing_project_digest(winner, creation_digest)
                        return _db_project_to_response(
                            winner, scope=request.scope, replayed=True
                        )
                raise WorkflowIdempotencyConflictError(
                    "project creation idempotency key conflict"
                ) from exc

            logger.info(
                "Created draft research project",
                project_id=str(db_project.id),
                title=request.title,
                user_id=tenant_context.user_id,
                organization_id=tenant_context.organization_id,
            )
            return _db_project_to_response(db_project, scope=request.scope)

        # 2. Create-and-start via explicit legacy authority_reference.
        if request.authority_reference is not None:
            resolved_exec = _resolved_execution_service(execution_service)
            if creation_key is not None and hasattr(
                repo, "get_by_creation_idempotency_key"
            ):
                existing = await repo.get_by_creation_idempotency_key(
                    creation_key, organization_id=tenant_context.organization_id
                )
                if existing is not None:
                    assert creation_digest is not None
                    _verify_existing_project_digest(existing, creation_digest)
                    return _db_project_to_response(
                        existing, scope=request.scope, replayed=True
                    )

            auth_create_kwargs: dict[str, Any] = {
                "title": request.title,
                "query": json.dumps(request.query.model_dump()),
                "user_id": tenant_context.user_id,
                "organization_id": tenant_context.organization_id,
                "domains": request.scope.domains if request.scope else [],
                "status": ProjectStatus.DRAFT,
                "project_metadata": _initial_project_metadata(
                    "create_and_start", request.scope
                ),
            }
            if creation_key is not None:
                auth_create_kwargs["creation_idempotency_key"] = creation_key
                auth_create_kwargs["creation_request_digest"] = creation_digest

            session = getattr(repo, "session", None)
            if session is not None and hasattr(
                resolved_exec, "prepare_research_execution"
            ):
                admitted_for_cleanup: Any = None
                try:
                    db_project = await repo.create(**auth_create_kwargs)
                    project = _db_project_to_response(db_project, scope=request.scope)
                    admitted = await resolved_exec.prepare_research_execution(
                        project,
                        authority_reference=request.authority_reference,
                        organization_id=tenant_context.organization_id,
                        session=session,
                    )
                    admitted_for_cleanup = admitted
                    db_project.status = ProjectStatus.IN_PROGRESS
                    if hasattr(db_project, "workflow_id"):
                        db_project.workflow_id = admitted.execution_id
                    if hasattr(db_project, "project_metadata"):
                        db_project.project_metadata = {
                            **(db_project.project_metadata or {}),
                            "creation_mode": "create_and_start",
                            "run_id": admitted.run_id,
                            "execution_id": admitted.execution_id,
                        }
                    if hasattr(session, "flush"):
                        await session.flush()
                    await _safe_commit(repo)
                except IntegrityError as exc:
                    if hasattr(resolved_exec, "release_admitted_execution"):
                        resolved_exec.release_admitted_execution(admitted_for_cleanup)
                    await _safe_rollback(repo)
                    _restore_tenant_scope(repo, tenant_context.organization_id)
                    if creation_key is not None and hasattr(
                        repo, "get_by_creation_idempotency_key"
                    ):
                        winner = await repo.get_by_creation_idempotency_key(
                            creation_key, organization_id=tenant_context.organization_id
                        )
                        if winner is not None:
                            assert creation_digest is not None
                            _verify_existing_project_digest(winner, creation_digest)
                            return _db_project_to_response(
                                winner, scope=request.scope, replayed=True
                            )
                    raise WorkflowIdempotencyConflictError(
                        "project creation idempotency key conflict"
                    ) from exc
                except Exception:
                    if hasattr(resolved_exec, "release_admitted_execution"):
                        resolved_exec.release_admitted_execution(admitted_for_cleanup)
                    await _safe_rollback(repo)
                    raise
                except BaseException:
                    if hasattr(resolved_exec, "release_admitted_execution"):
                        resolved_exec.release_admitted_execution(admitted_for_cleanup)
                    raise

                # Dispatch immediately after commit before any post-commit await
                # so refresh failures or cancellation never skip scheduling or leak capacity.
                if not admitted.replayed:
                    resolved_exec.schedule_admitted_execution(admitted)
                if hasattr(session, "refresh"):
                    await session.refresh(db_project)
                return _db_project_to_response(
                    db_project,
                    scope=request.scope,
                    replayed=True if admitted.replayed else None,
                )

            try:
                db_project = await repo.create(**auth_create_kwargs)
                project = _db_project_to_response(db_project, scope=request.scope)
                execution_id = await resolved_exec.start_research_execution(
                    project,
                    authority_reference=request.authority_reference,
                    organization_id=tenant_context.organization_id,
                )
                await repo.update_status(
                    db_project.id,
                    ProjectStatus.IN_PROGRESS,
                    organization_id=tenant_context.organization_id,
                )
                if hasattr(db_project, "workflow_id"):
                    db_project.workflow_id = execution_id
                if hasattr(db_project, "project_metadata"):
                    db_project.project_metadata = {
                        **(db_project.project_metadata or {}),
                        "creation_mode": "create_and_start",
                        "execution_id": execution_id,
                    }
                await _safe_commit(repo)
                project.status = ResearchStatus.IN_PROGRESS
                project.metadata = {
                    **project.metadata,
                    "creation_mode": "create_and_start",
                    "execution_id": execution_id,
                }
                return project
            except Exception:
                await _safe_rollback(repo)
                raise

        # 3. Single-transaction create-and-start via WorkflowLaunchService.
        if creation_key is None or creation_digest is None:
            raise WorkflowLaunchRejectedError(
                "IDEMPOTENCY_KEY_REQUIRED",
                400,
                "Idempotency-Key header is required for create-and-start",
            )

        resolved_launch_service = _resolved_workflow_launch_service(
            workflow_launch_service
        )
        if resolved_launch_service is None:
            raise HTTPException(
                status_code=http_status.HTTP_503_SERVICE_UNAVAILABLE,
                detail={
                    "code": "WORKFLOW_LAUNCH_UNAVAILABLE",
                    "message": "Workflow launch service is unavailable",
                },
            )

        if hasattr(repo, "get_by_creation_idempotency_key"):
            existing = await repo.get_by_creation_idempotency_key(
                creation_key, organization_id=tenant_context.organization_id
            )
            if existing is not None:
                _verify_existing_project_digest(existing, creation_digest)
                return _db_project_to_response(
                    existing, scope=request.scope, replayed=True
                )

        launch_request = WorkflowLaunchRequest(
            workflow_id=request.workflow_id,
            workflow_version=request.workflow_version,
            objective=request.query.text,
            inputs={},
            dry_run=request.dry_run,
            mode=request.mode,
            budget=request.budget,
            provider_policy_id=request.provider_policy_id,
            parent_run_id=request.parent_run_id,
        )
        # Validate workflow/preferences before inserting any project row.
        resolved_launch_service.select(
            launch_request,
            requester=tenant_context.user_id,
            idempotency_key=creation_key,
        )

        session = getattr(repo, "session", None)
        launch_for_cleanup: Any = None
        try:
            db_project = await repo.create(
                title=request.title,
                query=json.dumps(request.query.model_dump()),
                user_id=tenant_context.user_id,
                organization_id=tenant_context.organization_id,
                domains=request.scope.domains if request.scope else [],
                status=ProjectStatus.IN_PROGRESS,
                creation_idempotency_key=creation_key,
                creation_request_digest=creation_digest,
                project_metadata=_initial_project_metadata(
                    "create_and_start", request.scope
                ),
            )
            project = _db_project_to_response(db_project, scope=request.scope)
            launch_result = await resolved_launch_service.launch(
                launch_request,
                tenant_context=tenant_context,
                idempotency_key=creation_key,
                project=project,
                session=session,
            )
            launch_for_cleanup = launch_result
            if launch_result.replayed:
                raise WorkflowIdempotencyConflictError(
                    "idempotency key is already bound to a different launch"
                )
            db_project.workflow_id = launch_result.execution_id
            db_project.status = ProjectStatus.IN_PROGRESS
            db_project.project_metadata = {
                **(db_project.project_metadata or {}),
                "creation_mode": "create_and_start",
                "run_id": launch_result.run_id,
                "execution_id": launch_result.execution_id,
                "workflow_id": launch_result.workflow_id,
                "workflow_version": launch_result.workflow_version,
                "dry_run": launch_result.dry_run,
                "parent_run_id": launch_result.parent_run_id,
            }
            if session is not None and hasattr(session, "flush"):
                await session.flush()
            await _safe_commit(repo)
        except IntegrityError as exc:
            if hasattr(resolved_launch_service, "release_admitted"):
                resolved_launch_service.release_admitted(launch_for_cleanup)
            await _safe_rollback(repo)
            _restore_tenant_scope(repo, tenant_context.organization_id)
            if hasattr(repo, "get_by_creation_idempotency_key"):
                winner = await repo.get_by_creation_idempotency_key(
                    creation_key, organization_id=tenant_context.organization_id
                )
                if winner is not None:
                    _verify_existing_project_digest(winner, creation_digest)
                    return _db_project_to_response(
                        winner, scope=request.scope, replayed=True
                    )
            raise WorkflowIdempotencyConflictError(
                "project creation idempotency key conflict"
            ) from exc
        except Exception:
            if hasattr(resolved_launch_service, "release_admitted"):
                resolved_launch_service.release_admitted(launch_for_cleanup)
            await _safe_rollback(repo)
            raise
        except BaseException:
            if hasattr(resolved_launch_service, "release_admitted"):
                resolved_launch_service.release_admitted(launch_for_cleanup)
            raise

        # Dispatch immediately after commit before any post-commit await
        # so refresh failures or cancellation never skip scheduling or leak capacity.
        if not launch_result.replayed and launch_result.admitted is not None:
            resolved_launch_service.schedule_admitted(launch_result)

        if session is not None and hasattr(session, "refresh"):
            await session.refresh(db_project)
        response_project = _db_project_to_response(
            db_project, scope=request.scope, replayed=False
        )

        logger.info(
            "Created and started research project",
            project_id=str(response_project.id),
            run_id=launch_result.run_id,
            execution_id=launch_result.execution_id,
            user_id=tenant_context.user_id,
            organization_id=tenant_context.organization_id,
        )
        return response_project
    except Exception as exc:
        raise_launch_http_error(exc, operation="create_research_project", log=logger)


@router.post(
    "/projects/{project_id}/start",
    response_model=ResearchProject,
    status_code=http_status.HTTP_200_OK,
)
async def start_research_project(
    project_id: UUID,
    request: StartResearchProjectRequest = Body(
        default_factory=StartResearchProjectRequest
    ),
    repo: ResearchRepository = Depends(get_research_repo),
    tenant_context: TenantContext = Depends(get_tenant_context),
    execution_service: DirectExecutionService = _EXECUTION_SERVICE_DEPENDENCY,
    workflow_launch_service: WorkflowLaunchService | None = (
        _WORKFLOW_LAUNCH_SERVICE_DEPENDENCY
    ),
    idempotency_key: str | None = _IDEMPOTENCY_KEY_HEADER,
) -> ResearchProject:
    """Start a governed run against an existing authorized project.

    Preserves the existing project untouched if admission or validation fails.
    """
    try:
        refuse_dry_run(request.dry_run)
        db_project = await repo.get_for_user(
            project_id,
            user_id=tenant_context.user_id,
            organization_id=tenant_context.organization_id,
        )
        if not db_project:
            raise HTTPException(
                status_code=http_status.HTTP_404_NOT_FOUND,
                detail=f"Research project {project_id} not found",
            )

        project = _db_project_to_response(db_project)

        if request.authority_reference is not None:
            resolved_exec = _resolved_execution_service(execution_service)
            execution_id = await resolved_exec.start_research_execution(
                project,
                authority_reference=request.authority_reference,
                organization_id=tenant_context.organization_id,
            )
            await repo.update_status(
                db_project.id,
                ProjectStatus.IN_PROGRESS,
                organization_id=tenant_context.organization_id,
            )
            if hasattr(db_project, "workflow_id"):
                db_project.workflow_id = execution_id
            if hasattr(db_project, "project_metadata"):
                db_project.project_metadata = {
                    **(db_project.project_metadata or {}),
                    "execution_id": execution_id,
                }
            await _safe_commit(repo)
            project.status = ResearchStatus.IN_PROGRESS
            project.metadata = {**project.metadata, "execution_id": execution_id}
            return project

        resolved_launch_service = _resolved_workflow_launch_service(
            workflow_launch_service
        )
        if resolved_launch_service is None:
            raise HTTPException(
                status_code=http_status.HTTP_503_SERVICE_UNAVAILABLE,
                detail={
                    "code": "WORKFLOW_LAUNCH_UNAVAILABLE",
                    "message": "Workflow launch service is unavailable",
                },
            )

        raw_idem_key = _resolved_header(idempotency_key)
        launch_request = WorkflowLaunchRequest(
            workflow_id=request.workflow_id,
            workflow_version=request.workflow_version,
            objective=project.query.text,
            inputs={},
            dry_run=request.dry_run,
            mode=request.mode,
            budget=request.budget,
            provider_policy_id=request.provider_policy_id,
            parent_run_id=request.parent_run_id,
        )
        session = getattr(repo, "session", None)
        launch_for_cleanup: Any = None
        try:
            launch_result = await resolved_launch_service.launch(
                launch_request,
                tenant_context=tenant_context,
                idempotency_key=raw_idem_key,
                project=project,
                session=session,
            )
            launch_for_cleanup = launch_result
            if launch_result.project_id != str(project_id):
                raise WorkflowIdempotencyConflictError(
                    "idempotency key is already bound to a different launch"
                )
            if launch_result.replayed:
                response_project = _db_project_to_response(db_project, replayed=True)
                response_project.metadata.setdefault("run_id", launch_result.run_id)
                response_project.metadata.setdefault(
                    "execution_id", launch_result.execution_id
                )
                return response_project
            db_project.workflow_id = launch_result.execution_id
            db_project.status = ProjectStatus.IN_PROGRESS
            db_project.project_metadata = {
                **(db_project.project_metadata or {}),
                "run_id": launch_result.run_id,
                "execution_id": launch_result.execution_id,
                "workflow_id": launch_result.workflow_id,
                "workflow_version": launch_result.workflow_version,
                "dry_run": launch_result.dry_run,
                "parent_run_id": launch_result.parent_run_id,
            }
            if session is not None and hasattr(session, "flush"):
                await session.flush()
            await _safe_commit(repo)
        except IntegrityError as exc:
            if hasattr(resolved_launch_service, "release_admitted"):
                resolved_launch_service.release_admitted(launch_for_cleanup)
            await _safe_rollback(repo)
            _restore_tenant_scope(repo, tenant_context.organization_id)
            winner = await resolved_launch_service.resolve_idempotent_replay(
                launch_request,
                tenant_context=tenant_context,
                idempotency_key=raw_idem_key,
                project_id=str(project_id),
                session=session,
            )
            if winner is None or winner.project_id != str(project_id):
                raise WorkflowIdempotencyConflictError() from exc
            refreshed_project = await repo.get_for_user(
                project_id,
                user_id=tenant_context.user_id,
                organization_id=tenant_context.organization_id,
            )
            if refreshed_project is None:
                raise WorkflowIdempotencyConflictError() from exc
            response_project = _db_project_to_response(refreshed_project, replayed=True)
            response_project.metadata.setdefault("run_id", winner.run_id)
            response_project.metadata.setdefault("execution_id", winner.execution_id)
            return response_project
        except Exception:
            if hasattr(resolved_launch_service, "release_admitted"):
                resolved_launch_service.release_admitted(launch_for_cleanup)
            await _safe_rollback(repo)
            raise
        except BaseException:
            if hasattr(resolved_launch_service, "release_admitted"):
                resolved_launch_service.release_admitted(launch_for_cleanup)
            raise

        # Dispatch immediately after commit before any post-commit await
        # so refresh failures or cancellation never skip scheduling or leak capacity.
        if not launch_result.replayed and launch_result.admitted is not None:
            resolved_launch_service.schedule_admitted(launch_result)

        if session is not None and hasattr(session, "refresh"):
            await session.refresh(db_project)
        return _db_project_to_response(db_project, replayed=False)
    except Exception as exc:
        raise_launch_http_error(exc, operation="start_research_project", log=logger)


@router.get("/projects/{project_id}", response_model=ResearchProject)
async def get_research_project(
    project_id: UUID,
    repo: ResearchRepository = Depends(get_research_repo),
    tenant_context: TenantContext = Depends(get_tenant_context),
    execution_service: DirectExecutionService = _EXECUTION_SERVICE_DEPENDENCY,
) -> ResearchProject:
    """Get a research project by ID."""
    # Fetch from database
    db_project = await repo.get_for_user(
        project_id,
        user_id=tenant_context.user_id,
        organization_id=tenant_context.organization_id,
    )

    if not db_project:
        raise HTTPException(
            status_code=http_status.HTTP_404_NOT_FOUND,
            detail=f"Research project {project_id} not found",
        )

    project = _db_project_to_response(db_project)

    try:
        execution_service = _resolved_execution_service(execution_service)
        # Find execution for this project (simplified for demo)
        for execution in execution_service.active_executions.values():
            if execution.project_id == str(project_id):
                if execution.status == "completed":
                    project.status = ResearchStatus.COMPLETED
                    await repo.update_status(
                        project_id,
                        ProjectStatus.COMPLETED,
                        organization_id=tenant_context.organization_id,
                    )
                elif execution.status == "failed":
                    project.status = ResearchStatus.FAILED
                    await repo.update_status(
                        project_id,
                        ProjectStatus.FAILED,
                        organization_id=tenant_context.organization_id,
                    )
                elif execution.status in ["running", "pending"]:
                    project.status = ResearchStatus.IN_PROGRESS
                break
    except SQLAlchemyError as e:
        logger.warning(f"Could not get execution status: {e}")

    return project


@router.get("/projects", response_model=list[ResearchProject])
async def list_research_projects(
    user_id: str | None = Query(None),
    status: ResearchStatus | None = Query(None),
    limit: int = Query(10, ge=1, le=100),
    offset: int = Query(0, ge=0),
    repo: ResearchRepository = Depends(get_research_repo),
    tenant_context: TenantContext = Depends(get_tenant_context),
) -> list[ResearchProject]:
    """List research projects with filtering."""
    if user_id and user_id != tenant_context.user_id:
        raise HTTPException(
            status_code=http_status.HTTP_403_FORBIDDEN,
            detail="Cannot list projects for another user",
        )

    # The filter speaks the API's statuses; a DRAFT row is reported as
    # ``pending`` and no stored row is ever ``planning``.
    if status == ResearchStatus.PLANNING:
        return []
    db_status = (
        None
        if status is None
        else ProjectStatus.DRAFT
        if status == ResearchStatus.PENDING
        else ProjectStatus(status.value)
    )

    # Fetch from database with filters
    effective_user_id = user_id or tenant_context.user_id
    if effective_user_id:
        db_projects = await repo.get_by_user(
            effective_user_id,
            status=db_status,
            limit=limit,
            offset=offset,
            organization_id=tenant_context.organization_id,
        )

    return [_db_project_to_response(p) for p in db_projects]


@router.get("/projects/{project_id}/progress", response_model=ResearchProgress)
async def get_research_progress(
    project_id: UUID,
    repo: ResearchRepository = Depends(get_research_repo),
    tenant_context: TenantContext = Depends(get_tenant_context),
    execution_service: DirectExecutionService = _EXECUTION_SERVICE_DEPENDENCY,
) -> ResearchProgress:
    """Get real-time progress of a research project."""
    db_project = await repo.get_for_user(
        project_id,
        user_id=tenant_context.user_id,
        organization_id=tenant_context.organization_id,
    )
    if not db_project:
        raise HTTPException(
            status_code=http_status.HTTP_404_NOT_FOUND,
            detail=f"Research project {project_id} not found",
        )

    # Fetch progress from direct execution service
    execution_service = _resolved_execution_service(execution_service)

    # Find execution for this project
    execution_status = None
    for execution in execution_service.active_executions.values():
        if execution.project_id == str(project_id):
            execution_status = execution
            break

    if execution_status:
        total_tasks = 4  # Typical research workflow phases
        completed_tasks = int(
            execution_status.progress_percentage / 25
        )  # 25% per phase
        in_progress = 1 if execution_status.status == "running" else 0
        pending_tasks = max(0, total_tasks - completed_tasks - in_progress)

        progress = ResearchProgress(
            project_id=project_id,
            total_tasks=total_tasks,
            completed_tasks=completed_tasks,
            in_progress_tasks=in_progress,
            pending_tasks=pending_tasks,
            progress_percentage=execution_status.progress_percentage,
            current_agent=execution_status.current_phase,
        )
    else:
        # No active execution found - use DB status
        is_completed = db_project.status == ProjectStatus.COMPLETED
        progress = ResearchProgress(
            project_id=project_id,
            total_tasks=1,
            completed_tasks=1 if is_completed else 0,
            in_progress_tasks=0,
            pending_tasks=0,
            progress_percentage=100.0 if is_completed else 0.0,
            current_agent="completed" if is_completed else "pending",
        )

    return progress


@router.post(
    "/projects/{project_id}/cancel", status_code=http_status.HTTP_204_NO_CONTENT
)
async def cancel_research_project(
    project_id: UUID,
    repo: ResearchRepository = Depends(get_research_repo),
    tenant_context: TenantContext = Depends(get_tenant_context),
    execution_service: DirectExecutionService = _EXECUTION_SERVICE_DEPENDENCY,
) -> None:
    """Cancel a research project."""
    db_project = await repo.get_for_user(
        project_id,
        user_id=tenant_context.user_id,
        organization_id=tenant_context.organization_id,
    )
    if not db_project:
        raise HTTPException(
            status_code=http_status.HTTP_404_NOT_FOUND,
            detail=f"Research project {project_id} not found",
        )

    # Best-effort cancel of any in-flight execution
    execution_cancelled = False
    try:
        execution_service = _resolved_execution_service(execution_service)
        for execution in execution_service.active_executions.values():
            if execution.project_id == str(project_id):
                execution_cancelled = await execution_service.cancel_execution(
                    execution.execution_id
                )
                break
    except Exception as e:
        # An execution-service failure shouldn't prevent us from marking the
        # project as cancelled in the database — log and continue.
        logger.warning(
            "Direct execution service unavailable during cancel; continuing with DB-only cancel",
            project_id=str(project_id),
            error=str(e),
        )

    # Mark the project as cancelled in the database regardless of execution state.
    # A project may be cancellable even when no execution is currently in flight
    # (e.g. DRAFT projects that were never started, or projects whose execution
    # already finished but whose status hasn't been reconciled).
    await repo.update_status(
        project_id,
        ProjectStatus.CANCELLED,
        organization_id=tenant_context.organization_id,
    )
    logger.info(
        "Cancelled research project",
        project_id=str(project_id),
        had_active_execution=execution_cancelled,
    )


_ACTIVE_EXECUTION_STATUSES = frozenset(
    {"created", "queued", "pending", "planning", "running", "in_progress", "cancelling"}
)


def _merge_research_scope(
    existing: ResearchScope | None, incoming: ResearchScope
) -> ResearchScope:
    """Merge explicitly supplied fields from ``incoming`` over any stored scope."""
    if existing is None:
        return incoming
    merged = existing.model_dump(mode="json")
    updates = incoming.model_dump(mode="json", include=incoming.model_fields_set)
    if "parameters" in updates and isinstance(merged.get("parameters"), dict):
        updates["parameters"] = {**merged["parameters"], **updates["parameters"]}
    merged.update(updates)
    return ResearchScope.model_validate(merged)


async def _project_has_active_run(
    db_project: Any,
    *,
    project_id: UUID,
    repo: ResearchRepository,
    tenant_context: TenantContext,
    execution_service: DirectExecutionService,
) -> bool:
    if db_project.status == ProjectStatus.IN_PROGRESS:
        return True

    resolved_exec = _resolved_execution_service(execution_service)
    for execution in resolved_exec.active_executions.values():
        if (
            execution.project_id == str(project_id)
            and str(getattr(execution, "status", "")).lower()
            in _ACTIVE_EXECUTION_STATUSES
        ):
            return True

    session = getattr(repo, "session", None)
    if session is not None:
        try:
            UUID(tenant_context.organization_id)
        except (ValueError, TypeError):
            return False
        project_meta = getattr(db_project, "project_metadata", None)
        linked_run_id = (
            project_meta.get("run_id") if isinstance(project_meta, dict) else None
        )
        return await RunLifecycleRepository(session).has_active_run_for_project(
            str(project_id),
            organization_id=tenant_context.organization_id,
            run_id=linked_run_id if isinstance(linked_run_id, str) else None,
            execution_id=getattr(db_project, "workflow_id", None),
        )
    return False


@router.post("/projects/{project_id}/refine", response_model=ResearchProject)
async def refine_research_scope(
    project_id: UUID,
    scope: ResearchScope,
    repo: ResearchRepository = Depends(get_research_repo),
    tenant_context: TenantContext = Depends(get_tenant_context),
    execution_service: DirectExecutionService = _EXECUTION_SERVICE_DEPENDENCY,
) -> ResearchProject:
    """Persist a refined research scope when no run is active for the project."""
    db_project = await repo.get_for_user(
        project_id,
        user_id=tenant_context.user_id,
        organization_id=tenant_context.organization_id,
    )
    if not db_project:
        raise HTTPException(
            status_code=http_status.HTTP_404_NOT_FOUND,
            detail=f"Research project {project_id} not found",
        )

    if await _project_has_active_run(
        db_project,
        project_id=project_id,
        repo=repo,
        tenant_context=tenant_context,
        execution_service=execution_service,
    ):
        raise HTTPException(
            status_code=http_status.HTTP_409_CONFLICT,
            detail={
                "code": "PROJECT_RUN_ACTIVE",
                "message": "Cannot refine scope while a run is active for this project",
            },
        )

    existing_metadata = dict(getattr(db_project, "project_metadata", None) or {})
    merged_scope = _merge_research_scope(_persisted_scope(existing_metadata), scope)
    db_project.project_metadata = {
        **existing_metadata,
        "scope": merged_scope.model_dump(mode="json"),
    }
    if "domains" in scope.model_fields_set:
        db_project.domains = list(merged_scope.domains)

    session = getattr(repo, "session", None)
    if session is not None and hasattr(session, "flush"):
        await session.flush()
    await _safe_commit(repo)
    if session is not None and hasattr(session, "refresh"):
        await session.refresh(db_project)

    logger.info(
        "Refined research project scope",
        project_id=str(project_id),
        user_id=tenant_context.user_id,
        organization_id=tenant_context.organization_id,
    )
    return _db_project_to_response(db_project, scope=merged_scope)


def _project_persisted_project_results(
    rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    projected: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, dict):
            projected.append(row)
            continue
        item = public_report_content(row)
        if not isinstance(item, dict):
            projected.append(row)
            continue
        content = item.get("content")
        if isinstance(content, dict) and "verification" in content:
            item = {**item, "content": public_report_content(content)}
        projected.append(item)
    return projected


@router.get("/projects/{project_id}/results")
async def get_research_results(
    project_id: UUID,
    repo: ResearchRepository = Depends(get_research_repo),
    tenant_context: TenantContext = Depends(get_tenant_context),
    execution_service: DirectExecutionService = _EXECUTION_SERVICE_DEPENDENCY,
) -> dict[str, Any]:
    """Get the results of a completed research project."""
    db_project = await repo.get_for_user(
        project_id,
        user_id=tenant_context.user_id,
        organization_id=tenant_context.organization_id,
        load_relationships=["results", "checkpoints"],
    )
    if not db_project:
        raise HTTPException(
            status_code=http_status.HTTP_404_NOT_FOUND,
            detail=f"Research project {project_id} not found",
        )

    if db_project.results:
        # Rows persisted before verification fabrication was removed are still
        # served verbatim; flag them rather than present them as evidence, and
        # project any stored verification map on report-shaped rows.
        return {
            "project_id": str(project_id),
            "results": annotate_legacy_results(
                _project_persisted_project_results(jsonable_encoder(db_project.results))
            ),
        }

    # Prefer the durable persisted ``research_report`` artifact so results survive
    # API restarts when process memory is empty.
    session = getattr(repo, "session", None)
    if session is not None:
        try:
            UUID(tenant_context.organization_id)
        except (ValueError, TypeError):
            pass
        else:
            project_meta = getattr(db_project, "project_metadata", None)
            linked_run_id = (
                project_meta.get("run_id") if isinstance(project_meta, dict) else None
            )
            durable_report = await RunReadService(
                session, tenant_context.organization_id
            ).latest_research_report_for_project(
                str(project_id),
                run_id=linked_run_id if isinstance(linked_run_id, str) else None,
                execution_id=getattr(db_project, "workflow_id", None),
            )
            if durable_report is not None:
                return {
                    "project_id": str(project_id),
                    "run_id": durable_report["run_id"],
                    "artifact_id": durable_report["artifact_id"],
                    "content_sha256": durable_report["content_sha256"],
                    "results": durable_report["results"],
                }

    # Fall back to in-memory execution results for non-durable / pre-artifact runs.
    if execution_service is not None:
        execution_service = _resolved_execution_service(execution_service)
        for execution in execution_service.active_executions.values():
            if (
                execution.project_id == str(project_id)
                and execution.status == "completed"
                and (
                    execution.organization_id is None
                    or tenant_owns_authority(
                        execution.organization_id, tenant_context.organization_id
                    )
                )
            ):
                return {
                    "project_id": str(project_id),
                    "results": public_report_content(
                        execution.agent_results or execution.final_output or {}
                    ),
                    "quality_scores": execution.quality_scores,
                    "execution_time_seconds": execution.execution_time_seconds,
                }

    raise HTTPException(
        status_code=http_status.HTTP_404_NOT_FOUND,
        detail=f"Results for project {project_id} not available yet",
    )
