"""User privacy and account data routes."""

from __future__ import annotations

import asyncio
import logging
from typing import Any
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import JSONResponse
from sqlalchemy import delete, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from src.ai_brain.memory.multi_tier_memory import (
    MemoryPurgeIncompleteError,
    MultiTierMemorySystem,
)
from src.auth.jwt_service import JWTService, JWTServiceUnavailableError
from src.middleware.auth_middleware import get_current_active_user, get_jwt_service
from src.middleware.tenant_context import set_postgres_tenant_context
from src.models.db.audit_log import AuditEventType
from src.models.db.generated_report import GeneratedReport
from src.models.db.research_project import ResearchProject
from src.models.db.research_result import ResearchResult
from src.models.db.session import SessionDep
from src.models.db.similarity_check import EgressEvent
from src.models.db.uploaded_document import UploadedDocument, UsageLedger
from src.models.db.user import User
from src.models.db.workflow_checkpoint import WorkflowCheckpoint
from src.repositories.artifact_repository import ArtifactRepository
from src.security.audit_logger import AuditLogger, AuditPersistenceError
from src.services.document_fence import (
    AsyncHook,
    fence_and_delete_documents_with_prefixes,
)
from src.services.document_jobs import cancel_all

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/users", tags=["users"])


async def get_memory_system(request: Request) -> MultiTierMemorySystem | None:
    """Return the app-level memory system when one is attached."""

    memory_system = getattr(request.app.state, "memory_system", None)
    if isinstance(memory_system, MultiTierMemorySystem):
        return memory_system
    return None


async def get_audit_logger(request: Request) -> AuditLogger | None:
    """Return the app-level audit logger when one is attached."""

    audit_logger = getattr(request.app.state, "audit_logger", None)
    return audit_logger if isinstance(audit_logger, AuditLogger) else None


async def get_document_jobs(
    request: Request,
) -> set[asyncio.Task[None]] | None:
    """Return the worker's tracked document job tasks when attached."""

    jobs = getattr(request.app.state, "document_jobs", None)
    return jobs if isinstance(jobs, set) else None


async def _erase_user_documents_with_orgs(
    db: AsyncSession,
    user_id: UUID,
    *,
    on_fenced: AsyncHook | None = None,
) -> tuple[int, tuple[str, ...], list[tuple[UUID, UUID]]]:
    """Fence-invalidate and delete all uploaded documents owned by ``user_id``."""
    doc_rows = [
        (row[0], row[1])
        for row in (
            await db.execute(
                select(UploadedDocument.id, UploadedDocument.organization_id)
                .where(UploadedDocument.user_id == user_id)
                .order_by(UploadedDocument.id)
                .with_for_update()
            )
        ).all()
    ]
    if not doc_rows:
        return 0, (), []
    deleted, prefixes = await fence_and_delete_documents_with_prefixes(
        db, [row[0] for row in doc_rows], cascade_only=False, on_fenced=on_fenced
    )
    return deleted, prefixes, doc_rows[:deleted]


async def erase_user_documents(
    db: AsyncSession,
    user_id: UUID,
    *,
    on_fenced: AsyncHook | None = None,
) -> tuple[int, tuple[str, ...]]:
    """Fence-invalidate and delete all uploaded documents owned by ``user_id``."""
    deleted, prefixes, _ = await _erase_user_documents_with_orgs(
        db, user_id, on_fenced=on_fenced
    )
    return deleted, prefixes


# Stores that hold the user's identifier but are not touched by this route.
_RETAINED = {
    "audit_logs": "retained: the audit trail keeps denormalized username/email and the subject id; user_id is nulled",
    "agent_runs": "retained: run records keep requested_by",
    "agent_evidence": "retained: append-only digest and locator metadata only; backing uploaded document text is erased and linked artifacts are invalidated as source_purged",
}


@router.delete("/{user_id}/gdpr", response_model=None)
async def delete_user_gdpr(
    user_id: UUID,
    db: AsyncSession = SessionDep,
    memory_system: MultiTierMemorySystem | None = Depends(get_memory_system),
    audit_logger: AuditLogger | None = Depends(get_audit_logger),
    current_user: User = Depends(get_current_active_user),
    jwt_service: JWTService = Depends(get_jwt_service),
    document_jobs: set[asyncio.Task[None]] | None = Depends(get_document_jobs),
) -> dict[str, Any] | JSONResponse:
    """Delete user data from database records and memory tiers.

    Only the user themselves or a superuser may erase an account's data.
    """

    if current_user.id != user_id and not current_user.is_superuser:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Not allowed to delete another user's data",
        )

    user_id_text = str(user_id)

    # Revoke first: if the store is down nothing has been deleted, so a
    # retry is safe and no erased user's token stays valid.
    try:
        await jwt_service.revoke_all_user_tokens(user_id_text)
    except JWTServiceUnavailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Token revocation unavailable; erasure not performed",
        ) from exc

    # Every table below is under row-level security, so the erasure runs in the
    # target user's organization. ``users`` carries no policy, which is how the
    # organization is read before the tenant is set.
    organization_id = await db.scalar(
        select(User.organization_id).where(User.id == user_id)
    )
    if organization_id is not None:
        await set_postgres_tenant_context(db, str(organization_id))

    # Core deletes bypass ORM cascades, and these FKs have no ON DELETE, so
    # delete dependents first. report_formats go via the DB-level cascade.
    project_ids = select(ResearchProject.id).where(
        ResearchProject.user_id == user_id_text
    )
    report_result = await db.execute(
        delete(GeneratedReport).where(
            or_(
                GeneratedReport.user_id == user_id,
                GeneratedReport.project_id.in_(project_ids),
            )
        )
    )
    result_result = await db.execute(
        delete(ResearchResult).where(ResearchResult.project_id.in_(project_ids))
    )
    checkpoint_result = await db.execute(
        delete(WorkflowCheckpoint).where(WorkflowCheckpoint.project_id.in_(project_ids))
    )
    project_result = await db.execute(
        delete(ResearchProject).where(ResearchProject.user_id == user_id_text)
    )
    (
        documents_deleted,
        task_prefixes,
        purged_documents,
    ) = await _erase_user_documents_with_orgs(db, user_id)
    ledger_result = await db.execute(
        delete(UsageLedger).where(UsageLedger.user_id == user_id)
    )
    # Checks and matches are removed under the fence above; audit rows only detach.
    egress_result = await db.execute(
        delete(EgressEvent).where(EgressEvent.user_id == user_id)
    )
    user_result = await db.execute(delete(User).where(User.id == user_id))

    docs_by_org: dict[UUID, list[UUID]] = {}
    for doc_id, org_id in purged_documents:
        docs_by_org.setdefault(org_id, []).append(doc_id)

    upload_evidence_artifacts_invalidated = 0
    if docs_by_org:
        artifact_repo = ArtifactRepository(db)
        for org_id, doc_ids in docs_by_org.items():
            await set_postgres_tenant_context(db, str(org_id))
            upload_evidence_artifacts_invalidated += (
                await artifact_repo.invalidate_upload_artifacts(
                    org_id, doc_ids, trigger="gdpr_erasure"
                )
            )

    # Commit database erasure first so FORCE RLS tenant scoping is durable,
    # no PostgreSQL FOR UPDATE row lock is held across external memory/audit I/O,
    # and external failures never roll back a committed erasure.
    await db.commit()
    if task_prefixes and isinstance(document_jobs, set):
        running = {
            task for task in document_jobs if task.get_name().startswith(task_prefixes)
        }
        await cancel_all(running)

    # With no memory system attached nothing was purged, so say that rather
    # than report zero deletions as a completed erase. If a configured memory
    # store is unreachable, return an explicit incomplete outcome instead of 0.
    memory_deleted: dict[str, int] | None = None
    failed_stores: dict[str, str] = {}
    memory_purged = False
    if memory_system is not None:
        try:
            if isinstance(memory_system, MultiTierMemorySystem):
                memory_deleted = await memory_system.purge_user_data(
                    user_id_text,
                    organization_id=(
                        str(organization_id) if organization_id is not None else None
                    ),
                )
            else:
                memory_deleted = await memory_system.purge_user_data(user_id_text)
            memory_purged = True
        except MemoryPurgeIncompleteError as exc:
            memory_deleted = exc.deleted
            allowed_codes = {"store_unavailable", "erasure_failed"}
            failed_stores = {
                store: (code if code in allowed_codes else "store_unavailable")
                for store, code in exc.failed_stores.items()
            }
            logger.error(
                "GDPR memory erasure incomplete for user %s: %s",
                user_id_text,
                sorted(failed_stores),
            )
        except Exception:
            logger.exception("Memory tier purge failed after DB erasure")
            failed_stores = {"memory": "erasure_failed"}

    audit_recorded = False
    if audit_logger is not None:
        await audit_logger.log_event(
            event_type=AuditEventType.ACCOUNT_DELETED,
            action="account_deleted",
            user_id=user_id,
            resource_type="user",
            resource_id=user_id_text,
            metadata={
                "erased_by": str(current_user.id),
                "memory_purged": memory_purged,
                "failed_stores": sorted(failed_stores),
            },
        )
        try:
            await audit_logger.flush_buffer()
            audit_recorded = True
        except AuditPersistenceError:
            logger.exception("ACCOUNT_DELETED audit event not persisted")

    not_erased = dict(_RETAINED)
    if memory_system is None:
        not_erased["memory"] = "not_configured: no memory backend is attached"
    elif failed_stores:
        not_erased["memory"] = "incomplete: unreachable or failed stores: " + ", ".join(
            sorted(failed_stores)
        )

    payload: dict[str, Any] = {
        "user_id": user_id_text,
        "erasure_status": "incomplete" if failed_stores else "complete",
        "not_erased": not_erased,
        "audit_recorded": audit_recorded,
        "memory_purged": memory_purged,
        "failed_stores": failed_stores,
        "upload_evidence_artifacts_invalidated": upload_evidence_artifacts_invalidated,
        "deleted": {
            # SQLAlchemy 2.x: Result.rowcount is valid for DELETE/UPDATE; mypy stub gap.
            "users": user_result.rowcount or 0,  # type: ignore[attr-defined]
            "research_projects": project_result.rowcount or 0,  # type: ignore[attr-defined]
            "generated_reports": report_result.rowcount or 0,  # type: ignore[attr-defined]
            "research_results": result_result.rowcount or 0,  # type: ignore[attr-defined]
            "workflow_checkpoints": checkpoint_result.rowcount or 0,  # type: ignore[attr-defined]
            "uploaded_documents": documents_deleted,
            "usage_ledger": ledger_result.rowcount or 0,  # type: ignore[attr-defined]
            "egress_events": egress_result.rowcount or 0,  # type: ignore[attr-defined]
            "memory": memory_deleted,
        },
    }
    if failed_stores:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content=payload,
        )
    return payload


__all__ = [
    "erase_user_documents",
    "get_audit_logger",
    "get_document_jobs",
    "get_memory_system",
    "router",
]
