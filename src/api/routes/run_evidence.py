"""REST route for tenant-scoped run evidence metadata."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from sqlalchemy.ext.asyncio import AsyncSession

from src.api.services.evidence_service import (
    DEFAULT_EVIDENCE_LIMIT,
    MAX_EVIDENCE_LIMIT,
    EvidenceNotFoundError,
    InvalidEvidenceCursorError,
    RunEvidenceExcerpt,
    RunEvidencePage,
    RunNotFoundError,
    list_run_evidence,
    read_run_evidence_excerpt,
)
from src.core.memory_encryption import DocumentEncryptionUnavailable
from src.middleware.auth_middleware import get_current_token
from src.middleware.tenant_context import TenantContext, get_tenant_context
from src.models.db.session import SessionDep

_NO_STORE_HEADERS = {"Cache-Control": "no-store"}

router = APIRouter(dependencies=[Depends(get_current_token)])


@router.get("/runs/{run_id}/evidence", response_model=RunEvidencePage)
async def get_run_evidence(
    run_id: str,
    response: Response,
    cursor: str | None = Query(
        None, description="Opaque keyset cursor returned by a previous page"
    ),
    limit: int = Query(
        DEFAULT_EVIDENCE_LIMIT,
        ge=1,
        le=MAX_EVIDENCE_LIMIT,
        description="Maximum evidence rows to return (default 100, cap 500)",
    ),
    tenant_context: TenantContext = Depends(get_tenant_context),
    session: AsyncSession = SessionDep,
) -> RunEvidencePage:
    """Return metadata-only evidence rows for a run owned by the caller's tenant."""
    response.headers["Cache-Control"] = "no-store"
    try:
        return await list_run_evidence(
            session,
            run_id,
            organization_id=tenant_context.organization_id,
            cursor=cursor,
            limit=limit,
        )
    except RunNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
            headers=_NO_STORE_HEADERS,
        ) from exc
    except InvalidEvidenceCursorError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
            headers=_NO_STORE_HEADERS,
        ) from exc


@router.get(
    "/runs/{run_id}/evidence/{evidence_id}/excerpt",
    response_model=RunEvidenceExcerpt,
)
async def get_run_evidence_excerpt(
    run_id: str,
    evidence_id: str,
    response: Response,
    citation_handle: str | None = Query(
        None,
        description="Optional opaque citation handle from a verified v2 research report",
    ),
    tenant_context: TenantContext = Depends(get_tenant_context),
    session: AsyncSession = SessionDep,
) -> RunEvidenceExcerpt:
    """Return a digest-verified evidence excerpt for a tenant-owned run."""
    response.headers["Cache-Control"] = "no-store"
    try:
        return await read_run_evidence_excerpt(
            session,
            run_id,
            evidence_id,
            organization_id=tenant_context.organization_id,
            citation_handle=citation_handle,
        )
    except (RunNotFoundError, EvidenceNotFoundError) as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
            headers=_NO_STORE_HEADERS,
        ) from exc
    except DocumentEncryptionUnavailable:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"code": "document_storage_unavailable"},
            headers=_NO_STORE_HEADERS,
        ) from None


__all__ = ["router"]
