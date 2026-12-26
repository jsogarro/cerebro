"""REST route for tenant-scoped citation graph reads over library works."""

from __future__ import annotations

import base64
import json
import uuid
from datetime import datetime
from typing import Final, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from src.middleware.auth_middleware import get_current_token
from src.middleware.tenant_context import TenantContext, get_tenant_context
from src.models.db.session import SessionDep
from src.repositories.work_citation_repository import (
    CitationDirection,
    WorkCitationRepository,
)

DEFAULT_CITATIONS_LIMIT: Final[int] = 100
MAX_CITATIONS_LIMIT: Final[int] = 500
_NO_STORE_HEADERS: Final[dict[str, str]] = {"Cache-Control": "no-store"}

router = APIRouter(dependencies=[Depends(get_current_token)])


class WorkIdentifierOut(BaseModel):
    """One normalized scholarly identifier attached to a work."""

    scheme: Literal["doi", "arxiv", "pmid"]
    value: str


class WorkCitationItem(BaseModel):
    """One cited or citing work returned by the citations route (ids and identifiers only)."""

    work_id: str
    identifiers: list[WorkIdentifierOut]


class WorkCitationsPage(BaseModel):
    """One keyset-paginated page of works citing or cited by a work."""

    work_id: str
    direction: CitationDirection
    items: list[WorkCitationItem]
    next_cursor: str | None = None
    has_more: bool = False


def _encode_cursor(recorded_at: datetime, edge_id: uuid.UUID) -> str:
    payload = json.dumps(
        {"recorded_at": recorded_at.isoformat(), "id": str(edge_id)},
        separators=(",", ":"),
    ).encode("utf-8")
    return base64.urlsafe_b64encode(payload).decode("ascii")


def _decode_cursor(cursor: str) -> tuple[datetime, uuid.UUID]:
    try:
        raw = base64.urlsafe_b64decode(cursor.encode("ascii"))
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("cursor payload must be a JSON object")
        recorded_at = datetime.fromisoformat(str(data["recorded_at"]))
        edge_id = uuid.UUID(str(data["id"]))
        return recorded_at, edge_id
    except (ValueError, KeyError, TypeError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid citations pagination cursor",
            headers=_NO_STORE_HEADERS,
        ) from exc


@router.get(
    "/library/works/{work_id}/citations",
    response_model=WorkCitationsPage,
)
async def get_work_citations(
    work_id: uuid.UUID,
    response: Response,
    direction: CitationDirection = Query(
        "cites",
        description="Edge direction to traverse: 'cites' (outgoing) or 'cited_by' (incoming)",
    ),
    cursor: str | None = Query(
        None, description="Opaque keyset cursor returned by a previous page"
    ),
    limit: int = Query(
        DEFAULT_CITATIONS_LIMIT,
        ge=1,
        le=MAX_CITATIONS_LIMIT,
        description="Maximum edges to return (default 100, cap 500)",
    ),
    tenant_context: TenantContext = Depends(get_tenant_context),
    session: AsyncSession = SessionDep,
) -> WorkCitationsPage:
    """Return paged work ids and identifiers for works citing or cited by ``work_id``."""
    response.headers["Cache-Control"] = "no-store"
    after = _decode_cursor(cursor) if cursor is not None else None
    repo = WorkCitationRepository(session)
    if not await repo.work_exists(work_id, organization_id=tenant_context.organization_id):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Work not found",
            headers=_NO_STORE_HEADERS,
        )

    rows = await repo.list_citations_page(
        work_id,
        organization_id=tenant_context.organization_id,
        direction=direction,
        after=after,
        limit=limit,
    )
    has_more = len(rows) > limit
    page_rows = rows[:limit]
    next_cursor = (
        _encode_cursor(page_rows[-1].recorded_at, page_rows[-1].edge_id)
        if has_more and page_rows
        else None
    )
    identifiers_map = await repo.identifiers_by_work_ids(
        [row.work_id for row in page_rows],
        organization_id=tenant_context.organization_id,
    )
    items = [
        WorkCitationItem(
            work_id=str(row.work_id),
            identifiers=[
                WorkIdentifierOut(
                    scheme=scheme,  # type: ignore[arg-type]
                    value=value,
                )
                for scheme, value in identifiers_map.get(row.work_id, ())
            ],
        )
        for row in page_rows
    ]
    return WorkCitationsPage(
        work_id=str(work_id),
        direction=direction,
        items=items,
        next_cursor=next_cursor,
        has_more=has_more,
    )


__all__ = [
    "DEFAULT_CITATIONS_LIMIT",
    "MAX_CITATIONS_LIMIT",
    "WorkCitationItem",
    "WorkCitationsPage",
    "WorkIdentifierOut",
    "router",
]
