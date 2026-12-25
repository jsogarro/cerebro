"""REST routes for tenant-scoped library entity reads."""

from __future__ import annotations

import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from src.middleware.auth_middleware import get_current_token
from src.middleware.tenant_context import TenantContext, get_tenant_context
from src.models.db.session import SessionDep
from src.repositories.passage_entity_repository import PassageEntityRepository

_NO_STORE_HEADERS = {"Cache-Control": "no-store"}
_TENANT_DEP = Depends(get_tenant_context)
_TOKEN_DEP = Depends(get_current_token)

router = APIRouter(dependencies=[_TOKEN_DEP])


class WorkEntityCountResponse(BaseModel):
    normalized: str
    count: int


class WorkEntityGroupResponse(BaseModel):
    count: int
    entities: list[WorkEntityCountResponse]


class WorkEntitiesResponse(BaseModel):
    work_id: uuid.UUID
    total_mentions: int
    groups: dict[str, WorkEntityGroupResponse]


@router.get(
    "/library/works/{work_id}/entities",
    response_model=WorkEntitiesResponse,
)
async def get_work_entities(
    work_id: uuid.UUID,
    response: Response,
    tenant_context: Annotated[TenantContext, _TENANT_DEP],
    extractor_version: Annotated[
        str | None,
        Query(description="Optional extractor version filter"),
    ] = None,
    session: AsyncSession = SessionDep,
) -> WorkEntitiesResponse:
    """Return verified scientific entity mentions for a work, grouped by type with counts."""
    response.headers["Cache-Control"] = "no-store"
    summary = await PassageEntityRepository(session).get_work_entities(
        work_id,
        organization_id=tenant_context.organization_id,
        extractor_version=extractor_version,
    )
    if summary is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Work {work_id} not found",
            headers=_NO_STORE_HEADERS,
        )
    return WorkEntitiesResponse(
        work_id=summary.work_id,
        total_mentions=summary.total_mentions,
        groups={
            entity_type: WorkEntityGroupResponse(
                count=group.count,
                entities=[
                    WorkEntityCountResponse(
                        normalized=item.normalized,
                        count=item.count,
                    )
                    for item in group.entities
                ],
            )
            for entity_type, group in summary.groups.items()
        },
    )


__all__ = ["WorkEntitiesResponse", "router"]
