"""Tenant-scoped HTTP surface for organization daily spend and budget status."""

from typing import Annotated

from fastapi import APIRouter, Depends, Query
from sqlalchemy.ext.asyncio import AsyncSession

from src.api.services.cost_read_service import (
    DEFAULT_COST_RUN_LIMIT,
    MAX_COST_RUN_LIMIT,
    CostReadService,
    CostsOverviewResponse,
)
from src.middleware.tenant_context import TenantContext, get_tenant_context
from src.models.db.session import SessionDep

router = APIRouter(prefix="/costs", tags=["costs"])

RunLimit = Annotated[int, Query(ge=1, le=MAX_COST_RUN_LIMIT)]


@router.get("", response_model=CostsOverviewResponse)
async def get_costs_overview(
    limit: RunLimit = DEFAULT_COST_RUN_LIMIT,
    tenant_context: TenantContext = Depends(get_tenant_context),
    session: AsyncSession = SessionDep,
) -> CostsOverviewResponse:
    """Return the caller organization's daily journal spend, cap headroom, and run breakdown."""
    return await CostReadService(session, tenant_context.organization_id).overview(
        limit=limit
    )
