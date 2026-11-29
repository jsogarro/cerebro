"""Tenant-scoped memory CRUD routes (/api/v1/memory)."""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from pydantic import BaseModel, ConfigDict, Field

from src.ai_brain.memory.multi_tier_memory import MultiTierMemorySystem
from src.ai_brain.memory.qdrant_http import MemoryStoreUnavailableError
from src.api.routes.users import get_memory_system
from src.core.contracts.trust import TrustClassification
from src.middleware.tenant_context import TenantContext, get_tenant_context

router = APIRouter(prefix="/memory", tags=["memory"])

MemoryTierLiteral = Literal["working", "episodic", "semantic", "procedural"]


class MemoryEntryOut(BaseModel):
    """Single tenant-scoped memory entry."""

    id: str
    tier: MemoryTierLiteral
    content: str
    domain: str | None = None
    tags: list[str] = Field(default_factory=list)
    created_at: str
    trust_classification: str = TrustClassification.DERIVED_UNTRUSTED.value
    metadata: dict[str, Any] = Field(default_factory=dict)


class MemoryListResponse(BaseModel):
    """List of tenant-scoped memory entries."""

    items: list[MemoryEntryOut]
    total: int
    trust_classification: str = TrustClassification.DERIVED_UNTRUSTED.value


class MemoryCreateRequest(BaseModel):
    """Request body for creating a tenant-scoped memory entry."""

    model_config = ConfigDict(extra="forbid")

    tier: MemoryTierLiteral = "semantic"
    content: str = Field(min_length=1, max_length=20_000)
    domain: str | None = Field(default=None, max_length=128)
    tags: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


def _require_memory_system(
    memory_system: MultiTierMemorySystem | None = Depends(get_memory_system),
) -> MultiTierMemorySystem:
    if memory_system is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Memory system is not configured",
        )
    return memory_system


@router.get("", response_model=MemoryListResponse)
async def list_memory_entries(
    tier: MemoryTierLiteral | None = Query(default=None),
    domain: str | None = Query(default=None, max_length=128),
    q: str | None = Query(default=None, max_length=500),
    limit: int = Query(default=50, ge=1, le=200),
    tenant: TenantContext = Depends(get_tenant_context),
    memory_system: MultiTierMemorySystem = Depends(_require_memory_system),
) -> MemoryListResponse:
    """List or search memory entries belonging strictly to the caller's organization."""
    try:
        raw_items = await memory_system.list_tenant_entries(
            organization_id=tenant.organization_id,
            tier=tier,
            domain=domain,
            query=q,
            limit=limit,
        )
    except MemoryStoreUnavailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Memory backend is unavailable",
        ) from exc

    items = [MemoryEntryOut(**entry) for entry in raw_items]
    return MemoryListResponse(
        items=items,
        total=len(items),
        trust_classification=TrustClassification.DERIVED_UNTRUSTED.value,
    )


@router.post("", response_model=MemoryEntryOut, status_code=status.HTTP_201_CREATED)
async def create_memory_entry(
    payload: MemoryCreateRequest,
    tenant: TenantContext = Depends(get_tenant_context),
    memory_system: MultiTierMemorySystem = Depends(_require_memory_system),
) -> MemoryEntryOut:
    """Store a new memory entry scoped strictly to the caller's tenant."""
    try:
        created = await memory_system.create_tenant_entry(
            organization_id=tenant.organization_id,
            user_id=tenant.user_id,
            tier=payload.tier,
            content=payload.content,
            domain=payload.domain,
            tags=payload.tags,
            metadata=payload.metadata,
        )
    except MemoryStoreUnavailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Memory backend is unavailable",
        ) from exc
    return MemoryEntryOut(**created)


@router.get("/{memory_id}", response_model=MemoryEntryOut)
async def get_memory_entry(
    memory_id: str,
    tier: MemoryTierLiteral | None = Query(default=None),
    tenant: TenantContext = Depends(get_tenant_context),
    memory_system: MultiTierMemorySystem = Depends(_require_memory_system),
) -> MemoryEntryOut:
    """Fetch a single memory entry owned by the caller's organization."""
    try:
        entry = await memory_system.get_tenant_entry(
            memory_id,
            organization_id=tenant.organization_id,
            tier=tier,
        )
    except MemoryStoreUnavailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Memory backend is unavailable",
        ) from exc

    if entry is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Memory entry not found",
        )
    return MemoryEntryOut(**entry)


@router.delete("/{memory_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_memory_entry(
    memory_id: str,
    tier: MemoryTierLiteral | None = Query(default=None),
    tenant: TenantContext = Depends(get_tenant_context),
    memory_system: MultiTierMemorySystem = Depends(_require_memory_system),
) -> Response:
    """Delete a memory entry owned by the caller's organization."""
    try:
        deleted = await memory_system.delete_tenant_entry(
            memory_id,
            organization_id=tenant.organization_id,
            tier=tier,
        )
    except MemoryStoreUnavailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Memory backend is unavailable",
        ) from exc

    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Memory entry not found",
        )
    return Response(status_code=status.HTTP_204_NO_CONTENT)


__all__ = ["router"]
