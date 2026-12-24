"""Read-only listing of the trusted workflow catalogue."""

from decimal import Decimal
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel

from src.api.services.workflow_catalog import (
    WorkflowCatalogEntry,
    get_workflow_catalog,
)
from src.auth.models import TokenPayload
from src.middleware.auth_middleware import get_current_token

router = APIRouter()


class WorkflowSummary(BaseModel):
    workflow_id: str
    workflow_version: str
    name: str
    description: str
    task_types: list[str]
    input_schema: dict[str, Any]
    output_schema: dict[str, Any]
    routing_policy_id: str
    supports_dry_run: bool = False
    max_cost_usd: Decimal


class WorkflowCatalogResponse(BaseModel):
    catalog_hash: str
    workflows: list[WorkflowSummary]


def _to_workflow_summary(entry: WorkflowCatalogEntry) -> WorkflowSummary:
    workflow_dump = entry.workflow.model_dump(mode="json")
    return WorkflowSummary(
        workflow_id=entry.workflow.workflow_definition_id,
        workflow_version=entry.workflow.workflow_version,
        name=entry.workflow.name,
        description=entry.workflow.description,
        task_types=list(entry.workflow.task_types),
        input_schema=workflow_dump["input_schema"],
        output_schema=workflow_dump["output_schema"],
        routing_policy_id=entry.routing_policy.routing_policy_id,
        max_cost_usd=entry.budget_ceiling.max_cost_usd,
    )


@router.get("/workflows", response_model=WorkflowCatalogResponse)
async def list_workflows(
    _: TokenPayload = Depends(get_current_token),
) -> WorkflowCatalogResponse:
    """List launchable workflows; deployment configuration, never request input."""
    catalog = get_workflow_catalog()
    return WorkflowCatalogResponse(
        catalog_hash=catalog.catalog_hash,
        workflows=[_to_workflow_summary(entry) for entry in catalog.enabled()],
    )


@router.get("/workflows/{workflow_id}", response_model=WorkflowSummary)
async def get_workflow(
    workflow_id: str,
    workflow_version: str | None = Query(default=None),
    _: TokenPayload = Depends(get_current_token),
) -> WorkflowSummary:
    """Return one enabled trusted workflow entry, or 404 when unknown or disabled."""
    catalog = get_workflow_catalog()
    entry = catalog.resolve(workflow_id, workflow_version)
    if entry is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={
                "code": "WORKFLOW_NOT_FOUND",
                "message": "Workflow was not found",
            },
        )
    return _to_workflow_summary(entry)
