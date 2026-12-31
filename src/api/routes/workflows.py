"""Read-only listing of the trusted workflow catalogue."""

from decimal import Decimal
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel

from src.api.services.workflow_catalog import (
    WorkflowCatalogEntry,
    get_workflow_catalog,
)
from src.auth.models import TokenPayload
from src.core.budget import MIN_WORKER_CALL_TOKENS
from src.core.config import settings
from src.core.contracts import FallbackMode
from src.core.provider_readiness import configured_providers
from src.middleware.auth_middleware import get_current_token

router = APIRouter()

WorkflowReadinessStatus = Literal["configured", "unconfigured", "unavailable"]


class WorkflowProviderSummary(BaseModel):
    routing_policy_id: str
    routing_policy_version: str
    strategy: str
    collaboration_mode: str
    fallback_mode: str
    provider_allowlist: list[str]
    model_allowlist: list[str]
    default_provider: str | None
    configured_provider: str | None
    configured_providers: list[str]


class WorkflowReadinessSummary(BaseModel):
    status: WorkflowReadinessStatus
    launchable: bool
    provider_configured: bool
    probed: bool = False
    blocking_reasons: list[str]


class WorkflowBudgetSummary(BaseModel):
    max_cost_usd: Decimal
    max_total_tokens: int
    min_total_tokens: int
    max_tool_invocations: int
    max_parallel_tasks: int
    max_attempts_per_task: int
    task_timeout_seconds: int
    daily_budget_limit_usd: Decimal
    can_narrow_only: bool = True
    overshoot_possible: bool = True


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
    provider_policy: WorkflowProviderSummary
    readiness: WorkflowReadinessSummary
    budget: WorkflowBudgetSummary


class WorkflowCatalogResponse(BaseModel):
    catalog_hash: str
    workflows: list[WorkflowSummary]


def _to_workflow_summary(entry: WorkflowCatalogEntry) -> WorkflowSummary:
    workflow_dump = entry.workflow.model_dump(mode="json")
    policy = entry.routing_policy
    budget = entry.budget_ceiling

    allowlist = list(policy.provider_allowlist)
    configured_map = configured_providers()
    configured_allowed = [
        provider for provider in allowlist if configured_map.get(provider, False)
    ]
    provider_configured = bool(configured_allowed)
    min_total_tokens = len(policy.worker_types) * MIN_WORKER_CALL_TOKENS
    daily_limit_usd = Decimal(str(settings.COST_DAILY_BUDGET_LIMIT))

    blocking_reasons: list[str] = []
    if not provider_configured:
        blocking_reasons.append("PROVIDER_NOT_CONFIGURED")
    if daily_limit_usd <= 0:
        blocking_reasons.append("DAILY_SPEND_CAP_EXCEEDED")
    if budget.max_total_tokens < min_total_tokens:
        blocking_reasons.append("BUDGET_EXCEEDED")

    readiness_status: WorkflowReadinessStatus
    if not provider_configured:
        readiness_status = "unconfigured"
    elif blocking_reasons:
        readiness_status = "unavailable"
    else:
        readiness_status = "configured"

    return WorkflowSummary(
        workflow_id=entry.workflow.workflow_definition_id,
        workflow_version=entry.workflow.workflow_version,
        name=entry.workflow.name,
        description=entry.workflow.description,
        task_types=list(entry.workflow.task_types),
        input_schema=workflow_dump["input_schema"],
        output_schema=workflow_dump["output_schema"],
        routing_policy_id=policy.routing_policy_id,
        max_cost_usd=budget.max_cost_usd,
        provider_policy=WorkflowProviderSummary(
            routing_policy_id=policy.routing_policy_id,
            routing_policy_version=policy.routing_policy_version,
            strategy=policy.strategy,
            collaboration_mode=policy.collaboration_mode,
            fallback_mode=FallbackMode.FAIL_CLOSED.value,
            provider_allowlist=allowlist,
            model_allowlist=list(policy.model_allowlist),
            default_provider=allowlist[0] if allowlist else None,
            configured_provider=configured_allowed[0] if configured_allowed else None,
            configured_providers=configured_allowed,
        ),
        readiness=WorkflowReadinessSummary(
            status=readiness_status,
            launchable=not blocking_reasons,
            provider_configured=provider_configured,
            probed=False,
            blocking_reasons=blocking_reasons,
        ),
        budget=WorkflowBudgetSummary(
            max_cost_usd=budget.max_cost_usd,
            max_total_tokens=budget.max_total_tokens,
            min_total_tokens=min_total_tokens,
            max_tool_invocations=budget.max_tool_invocations,
            max_parallel_tasks=budget.max_parallel_tasks,
            max_attempts_per_task=budget.max_attempts_per_task,
            task_timeout_seconds=budget.task_timeout_seconds,
            daily_budget_limit_usd=daily_limit_usd,
        ),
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
