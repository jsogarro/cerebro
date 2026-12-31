"""Launch request contract, workflow selection, and durable launch orchestration.

One canonical request serves every launch adapter. Identity never comes from
it: the requester is the authenticated token subject, so ownership fields are
reserved and rejected. Selection only picks among catalogue entries and checks
the request against them; it makes no provider call and writes nothing.

HTTP mapping for ``WorkflowLaunchRejectedError.http_status``:
400 missing idempotency key, 403 missing/invalid tenant organization context,
404 unknown/disabled workflow or inaccessible/missing parent run, 409
idempotency digest conflict or active parent run, 422 anything the catalogue
or topology does not allow (mode, provider policy, budget, reserved keys,
unsupported domain/shape).
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import uuid
from collections.abc import Callable
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import TYPE_CHECKING, Annotated, Any, cast

from fastapi import HTTPException, Request, status
from jsonschema import Draft202012Validator
from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.ai_brain.integration.execution_plan_topology import (
    ExecutionTopologyUnsupportedError,
)
from src.ai_brain.router.hierarchical_cost_model import HierarchicalCostOptimizer
from src.ai_brain.router.routing_types import (
    RoutingExecutionPolicy,
    WorkflowShape,
    WorkflowShapeUnsupportedError,
)
from src.api.services.direct_execution_service import (
    AdmittedExecution,
    DirectExecutionService,
    RunAdmissionError,
    RunAlreadyAdmittedError,
    attach_session_transaction_callbacks,
    check_initial_budget_affordability,
    ensure_provider_configured,
    is_fixture_execution,
)
from src.api.services.execution_authority_resolver import (
    MINTED_AUTHORITY_VERSION_PREFIX,
    tenant_owns_authority,
)
from src.api.services.workflow_catalog import (
    DEFAULT_RESEARCH_WORKFLOW_ID,
    ExecutableWorkflowCatalog,
    WorkflowCatalogEntry,
)
from src.core.budget import (
    BudgetExceededError,
    DailySpendCapExceededError,
    check_plan_fits,
)
from src.core.config import settings
from src.core.contracts import (
    COLLABORATION_MODE_SUPPORT,
    CollaborationMode,
    CollaborationModeSupport,
    ExecutionBudget,
    FallbackMode,
    ProviderModelPolicy,
    ProviderModelRoute,
    Run,
    RunStatus,
    WorkerAssignment,
)
from src.core.contracts.base import IdempotencyKey
from src.core.contracts.states import TERMINAL_RUN_STATUSES
from src.middleware.tenant_context import TenantContext
from src.models.db.session import tenant_session
from src.models.execution_authority import ExecutionAuthorityBinding
from src.models.research_project import ResearchProject, ResearchQuery
from src.repositories.run_config_snapshot_repository import RunConfigSnapshotRepository
from src.repositories.run_lifecycle_repository import RunLifecycleRepository
from src.repositories.tenant_scope import normalize_organization_id
from src.services.model_invocation import price_digest
from src.services.prompts.agent_prompts import (
    REPORT_VERSION_CONTEXT_KEY,
    REPORT_VERSION_V1,
    REPORT_VERSION_V2,
)

if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

# Keys a caller could use to claim identity, authority or capability.
RESERVED_LAUNCH_KEYS = frozenset(
    {
        "user_id",
        "requested_by",
        "tenant_id",
        "organization_id",
        "authority_id",
        "authority_version",
        "authority_reference",
        "binding",
        "plan",
        "execution_plan",
        "requester",
        "owner_id",
        "org_id",
        "provider",
        "providers",
        "model",
        "fixture_mode",
        "fixture_result",
        "tools",
        "tool_allowlist",
        "permission_scopes",
        "fixtures",
        "objective",
        "query",
        "domains",
        "project_id",
        "dry_run",
        "workflow_id",
        "workflow_version",
        "run_id",
        "task_id",
        "attempt_id",
    }
)

_MAX_INPUT_BYTES = 64 * 1024
_TERMINAL_EXECUTION_STATUSES = frozenset({"completed", "failed", "cancelled"})


def _reserved_keys(node: object) -> set[str]:
    """Reserved names at any depth, matched case-insensitively."""
    found: set[str] = set()
    if isinstance(node, dict):
        for key, value in node.items():
            if str(key).lower().replace("-", "_") in RESERVED_LAUNCH_KEYS:
                found.add(str(key))
            found |= _reserved_keys(value)
    elif isinstance(node, list):
        for item in node:
            found |= _reserved_keys(item)
    return found


def _canonical_optional_id(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    return stripped or None


def _canonical_parent_run_id(parent_run_id: str | None) -> str | None:
    return _canonical_optional_id(parent_run_id)


class WorkflowLaunchRejectedError(Exception):
    """A launch refused before any run, provider call or write."""

    def __init__(self, code: str, http_status: int, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.http_status = http_status
        self.message = message


class WorkflowIdempotencyConflictError(WorkflowLaunchRejectedError):
    """Idempotency key collided with a different or unreadable launch request."""

    def __init__(
        self,
        message: str = "idempotency key was already used for a different launch request",
    ) -> None:
        super().__init__("IDEMPOTENCY_CONFLICT", 409, message)


class WorkflowParentNotFoundError(WorkflowLaunchRejectedError):
    """Parent run does not exist or belongs to another organization."""

    def __init__(self, message: str = "parent run was not found") -> None:
        super().__init__("PARENT_RUN_NOT_FOUND", 404, message)


class WorkflowParentActiveError(WorkflowLaunchRejectedError):
    """Parent run is still active and cannot be restarted yet."""

    def __init__(
        self,
        message: str = "parent run is still active; wait for it to finish before restarting",
    ) -> None:
        super().__init__("PARENT_RUN_ACTIVE", 409, message)


class BudgetHint(BaseModel):
    """A request may only narrow the catalogue ceiling."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    max_cost_usd: Decimal | None = Field(default=None, ge=0, allow_inf_nan=False)
    max_total_tokens: int | None = Field(default=None, ge=1)


class WorkflowLaunchRequest(BaseModel):
    """The canonical launch payload; unknown or reserved fields are rejected."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    workflow_id: Annotated[str, Field(min_length=1, max_length=255)] | None = None
    workflow_version: Annotated[str, Field(min_length=1, max_length=100)] | None = None
    objective: Annotated[str, Field(min_length=1, max_length=10_000)]
    inputs: dict[str, object] = Field(default_factory=dict)
    # Recorded with the run; a dry run still traverses admission.
    dry_run: bool = False
    # A collaboration-mode hint; it can only confirm the catalogue's mode.
    mode: str | None = None
    budget: BudgetHint | None = None
    provider_policy_id: str | None = None
    parent_run_id: str | None = None

    @model_validator(mode="after")
    def reject_reserved_inputs(self) -> WorkflowLaunchRequest:
        reserved = _reserved_keys(self.inputs)
        if reserved:
            raise ValueError(f"reserved launch keys: {sorted(reserved)}")
        try:
            serialized = json.dumps(self.inputs, default=str, allow_nan=False)
        except ValueError as exc:
            raise ValueError("inputs must contain only finite JSON values") from exc
        if len(serialized) > _MAX_INPUT_BYTES:
            raise ValueError("inputs exceed the size limit")
        return self


class WorkflowLaunchSelection(BaseModel):
    """The catalogue entry a request resolved to and what pins the launch."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    entry: WorkflowCatalogEntry
    budget: ExecutionBudget
    dry_run: bool
    idempotency_key: str
    launch_digest: str
    catalog_hash: str


@dataclass(frozen=True)
class WorkflowLaunchResult:
    """Durable handle returned for a newly admitted or replayed launch."""

    run_id: str
    execution_id: str
    project_id: str
    workflow_id: str
    workflow_version: str
    status: str
    dry_run: bool
    idempotency_key: str
    launch_digest: str
    catalog_hash: str
    parent_run_id: str | None = None
    replayed: bool = False
    admitted: AdmittedExecution | None = field(default=None, repr=False)


@dataclass(frozen=True)
class HierarchicalCatalogCostResult:
    """Honest cost estimate derived from pinned model catalog prices and topology."""

    estimated_cost: float | None
    cost_source: str
    pricing_provenance: dict[str, Any]
    model_costs: float | None
    supervisor_costs: float | None
    coordination_overhead: float | None
    communication_costs: float | None
    worker_count: int
    supervisor_count: int
    refinement_rounds: int
    cost_variance: float | None


@dataclass(frozen=True)
class WorkflowLaunchPreview:
    """Side-effect-free routing preview sharing launch catalog/selector eligibility."""

    workflow_id: str
    workflow_version: str
    catalog_hash: str
    eligible: bool
    strategy: str
    collaboration_mode: str
    worker_types: tuple[str, ...]
    supervisor_type: str | None
    domains: tuple[str, ...]
    complexity: str
    estimated_cost: float | None
    cost_source: str
    pricing_provenance: dict[str, Any]
    cost_breakdown: dict[str, float] | None
    estimated_time_seconds: None = None
    estimated_quality: None = None
    heuristic_routing_score: float | None = None
    score_kind: str = "heuristic"
    rejection_code: str | None = None
    rejection_reason: str | None = None


def compute_hierarchical_catalog_cost(
    decision: Any,
    *,
    worker_types: list[str] | tuple[str, ...] | None = None,
    collaboration_mode: CollaborationMode | None = None,
    supervisor_type: str | None = None,
    catalog_hash: str | None = None,
    workflow_id: str | None = None,
    workflow_version: str | None = None,
    hierarchical_optimizer: HierarchicalCostOptimizer | None = None,
) -> HierarchicalCatalogCostResult:
    """Compute an honest cost estimate from pinned catalog pricing and planned shape.

    Single-worker modes (``FAST_PATH`` and ``DIRECT``) incur zero supervisor or
    coordination overhead. Multi-worker modes (``PARALLEL`` and ``HIERARCHICAL``)
    combine pinned per-worker model pricing with the ``HierarchicalCostOptimizer``
    supervisor, coordination, and TalkHier communication calculators. When no
    pinned model rate is available, returns ``estimated_cost=None`` with
    ``cost_source="unpriced"`` rather than inventing a figure or assuming zero.
    """
    import math

    from src.agents.supervisors.base_supervisor import SupervisionMode
    from src.ai_brain.router.cost_optimizer import CostOptimizer
    from src.ai_brain.router.query_analyzer import ComplexityLevel

    optimization = getattr(decision, "optimization_result", None)
    primary_model = getattr(optimization, "primary_model", None)
    provider = getattr(primary_model, "provider", None)
    model_name = getattr(
        primary_model,
        "name",
        getattr(primary_model, "model_name", getattr(primary_model, "model", None)),
    )
    cost_per_1k = getattr(primary_model, "cost_per_1k_tokens", None)

    allocation = getattr(decision, "agent_allocation", None)
    resolved_workers = list(
        worker_types
        if worker_types is not None
        else getattr(allocation, "worker_types", []) or []
    )
    worker_count = max(
        len(resolved_workers),
        int(getattr(allocation, "worker_count", 0) or 0),
        1,
    )
    raw_mode = (
        collaboration_mode
        if collaboration_mode is not None
        else getattr(decision, "collaboration_mode", CollaborationMode.FAST_PATH)
    )
    try:
        resolved_mode = (
            raw_mode
            if isinstance(raw_mode, CollaborationMode)
            else CollaborationMode(str(raw_mode))
        )
    except ValueError:
        resolved_mode = CollaborationMode.FAST_PATH

    single_worker = resolved_mode in {
        CollaborationMode.FAST_PATH,
        CollaborationMode.DIRECT,
    }
    supervisor_count = 0 if single_worker else 1
    complexity_analysis = getattr(decision, "complexity_analysis", None)
    complexity_level = getattr(complexity_analysis, "level", ComplexityLevel.MODERATE)
    if not isinstance(complexity_level, ComplexityLevel):
        try:
            complexity_level = ComplexityLevel(str(complexity_level))
        except ValueError:
            complexity_level = ComplexityLevel.MODERATE

    refinement_rounds = (
        1
        if single_worker
        else (2 if complexity_level == ComplexityLevel.COMPLEX else 1)
    )

    valid_rate = (
        isinstance(cost_per_1k, (int, float))
        and not isinstance(cost_per_1k, bool)
        and math.isfinite(float(cost_per_1k))
        and float(cost_per_1k) >= 0.0
    )
    if not valid_rate:
        provenance: dict[str, Any] = {
            "source": "unpriced",
            "provider": provider,
            "model": model_name,
            "worker_count": worker_count,
            "supervisor_count": supervisor_count,
            "refinement_rounds": refinement_rounds,
        }
        if catalog_hash is not None:
            provenance["catalog_hash"] = catalog_hash
        if workflow_id is not None:
            provenance["workflow_id"] = workflow_id
        if workflow_version is not None:
            provenance["workflow_version"] = workflow_version
        return HierarchicalCatalogCostResult(
            estimated_cost=None,
            cost_source="unpriced",
            pricing_provenance=provenance,
            model_costs=None,
            supervisor_costs=None,
            coordination_overhead=None,
            communication_costs=None,
            worker_count=worker_count,
            supervisor_count=supervisor_count,
            refinement_rounds=refinement_rounds,
            cost_variance=None,
        )

    assert isinstance(cost_per_1k, (int, float))
    rate = float(cost_per_1k)
    opt_estimate = getattr(optimization, "estimated_cost", None)
    estimated_tokens = int(
        getattr(opt_estimate, "estimated_tokens", None)
        or getattr(complexity_analysis, "estimated_tokens", None)
        or 2000
    )
    per_worker_model_cost = (rate * estimated_tokens) / 1000.0
    model_costs = round(per_worker_model_cost * worker_count, 8)

    if single_worker:
        supervisor_cost_total = 0.0
        coordination_cost_total = 0.0
        communication_cost_total = 0.0
        total_cost = model_costs
        variance = round(total_cost * 0.2, 8)
    else:
        from types import SimpleNamespace

        from src.ai_brain.router.query_analyzer import ComplexityAnalysis

        h_opt = hierarchical_optimizer or HierarchicalCostOptimizer(
            base_cost_optimizer=CostOptimizer()
        )
        sup_type = (
            supervisor_type
            or getattr(allocation, "supervisor_type", None)
            or "research"
        )
        analysis_for_opt = cast(
            "ComplexityAnalysis",
            complexity_analysis
            if complexity_analysis is not None
            else SimpleNamespace(level=complexity_level),
        )
        estimated_runtime = h_opt._estimate_runtime_seconds(
            analysis_for_opt, worker_count, refinement_rounds
        )
        sup_inst = h_opt.supervisor_calculator.calculate_supervisor_instantiation_cost(
            sup_type, worker_count, complexity_level
        )
        sup_runtime = h_opt.supervisor_calculator.calculate_supervisor_runtime_cost(
            sup_type, estimated_runtime, refinement_rounds
        )
        supervisor_cost_total = round(sup_inst + sup_runtime, 8)

        supervision_mode = (
            SupervisionMode.PARALLEL
            if resolved_mode == CollaborationMode.PARALLEL
            else SupervisionMode.HYBRID
        )
        worker_inst = h_opt.worker_calculator.calculate_worker_instantiation_costs(
            worker_count, resolved_workers or ["worker"], complexity_level
        )
        coord_overhead = h_opt.worker_calculator.calculate_coordination_overhead(
            worker_count, supervision_mode, estimated_runtime
        )
        coordination_cost_total = round(worker_inst + coord_overhead, 8)

        tokens_per_round = max(int(estimated_tokens / 2), 500)
        comm_map = h_opt.communication_calculator.calculate_communication_costs(
            tokens_per_round,
            refinement_rounds,
            worker_count,
            enable_consensus_building=resolved_mode == CollaborationMode.HIERARCHICAL,
        )
        communication_cost_total = round(sum(comm_map.values()), 8)
        total_cost = round(
            model_costs
            + supervisor_cost_total
            + coordination_cost_total
            + communication_cost_total,
            8,
        )
        variance = round(
            h_opt._calculate_cost_variance(total_cost, analysis_for_opt), 8
        )

    provenance = {
        "source": "pinned_model_catalog",
        "provider": provider,
        "model": model_name,
        "cost_per_1k_tokens_usd": rate,
        "price_digest": price_digest(provider, model_name, rate),
        "estimated_tokens_per_worker": estimated_tokens,
        "worker_count": worker_count,
        "supervisor_count": supervisor_count,
        "refinement_rounds": refinement_rounds,
        "hierarchical_model": not single_worker,
    }
    if catalog_hash is not None:
        provenance["catalog_hash"] = catalog_hash
    if workflow_id is not None:
        provenance["workflow_id"] = workflow_id
    if workflow_version is not None:
        provenance["workflow_version"] = workflow_version

    return HierarchicalCatalogCostResult(
        estimated_cost=total_cost,
        cost_source="pinned_model_catalog",
        pricing_provenance=provenance,
        model_costs=model_costs,
        supervisor_costs=supervisor_cost_total,
        coordination_overhead=coordination_cost_total,
        communication_costs=communication_cost_total,
        worker_count=worker_count,
        supervisor_count=supervisor_count,
        refinement_rounds=refinement_rounds,
        cost_variance=variance,
    )


def _reject(code: str, status: int, message: str) -> WorkflowLaunchRejectedError:
    return WorkflowLaunchRejectedError(code, status, message)


def compute_launch_digest(
    *,
    requester: str,
    workflow_key: tuple[str, str],
    objective: str,
    inputs: dict[str, object],
    dry_run: bool,
    mode: str | None,
    budget: ExecutionBudget,
    provider_policy_id: str,
    parent_run_id: str | None,
    project_id: str | None = None,
) -> str:
    """Hash canonical caller-supplied launch inputs without IDs or timestamps."""
    return hashlib.sha256(
        json.dumps(
            {
                "requester": requester,
                "workflow": workflow_key,
                "objective": objective.strip(),
                "inputs": inputs,
                "dry_run": dry_run,
                "mode": mode,
                "budget": budget.model_dump(mode="json"),
                "provider_policy_id": provider_policy_id,
                "parent_run_id": _canonical_parent_run_id(parent_run_id),
                "project_id": _canonical_optional_id(project_id),
            },
            sort_keys=True,
            default=str,
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()


_STOCK_QUESTION_WORKFLOWS = frozenset({("research.single-worker", "1")})


class _InFlightLaunchCancelledError(Exception):
    """Internal signal that the leading in-flight launch was cancelled or rolled back."""


@dataclass(slots=True)
class _InFlightWorkflowLaunch:
    """In-flight launch claim keyed by ``(organization_id, idempotency_key)``."""

    future: asyncio.Future[WorkflowLaunchResult]
    launch_digest: str
    requester: str
    project_id: str | None
    session_owned: bool
    admitted: AdmittedExecution | None = None
    session_cleanup: Callable[[], None] | None = None


@dataclass(frozen=True, slots=True)
class _LaunchAttempt:
    """Validated inputs for admitting a new workflow launch."""

    request: WorkflowLaunchRequest
    selection: WorkflowLaunchSelection
    tenant_context: TenantContext
    normalized_org_str: str
    parent_run_id: str | None
    execution_service: DirectExecutionService
    project: ResearchProject | None
    context: dict[str, Any] | None
    execution_policy: RoutingExecutionPolicy | None
    fixture_result: dict[str, Any] | None
    session: AsyncSession | None


def _discard_unretrieved_launch_error(future: asyncio.Future[Any]) -> None:
    if future.done() and not future.cancelled():
        future.exception()


class WorkflowLaunchService:
    """Resolve, authorize, and durably launch governed workflows."""

    def __init__(
        self,
        catalog: ExecutableWorkflowCatalog,
        *,
        execution_service: DirectExecutionService | None = None,
        session_factory: Callable[[], AbstractAsyncContextManager[AsyncSession]]
        | None = None,
        clock: Callable[[], datetime] | None = None,
        run_id_factory: Callable[[], str] | None = None,
    ) -> None:
        self._catalog = catalog
        self._execution_service = execution_service
        self._session_factory = (
            session_factory
            if session_factory is not None
            else (
                execution_service.session_factory
                if execution_service is not None
                else None
            )
        )
        self._clock: Callable[[], datetime] = clock or (lambda: datetime.now(UTC))
        self._run_id_factory: Callable[[], str] = run_id_factory or (
            lambda: str(uuid.uuid4())
        )
        self._in_flight_launches: dict[tuple[str, str], _InFlightWorkflowLaunch] = {}
        self._admitted_in_flight_claims: dict[
            tuple[str, str], tuple[tuple[str, str], _InFlightWorkflowLaunch]
        ] = {}

    @property
    def catalog(self) -> ExecutableWorkflowCatalog:
        return self._catalog

    def select(
        self,
        request: WorkflowLaunchRequest,
        *,
        requester: str,
        idempotency_key: IdempotencyKey | None,
        project_id: str | None = None,
    ) -> WorkflowLaunchSelection:
        if not idempotency_key or not idempotency_key.strip():
            raise _reject(
                "IDEMPOTENCY_KEY_REQUIRED", 400, "Idempotency-Key header is required"
            )
        normalized_objective = request.objective.strip()
        if not normalized_objective:
            raise _reject("INPUTS_INVALID", 422, "objective must not be blank")
        entry = self._catalog.resolve(
            request.workflow_id or DEFAULT_RESEARCH_WORKFLOW_ID,
            request.workflow_version,
        )
        if entry is None:
            raise _reject("WORKFLOW_NOT_FOUND", 404, "workflow is not available")
        policy = entry.routing_policy
        if request.mode is not None:
            self._check_mode(request.mode, policy.collaboration_mode)
        if request.provider_policy_id not in (None, policy.routing_policy_id):
            raise _reject(
                "PROVIDER_POLICY_NOT_ALLOWED", 422, "provider policy is not authorized"
            )
        budget = self._narrow(entry.budget_ceiling, request.budget)
        schema = entry.workflow.model_dump(mode="json")["input_schema"]
        if not Draft202012Validator(schema).is_valid(
            {**request.inputs, "objective": normalized_objective}
        ):
            raise _reject("INPUTS_INVALID", 422, "inputs do not match the workflow")
        digest = compute_launch_digest(
            requester=requester,
            workflow_key=entry.key,
            objective=normalized_objective,
            inputs=request.inputs,
            dry_run=request.dry_run,
            mode=request.mode,
            budget=budget,
            provider_policy_id=policy.routing_policy_id,
            parent_run_id=request.parent_run_id,
            project_id=project_id,
        )
        return WorkflowLaunchSelection(
            entry=entry,
            budget=budget,
            dry_run=request.dry_run,
            idempotency_key=idempotency_key.strip(),
            launch_digest=digest,
            catalog_hash=self._catalog.catalog_hash,
        )

    @staticmethod
    def _shape_for_request(
        entry: WorkflowCatalogEntry, request: WorkflowLaunchRequest
    ) -> WorkflowShape:
        return replace(
            entry.shape(),
            admits_financial_stock=(
                request.workflow_id is not None
                and entry.key in _STOCK_QUESTION_WORKFLOWS
            ),
        )

    async def launch(
        self,
        request: WorkflowLaunchRequest,
        *,
        tenant_context: TenantContext,
        idempotency_key: IdempotencyKey | None,
        project: ResearchProject | None = None,
        context: dict[str, Any] | None = None,
        execution_policy: RoutingExecutionPolicy | None = None,
        fixture_result: dict[str, Any] | None = None,
        session: AsyncSession | None = None,
    ) -> WorkflowLaunchResult:
        """Validate, route once, and durably admit a governed workflow run.

        Coalesces concurrent identical requests by ``(organization_id,
        idempotency_key)`` after authorization and digest validation but before
        reserving local capacity, waiting for commit outside locks. Across
        processes, ``agent_runs`` tenant/idempotency uniqueness remains the
        authoritative arbiter.

        When ``session`` is provided, all writes flush inside the caller's
        transaction without committing or dispatching; the caller commits and
        then calls ``execution_service.schedule_admitted_execution(result.admitted)``
        when ``result.admitted is not None and not result.replayed``. On a
        concurrent uniqueness conflict inside a caller-owned ``session``, the
        raw ``sqlalchemy.exc.IntegrityError`` propagates intentionally so the
        caller can roll back its entire surrounding transaction (for example, a
        paired ``ResearchProject`` insert) before resolving or retrying.
        """
        has_db = session is not None or self._session_factory is not None
        normalized_org_str = self._validate_launch_context(
            tenant_context, has_db=has_db
        )
        explicit_project_id = str(project.id) if project is not None else None
        selection = self.select(
            request,
            requester=tenant_context.user_id,
            idempotency_key=idempotency_key,
            project_id=explicit_project_id,
        )
        execution_service = self._execution_service
        if execution_service is None:
            raise RuntimeError("WorkflowLaunchService requires an execution_service")

        parent_run_id = _canonical_parent_run_id(request.parent_run_id)
        in_flight_key = (normalized_org_str, selection.idempotency_key)
        claim, coalesced = await self._acquire_or_wait_in_flight(
            key=in_flight_key,
            selection=selection,
            requester=tenant_context.user_id,
            explicit_project_id=explicit_project_id,
            session_owned=session is not None,
        )
        if coalesced is not None:
            return coalesced

        attempt = _LaunchAttempt(
            request=request,
            selection=selection,
            tenant_context=tenant_context,
            normalized_org_str=normalized_org_str,
            parent_run_id=parent_run_id,
            execution_service=execution_service,
            project=project,
            context=context,
            execution_policy=execution_policy,
            fixture_result=fixture_result,
            session=session,
        )
        try:
            result = await self._admit_new_launch(attempt)
        except asyncio.CancelledError:
            if claim is not None:
                self._settle_in_flight(
                    in_flight_key, claim, error=_InFlightLaunchCancelledError()
                )
            raise
        except BaseException as exc:
            if claim is not None:
                self._settle_in_flight(in_flight_key, claim, error=exc)
            raise
        else:
            if claim is not None:
                defer_until_commit = (
                    session is not None
                    and not result.replayed
                    and self._attach_in_flight_session_listeners(
                        session, key=in_flight_key, claim=claim, result=result
                    )
                )
                if defer_until_commit and result.admitted is not None:
                    claim.admitted = result.admitted
                    self._admitted_in_flight_claims[
                        (result.admitted.run_id, result.admitted.execution_id)
                    ] = (in_flight_key, claim)
                if not defer_until_commit:
                    self._settle_in_flight(in_flight_key, claim, result=result)
            return result

    @staticmethod
    def _detach_claim_session_cleanup(claim: _InFlightWorkflowLaunch) -> None:
        cleanup = claim.session_cleanup
        claim.session_cleanup = None
        if cleanup is not None:
            cleanup()

    def _clear_claim_admitted_index(self, claim: _InFlightWorkflowLaunch) -> None:
        admitted = claim.admitted
        claim.admitted = None
        if admitted is None:
            return
        admitted_key = (admitted.run_id, admitted.execution_id)
        indexed = self._admitted_in_flight_claims.get(admitted_key)
        if indexed is not None and indexed[1] is claim:
            self._admitted_in_flight_claims.pop(admitted_key, None)

    def _settle_in_flight(
        self,
        key: tuple[str, str],
        claim: _InFlightWorkflowLaunch,
        *,
        result: WorkflowLaunchResult | None = None,
        error: BaseException | None = None,
    ) -> None:
        self._detach_claim_session_cleanup(claim)
        self._clear_claim_admitted_index(claim)
        if self._in_flight_launches.get(key) is claim:
            self._in_flight_launches.pop(key, None)
        if claim.future.done():
            return
        if error is not None:
            claim.future.set_exception(error)
        elif result is not None:
            claim.future.set_result(result)
        else:
            claim.future.set_exception(_InFlightLaunchCancelledError())

    def _complete_in_flight_session_event(
        self,
        key: tuple[str, str],
        claim: _InFlightWorkflowLaunch,
        *,
        outcome: WorkflowLaunchResult | None = None,
        error: BaseException | None = None,
    ) -> None:
        claim.session_cleanup = None
        self._clear_claim_admitted_index(claim)
        if self._in_flight_launches.get(key) is claim:
            self._in_flight_launches.pop(key, None)
        if claim.future.done():
            return
        if error is not None:
            claim.future.set_exception(error)
        elif outcome is not None:
            claim.future.set_result(outcome)

    def _attach_in_flight_session_listeners(
        self,
        session: AsyncSession,
        *,
        key: tuple[str, str],
        claim: _InFlightWorkflowLaunch,
        result: WorkflowLaunchResult,
    ) -> bool:
        self._detach_claim_session_cleanup(claim)

        def _on_commit() -> None:
            self._complete_in_flight_session_event(key, claim, outcome=result)

        def _on_abandon() -> None:
            self._complete_in_flight_session_event(
                key, claim, error=_InFlightLaunchCancelledError()
            )

        cleanup = attach_session_transaction_callbacks(
            session,
            on_commit=_on_commit,
            on_abandon=_on_abandon,
        )
        if cleanup is None:
            return False
        claim.session_cleanup = cleanup
        return True

    async def _precheck_launch(
        self,
        *,
        selection: WorkflowLaunchSelection,
        organization_id: str,
        parent_run_id: str | None,
        session: AsyncSession | None,
    ) -> WorkflowLaunchResult | None:
        if session is not None:
            return await self._precheck_in_session(
                session,
                selection=selection,
                organization_id=organization_id,
                parent_run_id=parent_run_id,
            )
        if self._session_factory is not None:
            factory = cast("Callable[[], AsyncSession]", self._session_factory)
            async with tenant_session(factory, organization_id) as read_session:
                return await self._precheck_in_session(
                    read_session,
                    selection=selection,
                    organization_id=organization_id,
                    parent_run_id=parent_run_id,
                )
        if parent_run_id is not None:
            self._check_in_memory_parent(parent_run_id, organization_id=organization_id)
        return None

    async def _admit_new_launch(
        self,
        attempt: _LaunchAttempt,
    ) -> WorkflowLaunchResult:
        request = attempt.request
        selection = attempt.selection
        tenant_context = attempt.tenant_context
        normalized_org_str = attempt.normalized_org_str
        parent_run_id = attempt.parent_run_id
        execution_service = attempt.execution_service
        project = attempt.project
        context = attempt.context
        execution_policy = attempt.execution_policy
        fixture_result = attempt.fixture_result
        session = attempt.session

        existing = await self._precheck_launch(
            selection=selection,
            organization_id=normalized_org_str,
            parent_run_id=parent_run_id,
            session=session,
        )
        if existing is not None:
            return existing

        entry = selection.entry
        normalized_objective = request.objective.strip()
        effective_project = project or ResearchProject(
            title=normalized_objective[:200],
            query=ResearchQuery(
                text=normalized_objective,
                domains=list(entry.domains),
            ),
            user_id=tenant_context.user_id,
        )
        launch_context: dict[str, Any] = {
            **dict(request.inputs),
            **(context or {}),
            "objective": normalized_objective,
            "query": normalized_objective,
            "domains": list(entry.domains),
            "project_id": effective_project.id,
            "user_id": tenant_context.user_id,
            "dry_run": selection.dry_run,
            "workflow_id": entry.workflow.workflow_definition_id,
            "workflow_version": entry.workflow.workflow_version,
        }
        try:
            proposal = await execution_service.masr_router.route(
                query=normalized_objective,
                context=dict(launch_context),
                execution_policy=execution_policy,
                shape=self._shape_for_request(entry, request),
            )
        except WorkflowShapeUnsupportedError as exc:
            raise _reject(
                "WORKFLOW_SHAPE_UNSUPPORTED",
                422,
                "query does not fit the selected workflow",
            ) from exc

        binding = self._build_binding(
            entry=entry,
            selection=selection,
            proposal=proposal,
            tenant_id=normalized_org_str,
            requester=tenant_context.user_id,
            objective=normalized_objective,
        )
        fixture_mode = is_fixture_execution(
            execution_policy=execution_policy,
            fixture_result=fixture_result,
            masr_router=execution_service.masr_router,
        )
        if not fixture_mode:
            ensure_provider_configured(binding.provider_model_policy.primary.provider)
        try:
            check_plan_fits(selection.budget, len(binding.workers))
            check_initial_budget_affordability(
                selection.budget,
                routing_decision=proposal,
                worker_count=len(binding.workers),
                model_name=binding.provider_model_policy.primary.model,
                require_positive_when_unpriced=not fixture_mode,
            )
        except BudgetExceededError as exc:
            raise _reject(
                exc.code,
                422,
                "request does not satisfy workflow budget or topology constraints",
            ) from exc

        admitted_report_version = (
            REPORT_VERSION_V2
            if (
                settings.RESEARCH_REPORT_V2_ENABLED
                and len(binding.workers) == 1
                and binding.workers[0].worker_type == "literature_review"
                and not binding.edges
                and binding.supervisor_id is None
            )
            else REPORT_VERSION_V1
        )
        snapshot_metadata: dict[str, Any] = {
            "launch": {
                "launch_digest": selection.launch_digest,
                "catalog_hash": selection.catalog_hash,
                "dry_run": selection.dry_run,
                "parent_run_id": parent_run_id,
                "workflow_id": entry.workflow.workflow_definition_id,
                "workflow_version": entry.workflow.workflow_version,
            }
        }
        if admitted_report_version == REPORT_VERSION_V2:
            launch_context[REPORT_VERSION_CONTEXT_KEY] = REPORT_VERSION_V2
            snapshot_metadata[REPORT_VERSION_CONTEXT_KEY] = REPORT_VERSION_V2

        caller_owned_session = session is not None
        try:
            admitted = await execution_service.admit_trusted_execution(
                effective_project,
                binding,
                proposal,
                context=launch_context,
                execution_policy=execution_policy,
                fixture_result=fixture_result,
                snapshot_metadata=snapshot_metadata,
                session=session,
                dispatch=not caller_owned_session,
            )
        except RunAlreadyAdmittedError:
            return await self._resolve_collision(
                selection=selection,
                organization_id=normalized_org_str,
            )
        except DailySpendCapExceededError as exc:
            raise _reject(
                exc.code,
                429,
                "organization daily spend cap exceeded",
            ) from exc
        except (BudgetExceededError, ExecutionTopologyUnsupportedError) as exc:
            raise _reject(
                str(getattr(exc, "code", "ADMISSION_REJECTED")),
                422,
                "request does not satisfy workflow budget or topology constraints",
            ) from exc
        except ValueError as exc:
            raise _reject(
                "plan_compile_failed",
                422,
                "execution plan could not be compiled for the selected workflow",
            ) from exc

        return WorkflowLaunchResult(
            run_id=admitted.run_id,
            execution_id=admitted.execution_id,
            project_id=admitted.project_id,
            workflow_id=entry.workflow.workflow_definition_id,
            workflow_version=entry.workflow.workflow_version,
            status=admitted.status,
            dry_run=selection.dry_run,
            idempotency_key=selection.idempotency_key,
            launch_digest=selection.launch_digest,
            catalog_hash=selection.catalog_hash,
            parent_run_id=parent_run_id,
            replayed=False,
            admitted=admitted if caller_owned_session else None,
        )

    def _validate_launch_context(
        self,
        tenant_context: TenantContext,
        *,
        has_db: bool,
    ) -> str:
        if not tenant_context.user_id or not tenant_context.user_id.strip():
            raise _reject(
                "AUTHENTICATION_REQUIRED", 401, "authenticated requester is required"
            )
        if (
            not tenant_context.organization_id
            or not tenant_context.organization_id.strip()
        ):
            raise _reject(
                "TENANT_CONTEXT_REQUIRED",
                403,
                "authenticated tenant organization is required",
            )
        if not has_db:
            return tenant_context.organization_id
        try:
            return str(normalize_organization_id(tenant_context.organization_id))
        except (ValueError, TypeError) as exc:
            raise _reject(
                "TENANT_CONTEXT_INVALID",
                403,
                "authenticated tenant organization is invalid",
            ) from exc

    async def _acquire_or_wait_in_flight(
        self,
        *,
        key: tuple[str, str],
        selection: WorkflowLaunchSelection,
        requester: str,
        explicit_project_id: str | None,
        session_owned: bool,
    ) -> tuple[_InFlightWorkflowLaunch | None, WorkflowLaunchResult | None]:
        while True:
            existing = self._in_flight_launches.get(key)
            if existing is None:
                future: asyncio.Future[WorkflowLaunchResult] = (
                    asyncio.get_running_loop().create_future()
                )
                future.add_done_callback(_discard_unretrieved_launch_error)
                claim = _InFlightWorkflowLaunch(
                    future=future,
                    launch_digest=selection.launch_digest,
                    requester=requester,
                    project_id=explicit_project_id,
                    session_owned=session_owned,
                )
                self._in_flight_launches[key] = claim
                return claim, None
            if (
                session_owned
                and explicit_project_id is not None
                and existing.project_id is not None
                and explicit_project_id != existing.project_id
            ):
                return None, None
            if existing.requester != requester or not hmac.compare_digest(
                existing.launch_digest, selection.launch_digest
            ):
                raise WorkflowIdempotencyConflictError
            try:
                winner = await asyncio.shield(existing.future)
            except _InFlightLaunchCancelledError:
                continue
            return None, replace(winner, replayed=True, admitted=None)

    async def _precheck_in_session(
        self,
        session: AsyncSession,
        *,
        selection: WorkflowLaunchSelection,
        organization_id: str,
        parent_run_id: str | None,
    ) -> WorkflowLaunchResult | None:
        lifecycle_repo = RunLifecycleRepository(session)
        existing_run = await lifecycle_repo.get_run_by_idempotency_key(
            selection.idempotency_key,
            organization_id=organization_id,
        )
        if existing_run is not None:
            return await self._resolve_existing_launch(
                session,
                existing_run,
                selection=selection,
                organization_id=organization_id,
            )
        if parent_run_id is not None:
            await self._validate_parent_in_session(
                lifecycle_repo,
                parent_run_id=parent_run_id,
                organization_id=organization_id,
            )
        return None

    async def _validate_parent_in_session(
        self,
        lifecycle_repo: RunLifecycleRepository,
        *,
        parent_run_id: str,
        organization_id: str,
    ) -> None:
        parent_row = await lifecycle_repo.get_run(
            parent_run_id, organization_id=organization_id
        )
        if parent_row is None:
            raise WorkflowParentNotFoundError
        try:
            parent_status = RunStatus(parent_row.status)
        except ValueError as exc:
            raise WorkflowParentActiveError from exc
        if parent_status not in TERMINAL_RUN_STATUSES:
            raise WorkflowParentActiveError

    def _check_in_memory_parent(
        self, parent_run_id: str, *, organization_id: str
    ) -> None:
        assert self._execution_service is not None
        for execution in self._execution_service.active_executions.values():
            if execution.run_id != parent_run_id:
                continue
            if execution.organization_id is None or not tenant_owns_authority(
                execution.organization_id, organization_id
            ):
                continue
            if execution.status not in _TERMINAL_EXECUTION_STATUSES:
                raise WorkflowParentActiveError
            return
        raise WorkflowParentNotFoundError

    async def resolve_idempotent_replay(
        self,
        request: WorkflowLaunchRequest,
        *,
        tenant_context: TenantContext,
        idempotency_key: IdempotencyKey | None,
        project_id: str | None = None,
        session: AsyncSession | None = None,
    ) -> WorkflowLaunchResult | None:
        """Resolve a committed winning launch after a caller-owned session conflict.

        Validates the canonical ``launch_digest`` (including requester, workflow,
        objective, inputs, dry_run, mode, budget, provider policy, parent run, and
        optional project binding). Returns ``None`` when no committed run exists
        for the key, or raises ``WorkflowIdempotencyConflictError`` on any digest
        mismatch.
        """
        selection = self.select(
            request,
            requester=tenant_context.user_id,
            idempotency_key=idempotency_key,
            project_id=project_id,
        )
        try:
            normalized_org_str = str(
                normalize_organization_id(tenant_context.organization_id)
            )
        except (ValueError, TypeError) as exc:
            raise _reject(
                "TENANT_CONTEXT_INVALID",
                403,
                "authenticated tenant organization is invalid",
            ) from exc

        if session is not None:
            existing_run = await RunLifecycleRepository(
                session
            ).get_run_by_idempotency_key(
                selection.idempotency_key,
                organization_id=normalized_org_str,
            )
            if existing_run is None:
                return None
            return await self._resolve_existing_launch(
                session,
                existing_run,
                selection=selection,
                organization_id=normalized_org_str,
            )

        if self._session_factory is None:
            return None
        factory = cast("Callable[[], AsyncSession]", self._session_factory)
        async with tenant_session(factory, normalized_org_str) as read_session:
            existing_run = await RunLifecycleRepository(
                read_session
            ).get_run_by_idempotency_key(
                selection.idempotency_key,
                organization_id=normalized_org_str,
            )
            if existing_run is None:
                return None
            return await self._resolve_existing_launch(
                read_session,
                existing_run,
                selection=selection,
                organization_id=normalized_org_str,
            )

    async def _resolve_collision(
        self,
        *,
        selection: WorkflowLaunchSelection,
        organization_id: str,
    ) -> WorkflowLaunchResult:
        if self._session_factory is None:
            raise WorkflowIdempotencyConflictError
        factory = cast("Callable[[], AsyncSession]", self._session_factory)
        async with tenant_session(factory, organization_id) as read_session:
            existing_run = await RunLifecycleRepository(
                read_session
            ).get_run_by_idempotency_key(
                selection.idempotency_key,
                organization_id=organization_id,
            )
            if existing_run is None:
                raise RunAdmissionError(
                    "idempotency collision could not locate winning run"
                )
            return await self._resolve_existing_launch(
                read_session,
                existing_run,
                selection=selection,
                organization_id=organization_id,
            )

    async def _resolve_existing_launch(
        self,
        session: AsyncSession,
        existing_run: Any,
        *,
        selection: WorkflowLaunchSelection,
        organization_id: str,
    ) -> WorkflowLaunchResult:
        snapshot = await RunConfigSnapshotRepository(session).get_by_run(
            existing_run.run_id,
            organization_id=organization_id,
        )
        if snapshot is None or not isinstance(snapshot.configuration, dict):
            raise WorkflowIdempotencyConflictError
        launch_meta = snapshot.configuration.get("launch")
        if not isinstance(launch_meta, dict):
            raise WorkflowIdempotencyConflictError
        stored_digest = launch_meta.get("launch_digest")
        if not isinstance(stored_digest, str) or not hmac.compare_digest(
            stored_digest, selection.launch_digest
        ):
            raise WorkflowIdempotencyConflictError

        tasks = await RunLifecycleRepository(session).get_tasks_for_run(
            existing_run.run_id,
            organization_id=organization_id,
        )
        if not tasks:
            raise WorkflowIdempotencyConflictError
        task_row = tasks[0]
        task_input = task_row.input if isinstance(task_row.input, dict) else {}
        stored_parent = launch_meta.get("parent_run_id")
        return WorkflowLaunchResult(
            run_id=existing_run.run_id,
            execution_id=task_row.task_key,
            project_id=str(task_input.get("project_id") or ""),
            workflow_id=existing_run.workflow_definition_id,
            workflow_version=existing_run.workflow_definition_version,
            status=existing_run.status,
            dry_run=bool(launch_meta.get("dry_run", False)),
            idempotency_key=selection.idempotency_key,
            launch_digest=selection.launch_digest,
            catalog_hash=str(launch_meta.get("catalog_hash") or selection.catalog_hash),
            parent_run_id=stored_parent if isinstance(stored_parent, str) else None,
            replayed=True,
            admitted=None,
        )

    def _build_binding(
        self,
        *,
        entry: WorkflowCatalogEntry,
        selection: WorkflowLaunchSelection,
        proposal: Any,
        tenant_id: str,
        requester: str,
        objective: str,
    ) -> ExecutionAuthorityBinding:
        now = self._clock()
        run_id = self._run_id_factory()
        policy = entry.routing_policy
        workflow = entry.workflow
        mode = CollaborationMode(policy.collaboration_mode)

        optimization = proposal.optimization_result
        primary_model = optimization.primary_model
        provider_name = getattr(primary_model, "provider", None)
        model_name = getattr(
            primary_model,
            "model_name",
            getattr(primary_model, "name", getattr(primary_model, "model", None)),
        )
        if not isinstance(provider_name, str) or not isinstance(model_name, str):
            raise _reject(
                "ROUTING_UNAVAILABLE", 422, "router returned an incomplete model route"
            )
        if provider_name not in policy.provider_allowlist:
            raise _reject(
                "PROVIDER_POLICY_NOT_ALLOWED",
                422,
                "selected provider is outside workflow policy",
            )
        if policy.model_allowlist and model_name not in policy.model_allowlist:
            raise _reject(
                "PROVIDER_POLICY_NOT_ALLOWED",
                422,
                "selected model is outside workflow policy",
            )
        if getattr(optimization, "fallback_models", ()):
            raise _reject(
                "ROUTING_UNAVAILABLE",
                422,
                "fallback routes are not allowed under fail-closed policy",
            )

        output_schema = workflow.model_dump(mode="json")["output_schema"]
        worker_ids = entry.worker_ids or tuple(
            f"worker-{idx}" for idx in range(1, len(policy.worker_types) + 1)
        )
        workers = tuple(
            WorkerAssignment(
                worker_id=worker_id,
                worker_type=worker_type,
                objective=objective[:2000],
                output_schema=output_schema,
                permission_scopes=entry.permission_scopes,
                tool_allowlist=entry.tool_allowlist,
                allowed_outbound_hosts=entry.allowed_outbound_hosts,
            )
            for worker_id, worker_type in zip(
                worker_ids, policy.worker_types, strict=True
            )
        )
        single_worker_mode = mode in {
            CollaborationMode.FAST_PATH,
            CollaborationMode.DIRECT,
        }
        supervisor_id = (
            None
            if single_worker_mode
            else (entry.supervisor_id or f"supervisor-{entry.domains[0]}")
        )
        supervisor_type = (
            None
            if single_worker_mode
            else (
                entry.supervisor_type
                or getattr(proposal.agent_allocation, "supervisor_type", None)
            )
        )
        provider_model_policy = ProviderModelPolicy(
            primary=ProviderModelRoute(provider=provider_name, model=model_name),
            fallback_mode=FallbackMode.FAIL_CLOSED,
            fallbacks=(),
            provider_allowlist=policy.provider_allowlist,
            model_allowlist=(policy.model_allowlist or (model_name,)),
        )
        run = Run(
            run_id=run_id,
            tenant_id=tenant_id,
            workflow_definition_id=workflow.workflow_definition_id,
            workflow_definition_version=workflow.workflow_version,
            routing_policy_id=policy.routing_policy_id,
            routing_policy_version=policy.routing_policy_version,
            idempotency_key=selection.idempotency_key,
            requested_by=requester,
            status=RunStatus.CREATED,
            created_at=now,
            updated_at=now,
        )
        deadline_seconds = max(
            selection.budget.task_timeout_seconds * max(len(workers), 1) + 30, 60
        )
        return ExecutionAuthorityBinding(
            authority_id=f"catalog:{workflow.workflow_definition_id}:{workflow.workflow_version}",
            authority_version=f"{MINTED_AUTHORITY_VERSION_PREFIX}{run_id}",
            run=run,
            workflow_definition=workflow,
            routing_policy=policy,
            domains=tuple(entry.domains),
            supervisor_id=supervisor_id,
            supervisor_type=supervisor_type,
            workers=workers,
            edges=tuple(entry.edges),
            provider_model_policy=provider_model_policy,
            budget=selection.budget,
            stop_conditions=("complete",),
            evaluator_requirements=tuple(entry.evaluator_requirements),
            deadline=now + timedelta(seconds=deadline_seconds),
            plan_id_factory=lambda: str(uuid.uuid4()),
            clock=self._clock,
        )

    @staticmethod
    def _check_mode(requested: str, catalogue_mode: str) -> None:
        try:
            mode = CollaborationMode(requested)
        except ValueError:
            raise _reject("MODE_UNSUPPORTED", 422, "unknown mode") from None
        if COLLABORATION_MODE_SUPPORT[mode] is not CollaborationModeSupport.IMPLEMENTED:
            raise _reject(
                "MODE_UNSUPPORTED", 422, f"mode {requested!r} is not supported"
            )
        if requested != catalogue_mode:
            raise _reject(
                "MODE_UNSUPPORTED", 422, "mode differs from the workflow's mode"
            )

    def schedule_admitted(self, result: WorkflowLaunchResult) -> str | None:
        """Schedule background execution after a caller-owned transaction commits."""
        if result.replayed or result.admitted is None:
            return None
        if self._execution_service is None:
            raise RuntimeError("WorkflowLaunchService requires an execution_service")
        return self._execution_service.schedule_admitted_execution(result.admitted)

    def release_admitted(self, result: WorkflowLaunchResult | None) -> None:
        """Release local capacity reserved for an abandoned unscheduled launch."""
        if result is None or result.replayed or result.admitted is None:
            return
        if self._execution_service is not None:
            self._execution_service.release_admitted_execution(result.admitted)
        admitted_key = (result.admitted.run_id, result.admitted.execution_id)
        indexed = self._admitted_in_flight_claims.get(admitted_key)
        if indexed is None:
            return
        key, claim = indexed
        if claim.admitted is not result.admitted:
            return
        self._settle_in_flight(key, claim, error=_InFlightLaunchCancelledError())

    async def get_execution_status(
        self, execution_id: str, *, organization_id: str
    ) -> Any:
        """Read execution status through the bound execution service."""
        if self._execution_service is None:
            return None
        return await self._execution_service.get_execution_status(
            execution_id, organization_id=organization_id
        )

    async def preview(
        self,
        request: WorkflowLaunchRequest,
        *,
        masr_router: Any | None = None,
        context: dict[str, Any] | None = None,
        strategy_override: Any | None = None,
        hierarchical_optimizer: HierarchicalCostOptimizer | None = None,
    ) -> WorkflowLaunchPreview:
        """Preview routing and catalog-priced cost without admission or provider calls.

        Applies the exact same catalog resolution, mode/provider/budget/schema checks,
        and ``WorkflowShape`` eligibility rules as :meth:`launch`. Unmeasured time and
        quality are always ``None``; heuristic scores are explicitly labeled.
        """
        selection = self.select(
            request,
            requester="preview",
            idempotency_key="preview",
        )
        entry = selection.entry
        router = masr_router or (
            self._execution_service.masr_router
            if self._execution_service is not None
            else None
        )
        if router is None:
            raise RuntimeError("WorkflowLaunchService preview requires a masr_router")

        normalized_objective = request.objective.strip()
        preview_context: dict[str, Any] = {
            **dict(request.inputs),
            **(context or {}),
            "objective": normalized_objective,
            "query": normalized_objective,
            "domains": list(entry.domains),
            "workflow_id": entry.workflow.workflow_definition_id,
            "workflow_version": entry.workflow.workflow_version,
        }
        shape = self._shape_for_request(entry, request)
        if strategy_override is not None:
            strategy_val = getattr(strategy_override, "value", str(strategy_override))
            shape = replace(shape, strategy=strategy_val)

        try:
            decision = await router.route(
                query=normalized_objective,
                context=preview_context,
                execution_policy=RoutingExecutionPolicy.fixture(),
                shape=shape,
            )
        except WorkflowShapeUnsupportedError as exc:
            return WorkflowLaunchPreview(
                workflow_id=entry.workflow.workflow_definition_id,
                workflow_version=entry.workflow.workflow_version,
                catalog_hash=self._catalog.catalog_hash,
                eligible=False,
                strategy=shape.strategy,
                collaboration_mode=shape.collaboration_mode.value,
                worker_types=tuple(shape.worker_types),
                supervisor_type=None,
                domains=tuple(entry.domains),
                complexity="unknown",
                estimated_cost=None,
                cost_source="unpriced",
                pricing_provenance={
                    "source": "unpriced",
                    "catalog_hash": self._catalog.catalog_hash,
                    "workflow_id": entry.workflow.workflow_definition_id,
                    "workflow_version": entry.workflow.workflow_version,
                },
                cost_breakdown=None,
                estimated_time_seconds=None,
                estimated_quality=None,
                heuristic_routing_score=None,
                score_kind="heuristic",
                rejection_code="WORKFLOW_SHAPE_UNSUPPORTED",
                rejection_reason=str(exc) or "query does not fit the selected workflow",
            )

        cost_result = compute_hierarchical_catalog_cost(
            decision,
            worker_types=shape.worker_types,
            collaboration_mode=shape.collaboration_mode,
            supervisor_type=getattr(
                getattr(decision, "agent_allocation", None), "supervisor_type", None
            ),
            catalog_hash=self._catalog.catalog_hash,
            workflow_id=entry.workflow.workflow_definition_id,
            workflow_version=entry.workflow.workflow_version,
            hierarchical_optimizer=hierarchical_optimizer,
        )
        complexity_analysis = getattr(decision, "complexity_analysis", None)
        raw_level = getattr(complexity_analysis, "level", None)
        complexity_str = (
            str(getattr(raw_level, "value", raw_level))
            if raw_level is not None
            else "moderate"
        )
        raw_domains = getattr(complexity_analysis, "domains", None) or entry.domains
        domains_tuple = tuple(str(getattr(d, "value", d)) for d in raw_domains)
        raw_strategy = getattr(decision, "routing_strategy", shape.strategy)
        strategy_str = str(getattr(raw_strategy, "value", raw_strategy))
        raw_score = getattr(decision, "confidence_score", None)
        heuristic_score = (
            float(raw_score)
            if isinstance(raw_score, (int, float)) and not isinstance(raw_score, bool)
            else None
        )
        breakdown = (
            {
                "model_costs": cost_result.model_costs or 0.0,
                "supervisor_costs": cost_result.supervisor_costs or 0.0,
                "coordination_overhead": cost_result.coordination_overhead or 0.0,
                "communication_costs": cost_result.communication_costs or 0.0,
                "total_cost": cost_result.estimated_cost,
            }
            if cost_result.estimated_cost is not None
            else None
        )
        single_worker = shape.collaboration_mode in {
            CollaborationMode.FAST_PATH,
            CollaborationMode.DIRECT,
        }
        return WorkflowLaunchPreview(
            workflow_id=entry.workflow.workflow_definition_id,
            workflow_version=entry.workflow.workflow_version,
            catalog_hash=self._catalog.catalog_hash,
            eligible=True,
            strategy=strategy_str,
            collaboration_mode=shape.collaboration_mode.value,
            worker_types=tuple(shape.worker_types),
            supervisor_type=(
                None
                if single_worker
                else getattr(
                    getattr(decision, "agent_allocation", None),
                    "supervisor_type",
                    None,
                )
            ),
            domains=domains_tuple,
            complexity=complexity_str,
            estimated_cost=cost_result.estimated_cost,
            cost_source=cost_result.cost_source,
            pricing_provenance=cost_result.pricing_provenance,
            cost_breakdown=breakdown,
            estimated_time_seconds=None,
            estimated_quality=None,
            heuristic_routing_score=heuristic_score,
            score_kind="heuristic",
        )

    @staticmethod
    def _narrow(ceiling: ExecutionBudget, hint: BudgetHint | None) -> ExecutionBudget:
        if hint is None:
            return ceiling
        updates: dict[str, object] = {}
        if hint.max_cost_usd is not None:
            updates["max_cost_usd"] = hint.max_cost_usd
        if hint.max_total_tokens is not None:
            updates["max_total_tokens"] = hint.max_total_tokens
        narrowed = ExecutionBudget.model_validate(
            {**ceiling.model_dump(mode="json"), **updates}
        )
        if (
            narrowed.max_cost_usd > ceiling.max_cost_usd
            or narrowed.max_total_tokens > ceiling.max_total_tokens
        ):
            raise _reject(
                "BUDGET_EXPANSION", 422, "budget exceeds the catalogue ceiling"
            )
        return narrowed


def get_application_workflow_launch_service(
    request: Request,
) -> WorkflowLaunchService:
    """Resolve the lifespan-owned WorkflowLaunchService or fail closed with 503."""
    service = getattr(request.app.state, "workflow_launch_service", None)
    if not isinstance(service, WorkflowLaunchService):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "code": "WORKFLOW_LAUNCH_UNAVAILABLE",
                "message": "Workflow launch service is unavailable",
            },
        )
    return service


def get_optional_workflow_launch_service(
    request: Request,
) -> WorkflowLaunchService | None:
    """Resolve the lifespan-owned WorkflowLaunchService when initialized."""
    service = getattr(request.app.state, "workflow_launch_service", None)
    return service if isinstance(service, WorkflowLaunchService) else None
