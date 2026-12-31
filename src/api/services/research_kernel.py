"""Application composition for the canonical research execution kernel."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from copy import deepcopy
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Annotated, Any, Protocol, TypeAlias, cast
from uuid import UUID

from fastapi import Depends, Request

from src.ai_brain.router.routing_types import RoutingExecutionPolicy
from src.api.services.agent_execution_service import (
    get_application_agent_execution_service,
)
from src.api.services.component_catalog import (
    ResearchWorkflow as RoutedResearchWorkflow,
)
from src.api.services.component_catalog import (
    ResearchWorkflowBackend,
    execute_routed_research,
)
from src.api.services.direct_execution_service import (
    RunAdmissionError,
    RunParamsConflictError,
    get_application_direct_execution_service,
    normalize_research_domains,
    research_query_sha256,
)
from src.api.services.execution_authority_resolver import (
    ExecutionAuthorityError,
    ExecutionAuthorityUnavailableError,
)
from src.api.services.run_read_service import (
    public_claim_support_rows,
    public_execution_errors,
    public_report_content,
)
from src.core.contracts.trust import TrustClassification
from src.core.kernel import (
    ResearchKernel,
    TypedRegistry,
    UnknownRegistryKeyError,
)
from src.core.kernel.component_keys import (
    AGENT_CHAIN_WORKFLOW_KEY,
    AGENT_MIXTURE_WORKFLOW_KEY,
    DIRECT_AGENT_WORKFLOW_KEY,
    ROUTED_RESEARCH_WORKFLOW_KEY,
)
from src.middleware.tenant_context import TenantContext
from src.models.agent_api_models import (
    AgentExecutionRequest,
    AgentExecutionResponse,
    AgentHealthStatus,
    AgentInfo,
    AgentMetricsResponse,
    AgentType,
    ChainOfAgentsRequest,
    ChainOfAgentsResponse,
    MixtureOfAgentsRequest,
    MixtureOfAgentsResponse,
)
from src.models.execution_authority import (
    ExecutionAuthorityBinding,
    ExecutionAuthorityReference,
)
from src.models.research_project import ResearchProject
from src.repositories.run_lifecycle_repository import RunCapExceededError


class ResearchExecutionBackend(ResearchWorkflowBackend, Protocol):
    """Legacy operations implemented by the direct-execution backend."""

    async def get_execution_status(
        self, execution_id: str, *, organization_id: str | None = None
    ) -> Any: ...

    async def get_execution_results(
        self, execution_id: str, *, organization_id: str | None = None
    ) -> dict[str, Any] | None: ...

    async def resume_execution(
        self, project_id: UUID, *, organization_id: str | None = None
    ) -> None: ...


class AgentExecutionBackend(Protocol):
    """Legacy operations implemented by the direct-agent backend."""

    async def execute_single_agent(
        self,
        agent_type: AgentType,
        request: AgentExecutionRequest,
        *,
        authority: ExecutionAuthorityBinding | None = None,
    ) -> AgentExecutionResponse: ...

    async def execute_chain_of_agents(
        self,
        request: ChainOfAgentsRequest,
        *,
        authority: ExecutionAuthorityBinding | None = None,
    ) -> ChainOfAgentsResponse: ...

    async def execute_mixture_of_agents(
        self,
        request: MixtureOfAgentsRequest,
        *,
        authority: ExecutionAuthorityBinding | None = None,
    ) -> MixtureOfAgentsResponse: ...

    async def get_agent_list(self) -> list[AgentInfo]: ...

    async def get_agent_metrics(
        self,
        agent_type: AgentType,
        *,
        organization_id: str | None = None,
    ) -> AgentMetricsResponse: ...

    async def get_agent_health(
        self,
        agent_type: AgentType,
        *,
        organization_id: str | None = None,
    ) -> AgentHealthStatus: ...

    async def get_service_stats(
        self, *, organization_id: str | None = None
    ) -> dict[str, Any]: ...

    async def get_active_execution_snapshot(
        self, *, organization_id: str
    ) -> tuple[dict[str, dict[str, Any]], int]: ...


class AgentKernelOperations(AgentExecutionBackend, Protocol):
    """Stateless agent calls exposed by the application kernel adapter."""


class DirectAgentWorkflow(Protocol):
    async def __call__(
        self,
        backend: AgentExecutionBackend,
        agent_type: AgentType,
        request: AgentExecutionRequest,
        *,
        authority: ExecutionAuthorityBinding | None = None,
    ) -> AgentExecutionResponse: ...


class AgentChainWorkflow(Protocol):
    async def __call__(
        self,
        backend: AgentExecutionBackend,
        request: ChainOfAgentsRequest,
        *,
        authority: ExecutionAuthorityBinding | None = None,
    ) -> ChainOfAgentsResponse: ...


class AgentMixtureWorkflow(Protocol):
    async def __call__(
        self,
        backend: AgentExecutionBackend,
        request: MixtureOfAgentsRequest,
        *,
        authority: ExecutionAuthorityBinding | None = None,
    ) -> MixtureOfAgentsResponse: ...


@dataclass(frozen=True, slots=True)
class _ApplicationKernelAdapter:
    """Stateless call-shape adapter over the existing execution backends."""

    backend: ResearchExecutionBackend
    component_registry: TypedRegistry
    agent_backend: AgentExecutionBackend | None = None

    async def __call__(
        self,
        project: ResearchProject,
        context: dict[str, Any] | None = None,
        *,
        authority_reference: ExecutionAuthorityReference | None = None,
        organization_id: str | None = None,
        execution_policy: RoutingExecutionPolicy | None = None,
    ) -> str:
        if execution_policy is not None and execution_policy.fixture_mode:
            raise ValueError(
                "fixture execution requires the direct service with a fixture_result"
            )
        try:
            workflow = cast(
                RoutedResearchWorkflow,
                self.component_registry.resolve(ROUTED_RESEARCH_WORKFLOW_KEY),
            )
        except UnknownRegistryKeyError:
            workflow = execute_routed_research
        if execution_policy is None:
            return await workflow(
                self.backend, project, context, authority_reference, organization_id
            )
        return await workflow(
            self.backend,
            project,
            context,
            authority_reference,
            organization_id,
            execution_policy=execution_policy,
        )

    async def get_execution_status(
        self, execution_id: str, *, organization_id: str | None = None
    ) -> Any:
        return await self.backend.get_execution_status(
            execution_id, organization_id=organization_id
        )

    async def get_execution_results(
        self,
        execution_id: str,
        *,
        organization_id: str | None = None,
    ) -> dict[str, Any] | None:
        return await self.backend.get_execution_results(
            execution_id, organization_id=organization_id
        )

    async def resume_execution(
        self, project_id: UUID, *, organization_id: str | None = None
    ) -> None:
        return await self.backend.resume_execution(
            project_id, organization_id=organization_id
        )

    def _agents(self) -> AgentExecutionBackend:
        if self.agent_backend is None:
            raise TypeError("Research kernel was not composed for agent execution")
        return self.agent_backend

    async def execute_single_agent(
        self,
        agent_type: AgentType,
        request: AgentExecutionRequest,
        *,
        authority: ExecutionAuthorityBinding | None = None,
    ) -> AgentExecutionResponse:
        backend = self._agents()
        try:
            workflow = cast(
                DirectAgentWorkflow,
                self.component_registry.resolve(DIRECT_AGENT_WORKFLOW_KEY),
            )
        except UnknownRegistryKeyError:
            return await backend.execute_single_agent(
                agent_type, request, authority=authority
            )
        return await workflow(backend, agent_type, request, authority=authority)

    async def execute_chain_of_agents(
        self,
        request: ChainOfAgentsRequest,
        *,
        authority: ExecutionAuthorityBinding | None = None,
    ) -> ChainOfAgentsResponse:
        backend = self._agents()
        try:
            workflow = cast(
                AgentChainWorkflow,
                self.component_registry.resolve(AGENT_CHAIN_WORKFLOW_KEY),
            )
        except UnknownRegistryKeyError:
            return await backend.execute_chain_of_agents(request, authority=authority)
        return await workflow(backend, request, authority=authority)

    async def execute_mixture_of_agents(
        self,
        request: MixtureOfAgentsRequest,
        *,
        authority: ExecutionAuthorityBinding | None = None,
    ) -> MixtureOfAgentsResponse:
        backend = self._agents()
        try:
            workflow = cast(
                AgentMixtureWorkflow,
                self.component_registry.resolve(AGENT_MIXTURE_WORKFLOW_KEY),
            )
        except UnknownRegistryKeyError:
            return await backend.execute_mixture_of_agents(request, authority=authority)
        return await workflow(backend, request, authority=authority)

    async def get_agent_list(self) -> list[AgentInfo]:
        return await self._agents().get_agent_list()

    async def get_agent_metrics(
        self,
        agent_type: AgentType,
        *,
        organization_id: str | None = None,
    ) -> AgentMetricsResponse:
        return await self._agents().get_agent_metrics(
            agent_type, organization_id=organization_id
        )

    async def get_agent_health(
        self,
        agent_type: AgentType,
        *,
        organization_id: str | None = None,
    ) -> AgentHealthStatus:
        return await self._agents().get_agent_health(
            agent_type, organization_id=organization_id
        )

    async def get_service_stats(
        self, *, organization_id: str | None = None
    ) -> dict[str, Any]:
        return await self._agents().get_service_stats(organization_id=organization_id)

    async def get_active_execution_snapshot(
        self, *, organization_id: str
    ) -> tuple[dict[str, dict[str, Any]], int]:
        return await self._agents().get_active_execution_snapshot(
            organization_id=organization_id
        )


ApplicationResearchKernel: TypeAlias = ResearchKernel[..., str]


def compose_application_research_kernel(
    backend: ResearchExecutionBackend,
    agent_backend: AgentExecutionBackend | None = None,
) -> ApplicationResearchKernel:
    """Compose a canonical kernel over the existing execution implementation."""

    registry = getattr(backend, "component_registry", None)
    if not isinstance(registry, TypedRegistry):
        registry = getattr(backend, "supervisor_registry", None)
    if not isinstance(registry, TypedRegistry):
        # Lightweight compatibility fakes predate the typed registry. They remain
        # substitutable at the HTTP boundary without becoming production catalogs.
        registry = TypedRegistry()
    agent_registry = getattr(agent_backend, "component_registry", None)
    if isinstance(agent_registry, TypedRegistry) and agent_registry is not registry:
        raise TypeError(
            "Research and agent execution backends must share one component registry"
        )
    return ResearchKernel(
        executor=_ApplicationKernelAdapter(backend, registry, agent_backend),
        registry=registry,
    )


def _execution_adapter(
    kernel: ApplicationResearchKernel,
) -> _ApplicationKernelAdapter:
    """Return the adapter owned by a composed application kernel."""

    adapter = kernel.executor
    if not isinstance(adapter, _ApplicationKernelAdapter):
        raise TypeError("Research kernel was not composed for direct execution")
    return adapter


def get_application_research_kernel(
    request: Request,
    backend: Annotated[
        ResearchExecutionBackend,
        Depends(get_application_direct_execution_service),
    ],
) -> ApplicationResearchKernel:
    """Resolve the lifespan-owned kernel or adapt an overridden legacy backend."""

    kernel = getattr(request.app.state, "research_kernel", None)
    if isinstance(kernel, ResearchKernel):
        adapter = kernel.executor
        if (
            isinstance(adapter, _ApplicationKernelAdapter)
            and adapter.backend is backend
        ):
            return cast(ApplicationResearchKernel, kernel)

    # Existing test and integration clients override the established direct
    # execution dependency, including raw ASGI clients that do not run lifespan.
    return compose_application_research_kernel(backend)


def get_application_agent_research_kernel(
    request: Request,
    backend: Annotated[
        AgentExecutionBackend,
        Depends(get_application_agent_execution_service),
    ],
) -> ApplicationResearchKernel:
    """Resolve the app kernel or adapt an overridden agent backend."""

    kernel = getattr(request.app.state, "research_kernel", None)
    if isinstance(kernel, ResearchKernel):
        adapter = kernel.executor
        if isinstance(adapter, _ApplicationKernelAdapter):
            if adapter.agent_backend is backend:
                return cast(ApplicationResearchKernel, kernel)
            return compose_application_research_kernel(adapter.backend, backend)

    return get_legacy_agent_research_kernel(backend)


def get_legacy_research_kernel() -> ApplicationResearchKernel:
    """Retain direct-call compatibility outside FastAPI dependency injection."""

    from .direct_execution_service import get_direct_execution_service

    return compose_application_research_kernel(get_direct_execution_service())


def get_legacy_agent_research_kernel(
    backend: AgentExecutionBackend | None = None,
) -> ApplicationResearchKernel:
    """Retain direct-call and raw-ASGI compatibility for legacy agent clients."""

    from .agent_execution_service import get_agent_execution_service
    from .direct_execution_service import get_direct_execution_service

    return compose_application_research_kernel(
        get_direct_execution_service(),
        backend if backend is not None else get_agent_execution_service(),
    )


def get_kernel_agent_operations(
    kernel: ApplicationResearchKernel,
) -> AgentKernelOperations:
    """Return stateless agent methods owned by the canonical kernel adapter."""

    adapter = _execution_adapter(kernel)
    adapter._agents()
    return adapter


@dataclass(frozen=True, slots=True)
class StartResult:
    """Outcome of admitting or replaying a research execution."""

    execution_id: str
    run_id: str | None
    project_id: str
    status: str
    replayed: bool
    execution_status: Any = None


async def start_intelligent_research(
    kernel: ApplicationResearchKernel,
    *,
    tenant: TenantContext,
    query: str,
    domains: Sequence[str] | None,
    authority_reference: ExecutionAuthorityReference | None,
    context: dict[str, Any] | None = None,
) -> StartResult:
    """Admit or replay a research execution via the canonical kernel.

    Shared by REST (``POST /api/v1/query/research``) and MCP
    (``start_research``). Because a fresh ``ResearchProject`` UUID is minted
    per call, a replayed execution carries the originally admitted project id,
    yielding ``replayed = status.project_id != str(project.id)``.
    """
    from src.models.research_project import ResearchDepth, ResearchQuery, ResearchScope

    project = ResearchProject(
        title=f"API Query: {query[:50]}...",
        query=ResearchQuery(
            text=query,
            domains=normalize_research_domains(domains),
            depth_level=ResearchDepth.COMPREHENSIVE.value,
        ),
        user_id=tenant.user_id,
        scope=ResearchScope(),
    )

    execution_id = await kernel.execute(
        project,
        context=dict(context) if context is not None else {},
        authority_reference=authority_reference,
        organization_id=tenant.organization_id,
    )

    execution_status = await get_kernel_execution_status(
        kernel,
        execution_id,
        organization_id=tenant.organization_id,
    )

    status_project_id = getattr(execution_status, "project_id", None)
    replayed = bool(status_project_id) and status_project_id != str(project.id)
    effective_project_id = (
        str(status_project_id) if status_project_id else str(project.id)
    )

    return StartResult(
        execution_id=execution_id,
        run_id=getattr(execution_status, "run_id", None),
        project_id=effective_project_id,
        status=getattr(execution_status, "status", None) or "pending",
        replayed=replayed,
        execution_status=execution_status,
    )


def _resolve_authority_resolver(
    kernel: ApplicationResearchKernel,
    authority_resolver: Any | None,
) -> Any:
    resolver = authority_resolver
    if resolver is None:
        backend = getattr(kernel.executor, "backend", None)
        resolver = getattr(backend, "execution_authority_resolver", None)
    if resolver is None or not callable(
        getattr(resolver, "mint_authority_from_template", None)
    ):
        raise ExecutionAuthorityUnavailableError("execution authority is unavailable")
    return resolver


async def mint_and_start_research(
    kernel: ApplicationResearchKernel,
    *,
    tenant: TenantContext,
    template_authority_id: str,
    template_authority_version: str,
    request_id: str,
    query: str,
    domains: Sequence[str] | None,
    authority_resolver: Any | None = None,
    on_minted: Callable[[str, str], None] | None = None,
) -> tuple[StartResult, str, str]:
    """Deterministically mint a single-run authority from a template and start it."""
    resolver = _resolve_authority_resolver(kernel, authority_resolver)
    minted = await resolver.mint_authority_from_template(
        ExecutionAuthorityReference(
            authority_id=template_authority_id,
            authority_version=template_authority_version,
        ),
        organization_id=tenant.organization_id,
        user_id=tenant.user_id,
        request_id=request_id,
    )
    if on_minted is not None:
        on_minted(minted.authority_id, minted.authority_version)

    start_result = await start_intelligent_research(
        kernel,
        tenant=tenant,
        query=query,
        domains=domains,
        authority_reference=ExecutionAuthorityReference(
            authority_id=minted.authority_id,
            authority_version=minted.authority_version,
        ),
    )
    return start_result, minted.authority_id, minted.authority_version


async def get_kernel_execution_status(
    kernel: ApplicationResearchKernel,
    execution_id: str,
    *,
    organization_id: str | None = None,
) -> Any:
    """Read status through the adapter owned by the canonical kernel."""

    return await _execution_adapter(kernel).get_execution_status(
        execution_id, organization_id=organization_id
    )


async def get_kernel_execution_results(
    kernel: ApplicationResearchKernel,
    execution_id: str,
    *,
    organization_id: str | None = None,
) -> dict[str, Any] | None:
    """Read results through the adapter owned by the canonical kernel."""

    raw = await _execution_adapter(kernel).get_execution_results(
        execution_id, organization_id=organization_id
    )
    if raw is None:
        return None
    return cast(dict[str, Any], public_report_content(raw))


async def resume_kernel_execution(
    kernel: ApplicationResearchKernel,
    project_id: UUID,
    *,
    organization_id: str | None = None,
) -> None:
    """Refuse to resume through the adapter owned by the canonical kernel.

    Returns ``None`` for a project the caller cannot see; otherwise raises
    ``ResumeUnsupportedError``.
    """

    return await _execution_adapter(kernel).resume_execution(
        project_id, organization_id=organization_id
    )


def _recorded_plan_summary(exec_status: Any) -> dict[str, Any] | None:
    """Expose opaque identifiers and numeric budgets for plan-backed runs."""
    plan = getattr(exec_status, "execution_plan", None)
    if plan is None:
        return None
    decision = plan.routing_decision
    budget = decision.budget
    return {
        "execution_plan_id": str(plan.execution_plan_id),
        "plan_version": plan.plan_version,
        "collaboration_mode": decision.collaboration_mode.value,
        "primary_provider": str(decision.provider_model_policy.primary.provider),
        "primary_model": str(decision.provider_model_policy.primary.model),
        "budget": {
            "max_cost_usd": float(budget.max_cost_usd),
            "max_total_tokens": budget.max_total_tokens,
            "max_tool_invocations": budget.max_tool_invocations,
            "max_parallel_tasks": budget.max_parallel_tasks,
            "max_attempts_per_task": budget.max_attempts_per_task,
            "task_timeout_seconds": budget.task_timeout_seconds,
        },
    }


def execution_status_payload(
    execution_id: str,
    exec_status: Any,
) -> dict[str, Any]:
    """Build the shared status payload served by both REST and MCP."""
    return {
        "execution_id": execution_id,
        "run_id": getattr(exec_status, "run_id", None),
        "status": exec_status.status,
        "progress_percentage": exec_status.progress_percentage,
        "current_phase": exec_status.current_phase,
        "supervisor_type": exec_status.supervisor_type,
        "workers_used": exec_status.workers_used,
        "routing_decision": exec_status.routing_decision,
        "execution_plan": _recorded_plan_summary(exec_status),
        "execution_time_seconds": exec_status.execution_time_seconds,
        "errors": public_execution_errors(
            getattr(exec_status, "errors", None),
            failure_code=getattr(exec_status, "failure_code", None),
        ),
        "timestamp": datetime.now(UTC).isoformat(),
    }


def _label_external_content(value: Any) -> Any:
    """Mark retrieved source objects with ``external_untrusted`` without mutating inputs."""
    trust_value = TrustClassification.EXTERNAL_UNTRUSTED.value
    if isinstance(value, dict):
        labeled: dict[str, Any] = {}
        for key, item in value.items():
            if key == "sources" and isinstance(item, list):
                labeled[key] = [
                    {**_label_external_content(src), "trust": trust_value}
                    if isinstance(src, dict)
                    else _label_external_content(src)
                    for src in item
                ]
            else:
                labeled[key] = _label_external_content(item)
        return labeled
    if isinstance(value, list):
        return [_label_external_content(item) for item in value]
    return deepcopy(value)


def _summarize_claim_verdicts(rows: list[tuple[str, Any]]) -> dict[str, Any]:
    counts = {
        "supported": 0,
        "partially_supported": 0,
        "disputed": 0,
        "unsupported": 0,
    }
    if not rows:
        return {
            "verified": False,
            "status": "unverified",
            "reason": "no_claim_support_records",
            "counts": counts,
            "claims": [],
        }

    claims: list[dict[str, Any]] = []
    for claim_id, row in rows:
        row_status = str(row.status)
        if row_status in counts:
            counts[row_status] += 1
        claims.append(
            {
                "claim_id": claim_id,
                "claim_text": row.claim_text,
                "status": row_status,
                "absent_evidence_reason": row.absent_evidence_reason,
                "evidence_count": int(row.evidence_count),
            }
        )
    verified = (counts["supported"] + counts["partially_supported"]) > 0
    return {
        "verified": verified,
        "status": "verified" if verified else "unverified",
        "counts": counts,
        "claims": claims,
    }


async def build_research_results_payload(
    kernel: ApplicationResearchKernel,
    execution_id: str,
    *,
    organization_id: str,
    session_factory: Callable[[], Any] | None = None,
) -> dict[str, Any] | None:
    """Build the tenant-scoped results payload with run_id, trust labels, and claim verdicts."""
    if not organization_id:
        raise ValueError("organization_id is required")

    results = await get_kernel_execution_results(
        kernel, execution_id, organization_id=organization_id
    )
    if results is None:
        return None

    exec_status = await get_kernel_execution_status(
        kernel, execution_id, organization_id=organization_id
    )
    run_id: str | None = (
        getattr(exec_status, "run_id", None) if exec_status is not None else None
    )

    public_claims: list[tuple[str, Any]] = []
    if session_factory is not None and run_id:
        from src.models.db.session import tenant_session
        from src.repositories.artifact_repository import ArtifactRepository
        from src.repositories.claim_support_repository import ClaimSupportRepository
        from src.repositories.run_config_snapshot_repository import (
            RunConfigSnapshotRepository,
        )
        from src.repositories.tenant_scope import normalize_organization_id

        normalized_org = normalize_organization_id(organization_id)
        async with tenant_session(session_factory, normalized_org) as session:
            claim_rows = await ClaimSupportRepository(
                session
            ).list_claim_supports_for_run(
                run_id,
                organization_id=normalized_org,
                latest_per_claim=True,
            )
            artifacts_by_id = (
                await ArtifactRepository(session).get_artifacts_by_ids(
                    [row.artifact_id for row in claim_rows],
                    organization_id=normalized_org,
                )
                if claim_rows
                else {}
            )
            snapshot = (
                await RunConfigSnapshotRepository(session).get_by_run(
                    run_id, organization_id=normalized_org
                )
                if claim_rows
                else None
            )
            pinned_versions = snapshot.pinned_versions if snapshot is not None else None
            public_claims = public_claim_support_rows(
                claim_rows,
                artifacts_by_id,
                pinned_versions_by_run={run_id: pinned_versions},
            )

    return {
        "execution_id": execution_id,
        "run_id": run_id,
        "content_trust": TrustClassification.EXTERNAL_UNTRUSTED.value,
        "results": _label_external_content(results),
        "claim_verdicts": _summarize_claim_verdicts(public_claims),
    }


__all__ = [
    "AgentExecutionBackend",
    "AgentKernelOperations",
    "ApplicationResearchKernel",
    "ExecutionAuthorityError",
    "ExecutionAuthorityUnavailableError",
    "ResearchExecutionBackend",
    "RunAdmissionError",
    "RunCapExceededError",
    "RunParamsConflictError",
    "StartResult",
    "build_research_results_payload",
    "compose_application_research_kernel",
    "execution_status_payload",
    "get_application_agent_research_kernel",
    "get_application_research_kernel",
    "get_kernel_agent_operations",
    "get_kernel_execution_results",
    "get_kernel_execution_status",
    "get_legacy_agent_research_kernel",
    "get_legacy_research_kernel",
    "mint_and_start_research",
    "research_query_sha256",
    "resume_kernel_execution",
    "start_intelligent_research",
]
