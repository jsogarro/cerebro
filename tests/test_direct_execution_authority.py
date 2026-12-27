"""Pre-dispatch authority enforcement for direct execution."""

from datetime import UTC, datetime, timedelta
from decimal import Decimal
from unittest.mock import AsyncMock, Mock

import pytest

from src.ai_brain.integration.execution_plan_topology import (
    ExecutionPlanTopologyExecutor,
)
from src.ai_brain.router.execution_plan_compiler import ExecutionPlanCompiler
from src.ai_brain.router.masr import MASRouter
from src.ai_brain.router.routing_types import (
    RoutingExecutionPolicy,
    RoutingStrategy,
    WorkflowShape,
    WorkflowShapeUnsupportedError,
)
from src.api.services.direct_execution_service import DirectExecutionService
from src.api.services.execution_authority_resolver import (
    ExecutionAuthorityRequiredError,
    ExecutionAuthorityUnavailableError,
    MappingExecutionAuthorityResolver,
)
from src.core.contracts import (
    CollaborationMode,
    ExecutionBudget,
    FallbackMode,
    ProviderModelPolicy,
    ProviderModelRoute,
    RoutingEdge,
    WorkerAssignment,
)
from src.models.execution_authority import (
    ExecutionAuthorityBinding,
    ExecutionAuthorityReference,
)
from src.models.research_project import (
    ResearchDepth,
    ResearchProject,
    ResearchQuery,
    ResearchScope,
)


class _Allocation:
    supervisor_type = "research"

    def __init__(self) -> None:
        self.worker_types = ["literature", "synthesis"]


class _Model:
    provider = "gemini"
    model_name = "gemini-2.5-pro"


class _Optimization:
    primary_model = _Model()
    fallback_models: list[object] = []


class _Complexity:
    domains = ["research"]


class _Decision:
    routing_strategy = RoutingStrategy.BALANCED
    collaboration_mode = CollaborationMode.HIERARCHICAL
    optimization_result = _Optimization()
    complexity_analysis = _Complexity()

    def __init__(self) -> None:
        # Per instance: tests mutate it, and a class-level one leaks across tests.
        self.agent_allocation = _Allocation()


def _binding() -> ExecutionAuthorityBinding:
    now = datetime(2026, 7, 28, tzinfo=UTC)
    return ExecutionAuthorityBinding.create_for_test(
        authority_id="authority-1",
        authority_version="1",
        run_id="run-1",
        workflow_definition_id="workflow-1",
        routing_policy_id="policy-1",
        strategy="balanced",
        collaboration_mode="hierarchical",
        domains=("research",),
        supervisor_id="supervisor-1",
        supervisor_type="research",
        workers=(
            WorkerAssignment(
                worker_id="worker-1",
                worker_type="literature",
                objective="Find sources",
                output_schema={},
                permission_scopes=(),
                tool_allowlist=(),
            ),
            WorkerAssignment(
                worker_id="worker-2",
                worker_type="synthesis",
                objective="Synthesize",
                output_schema={},
                permission_scopes=(),
                tool_allowlist=(),
            ),
        ),
        edges=(
            RoutingEdge(
                source_node_id="supervisor-1",
                target_node_id="worker-1",
                relation="delegates",
            ),
        ),
        provider_model_policy=ProviderModelPolicy(
            primary=ProviderModelRoute(provider="gemini", model="gemini-2.5-pro"),
            fallback_mode=FallbackMode.FAIL_CLOSED,
            fallbacks=(),
            provider_allowlist=("gemini",),
            model_allowlist=("gemini-2.5-pro",),
        ),
        budget=ExecutionBudget(
            max_cost_usd=Decimal("1.00"),
            max_total_tokens=1000,
            max_tool_invocations=0,
            max_parallel_tasks=2,
            max_attempts_per_task=1,
            task_timeout_seconds=60,
        ),
        stop_conditions=("complete",),
        evaluator_requirements=(),
        deadline=now + timedelta(minutes=5),
        compiled_at=now,
    )


def _project(text: str = "Research the authority boundary") -> ResearchProject:
    return ResearchProject(
        title="Authority test project",
        query=ResearchQuery(
            text=text,
            domains=["research"],
            depth_level=ResearchDepth.COMPREHENSIVE,
        ),
        user_id="user-1",
        scope=ResearchScope(max_sources=1),
    )


# Authority resolution is tenant-scoped, so starting an execution names the
# organization that owns the binding ``_binding`` builds.
OWNING_ORGANIZATION = "tenant-1"


def _service(
    *, resolver: object | None = None
) -> tuple[DirectExecutionService, AsyncMock]:
    router = AsyncMock()
    router.route.return_value = _Decision()
    bridge = AsyncMock()
    bridge.admit_execution_plan = Mock()
    bridge.health_check.return_value = {"status": "healthy"}
    supervisor_factory = Mock()
    supervisor_factory.health_check = AsyncMock(return_value={"status": "healthy"})
    return (
        DirectExecutionService(
            masr_router=router,
            supervisor_bridge=bridge,
            supervisor_factory=supervisor_factory,
            execution_authority_resolver=resolver,
            execution_plan_compiler=ExecutionPlanCompiler(),
        ),
        router,
    )


@pytest.mark.asyncio
async def test_missing_authority_fails_before_masr_state_or_task_creation() -> None:
    service, router = _service()

    with pytest.raises(ExecutionAuthorityRequiredError):
        await service.start_research_execution(_project())

    router.route.assert_not_called()
    assert service.active_executions == {}
    assert service.execution_stats["total_executions"] == 0
    assert service._background_tasks == set()


@pytest.mark.asyncio
async def test_unknown_authority_fails_before_masr_state_or_task_creation() -> None:
    service, router = _service(resolver=MappingExecutionAuthorityResolver({}))

    with pytest.raises(ExecutionAuthorityUnavailableError):
        await service.start_research_execution(
            _project(),
            authority_reference=ExecutionAuthorityReference(
                authority_id="unknown", authority_version="1"
            ),
            organization_id=OWNING_ORGANIZATION,
        )

    router.route.assert_not_called()
    assert service.active_executions == {}
    assert service.execution_stats["total_executions"] == 0
    assert service._background_tasks == set()


@pytest.mark.asyncio
async def test_valid_authority_resolves_routes_and_compiles_once_before_recording_plan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    binding = _binding()
    resolver = Mock()
    resolver.resolve.side_effect = lambda reference, organization_id=None: binding
    service, router = _service(resolver=resolver)
    events: list[str] = []
    router.route.side_effect = lambda **_kwargs: events.append("route") or _Decision()
    original_compile = service.execution_plan_compiler.compile
    compile_spy = Mock(
        side_effect=lambda proposal, authority: (
            events.append("compile") or original_compile(proposal, authority)
        )
    )
    monkeypatch.setattr(service.execution_plan_compiler, "compile", compile_spy)
    resolver.resolve.side_effect = lambda reference, organization_id=None: (
        events.append("resolve") or binding
    )

    execution_id = await service.start_research_execution(
        _project(),
        authority_reference=ExecutionAuthorityReference(
            authority_id="authority-1", authority_version="1"
        ),
        organization_id=OWNING_ORGANIZATION,
    )

    router.route.assert_awaited_once()
    resolver.resolve.assert_called_once()
    compile_spy.assert_called_once()
    assert events == ["resolve", "route", "compile"]
    assert service.active_executions[execution_id].execution_plan is not None
    assert service.execution_stats["total_executions"] == 1
    await service.close()


@pytest.mark.asyncio
async def test_compiler_mismatch_fails_before_state_or_task_creation() -> None:
    binding = _binding()
    resolver = MappingExecutionAuthorityResolver({("authority-1", "1"): binding})
    service, router = _service(resolver=resolver)
    proposal = _Decision()
    proposal.agent_allocation.worker_types = ["untrusted-worker"]
    router.route.return_value = proposal

    with pytest.raises(ValueError, match="worker types"):
        await service.start_research_execution(
            _project(),
            authority_reference=ExecutionAuthorityReference(
                authority_id="authority-1", authority_version="1"
            ),
            organization_id=OWNING_ORGANIZATION,
        )

    router.route.assert_awaited_once()
    assert service.active_executions == {}
    assert service.execution_stats["total_executions"] == 0
    assert service._background_tasks == set()


def test_decisions_do_not_share_an_allocation() -> None:
    first = _Decision()
    first.agent_allocation.worker_types = ["mutated"]

    assert _Decision().agent_allocation.worker_types == ["literature", "synthesis"]


def _single_worker_fast_path_binding(
    *,
    provider: str = "deepseek",
    model: str = "deepseek-v3",
    provider_allowlist: tuple[str, ...] | None = None,
    model_allowlist: tuple[str, ...] | None = None,
) -> ExecutionAuthorityBinding:
    now = datetime.now(UTC)
    return ExecutionAuthorityBinding.create_for_test(
        authority_id="fast-path-authority",
        authority_version="1",
        run_id="fast-path-run",
        workflow_definition_id="research.single-worker",
        routing_policy_id="research.single-worker.policy",
        strategy="balanced",
        collaboration_mode="fast_path",
        domains=("research",),
        supervisor_id=None,
        supervisor_type=None,
        workers=(
            WorkerAssignment(
                worker_id="worker-1",
                worker_type="literature_review",
                objective="Review sources",
                output_schema={},
                permission_scopes=(),
                tool_allowlist=(),
            ),
        ),
        edges=(),
        provider_model_policy=ProviderModelPolicy(
            primary=ProviderModelRoute(provider=provider, model=model),
            fallback_mode=FallbackMode.FAIL_CLOSED,
            fallbacks=(),
            provider_allowlist=provider_allowlist or (provider,),
            model_allowlist=model_allowlist or (model,),
        ),
        budget=ExecutionBudget(
            max_cost_usd=Decimal("1.00"),
            max_total_tokens=10_000,
            max_tool_invocations=5,
            max_parallel_tasks=1,
            max_attempts_per_task=1,
            task_timeout_seconds=60,
        ),
        stop_conditions=("complete",),
        evaluator_requirements=(),
        deadline=now + timedelta(minutes=10),
        compiled_at=now,
    )


def _real_masr_service(
    binding: ExecutionAuthorityBinding,
) -> DirectExecutionService:
    topology = ExecutionPlanTopologyExecutor(
        worker_executor=AsyncMock(),
        capability_checker=lambda _worker_type: True,
    )
    bridge = AsyncMock()
    bridge.admit_execution_plan = Mock(side_effect=topology.admit)
    bridge.execute_execution_plan.return_value = Mock(
        output={"ok": True}, workers_used=1
    )
    bridge.health_check.return_value = {"status": "healthy"}
    supervisor_factory = Mock()
    supervisor_factory.health_check = AsyncMock(return_value={"status": "healthy"})

    return DirectExecutionService(
        masr_router=MASRouter(config={"enable_caching": False}),
        supervisor_bridge=bridge,
        supervisor_factory=supervisor_factory,
        execution_authority_resolver=MappingExecutionAuthorityResolver(
            {(binding.authority_id, binding.authority_version): binding}
        ),
        execution_plan_compiler=ExecutionPlanCompiler(),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("fixture_mode", [False, True])
async def test_propose_routing_passes_workflow_shape_derived_from_binding(
    fixture_mode: bool,
) -> None:
    binding = _binding()
    resolver = MappingExecutionAuthorityResolver({("authority-1", "1"): binding})
    service, router = _service(resolver=resolver)
    policy = RoutingExecutionPolicy.fixture() if fixture_mode else None

    try:
        await service.start_research_execution(
            _project(),
            authority_reference=ExecutionAuthorityReference(
                authority_id="authority-1", authority_version="1"
            ),
            organization_id=OWNING_ORGANIZATION,
            execution_policy=policy,
        )

        router.route.assert_awaited_once()
        kwargs = router.route.call_args.kwargs
        assert kwargs.get("shape") == WorkflowShape(
            strategy="balanced",
            domains=("research",),
            collaboration_mode=CollaborationMode.HIERARCHICAL,
            worker_types=("literature", "synthesis"),
            provider_allowlist=("gemini",),
        )
        if fixture_mode:
            assert kwargs.get("execution_policy") is policy
        else:
            assert "execution_policy" not in kwargs
    finally:
        await service.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "query_text",
    [
        "What is photosynthesis?",
        "Compare sparse attention mechanisms in peer-reviewed research papers and synthesize methodological limitations.",
    ],
)
async def test_real_masr_router_admits_single_worker_fast_path_authority(
    query_text: str,
) -> None:
    binding = _single_worker_fast_path_binding()
    service = _real_masr_service(binding)

    try:
        execution_id = await service.start_research_execution(
            _project(query_text),
            authority_reference=ExecutionAuthorityReference(
                authority_id=binding.authority_id,
                authority_version=binding.authority_version,
            ),
            organization_id=OWNING_ORGANIZATION,
        )

        plan = service.active_executions[execution_id].execution_plan
        assert plan is not None
        assert plan.routing_decision.collaboration_mode is CollaborationMode.FAST_PATH
        assert [w.worker_type for w in plan.routing_decision.workers] == [
            "literature_review"
        ]
        assert plan.routing_decision.provider_model_policy.fallbacks == ()
    finally:
        await service.close()


@pytest.mark.asyncio
async def test_real_masr_router_narrows_to_primary_provider_when_allowlist_has_multiple() -> (
    None
):
    binding = _single_worker_fast_path_binding(
        provider="gemini",
        model="gemini-2.5-flash",
        provider_allowlist=("deepseek", "gemini"),
        model_allowlist=("deepseek-v3", "gemini-2.5-flash"),
    )
    service = _real_masr_service(binding)

    try:
        execution_id = await service.start_research_execution(
            _project("Summarize recent literature on sleep and memory"),
            authority_reference=ExecutionAuthorityReference(
                authority_id=binding.authority_id,
                authority_version=binding.authority_version,
            ),
            organization_id=OWNING_ORGANIZATION,
        )

        plan = service.active_executions[execution_id].execution_plan
        assert plan is not None
        assert plan.routing_decision.provider_model_policy.primary.provider == "gemini"
        assert (
            plan.routing_decision.provider_model_policy.primary.model
            == "gemini-2.5-flash"
        )
    finally:
        await service.close()


@pytest.mark.asyncio
async def test_real_masr_router_admits_hierarchical_authority_with_no_fallbacks() -> (
    None
):
    now = datetime.now(UTC)
    binding = ExecutionAuthorityBinding.create_for_test(
        authority_id="hier-authority",
        authority_version="1",
        run_id="hier-run",
        workflow_definition_id="workflow-hier",
        routing_policy_id="policy-hier",
        strategy="quality_focused",
        collaboration_mode="hierarchical",
        domains=("research",),
        supervisor_id="supervisor-1",
        supervisor_type="research",
        workers=(
            WorkerAssignment(
                worker_id="worker-1",
                worker_type="literature_review",
                objective="Find sources",
                output_schema={},
                permission_scopes=(),
                tool_allowlist=(),
            ),
            WorkerAssignment(
                worker_id="worker-2",
                worker_type="synthesis",
                objective="Synthesize",
                output_schema={},
                permission_scopes=(),
                tool_allowlist=(),
            ),
        ),
        edges=(
            RoutingEdge(
                source_node_id="supervisor-1",
                target_node_id="worker-1",
                relation="delegates",
            ),
            RoutingEdge(
                source_node_id="supervisor-1",
                target_node_id="worker-2",
                relation="delegates",
            ),
        ),
        provider_model_policy=ProviderModelPolicy(
            primary=ProviderModelRoute(provider="deepseek", model="deepseek-v3"),
            fallback_mode=FallbackMode.FAIL_CLOSED,
            fallbacks=(),
            provider_allowlist=("deepseek",),
            model_allowlist=("deepseek-v3",),
        ),
        budget=ExecutionBudget(
            max_cost_usd=Decimal("1.00"),
            max_total_tokens=10_000,
            max_tool_invocations=5,
            max_parallel_tasks=2,
            max_attempts_per_task=1,
            task_timeout_seconds=60,
        ),
        stop_conditions=("complete",),
        evaluator_requirements=(),
        deadline=now + timedelta(minutes=10),
        compiled_at=now,
    )
    service = _real_masr_service(binding)

    try:
        execution_id = await service.start_research_execution(
            _project(
                "Compare sparse attention mechanisms in peer-reviewed research papers and synthesize limitations."
            ),
            authority_reference=ExecutionAuthorityReference(
                authority_id="hier-authority", authority_version="1"
            ),
            organization_id=OWNING_ORGANIZATION,
        )

        plan = service.active_executions[execution_id].execution_plan
        assert plan is not None
        assert (
            plan.routing_decision.collaboration_mode is CollaborationMode.HIERARCHICAL
        )
        assert plan.routing_decision.provider_model_policy.fallbacks == ()
    finally:
        await service.close()


@pytest.mark.asyncio
async def test_real_masr_router_rejects_out_of_domain_query_before_admission() -> None:
    binding = _single_worker_fast_path_binding()
    service = _real_masr_service(binding)

    try:
        with pytest.raises(WorkflowShapeUnsupportedError, match="domain"):
            await service.start_research_execution(
                _project("Write a blog post and analyze our quarterly revenue data"),
                authority_reference=ExecutionAuthorityReference(
                    authority_id=binding.authority_id,
                    authority_version=binding.authority_version,
                ),
                organization_id=OWNING_ORGANIZATION,
            )

        assert service.active_executions == {}
        assert service.execution_stats["total_executions"] == 0
        assert service._background_tasks == set()
    finally:
        await service.close()
