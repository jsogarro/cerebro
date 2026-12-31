"""Admission cap counts in-flight executions, not finished ones (issue #143)."""

import asyncio
import dataclasses
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.api.services.direct_execution_service import (
    DirectExecutionService,
    ExecutionStatus,
)
from src.api.services.execution_authority_resolver import (
    PersistedExecutionAuthorityResolver,
)
from src.models.execution_authority import ExecutionAuthorityReference
from tests.test_direct_execution_authority import (
    OWNING_ORGANIZATION,
    _binding,
    _Decision,
    _project,
    _service,
)


def _capacity_service(
    cap: int, gate: asyncio.Event | None = None
) -> DirectExecutionService:
    """Service whose resolver mints a fresh run per call; workflow is mocked."""
    base = _binding()
    counter = iter(range(10_000))
    resolver = Mock()
    resolver.resolve.side_effect = lambda reference, organization_id=None: (
        dataclasses.replace(
            base, run=base.run.model_copy(update={"run_id": f"run-{next(counter)}"})
        )
    )
    service, router = _service(resolver=resolver)
    # The authority module's decision shares a mutable class-level allocation
    # that another test rewrites; pin a private one so order cannot matter.
    decision = _Decision()
    decision.agent_allocation = SimpleNamespace(
        supervisor_type="research", worker_types=["literature", "synthesis"]
    )
    router.route.return_value = decision
    service.max_concurrent_executions = cap

    async def fake_workflow(project, execution_status, *args, **kwargs) -> None:
        execution_status.status = "running"
        if gate is not None:
            await gate.wait()
        execution_status.status = "completed"

    service._execute_research_workflow = fake_workflow  # type: ignore[method-assign]
    return service


async def _admit(service: DirectExecutionService) -> str:
    return await service.start_research_execution(
        _project(),
        authority_reference=ExecutionAuthorityReference(
            authority_id="authority-1", authority_version="1"
        ),
        organization_id=OWNING_ORGANIZATION,
    )


async def _drain(service: DirectExecutionService) -> None:
    await asyncio.gather(*list(service._background_tasks))


@pytest.mark.asyncio
async def test_finished_executions_do_not_consume_capacity() -> None:
    service = _capacity_service(cap=50)
    ids = []
    for _ in range(50):
        ids.append(await _admit(service))
        await _drain(service)

    ids.append(await _admit(service))
    ids.append(await _admit(service))
    await _drain(service)

    assert len(set(ids)) == 52
    # Finished runs stay readable.
    assert service.active_executions[ids[0]].status == "completed"
    await service.close()


@pytest.mark.asyncio
async def test_cap_still_refuses_when_genuinely_running() -> None:
    gate = asyncio.Event()
    service = _capacity_service(cap=50, gate=gate)
    for _ in range(50):
        await _admit(service)
    await asyncio.sleep(0)

    with pytest.raises(RuntimeError, match="Maximum concurrent executions"):
        await _admit(service)

    gate.set()
    await _drain(service)
    await _admit(service)  # capacity returns once they finish
    await _drain(service)
    await service.close()


@pytest.mark.asyncio
async def test_cancel_stops_the_running_workflow() -> None:
    service = _capacity_service(cap=50)
    interrupted = asyncio.Event()

    async def workflow(project, execution_status, *args, **kwargs) -> None:
        execution_status.status = "running"
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            interrupted.set()
            raise

    service._execute_research_workflow = workflow  # type: ignore[method-assign]
    execution_id = await _admit(service)
    await asyncio.sleep(0)

    assert await service.cancel_execution(execution_id) is True
    await asyncio.wait_for(interrupted.wait(), timeout=1)

    await asyncio.sleep(0)
    assert not service._background_tasks
    await service.close()


@pytest.mark.asyncio
async def test_cancelled_workflow_task_records_its_cancellation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "src.api.services.direct_execution_service.asdict", lambda _decision: {}
    )
    service, _router = _service()
    started = asyncio.Event()
    recorded: list[str] = []

    async def block(*args, **kwargs):
        started.set()
        await asyncio.Event().wait()

    async def record(execution_status) -> None:
        recorded.append(execution_status.execution_id)

    service.supervisor_bridge.execute_execution_plan = block
    service._record_requested_cancellation = record  # type: ignore[method-assign]
    execution_status = ExecutionStatus(
        execution_id="exec-1", project_id="p", status="pending"
    )
    execution_status._budget_ledger = Mock()
    plan = Mock()
    plan.routing_decision.domains = []
    task = asyncio.create_task(
        service._execute_research_workflow(
            _project(),
            execution_status,
            None,
            None,
            None,
            Mock(),
            plan,
        )
    )
    await asyncio.wait_for(started.wait(), timeout=1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert recorded == ["exec-1"]
    await service.close()


@pytest.mark.asyncio
async def test_admission_loads_an_authority_the_cache_has_not_seen() -> None:
    resolver = PersistedExecutionAuthorityResolver()

    async def load_authority(reference, *, organization_id=None) -> None:
        resolver.cache_binding(_binding())

    resolver.load_authority = load_authority  # type: ignore[method-assign]
    service, router = _service(resolver=resolver)
    router.route.return_value = _Decision()

    async def finished(*args, **kwargs) -> None:
        return None

    service._execute_research_workflow = finished  # type: ignore[method-assign]
    execution_id = await _admit(service)

    assert execution_id in service.active_executions
    await _drain(service)
    await service.close()


@pytest.mark.asyncio
async def test_restored_placeholders_do_not_consume_capacity() -> None:
    service = _capacity_service(cap=1)
    service.active_executions["restored"] = ExecutionStatus(
        execution_id="restored", project_id="p", status="running", restored=True
    )

    await _admit(service)
    await _drain(service)
    await service.close()


# ---------------------------------------------------------------------------
# N7 A: Local capacity reservation, coalescing, scheduling & pre-dispatch checks
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_concurrent_distinct_admissions_paused_at_db_await_never_exceed_capacity() -> (
    None
):
    from src.api.services.launch_errors import map_launch_error

    gate = asyncio.Event()
    entered_admit = asyncio.Event()
    release_admit = asyncio.Event()
    service = _capacity_service(cap=1, gate=gate)

    orig_admit_run = service._admit_run

    async def paused_admit_run(*args, **kwargs) -> None:
        if not entered_admit.is_set():
            entered_admit.set()
            await release_admit.wait()
        await orig_admit_run(*args, **kwargs)

    service._admit_run = paused_admit_run  # type: ignore[method-assign]

    first_task = asyncio.create_task(_admit(service))
    await asyncio.wait_for(entered_admit.wait(), timeout=1.0)

    # Distinct request racing while first is paused at DB await must saturate.
    with pytest.raises(RuntimeError, match="Maximum concurrent executions") as exc_info:
        await _admit(service)
    mapped = map_launch_error(exc_info.value)
    assert mapped.status_code == 429
    assert mapped.detail["code"] == "CAPACITY_SATURATED"

    release_admit.set()
    first_id = await first_task
    assert first_id in service.active_executions

    gate.set()
    await _drain(service)

    # Capacity returns once the first run completes.
    second_id = await _admit(service)
    assert second_id != first_id
    await _drain(service)
    await service.close()


@pytest.mark.asyncio
async def test_abandoned_admission_on_failure_and_cancellation_releases_capacity() -> (
    None
):
    from src.api.services.direct_execution_service import RunAdmissionError

    service = _capacity_service(cap=1)
    entered = asyncio.Event()
    block = asyncio.Event()
    mode = {"behavior": "fail"}
    orig_admit_run = service._admit_run

    async def scripted_admit_run(*args, **kwargs) -> None:
        if mode["behavior"] == "fail":
            raise RunAdmissionError("db unavailable")
        if mode["behavior"] == "block":
            entered.set()
            await block.wait()
        await orig_admit_run(*args, **kwargs)

    service._admit_run = scripted_admit_run  # type: ignore[method-assign]

    # Case A: admission persistence failure releases reservation.
    with pytest.raises(RunAdmissionError):
        await _admit(service)

    # Case B: cancellation while paused at DB await releases reservation.
    mode["behavior"] = "block"
    cancelled_task = asyncio.create_task(_admit(service))
    await asyncio.wait_for(entered.wait(), timeout=1.0)
    cancelled_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await cancelled_task

    # Subsequent admission must succeed.
    mode["behavior"] = "ok"
    exec_id = await _admit(service)
    assert exec_id in service.active_executions
    await _drain(service)
    await service.close()


@pytest.mark.asyncio
async def test_delayed_dispatch_holds_capacity_and_release_frees_it() -> None:
    gate = asyncio.Event()
    service = _capacity_service(cap=1, gate=gate)
    binding = _binding()
    decision = service.masr_router.route.return_value

    admitted = await service.admit_trusted_execution(
        _project(),
        binding,
        decision,
        dispatch=False,
    )

    # Held until scheduled or explicitly released.
    with pytest.raises(RuntimeError, match="Maximum concurrent executions"):
        await _admit(service)

    # Releasing an uncommitted/abandoned admission frees capacity immediately.
    service.release_admitted_execution(admitted)
    admitted2 = await service.admit_trusted_execution(
        _project(),
        dataclasses.replace(
            binding, run=binding.run.model_copy(update={"run_id": "run-delayed-2"})
        ),
        decision,
        dispatch=False,
    )

    # Still held before schedule_admitted_execution.
    with pytest.raises(RuntimeError, match="Maximum concurrent executions"):
        await _admit(service)

    # Transfer once on committed dispatch; re-scheduling is idempotent.
    exec_id = service.schedule_admitted_execution(admitted2)
    assert service.schedule_admitted_execution(admitted2) == exec_id

    # Still saturated while running (transferred, not double-counted).
    with pytest.raises(RuntimeError, match="Maximum concurrent executions"):
        await _admit(service)

    gate.set()
    await _drain(service)

    # Freed once finished.
    final_id = await _admit(service)
    assert final_id != exec_id
    await _drain(service)
    await service.close()


@pytest.mark.asyncio
async def test_scheduling_failure_releases_reservation_without_phantom_work(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = _capacity_service(cap=1)
    real_create_task = asyncio.create_task

    def failing_create_task(coro, *args, **kwargs):
        coro.close()
        raise RuntimeError("scheduler failed")

    monkeypatch.setattr(asyncio, "create_task", failing_create_task)
    with pytest.raises(RuntimeError, match="scheduler failed"):
        await _admit(service)

    # No phantom execution accepted and capacity is free.
    assert service.active_executions == {}
    monkeypatch.setattr(asyncio, "create_task", real_create_task)
    exec_id = await _admit(service)
    assert exec_id in service.active_executions
    await _drain(service)
    await service.close()


@pytest.mark.asyncio
async def test_workflow_launch_coalesces_concurrent_same_key_under_cap_one() -> None:
    from src.ai_brain.router.execution_plan_compiler import ExecutionPlanCompiler
    from src.ai_brain.router.factory import settings_to_router_config
    from src.ai_brain.router.masr import MASRouter
    from src.ai_brain.router.routing_types import RoutingExecutionPolicy
    from src.api.services.workflow_catalog import (
        DEFAULT_RESEARCH_WORKFLOW_ID,
        ExecutableWorkflowCatalog,
        default_workflow_entries,
    )
    from src.api.services.workflow_launch_service import (
        WorkflowIdempotencyConflictError,
        WorkflowLaunchRequest,
        WorkflowLaunchService,
    )
    from src.core.config import get_settings
    from src.core.kernel.component_keys import AGENT_KEYS
    from src.middleware.tenant_context import TenantContext

    entered_admit = asyncio.Event()
    release_admit = asyncio.Event()
    gate = asyncio.Event()

    bridge = Mock()
    bridge.admit_execution_plan = Mock()

    async def slow_exec(*_args, **_kwargs):
        await gate.wait()
        return Mock(output={"summary": "ok"}, workers_used=1, succeeded=True)

    bridge.execute_execution_plan = slow_exec
    exec_service = DirectExecutionService(
        masr_router=MASRouter(
            config=settings_to_router_config(get_settings(), fixture_mode=True)
        ),
        supervisor_bridge=bridge,
        supervisor_factory=Mock(),
        execution_plan_compiler=ExecutionPlanCompiler(),
    )
    exec_service.max_concurrent_executions = 1

    orig_admit_run = exec_service._admit_run

    async def paused_admit_run(*args, **kwargs) -> None:
        if not entered_admit.is_set():
            entered_admit.set()
            await release_admit.wait()
        await orig_admit_run(*args, **kwargs)

    exec_service._admit_run = paused_admit_run  # type: ignore[method-assign]

    catalog = ExecutableWorkflowCatalog(
        default_workflow_entries(), registered_workers=tuple(AGENT_KEYS)
    )
    launch_service = WorkflowLaunchService(catalog, execution_service=exec_service)
    ctx = TenantContext(user_id="user-1", organization_id="org-1")
    req = WorkflowLaunchRequest(
        workflow_id=DEFAULT_RESEARCH_WORKFLOW_ID,
        objective="What is photosynthesis?",
    )

    try:
        winner_task = asyncio.create_task(
            launch_service.launch(
                req,
                tenant_context=ctx,
                idempotency_key="k1",
                execution_policy=RoutingExecutionPolicy.fixture(),
                fixture_result={"summary": "ok"},
            )
        )
        await asyncio.wait_for(entered_admit.wait(), timeout=1.0)

        # Distinct key hits local capacity saturation (429).
        with pytest.raises(RuntimeError, match="Maximum concurrent executions"):
            await launch_service.launch(
                req,
                tenant_context=ctx,
                idempotency_key="k2",
                execution_policy=RoutingExecutionPolicy.fixture(),
                fixture_result={"summary": "ok"},
            )

        # Same key with different objective fails closed with 409.
        with pytest.raises(WorkflowIdempotencyConflictError):
            await launch_service.launch(
                WorkflowLaunchRequest(
                    workflow_id=DEFAULT_RESEARCH_WORKFLOW_ID,
                    objective="Different objective",
                ),
                tenant_context=ctx,
                idempotency_key="k1",
                execution_policy=RoutingExecutionPolicy.fixture(),
                fixture_result={"summary": "ok"},
            )

        # Identical concurrent request coalesces without reserving capacity.
        duplicate_task = asyncio.create_task(
            launch_service.launch(
                req,
                tenant_context=ctx,
                idempotency_key="k1",
                execution_policy=RoutingExecutionPolicy.fixture(),
                fixture_result={"summary": "ok"},
            )
        )
        await asyncio.sleep(0)
        assert not duplicate_task.done()

        release_admit.set()
        res_winner, res_dup = await asyncio.gather(winner_task, duplicate_task)
        assert res_winner.run_id == res_dup.run_id
        assert res_winner.execution_id == res_dup.execution_id
        assert res_winner.replayed is False
        assert res_dup.replayed is True
        assert bridge.admit_execution_plan.call_count == 1

        gate.set()
        await _drain(exec_service)
    finally:
        gate.set()
        release_admit.set()
        await exec_service.close()


@pytest.mark.asyncio
async def test_pre_dispatch_refuses_unconfigured_provider_and_unaffordable_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from decimal import Decimal

    from src.ai_brain.router.execution_plan_compiler import ExecutionPlanCompiler
    from src.ai_brain.router.factory import settings_to_router_config
    from src.ai_brain.router.masr import MASRouter
    from src.api.services.launch_errors import map_launch_error
    from src.api.services.workflow_catalog import (
        DEFAULT_RESEARCH_WORKFLOW_ID,
        ExecutableWorkflowCatalog,
        default_workflow_entries,
    )
    from src.api.services.workflow_launch_service import (
        BudgetHint,
        WorkflowLaunchRejectedError,
        WorkflowLaunchRequest,
        WorkflowLaunchService,
    )
    from src.core.config import get_settings
    from src.core.kernel.component_keys import AGENT_KEYS
    from src.middleware.tenant_context import TenantContext

    bridge = Mock()
    bridge.admit_execution_plan = Mock()
    bridge.execute_execution_plan = Mock()

    # Non-fixture router with unconfigured provider.
    monkeypatch.setattr(
        "src.api.services.direct_execution_service.configured_providers",
        lambda: {
            "deepseek": False,
            "gemini": False,
            "llama": False,
            "openrouter": False,
        },
    )

    exec_service = DirectExecutionService(
        masr_router=MASRouter(
            config=settings_to_router_config(get_settings(), fixture_mode=False)
        ),
        supervisor_bridge=bridge,
        supervisor_factory=Mock(),
        execution_plan_compiler=ExecutionPlanCompiler(),
    )
    catalog = ExecutableWorkflowCatalog(
        default_workflow_entries(), registered_workers=tuple(AGENT_KEYS)
    )
    launch_service = WorkflowLaunchService(catalog, execution_service=exec_service)
    ctx = TenantContext(user_id="user-1", organization_id="org-1")

    try:
        # 1. Unconfigured provider -> refused before dispatch (503 PROVIDER_NOT_CONFIGURED).
        with pytest.raises(Exception) as unconfigured_exc:
            await launch_service.launch(
                WorkflowLaunchRequest(
                    workflow_id=DEFAULT_RESEARCH_WORKFLOW_ID,
                    objective="What is photosynthesis?",
                ),
                tenant_context=ctx,
                idempotency_key="u1",
            )
        mapped = map_launch_error(unconfigured_exc.value)
        assert mapped.status_code == 503
        assert mapped.detail["code"] == "PROVIDER_NOT_CONFIGURED"
        assert bridge.admit_execution_plan.call_count == 0
        assert bridge.execute_execution_plan.call_count == 0

        # 2. Configure provider, submit unaffordable max_cost_usd -> refused before dispatch (422 BUDGET_EXCEEDED).
        monkeypatch.setattr(
            "src.api.services.direct_execution_service.configured_providers",
            lambda: {
                "deepseek": True,
                "gemini": False,
                "llama": False,
                "openrouter": False,
            },
        )
        with pytest.raises(WorkflowLaunchRejectedError) as budget_exc:
            await launch_service.launch(
                WorkflowLaunchRequest(
                    workflow_id=DEFAULT_RESEARCH_WORKFLOW_ID,
                    objective="What is photosynthesis?",
                    budget=BudgetHint(max_cost_usd=Decimal("0.0001")),
                ),
                tenant_context=ctx,
                idempotency_key="b1",
            )
        assert budget_exc.value.http_status == 422
        assert budget_exc.value.code == "BUDGET_EXCEEDED"
        assert bridge.admit_execution_plan.call_count == 0
        assert bridge.execute_execution_plan.call_count == 0
    finally:
        await exec_service.close()


# ---------------------------------------------------------------------------
# N7 combined review fixes: session close/savepoints, post-commit refresh,
# and governed pricing lower bound
# ---------------------------------------------------------------------------


def _make_session_launch_harness():
    import uuid

    from sqlalchemy import create_engine

    from src.ai_brain.router.execution_plan_compiler import ExecutionPlanCompiler
    from src.ai_brain.router.factory import settings_to_router_config
    from src.ai_brain.router.masr import MASRouter
    from src.api.services.workflow_catalog import (
        DEFAULT_RESEARCH_WORKFLOW_ID,
        ExecutableWorkflowCatalog,
        default_workflow_entries,
    )
    from src.api.services.workflow_launch_service import (
        WorkflowLaunchRequest,
        WorkflowLaunchService,
    )
    from src.core.config import get_settings
    from src.core.kernel.component_keys import AGENT_KEYS
    from src.middleware.tenant_context import TenantContext

    engine = create_engine("sqlite:///:memory:")
    bridge = Mock()
    bridge.admit_execution_plan = Mock()

    async def fast_exec(*_args, **_kwargs):
        return Mock(output={"summary": "ok"}, workers_used=1, succeeded=True)

    bridge.execute_execution_plan = fast_exec
    exec_service = DirectExecutionService(
        masr_router=MASRouter(
            config=settings_to_router_config(get_settings(), fixture_mode=True)
        ),
        supervisor_bridge=bridge,
        supervisor_factory=Mock(),
        execution_plan_compiler=ExecutionPlanCompiler(),
    )
    exec_service.max_concurrent_executions = 1

    async def noop(*_args, **_kwargs):
        return None

    exec_service._admit_run = noop  # type: ignore[method-assign]
    exec_service._precheck_daily_spend_cap = noop  # type: ignore[method-assign]

    catalog = ExecutableWorkflowCatalog(
        default_workflow_entries(), registered_workers=tuple(AGENT_KEYS)
    )
    launch_service = WorkflowLaunchService(catalog, execution_service=exec_service)
    launch_service._precheck_launch = noop  # type: ignore[method-assign]
    ctx = TenantContext(user_id="user-1", organization_id=str(uuid.uuid4()))
    req = WorkflowLaunchRequest(
        workflow_id=DEFAULT_RESEARCH_WORKFLOW_ID,
        objective="What is photosynthesis?",
    )
    return engine, exec_service, launch_service, ctx, req


@pytest.mark.asyncio
async def test_session_close_before_root_commit_releases_capacity_and_idempotency_waiters() -> (
    None
):
    from sqlalchemy.orm import Session

    from src.ai_brain.router.routing_types import RoutingExecutionPolicy

    engine, exec_service, launch_service, ctx, req = _make_session_launch_harness()
    try:
        with Session(engine) as sync_sess:
            sync_sess.begin()
            caller_session = SimpleNamespace(sync_session=sync_sess)

            winner = await launch_service.launch(
                req,
                tenant_context=ctx,
                idempotency_key="close-k1",
                execution_policy=RoutingExecutionPolicy.fixture(),
                fixture_result={"summary": "ok"},
                session=caller_session,  # type: ignore[arg-type]
            )
            assert winner.admitted is not None
            assert winner.admitted.execution_id in exec_service._reserved_execution_ids

            waiter_task = asyncio.create_task(
                launch_service.launch(
                    req,
                    tenant_context=ctx,
                    idempotency_key="close-k1",
                    execution_policy=RoutingExecutionPolicy.fixture(),
                    fixture_result={"summary": "ok"},
                )
            )
            await asyncio.sleep(0)
            assert not waiter_task.done()

            # Closing session without commit or explicit rollback skips after_rollback.
            sync_sess.close()

            assert (
                winner.admitted.execution_id not in exec_service._reserved_execution_ids
            )
            waiter_result = await asyncio.wait_for(waiter_task, timeout=1.0)
            assert waiter_result.replayed is False
            await _drain(exec_service)
    finally:
        await exec_service.close()
        engine.dispose()


@pytest.mark.asyncio
async def test_session_savepoint_semantics_for_capacity_and_idempotency_waiters() -> (
    None
):
    from sqlalchemy.orm import Session

    from src.ai_brain.router.routing_types import RoutingExecutionPolicy

    engine, exec_service, launch_service, ctx, req = _make_session_launch_harness()
    try:
        # Case A: Unrelated savepoint rollback after root admission must NOT release
        # capacity or wake waiters before root commit.
        with Session(engine) as sync_sess:
            sync_sess.begin()
            caller_session = SimpleNamespace(sync_session=sync_sess)
            winner = await launch_service.launch(
                req,
                tenant_context=ctx,
                idempotency_key="sp-rollback-k1",
                execution_policy=RoutingExecutionPolicy.fixture(),
                fixture_result={"summary": "ok"},
                session=caller_session,  # type: ignore[arg-type]
            )
            assert winner.admitted is not None
            waiter = asyncio.create_task(
                launch_service.launch(
                    req,
                    tenant_context=ctx,
                    idempotency_key="sp-rollback-k1",
                    execution_policy=RoutingExecutionPolicy.fixture(),
                    fixture_result={"summary": "ok"},
                )
            )
            await asyncio.sleep(0)

            sp = sync_sess.begin_nested()
            sp.rollback()
            await asyncio.sleep(0)

            assert winner.admitted.execution_id in exec_service._reserved_execution_ids
            assert not waiter.done()

            sync_sess.commit()
            coalesced = await asyncio.wait_for(waiter, timeout=1.0)
            assert coalesced.replayed is True
            assert coalesced.run_id == winner.run_id
            exec_service.release_admitted_execution(winner.admitted)

        # Case B: Savepoint commit after root admission must NOT prematurely resolve
        # waiters or detach rollback cleanup; subsequent root close must release both.
        with Session(engine) as sync_sess:
            sync_sess.begin()
            caller_session = SimpleNamespace(sync_session=sync_sess)
            winner = await launch_service.launch(
                req,
                tenant_context=ctx,
                idempotency_key="sp-commit-k2",
                execution_policy=RoutingExecutionPolicy.fixture(),
                fixture_result={"summary": "ok"},
                session=caller_session,  # type: ignore[arg-type]
            )
            assert winner.admitted is not None
            waiter = asyncio.create_task(
                launch_service.launch(
                    req,
                    tenant_context=ctx,
                    idempotency_key="sp-commit-k2",
                    execution_policy=RoutingExecutionPolicy.fixture(),
                    fixture_result={"summary": "ok"},
                )
            )
            await asyncio.sleep(0)

            sp = sync_sess.begin_nested()
            sp.commit()
            await asyncio.sleep(0)
            assert not waiter.done()

            sync_sess.close()
            assert (
                winner.admitted.execution_id not in exec_service._reserved_execution_ids
            )
            waiter_result = await asyncio.wait_for(waiter, timeout=1.0)
            assert waiter_result.replayed is False
            await _drain(exec_service)

        # Case C: Admission inside a savepoint that rolls back must release capacity
        # and fail waiters even if the outer root transaction later commits.
        with Session(engine) as sync_sess:
            sync_sess.begin()
            sp = sync_sess.begin_nested()
            caller_session = SimpleNamespace(sync_session=sync_sess)
            winner = await launch_service.launch(
                req,
                tenant_context=ctx,
                idempotency_key="sp-inside-k3",
                execution_policy=RoutingExecutionPolicy.fixture(),
                fixture_result={"summary": "ok"},
                session=caller_session,  # type: ignore[arg-type]
            )
            assert winner.admitted is not None
            waiter = asyncio.create_task(
                launch_service.launch(
                    req,
                    tenant_context=ctx,
                    idempotency_key="sp-inside-k3",
                    execution_policy=RoutingExecutionPolicy.fixture(),
                    fixture_result={"summary": "ok"},
                )
            )
            await asyncio.sleep(0)

            sp.rollback()
            assert (
                winner.admitted.execution_id not in exec_service._reserved_execution_ids
            )
            sync_sess.commit()
            waiter_result = await asyncio.wait_for(waiter, timeout=1.0)
            assert waiter_result.replayed is False
            await _drain(exec_service)
    finally:
        await exec_service.close()
        engine.dispose()


@pytest.mark.asyncio
async def test_session_add_and_flush_before_commit_preserves_capacity_and_waiters() -> (
    None
):
    from sqlalchemy import Column, Integer, String
    from sqlalchemy.orm import DeclarativeBase, Session

    from src.ai_brain.router.routing_types import RoutingExecutionPolicy

    class _FlushBase(DeclarativeBase):
        pass

    class _FlushProbe(_FlushBase):
        __tablename__ = "flush_probe"
        id = Column(Integer, primary_key=True, autoincrement=True)
        label = Column(String, nullable=False)

    engine, exec_service, launch_service, ctx, req = _make_session_launch_harness()
    _FlushBase.metadata.create_all(engine)
    try:
        with Session(engine) as sync_sess:
            sync_sess.begin()
            caller_session = SimpleNamespace(sync_session=sync_sess)

            winner = await launch_service.launch(
                req,
                tenant_context=ctx,
                idempotency_key="flush-subtx-k1",
                execution_policy=RoutingExecutionPolicy.fixture(),
                fixture_result={"summary": "ok"},
                session=caller_session,  # type: ignore[arg-type]
            )
            assert winner.admitted is not None
            waiter = asyncio.create_task(
                launch_service.launch(
                    req,
                    tenant_context=ctx,
                    idempotency_key="flush-subtx-k1",
                    execution_policy=RoutingExecutionPolicy.fixture(),
                    fixture_result={"summary": "ok"},
                )
            )
            await asyncio.sleep(0)
            assert not waiter.done()

            # Real Session add + flush creates an internal flush subtransaction
            # (nested=False, parent!=None). Must NOT abandon capacity or waiters.
            sync_sess.add(_FlushProbe(label="post-launch-update"))
            sync_sess.flush()
            await asyncio.sleep(0)

            assert winner.admitted.execution_id in exec_service._reserved_execution_ids
            assert not waiter.done()

            sync_sess.commit()
            coalesced = await asyncio.wait_for(waiter, timeout=1.0)
            assert coalesced.replayed is True
            assert coalesced.run_id == winner.run_id
            exec_service.release_admitted_execution(winner.admitted)
    finally:
        await exec_service.close()
        engine.dispose()


class _FakeRefreshSession:
    def __init__(self, events: list[str], refresh_error: BaseException) -> None:
        self._events = events
        self._refresh_error = refresh_error

    async def flush(self) -> None:
        self._events.append("flush")

    async def commit(self) -> None:
        self._events.append("commit")

    async def rollback(self) -> None:
        self._events.append("rollback")

    async def refresh(self, _obj: object) -> None:
        self._events.append("refresh")
        raise self._refresh_error


class _FakeRefreshRepo:
    def __init__(
        self, session: _FakeRefreshSession, db_project: SimpleNamespace
    ) -> None:
        self.session = session
        self._db_project = db_project

    async def get_by_creation_idempotency_key(self, *_args, **_kwargs):
        return None

    async def create(self, **_kwargs):
        return self._db_project

    async def get_for_user(self, *_args, **_kwargs):
        return self._db_project


class _FakeRefreshLaunchService:
    def __init__(
        self,
        project_id: object,
        events: list[str],
        scheduled: list[str],
        reserved: set[str],
    ) -> None:
        self._project_id = project_id
        self._events = events
        self._scheduled = scheduled
        self._reserved = reserved

    def select(self, *_args, **_kwargs):
        return Mock()

    async def launch(self, *_args, **_kwargs):
        import uuid

        from src.api.services.direct_execution_service import AdmittedExecution
        from src.api.services.workflow_catalog import DEFAULT_RESEARCH_WORKFLOW_ID
        from src.api.services.workflow_launch_service import WorkflowLaunchResult

        exec_id = f"exec-{uuid.uuid4().hex[:8]}"
        self._reserved.add(exec_id)
        admitted = AdmittedExecution(
            execution_id=exec_id,
            run_id=f"run-{uuid.uuid4().hex[:8]}",
            project_id=str(self._project_id),
            status="queued",
            replayed=False,
        )
        return WorkflowLaunchResult(
            run_id=admitted.run_id,
            execution_id=exec_id,
            project_id=str(self._project_id),
            workflow_id=DEFAULT_RESEARCH_WORKFLOW_ID,
            workflow_version="1",
            status="queued",
            dry_run=False,
            replayed=False,
            launch_digest="digest",
            catalog_hash="hash",
            idempotency_key="k1",
            admitted=admitted,
        )

    def schedule_admitted(self, result) -> str | None:
        assert result.admitted is not None
        self._events.append("schedule")
        self._scheduled.append(result.admitted.execution_id)
        self._reserved.discard(result.admitted.execution_id)
        return result.admitted.execution_id

    def release_admitted(self, result) -> None:
        if result is not None and result.admitted is not None:
            self._reserved.discard(result.admitted.execution_id)


def _make_refresh_route_harness(
    ctx: object, project_id: object, refresh_error: BaseException
):
    import json
    from datetime import UTC, datetime

    from src.models.db.research_project import ProjectStatus

    now = datetime.now(UTC)
    db_project = SimpleNamespace(
        id=project_id,
        title="Refresh test",
        query=json.dumps({"text": "What is photosynthesis?", "domains": ["biology"]}),
        user_id=ctx.user_id,
        organization_id=ctx.organization_id,
        domains=[],
        status=ProjectStatus.DRAFT,
        workflow_id=None,
        project_metadata={},
        created_at=now,
        updated_at=now,
        completed_at=None,
        error_message=None,
    )
    events: list[str] = []
    scheduled: list[str] = []
    reserved: set[str] = set()
    repo = _FakeRefreshRepo(_FakeRefreshSession(events, refresh_error), db_project)
    launch_svc = _FakeRefreshLaunchService(project_id, events, scheduled, reserved)
    return repo, launch_svc, events, scheduled, reserved


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "refresh_error", [RuntimeError("refresh boom"), asyncio.CancelledError()]
)
async def test_research_routes_schedule_once_when_post_commit_refresh_fails_or_cancels(
    refresh_error: BaseException,
) -> None:
    import uuid

    from fastapi import HTTPException

    from src.api.routes.research import (
        CreateResearchProjectRequest,
        StartResearchProjectRequest,
        create_research_project,
        start_research_project,
    )
    from src.api.services.workflow_catalog import DEFAULT_RESEARCH_WORKFLOW_ID
    from src.middleware.tenant_context import TenantContext
    from src.models.research_project import ResearchQuery

    ctx = TenantContext(user_id=str(uuid.uuid4()), organization_id=str(uuid.uuid4()))
    expected_exc = (
        asyncio.CancelledError
        if isinstance(refresh_error, asyncio.CancelledError)
        else HTTPException
    )

    # 1. create_research_project (WorkflowLaunchService path)
    project_id_1 = uuid.uuid4()
    repo_1, launch_svc_1, events_1, scheduled_1, reserved_1 = (
        _make_refresh_route_harness(ctx, project_id_1, refresh_error)
    )
    create_req = CreateResearchProjectRequest(
        title="Refresh test",
        query=ResearchQuery(text="What is photosynthesis?", domains=["biology"]),
        auto_start=True,
        workflow_id=DEFAULT_RESEARCH_WORKFLOW_ID,
    )
    with pytest.raises(expected_exc):
        await create_research_project(
            create_req,
            repo=repo_1,  # type: ignore[arg-type]
            tenant_context=ctx,
            workflow_launch_service=launch_svc_1,  # type: ignore[arg-type]
            idempotency_key="create-refresh-k1",
        )
    assert len(scheduled_1) == 1
    assert reserved_1 == set()
    assert "rollback" not in events_1
    assert (
        events_1.index("commit")
        < events_1.index("schedule")
        < events_1.index("refresh")
    )

    # 2. start_research_project (/projects/{id}/start path)
    project_id_2 = uuid.uuid4()
    repo_2, launch_svc_2, events_2, scheduled_2, reserved_2 = (
        _make_refresh_route_harness(ctx, project_id_2, refresh_error)
    )
    start_req = StartResearchProjectRequest(workflow_id=DEFAULT_RESEARCH_WORKFLOW_ID)
    with pytest.raises(expected_exc):
        await start_research_project(
            project_id_2,
            start_req,
            repo=repo_2,  # type: ignore[arg-type]
            tenant_context=ctx,
            workflow_launch_service=launch_svc_2,  # type: ignore[arg-type]
            idempotency_key="start-refresh-k1",
        )
    assert len(scheduled_2) == 1
    assert reserved_2 == set()
    assert "rollback" not in events_2
    assert (
        events_2.index("commit")
        < events_2.index("schedule")
        < events_2.index("refresh")
    )


@pytest.mark.asyncio
async def test_governed_pricing_lower_bound_rejects_0_005_deepseek_and_keeps_local_free(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from decimal import Decimal

    from src.ai_brain.router.execution_plan_compiler import ExecutionPlanCompiler
    from src.ai_brain.router.factory import settings_to_router_config
    from src.ai_brain.router.masr import MASRouter
    from src.ai_brain.router.routing_types import RoutingExecutionPolicy
    from src.api.services.direct_execution_service import (
        check_initial_budget_affordability,
        minimum_initial_cost_usd,
    )
    from src.api.services.workflow_catalog import (
        DEFAULT_RESEARCH_WORKFLOW_ID,
        ExecutableWorkflowCatalog,
        default_workflow_entries,
    )
    from src.api.services.workflow_launch_service import (
        BudgetHint,
        WorkflowLaunchRejectedError,
        WorkflowLaunchRequest,
        WorkflowLaunchService,
    )
    from src.core.config import get_settings, settings
    from src.core.contracts import ExecutionBudget
    from src.core.kernel.component_keys import AGENT_KEYS
    from src.middleware.tenant_context import TenantContext

    # 1. DeepSeek 2000 output tokens alone = 2000 * ($3.96 / 1M) = $0.00792.
    deepseek_decision = SimpleNamespace(
        optimization_result=SimpleNamespace(
            primary_model=SimpleNamespace(
                name="deepseek-v3",
                provider="deepseek",
                cost_per_1k_tokens=0.002,  # stale routing heuristic would yield 0.004
            )
        )
    )
    assert minimum_initial_cost_usd(deepseek_decision, worker_count=1) == Decimal(
        "0.00792"
    )
    assert minimum_initial_cost_usd(deepseek_decision, worker_count=2) == Decimal(
        "0.01584"
    )

    # 2. Zero-priced local model stays free (Decimal(0), NOT None) even with $0 budget.
    local_decision = SimpleNamespace(
        optimization_result=SimpleNamespace(
            primary_model=SimpleNamespace(
                name="llama3.3:70b",
                provider="llama",
                cost_per_1k_tokens=0.0,
            )
        )
    )
    assert minimum_initial_cost_usd(local_decision, worker_count=1) == Decimal(0)
    assert check_initial_budget_affordability(
        ExecutionBudget(
            max_cost_usd=Decimal(0),
            max_total_tokens=2000,
            max_tool_invocations=1,
            max_parallel_tasks=1,
            max_attempts_per_task=1,
            task_timeout_seconds=60,
        ),
        routing_decision=local_decision,
        worker_count=1,
        require_positive_when_unpriced=True,
    ) == Decimal(0)

    # 3. Live workflow launch rejects $0.005 pre-dispatch for DeepSeek.
    bridge = Mock()
    bridge.admit_execution_plan = Mock()
    bridge.execute_execution_plan = Mock()
    monkeypatch.setattr(
        "src.api.services.direct_execution_service.configured_providers",
        lambda: {
            "deepseek": True,
            "gemini": False,
            "llama": True,
            "openrouter": False,
        },
    )
    exec_service = DirectExecutionService(
        masr_router=MASRouter(
            config=settings_to_router_config(get_settings(), fixture_mode=False)
        ),
        supervisor_bridge=bridge,
        supervisor_factory=Mock(),
        execution_plan_compiler=ExecutionPlanCompiler(),
    )
    catalog = ExecutableWorkflowCatalog(
        default_workflow_entries(), registered_workers=tuple(AGENT_KEYS)
    )
    launch_service = WorkflowLaunchService(catalog, execution_service=exec_service)
    ctx = TenantContext(user_id="user-1", organization_id="org-1")

    try:
        with pytest.raises(WorkflowLaunchRejectedError) as budget_exc:
            await launch_service.launch(
                WorkflowLaunchRequest(
                    workflow_id=DEFAULT_RESEARCH_WORKFLOW_ID,
                    objective="What is photosynthesis?",
                    budget=BudgetHint(max_cost_usd=Decimal("0.005")),
                ),
                tenant_context=ctx,
                idempotency_key="deepseek-005",
            )
        assert budget_exc.value.http_status == 422
        assert budget_exc.value.code == "BUDGET_EXCEEDED"
        assert bridge.admit_execution_plan.call_count == 0
        assert bridge.execute_execution_plan.call_count == 0

        # 4. Daily spend precheck also enforces the 0.00792 governed lower bound:
        # a $0.005 daily cap rejects DeepSeek pre-dispatch even when run budget is $0.10.
        monkeypatch.setattr(settings, "COST_DAILY_BUDGET_LIMIT", 0.005)
        exec_service.session_factory = Mock()
        with pytest.raises(WorkflowLaunchRejectedError) as daily_exc:
            await launch_service.launch(
                WorkflowLaunchRequest(
                    workflow_id=DEFAULT_RESEARCH_WORKFLOW_ID,
                    objective="What is photosynthesis?",
                    budget=BudgetHint(max_cost_usd=Decimal("0.10")),
                ),
                tenant_context=ctx,
                idempotency_key="deepseek-daily-005",
            )
        assert daily_exc.value.http_status == 429
        assert daily_exc.value.code == "DAILY_SPEND_CAP_EXCEEDED"
        assert bridge.admit_execution_plan.call_count == 0

        # 5. Fixture controls preserved: $0 still rejected as BUDGET_EXCEEDED,
        # while $0.10 fixture run is NOT rejected by the $0.005 daily cap.
        with pytest.raises(WorkflowLaunchRejectedError) as fix_zero_exc:
            await launch_service.launch(
                WorkflowLaunchRequest(
                    workflow_id=DEFAULT_RESEARCH_WORKFLOW_ID,
                    objective="What is photosynthesis?",
                    budget=BudgetHint(max_cost_usd=Decimal(0)),
                ),
                tenant_context=ctx,
                idempotency_key="fixture-zero",
                execution_policy=RoutingExecutionPolicy.fixture(),
                fixture_result={"summary": "ok"},
            )
        assert fix_zero_exc.value.http_status == 422
        assert fix_zero_exc.value.code == "BUDGET_EXCEEDED"
    finally:
        await exec_service.close()


@pytest.mark.asyncio
async def test_release_admitted_stale_result_cannot_cancel_successor_claim() -> None:
    from sqlalchemy.orm import Session

    from src.ai_brain.router.routing_types import RoutingExecutionPolicy

    engine, exec_service, launch_service, ctx, req = _make_session_launch_harness()
    exec_service.max_concurrent_executions = 2
    try:
        # 1. Launch 1 is admitted in session 1 and then rolled back.
        with Session(engine) as sync_sess_1:
            sync_sess_1.begin()
            first_result = await launch_service.launch(
                req,
                tenant_context=ctx,
                idempotency_key="stale-k1",
                execution_policy=RoutingExecutionPolicy.fixture(),
                fixture_result={"summary": "ok"},
                session=SimpleNamespace(sync_session=sync_sess_1),  # type: ignore[arg-type]
            )
            assert first_result.admitted is not None
            sync_sess_1.rollback()

        # 2. A successor launch claims the same (org, key) with identical digest.
        with Session(engine) as sync_sess_2:
            sync_sess_2.begin()
            second_result = await launch_service.launch(
                req,
                tenant_context=ctx,
                idempotency_key="stale-k1",
                execution_policy=RoutingExecutionPolicy.fixture(),
                fixture_result={"summary": "ok"},
                session=SimpleNamespace(sync_session=sync_sess_2),  # type: ignore[arg-type]
            )
            assert second_result.admitted is not None
            assert second_result.launch_digest == first_result.launch_digest
            assert second_result.run_id != first_result.run_id

            waiter = asyncio.create_task(
                launch_service.launch(
                    req,
                    tenant_context=ctx,
                    idempotency_key="stale-k1",
                    execution_policy=RoutingExecutionPolicy.fixture(),
                    fixture_result={"summary": "ok"},
                )
            )
            await asyncio.sleep(0)
            assert not waiter.done()

            # Stale cleanup for launch 1 must NOT drop successor claim 2.
            launch_service.release_admitted(first_result)
            await asyncio.sleep(0)
            assert not waiter.done()
            assert (
                second_result.admitted.execution_id
                in exec_service._reserved_execution_ids
            )

            sync_sess_2.commit()
            coalesced = await asyncio.wait_for(waiter, timeout=1.0)
            assert coalesced.replayed is True
            assert coalesced.run_id == second_result.run_id
            exec_service.release_admitted_execution(second_result.admitted)

        # 3. Positive control: releasing the active owned result DOES wake its waiter.
        with Session(engine) as sync_sess_3:
            sync_sess_3.begin()
            active_result = await launch_service.launch(
                req,
                tenant_context=ctx,
                idempotency_key="active-release-k1",
                execution_policy=RoutingExecutionPolicy.fixture(),
                fixture_result={"summary": "ok"},
                session=SimpleNamespace(sync_session=sync_sess_3),  # type: ignore[arg-type]
            )
            assert active_result.admitted is not None
            active_waiter = asyncio.create_task(
                launch_service.launch(
                    req,
                    tenant_context=ctx,
                    idempotency_key="active-release-k1",
                    execution_policy=RoutingExecutionPolicy.fixture(),
                    fixture_result={"summary": "ok"},
                )
            )
            await asyncio.sleep(0)
            assert not active_waiter.done()

            launch_service.release_admitted(active_result)
            retried = await asyncio.wait_for(active_waiter, timeout=1.0)
            assert retried.replayed is False
            assert retried.run_id != active_result.run_id
            await _drain(exec_service)
    finally:
        await exec_service.close()
        engine.dispose()


@pytest.mark.asyncio
async def test_release_admitted_cannot_cancel_other_tenant_in_flight_claim() -> None:
    import uuid

    from sqlalchemy.orm import Session

    from src.ai_brain.router.routing_types import RoutingExecutionPolicy
    from src.api.services.workflow_launch_service import WorkflowLaunchResult
    from src.middleware.tenant_context import TenantContext

    engine, exec_service, launch_service, ctx_a, req = _make_session_launch_harness()
    exec_service.max_concurrent_executions = 3
    ctx_b = TenantContext(user_id=ctx_a.user_id, organization_id=str(uuid.uuid4()))
    try:
        with Session(engine) as sync_sess_a, Session(engine) as sync_sess_b:
            sync_sess_a.begin()
            sync_sess_b.begin()

            result_a = await launch_service.launch(
                req,
                tenant_context=ctx_a,
                idempotency_key="shared-k1",
                execution_policy=RoutingExecutionPolicy.fixture(),
                fixture_result={"summary": "ok"},
                session=SimpleNamespace(sync_session=sync_sess_a),  # type: ignore[arg-type]
            )
            result_b = await launch_service.launch(
                req,
                tenant_context=ctx_b,
                idempotency_key="shared-k1",
                execution_policy=RoutingExecutionPolicy.fixture(),
                fixture_result={"summary": "ok"},
                session=SimpleNamespace(sync_session=sync_sess_b),  # type: ignore[arg-type]
            )
            assert result_a.admitted is not None
            assert result_b.admitted is not None
            # Launch digest excludes organization_id, so both digests match.
            assert result_a.launch_digest == result_b.launch_digest

            waiter_a = asyncio.create_task(
                launch_service.launch(
                    req,
                    tenant_context=ctx_a,
                    idempotency_key="shared-k1",
                    execution_policy=RoutingExecutionPolicy.fixture(),
                    fixture_result={"summary": "ok"},
                )
            )
            waiter_b = asyncio.create_task(
                launch_service.launch(
                    req,
                    tenant_context=ctx_b,
                    idempotency_key="shared-k1",
                    execution_policy=RoutingExecutionPolicy.fixture(),
                    fixture_result={"summary": "ok"},
                )
            )
            await asyncio.sleep(0)
            assert not waiter_a.done()
            assert not waiter_b.done()

            # Releasing tenant A must release tenant A's claim only, never tenant B's.
            launch_service.release_admitted(result_a)
            retried_a = await asyncio.wait_for(waiter_a, timeout=1.0)
            assert retried_a.replayed is False
            assert retried_a.run_id != result_a.run_id
            await asyncio.sleep(0)

            assert not waiter_b.done()
            assert (
                result_b.admitted.execution_id in exec_service._reserved_execution_ids
            )

            sync_sess_b.commit()
            coalesced_b = await asyncio.wait_for(waiter_b, timeout=1.0)
            assert coalesced_b.replayed is True
            assert coalesced_b.run_id == result_b.run_id
            exec_service.release_admitted_execution(result_b.admitted)
            await _drain(exec_service)

        # No API leakage: WorkflowLaunchResult public fields stay unchanged.
        assert tuple(f.name for f in dataclasses.fields(WorkflowLaunchResult)) == (
            "run_id",
            "execution_id",
            "project_id",
            "workflow_id",
            "workflow_version",
            "status",
            "dry_run",
            "idempotency_key",
            "launch_digest",
            "catalog_hash",
            "parent_run_id",
            "replayed",
            "admitted",
        )
    finally:
        await exec_service.close()
        engine.dispose()
