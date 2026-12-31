"""Real-Postgres integration tests for durable workflow launch, scoped idempotency,
G26 prompt pinning, cross-process async authority resolution, project creation
idempotency migration, and FORCE RLS under ``cerebro_app`` / ``cerebro_maint``."""

from __future__ import annotations

import asyncio
import dataclasses
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import Mock

import pytest
import pytest_asyncio
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError
from testcontainers.postgres import PostgresContainer

from src.ai_brain.integration.execution_plan_topology import (
    ExecutionPlanTopologyExecutor,
)
from src.ai_brain.router.execution_plan_compiler import ExecutionPlanCompiler
from src.ai_brain.router.factory import settings_to_router_config
from src.ai_brain.router.masr import MASRouter
from src.ai_brain.router.routing_types import RoutingExecutionPolicy
from src.api.services.direct_execution_service import DirectExecutionService
from src.api.services.execution_authority_resolver import (
    ExecutionAuthorityUnavailableError,
    PersistedExecutionAuthorityResolver,
)
from src.api.services.workflow_catalog import (
    DEFAULT_RESEARCH_WORKFLOW_ID,
    ExecutableWorkflowCatalog,
    default_workflow_entries,
)
from src.api.services.workflow_launch_service import (
    WorkflowIdempotencyConflictError,
    WorkflowLaunchRequest,
    WorkflowLaunchService,
    WorkflowParentActiveError,
    WorkflowParentNotFoundError,
)
from src.core.config import get_settings
from src.core.contracts import PinnedComponentKind, PinnedVersions, RunStatus
from src.core.kernel.component_keys import AGENT_KEYS
from src.middleware.tenant_context import TenantContext
from src.models.db.research_project import ProjectStatus
from src.models.db.research_project import ResearchProject as DBResearchProject
from src.models.db.session import tenant_session
from src.models.db.user import User
from src.models.execution_authority import ExecutionAuthorityReference
from src.repositories.execution_authority_repository import ExecutionAuthorityRepository
from src.repositories.research_repository import ResearchRepository
from src.repositories.run_config_snapshot_repository import (
    RunConfigSnapshotRepository,
    hash_configuration,
)
from src.repositories.run_lifecycle_repository import RunLifecycleRepository
from src.services.prompts.agent_prompts import get_agent_prompt_pin
from tests.integration.crash_fixtures import make_binding
from tests.integration.rls_fixtures import (  # noqa: F401
    Factory,
    admin_fixture,
    app_fixture,
    engines_fixture,
    maint_fixture,
    server_fixture,
)
from tests.integration.test_rls_roles import ALEMBIC, _run

pytestmark = [
    pytest.mark.integration,
    pytest.mark.slow,
    pytest.mark.asyncio(loop_scope="module"),
]

ORG_A = str(uuid.uuid4())
ORG_B = str(uuid.uuid4())
USER_A = str(uuid.uuid4())
USER_B = str(uuid.uuid4())


class _RealTopologyCountingBridge:
    def __init__(self) -> None:
        self.admit_calls = 0
        self.execute_calls = 0
        self._topology = ExecutionPlanTopologyExecutor(
            worker_executor=self._never_called,
            capability_checker=lambda worker_type: (
                AGENT_KEYS.get(worker_type) is not None
            ),
        )

    @staticmethod
    async def _never_called(_worker: Any, _task: Any) -> Any:
        raise AssertionError("fixture mode must not invoke live workers")

    def admit_execution_plan(self, plan: Any) -> None:
        self.admit_calls += 1
        self._topology.admit(plan)

    async def execute_execution_plan(self, *_args: Any, **_kwargs: Any) -> Any:
        self.execute_calls += 1
        await asyncio.sleep(0)
        return Mock(output={"summary": "ok"}, workers_used=1, succeeded=True)


def _catalog() -> ExecutableWorkflowCatalog:
    return ExecutableWorkflowCatalog(
        default_workflow_entries(), registered_workers=tuple(AGENT_KEYS)
    )


def _stack(
    app: Factory, maint: Factory
) -> tuple[WorkflowLaunchService, DirectExecutionService, _RealTopologyCountingBridge]:
    bridge = _RealTopologyCountingBridge()
    resolver = PersistedExecutionAuthorityResolver(
        session_factory=maint,
        write_session_factory=app,
    )
    exec_service = DirectExecutionService(
        masr_router=MASRouter(
            config=settings_to_router_config(get_settings(), fixture_mode=True)
        ),
        supervisor_bridge=bridge,
        supervisor_factory=Mock(),
        session_factory=app,
        maintenance_session_factory=maint,
        execution_authority_resolver=resolver,
        execution_plan_compiler=ExecutionPlanCompiler(),
    )
    launch_service = WorkflowLaunchService(
        _catalog(),
        execution_service=exec_service,
        session_factory=app,
    )
    return launch_service, exec_service, bridge


def _request(**overrides: Any) -> WorkflowLaunchRequest:
    data: dict[str, Any] = {
        "workflow_id": DEFAULT_RESEARCH_WORKFLOW_ID,
        "objective": "What is photosynthesis?",
    }
    data.update(overrides)
    return WorkflowLaunchRequest(**data)


async def _wait_run_terminal(app: Factory, run_id: str, org_id: str) -> str:
    for _ in range(200):
        async with tenant_session(app, org_id) as session:
            row = await RunLifecycleRepository(session).get_run(
                run_id, organization_id=org_id
            )
        if row is not None and row.status in (
            RunStatus.SUCCEEDED.value,
            RunStatus.FAILED.value,
            RunStatus.CANCELLED.value,
        ):
            return row.status
        await asyncio.sleep(0.02)
    raise AssertionError(f"run {run_id} did not reach terminal status")


@pytest_asyncio.fixture(autouse=True, loop_scope="module")
async def _clean(admin: Factory) -> None:
    async with admin() as session:
        await session.execute(
            text(
                "TRUNCATE research_projects, agent_execution_authorities, "
                "agent_runs, agent_run_tasks, agent_task_attempts, "
                "agent_run_config_snapshots, agent_run_events, "
                "agent_run_event_outbox, agent_capability_grants, "
                "agent_artifacts, agent_claim_supports, model_call_reservations "
                "CASCADE"
            )
        )
        await session.commit()


async def test_clean_db_with_zero_preseeded_snapshots_launches_and_pins_prompts(
    app: Factory, maint: Factory, admin: Factory
) -> None:
    async with admin() as session:
        pre_snaps = await session.scalar(
            text("SELECT count(*) FROM agent_run_config_snapshots")
        )
        assert pre_snaps == 0

    launch_service, exec_service, bridge = _stack(app, maint)
    ctx = TenantContext(user_id=USER_A, organization_id=ORG_A)
    try:
        result = await launch_service.launch(
            _request(),
            tenant_context=ctx,
            idempotency_key="pg-clean-1",
            execution_policy=RoutingExecutionPolicy.fixture(),
            fixture_result={"answer": "chlorophyll converts light to energy"},
        )
        assert result.replayed is False
        assert bridge.admit_calls == 1

        terminal_status = await _wait_run_terminal(app, result.run_id, ORG_A)
        assert terminal_status == RunStatus.SUCCEEDED.value

        expected_pin = get_agent_prompt_pin("literature_review")
        assert expected_pin is not None

        async with tenant_session(app, ORG_A) as session:
            run_row = await RunLifecycleRepository(session).get_run(
                result.run_id, organization_id=ORG_A
            )
            assert run_row is not None
            assert run_row.fencing_token >= 1
            assert run_row.owner_instance_id == exec_service.owner_instance_id

            snap = await RunConfigSnapshotRepository(session).get_by_run(
                result.run_id, organization_id=ORG_A
            )
            assert snap is not None
            assert snap.content_sha256 == hash_configuration(snap.configuration)
            pinned = PinnedVersions.model_validate(snap.pinned_versions)
            assert (
                pinned.content_hash_of(
                    PinnedComponentKind.PROMPT, expected_pin.component_id
                )
                == expected_pin.content_sha256
            )
            assert snap.configuration["launch"]["launch_digest"] == result.launch_digest
    finally:
        await exec_service.close()


async def test_concurrent_same_key_across_two_services_coalesces_to_one_run_and_dispatch(
    app: Factory, maint: Factory, admin: Factory
) -> None:
    launch_a, exec_a, _bridge_a = _stack(app, maint)
    launch_b, exec_b, _bridge_b = _stack(app, maint)
    ctx = TenantContext(user_id=USER_A, organization_id=ORG_A)
    req = _request(objective="Summarize recent literature on sleep and memory")
    try:
        res_a, res_b = await asyncio.gather(
            launch_a.launch(
                req,
                tenant_context=ctx,
                idempotency_key="pg-race-1",
                execution_policy=RoutingExecutionPolicy.fixture(),
                fixture_result={"summary": "coalesced"},
            ),
            launch_b.launch(
                req,
                tenant_context=ctx,
                idempotency_key="pg-race-1",
                execution_policy=RoutingExecutionPolicy.fixture(),
                fixture_result={"summary": "coalesced"},
            ),
        )
        assert res_a.run_id == res_b.run_id
        assert res_a.execution_id == res_b.execution_id
        assert {res_a.replayed, res_b.replayed} == {False, True}

        terminal_status = await _wait_run_terminal(app, res_a.run_id, ORG_A)
        assert terminal_status == RunStatus.SUCCEEDED.value

        async with admin() as session:
            run_count = await session.scalar(text("SELECT count(*) FROM agent_runs"))
            started_count = await session.scalar(
                text(
                    "SELECT count(*) FROM agent_run_events "
                    "WHERE event_type = 'run.started'"
                )
            )
            assert run_count == 1
            assert started_count == 1
    finally:
        await exec_a.close()
        await exec_b.close()


async def test_concurrent_same_key_explicit_stock_question_coalesces_to_one_run_and_dispatch(
    app: Factory, maint: Factory, admin: Factory
) -> None:
    launch_a, exec_a, _bridge_a = _stack(app, maint)
    launch_b, exec_b, _bridge_b = _stack(app, maint)
    ctx = TenantContext(user_id=USER_A, organization_id=ORG_A)
    req = _request(objective="Compare stock prices of Apple and Microsoft")
    try:
        res_a, res_b = await asyncio.gather(
            launch_a.launch(
                req,
                tenant_context=ctx,
                idempotency_key="pg-race-stock-1",
                execution_policy=RoutingExecutionPolicy.fixture(),
                fixture_result={"summary": "coalesced"},
            ),
            launch_b.launch(
                req,
                tenant_context=ctx,
                idempotency_key="pg-race-stock-1",
                execution_policy=RoutingExecutionPolicy.fixture(),
                fixture_result={"summary": "coalesced"},
            ),
        )
        assert res_a.run_id == res_b.run_id
        assert res_a.execution_id == res_b.execution_id
        assert {res_a.replayed, res_b.replayed} == {False, True}

        terminal_status = await _wait_run_terminal(app, res_a.run_id, ORG_A)
        assert terminal_status == RunStatus.SUCCEEDED.value

        async with admin() as session:
            run_count = await session.scalar(text("SELECT count(*) FROM agent_runs"))
            started_count = await session.scalar(
                text(
                    "SELECT count(*) FROM agent_run_events "
                    "WHERE event_type = 'run.started'"
                )
            )
            assert run_count == 1
            assert started_count == 1
    finally:
        await exec_a.close()
        await exec_b.close()


async def test_same_key_with_changed_query_or_parent_returns_409_and_enforces_rls_parent(
    app: Factory, maint: Factory
) -> None:
    launch_service, exec_service, _bridge = _stack(app, maint)
    ctx_a = TenantContext(user_id=USER_A, organization_id=ORG_A)
    ctx_b = TenantContext(user_id=USER_B, organization_id=ORG_B)
    try:
        parent = await launch_service.launch(
            _request(objective="Parent confidential query alpha"),
            tenant_context=ctx_a,
            idempotency_key="pg-parent-1",
            execution_policy=RoutingExecutionPolicy.fixture(),
            fixture_result={"summary": "done"},
        )
        assert await _wait_run_terminal(app, parent.run_id, ORG_A) == (
            RunStatus.SUCCEEDED.value
        )

        # Changed query on same key -> 409, no original payload disclosed.
        with pytest.raises(WorkflowIdempotencyConflictError) as conflict:
            await launch_service.launch(
                _request(objective="Different query"),
                tenant_context=ctx_a,
                idempotency_key="pg-parent-1",
            )
        assert conflict.value.http_status == 409
        assert "alpha" not in str(conflict.value).lower()

        # Tenant B cannot use Tenant A's terminal run as parent -> nondisclosing 404.
        with pytest.raises(WorkflowParentNotFoundError) as foreign_parent:
            await launch_service.launch(
                _request(parent_run_id=parent.run_id),
                tenant_context=ctx_b,
                idempotency_key="pg-foreign-parent",
            )
        assert foreign_parent.value.http_status == 404

        # Tenant A can restart from own terminal parent; same key with different parent -> 409.
        child = await launch_service.launch(
            _request(parent_run_id=parent.run_id),
            tenant_context=ctx_a,
            idempotency_key="pg-child-1",
            execution_policy=RoutingExecutionPolicy.fixture(),
            fixture_result={"summary": "child-done"},
        )
        assert await _wait_run_terminal(app, child.run_id, ORG_A) == (
            RunStatus.SUCCEEDED.value
        )
        assert child.parent_run_id == parent.run_id

        with pytest.raises(WorkflowIdempotencyConflictError):
            await launch_service.launch(
                _request(parent_run_id=None),
                tenant_context=ctx_a,
                idempotency_key="pg-child-1",
            )

        # Live (queued) run in ORG_A cannot be restarted -> 409.
        async with tenant_session(app, ORG_A) as session:
            live = await launch_service.launch(
                _request(),
                tenant_context=ctx_a,
                idempotency_key="pg-live-parent",
                session=session,
            )
            await session.commit()
        with pytest.raises(WorkflowParentActiveError) as active_exc:
            await launch_service.launch(
                _request(parent_run_id=live.run_id),
                tenant_context=ctx_a,
                idempotency_key="pg-live-restart",
            )
        assert active_exc.value.http_status == 409
    finally:
        await exec_service.close()


async def test_cross_process_async_resolver_db_lookup_and_tenant_cache_isolation(
    app: Factory, maint: Factory, admin: Factory
) -> None:
    binding_a = make_binding(
        "pg-xproc-a",
        authority_id="pg-auth-xproc",
        org_id=ORG_A,
        deadline=datetime.now(UTC) + timedelta(hours=1),
    )
    ref = ExecutionAuthorityReference(
        authority_id="pg-auth-xproc", authority_version="1"
    )

    # Process A writes an operator authority row under cerebro_app + tenant_session.
    async with tenant_session(app, ORG_A) as session:
        await ExecutionAuthorityRepository(session).create(
            binding_a, organization_id=ORG_A, is_template=False
        )
        await session.commit()

    # Process B has a completely cold resolver and sees it immediately.
    resolver_b = PersistedExecutionAuthorityResolver(
        session_factory=maint,
        write_session_factory=app,
    )
    resolved = await resolver_b.resolve_async(ref, organization_id=ORG_A)
    assert resolved.run.run_id == "pg-xproc-a"
    assert (ORG_A, "pg-auth-xproc", "1") in resolver_b._bindings

    # Tenant B cannot see Tenant A's authority even though it is cached in resolver_b.
    with pytest.raises(ExecutionAuthorityUnavailableError):
        await resolver_b.resolve_async(ref, organization_id=ORG_B)
    with pytest.raises(ExecutionAuthorityUnavailableError):
        resolver_b.resolve(ref, organization_id=ORG_B)

    # If the row is deleted/revoked in Postgres, resolve_async must NOT revive stale cache.
    async with admin() as session:
        await session.execute(
            text("ALTER TABLE agent_execution_authorities DISABLE TRIGGER USER")
        )
        await session.execute(
            text(
                "DELETE FROM agent_execution_authorities "
                "WHERE authority_id = 'pg-auth-xproc'"
            )
        )
        await session.execute(
            text("ALTER TABLE agent_execution_authorities ENABLE TRIGGER USER")
        )
        await session.commit()

    with pytest.raises(ExecutionAuthorityUnavailableError):
        await resolver_b.resolve_async(ref, organization_id=ORG_A)
    assert (ORG_A, "pg-auth-xproc", "1") not in resolver_b._bindings

    # Template row is never resolved as a runnable authority.
    now = datetime.now(UTC)
    tpl = dataclasses.replace(
        make_binding(
            "pg-tpl-seed",
            authority_id="pg-auth-tpl",
            org_id=ORG_A,
            deadline=now + timedelta(hours=1),
        ),
        run=make_binding(
            "pg-tpl-seed", authority_id="pg-auth-tpl", org_id=ORG_A
        ).run.model_copy(update={"created_at": now, "updated_at": now}),
    )
    async with tenant_session(app, ORG_A) as session:
        await ExecutionAuthorityRepository(session).create(
            tpl, organization_id=ORG_A, is_template=True
        )
        await session.commit()
    with pytest.raises(ExecutionAuthorityUnavailableError):
        await resolver_b.resolve_async(
            ExecutionAuthorityReference(
                authority_id="pg-auth-tpl", authority_version="1"
            ),
            organization_id=ORG_A,
        )


async def test_project_creation_idempotency_index_and_scoped_lookup_under_rls(
    app: Factory, admin: Factory
) -> None:
    async with admin() as session:
        session.add_all(
            [
                User(
                    id=uuid.UUID(USER_A),
                    email="a@example.com",
                    username="user_a",
                    hashed_password="x",
                    organization_id=uuid.UUID(ORG_A),
                ),
                User(
                    id=uuid.UUID(USER_B),
                    email="b@example.com",
                    username="user_b",
                    hashed_password="x",
                    organization_id=uuid.UUID(ORG_B),
                ),
            ]
        )
        await session.commit()

    # Two rows with NULL creation_idempotency_key in the same org are allowed.
    async with tenant_session(app, ORG_A) as session:
        session.add_all(
            [
                DBResearchProject(
                    title="Null key 1",
                    query="q1",
                    domains=["research"],
                    status=ProjectStatus.DRAFT,
                    user_id=uuid.UUID(USER_A),
                    organization_id=uuid.UUID(ORG_A),
                ),
                DBResearchProject(
                    title="Null key 2",
                    query="q2",
                    domains=["research"],
                    status=ProjectStatus.DRAFT,
                    user_id=uuid.UUID(USER_A),
                    organization_id=uuid.UUID(ORG_A),
                ),
            ]
        )
        await session.commit()

    # Non-null key is unique within ORG_A, but ORG_B may reuse the same key.
    async with tenant_session(app, ORG_A) as session:
        session.add(
            DBResearchProject(
                title="Keyed A",
                query="q",
                domains=["research"],
                status=ProjectStatus.DRAFT,
                user_id=uuid.UUID(USER_A),
                organization_id=uuid.UUID(ORG_A),
                creation_idempotency_key="create:k1",
                creation_request_digest="1" * 64,
            )
        )
        await session.commit()

    async with tenant_session(app, ORG_B) as session:
        session.add(
            DBResearchProject(
                title="Keyed B",
                query="q",
                domains=["research"],
                status=ProjectStatus.DRAFT,
                user_id=uuid.UUID(USER_B),
                organization_id=uuid.UUID(ORG_B),
                creation_idempotency_key="create:k1",
                creation_request_digest="2" * 64,
            )
        )
        await session.commit()

    async with tenant_session(app, ORG_A) as session:
        session.add(
            DBResearchProject(
                title="Duplicate A",
                query="q",
                domains=["research"],
                status=ProjectStatus.DRAFT,
                user_id=uuid.UUID(USER_A),
                organization_id=uuid.UUID(ORG_A),
                creation_idempotency_key="create:k1",
                creation_request_digest="3" * 64,
            )
        )
        with pytest.raises(IntegrityError):
            await session.commit()
        await session.rollback()

    async with tenant_session(app, ORG_A) as session:
        found = await ResearchRepository(session).get_by_creation_idempotency_key(
            "create:k1", organization_id=ORG_A
        )
        assert found is not None
        assert found.title == "Keyed A"
        assert found.creation_request_digest == "1" * 64


async def test_project_creation_idempotency_migration_upgrade_downgrade_upgrade(
    server: PostgresContainer, admin: Factory
) -> None:
    host, port = server.get_container_host_ip(), server.get_exposed_port(5432)
    admin_url = f"postgresql://{server.username}:{server.password}@{host}:{port}/{server.dbname}"
    _run([str(ALEMBIC), "downgrade", "b2d6f9a1c4e8"], admin_url)
    async with admin() as session:
        cols_down = (
            (
                await session.execute(
                    text(
                        "SELECT column_name FROM information_schema.columns "
                        "WHERE table_name = 'research_projects' "
                        "AND column_name IN ('creation_idempotency_key', 'creation_request_digest')"
                    )
                )
            )
            .scalars()
            .all()
        )
        assert cols_down == []

    _run([str(ALEMBIC), "upgrade", "head"], admin_url)
    async with admin() as session:
        cols_up = sorted(
            (
                await session.execute(
                    text(
                        "SELECT column_name FROM information_schema.columns "
                        "WHERE table_name = 'research_projects' "
                        "AND column_name IN ('creation_idempotency_key', 'creation_request_digest')"
                    )
                )
            )
            .scalars()
            .all()
        )
        assert cols_up == ["creation_idempotency_key", "creation_request_digest"]
        idx_exists = await session.scalar(
            text(
                "SELECT count(*) FROM pg_indexes "
                "WHERE tablename = 'research_projects' "
                "AND indexname = 'uq_research_project_org_creation_idempotency'"
            )
        )
        assert idx_exists == 1


async def test_revoked_operator_authority_with_admitted_run_snapshot_never_revives(
    app: Factory, maint: Factory, admin: Factory
) -> None:
    """H3 (real Postgres + RLS): once an operator authority admits a run (creating an
    immutable agent_run_config_snapshots row), revoking/deleting the authority from
    agent_execution_authorities must never revive it via the snapshot table."""
    from unittest.mock import AsyncMock

    from tests.integration.crash_fixtures import _RoutingDecisionStub, make_project

    binding = make_binding(
        "pg-revoke-snap-run",
        authority_id="pg-auth-revoke-snap",
        org_id=ORG_A,
        deadline=datetime.now(UTC) + timedelta(hours=1),
    )
    ref = ExecutionAuthorityReference(
        authority_id="pg-auth-revoke-snap", authority_version="1"
    )
    async with tenant_session(app, ORG_A) as session:
        await ExecutionAuthorityRepository(session).create(
            binding, organization_id=ORG_A, is_template=False
        )
        await session.commit()

    class _StubBridge:
        def admit_execution_plan(self, _plan: Any) -> None:
            return None

        async def execute_execution_plan(self, *_args: Any, **_kwargs: Any) -> Any:
            await asyncio.sleep(0)
            return Mock(output={"summary": "ok"}, workers_used=1, succeeded=True)

    resolver = PersistedExecutionAuthorityResolver(
        session_factory=maint,
        write_session_factory=app,
    )
    router = AsyncMock()
    router.route = AsyncMock(return_value=_RoutingDecisionStub())
    service = DirectExecutionService(
        masr_router=router,
        supervisor_bridge=_StubBridge(),
        supervisor_factory=Mock(),
        session_factory=app,
        maintenance_session_factory=maint,
        execution_authority_resolver=resolver,
        execution_plan_compiler=ExecutionPlanCompiler(),
    )
    try:
        await service.start_research_execution(
            make_project("PG revoke after snapshot"),
            authority_reference=ref,
            organization_id=ORG_A,
        )
        assert await _wait_run_terminal(app, "pg-revoke-snap-run", ORG_A) == (
            RunStatus.SUCCEEDED.value
        )

        # Verify immutable snapshot row exists in agent_run_config_snapshots.
        async with admin() as session:
            snap_count = await session.scalar(
                text(
                    "SELECT count(*) FROM agent_run_config_snapshots "
                    "WHERE authority_id = 'pg-auth-revoke-snap'"
                )
            )
            assert snap_count == 1

            # Delete/revoke from agent_execution_authorities while leaving snapshot intact.
            await session.execute(
                text("ALTER TABLE agent_execution_authorities DISABLE TRIGGER USER")
            )
            await session.execute(
                text(
                    "DELETE FROM agent_execution_authorities "
                    "WHERE authority_id = 'pg-auth-revoke-snap'"
                )
            )
            await session.execute(
                text("ALTER TABLE agent_execution_authorities ENABLE TRIGGER USER")
            )
            await session.commit()

        with pytest.raises(ExecutionAuthorityUnavailableError):
            await resolver.resolve_async(ref, organization_id=ORG_A)
        assert (ORG_A, "pg-auth-revoke-snap", "1") not in resolver._bindings
    finally:
        await service.close()


# ---------------------------------------------------------------------------
# P02-C Real-Postgres HTTP Integration Tests (FORCE RLS under cerebro_app)
# ---------------------------------------------------------------------------


def _build_pg_http_app(
    launch_service: WorkflowLaunchService,
    exec_service: DirectExecutionService,
    app_factory: Factory,
    *,
    tenant_holder: dict[str, TenantContext],
) -> Any:
    from collections.abc import AsyncIterator

    from fastapi import FastAPI, HTTPException
    from fastapi.exceptions import RequestValidationError

    from src.api.middleware.error_envelope import (
        http_exception_handler,
        validation_exception_handler,
    )
    from src.api.routes import query_api, research, workflows
    from src.api.services.direct_execution_service import (
        get_application_direct_execution_service,
    )
    from src.api.services.research_kernel import (
        compose_application_research_kernel,
        get_application_research_kernel,
    )
    from src.api.services.workflow_launch_service import (
        get_optional_workflow_launch_service,
    )
    from src.middleware.tenant_context import get_tenant_context
    from tests.fixtures.authenticated_caller import allow_authenticated

    pg_app = FastAPI()
    pg_app.add_exception_handler(HTTPException, http_exception_handler)  # type: ignore[arg-type]
    pg_app.add_exception_handler(RequestValidationError, validation_exception_handler)  # type: ignore[arg-type]
    pg_app.include_router(query_api.router)
    pg_app.include_router(research.router, prefix="/api/v1")
    pg_app.include_router(workflows.router, prefix="/api/v1")
    allow_authenticated(pg_app)

    pg_app.state.workflow_launch_service = launch_service
    pg_app.state.direct_execution_service = exec_service

    async def _scoped_repo() -> AsyncIterator[ResearchRepository]:
        org_id = tenant_holder["ctx"].organization_id
        async with tenant_session(app_factory, org_id) as session:
            try:
                yield ResearchRepository(session)
                await session.commit()
            except Exception:
                await session.rollback()
                raise

    pg_app.dependency_overrides[get_tenant_context] = lambda: tenant_holder["ctx"]
    pg_app.dependency_overrides[get_application_direct_execution_service] = lambda: (
        exec_service
    )
    pg_app.dependency_overrides[get_application_research_kernel] = lambda: (
        compose_application_research_kernel(exec_service)
    )
    pg_app.dependency_overrides[get_optional_workflow_launch_service] = lambda: (
        launch_service
    )
    pg_app.dependency_overrides[research.get_research_repo] = _scoped_repo
    return pg_app


async def _seed_pg_users(admin: Factory) -> None:
    async with admin() as session:
        for uid, email, uname, org in [
            (USER_A, "pg_a@example.com", "pg_user_a", ORG_A),
            (USER_B, "pg_b@example.com", "pg_user_b", ORG_B),
        ]:
            existing = await session.get(User, uuid.UUID(uid))
            if existing is None:
                session.add(
                    User(
                        id=uuid.UUID(uid),
                        email=email,
                        username=uname,
                        hashed_password="x",
                        organization_id=uuid.UUID(org),
                    )
                )
        await session.commit()


async def test_http_clean_db_reference_free_launch_and_idempotency_on_postgres(
    app: Factory, maint: Factory, admin: Factory
) -> None:
    import httpx

    await _seed_pg_users(admin)
    launch_service, exec_service, bridge = _stack(app, maint)
    holder = {"ctx": TenantContext(user_id=USER_A, organization_id=ORG_A)}
    http_app = _build_pg_http_app(
        launch_service, exec_service, app, tenant_holder=holder
    )
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=http_app),
            base_url="http://testserver",
        ) as client:
            # Missing Idempotency-Key -> 400
            r_no_key = await client.post(
                "/api/v1/query/research",
                json={"query": "What is photosynthesis?"},
            )
            assert r_no_key.status_code == 400
            assert r_no_key.json()["error"]["code"] == "IDEMPOTENCY_KEY_REQUIRED"

            # Clean DB reference-free HTTP launch with spoofed body user_id
            r1 = await client.post(
                "/api/v1/query/research",
                headers={"Idempotency-Key": "pg-http-q-1"},
                json={
                    "query": "What is photosynthesis?",
                    "user_id": USER_B,
                    "dry_run": False,
                },
            )
            assert r1.status_code == 200, r1.text
            run_id = r1.json()["run_id"]
            assert run_id
            assert (
                await _wait_run_terminal(app, run_id, ORG_A)
                == RunStatus.SUCCEEDED.value
            )

            # Replay returns same handle without second dispatch
            r2 = await client.post(
                "/api/v1/query/research",
                headers={"Idempotency-Key": "pg-http-q-1"},
                json={"query": "What is photosynthesis?", "dry_run": False},
            )
            assert r2.status_code == 200
            assert r2.json()["run_id"] == run_id
            assert r2.json()["replayed"] is True
            assert bridge.admit_calls == 1

            # Changed query -> 409 nondisclosing
            r_conflict = await client.post(
                "/api/v1/query/research",
                headers={"Idempotency-Key": "pg-http-q-1"},
                json={"query": "Different query", "dry_run": False},
            )
            assert r_conflict.status_code == 409
            assert "photosynthesis" not in r_conflict.text.lower()

            # Persisted requester is token subject USER_A, never body user_id USER_B
            async with tenant_session(app, ORG_A) as session:
                run_row = await RunLifecycleRepository(session).get_run(
                    run_id, organization_id=ORG_A
                )
                assert run_row is not None
                assert run_row.requested_by == USER_A

            # Tenant B referencing ORG_A's run as parent -> nondisclosing 404
            holder["ctx"] = TenantContext(user_id=USER_B, organization_id=ORG_B)
            r_foreign = await client.post(
                "/api/v1/query/research",
                headers={"Idempotency-Key": "pg-http-foreign-p"},
                json={"query": "What is photosynthesis?", "parent_run_id": run_id},
            )
            assert r_foreign.status_code == 404

            # GET /api/v1/workflows/{workflow_id}
            wf_ok = await client.get(
                f"/api/v1/workflows/{DEFAULT_RESEARCH_WORKFLOW_ID}"
            )
            assert wf_ok.status_code == 200
            assert wf_ok.json()["workflow_id"] == DEFAULT_RESEARCH_WORKFLOW_ID
            assert (
                await client.get("/api/v1/workflows/does.not.exist")
            ).status_code == 404
    finally:
        await exec_service.close()


async def test_http_concurrent_create_and_start_leaves_zero_orphan_projects_on_postgres(
    app: Factory, maint: Factory, admin: Factory
) -> None:
    import httpx

    await _seed_pg_users(admin)
    launch_a, exec_a, _bridge_a = _stack(app, maint)
    launch_b, exec_b, _bridge_b = _stack(app, maint)
    holder_a = {"ctx": TenantContext(user_id=USER_A, organization_id=ORG_A)}
    holder_b = {"ctx": TenantContext(user_id=USER_A, organization_id=ORG_A)}
    http_app_a = _build_pg_http_app(launch_a, exec_a, app, tenant_holder=holder_a)
    http_app_b = _build_pg_http_app(launch_b, exec_b, app, tenant_holder=holder_b)
    payload = {
        "title": "Concurrent Atomic Project",
        "query": {"text": "What is photosynthesis?", "domains": ["research"]},
        "auto_start": True,
        "dry_run": False,
    }
    try:
        async with (
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=http_app_a),
                base_url="http://testserver",
            ) as client_a,
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=http_app_b),
                base_url="http://testserver",
            ) as client_b,
        ):
            resp_a, resp_b = await asyncio.gather(
                client_a.post(
                    "/api/v1/research/projects",
                    headers={"Idempotency-Key": "pg-cas-race-1"},
                    json=payload,
                ),
                client_b.post(
                    "/api/v1/research/projects",
                    headers={"Idempotency-Key": "pg-cas-race-1"},
                    json=payload,
                ),
            )
            assert resp_a.status_code == 201, resp_a.text
            assert resp_b.status_code == 201, resp_b.text
            body_a, body_b = resp_a.json(), resp_b.json()
            assert body_a["id"] == body_b["id"]
            assert body_a["metadata"]["run_id"] == body_b["metadata"]["run_id"]
            assert {
                body_a["metadata"].get("replayed", False),
                body_b["metadata"].get("replayed", False),
            } == {False, True}

            run_id = body_a["metadata"]["run_id"]
            assert (
                await _wait_run_terminal(app, run_id, ORG_A)
                == RunStatus.SUCCEEDED.value
            )

            # Changed payload on same key -> 409 nondisclosing
            conflict = await client_a.post(
                "/api/v1/research/projects",
                headers={"Idempotency-Key": "pg-cas-race-1"},
                json={**payload, "title": "Altered Title"},
            )
            assert conflict.status_code == 409

            # Admission failure during create-and-start rolls back completely
            bad = await client_a.post(
                "/api/v1/research/projects",
                headers={"Idempotency-Key": "pg-cas-fail-1"},
                json={**payload, "title": "Will Rollback", "mode": "debate"},
            )
            assert bad.status_code == 422

            # Explicit draft creates 1 DRAFT project and 0 runs
            draft = await client_a.post(
                "/api/v1/research/projects",
                headers={"Idempotency-Key": "pg-draft-1"},
                json={
                    "title": "Explicit Draft",
                    "query": {
                        "text": "What is photosynthesis?",
                        "domains": ["research"],
                    },
                },
            )
            assert draft.status_code == 201, draft.text
            assert draft.json()["status"] == "pending"

        async with admin() as session:
            proj_count = await session.scalar(
                text("SELECT count(*) FROM research_projects")
            )
            run_count = await session.scalar(text("SELECT count(*) FROM agent_runs"))
            started_count = await session.scalar(
                text(
                    "SELECT count(*) FROM agent_run_events "
                    "WHERE event_type = 'run.started'"
                )
            )
            # Exactly 2 projects (1 atomic create-and-start + 1 explicit draft) and 1 run
            assert proj_count == 2
            assert run_count == 1
            assert started_count == 1
    finally:
        await exec_a.close()
        await exec_b.close()


# ---------------------------------------------------------------------------
# N7 A: Real-Postgres capacity, coalescing, rollback, delayed dispatch & pre-dispatch
# ---------------------------------------------------------------------------


async def test_pg_capacity_coalescing_rollback_and_delayed_dispatch(
    app: Factory, maint: Factory, admin: Factory
) -> None:
    from src.api.services.direct_execution_service import (
        ExecutionCapacitySaturatedError,
    )
    from src.api.services.launch_errors import map_launch_error

    launch_service, exec_service, bridge = _stack(app, maint)
    exec_service.max_concurrent_executions = 1
    ctx = TenantContext(user_id=USER_A, organization_id=ORG_A)
    req = _request(objective="Compare neural plasticity mechanisms")

    entered_admit = asyncio.Event()
    release_admit = asyncio.Event()
    orig_admit = exec_service._admit_run_in_session

    async def paused_admit(*args: Any, **kwargs: Any) -> Any:
        if not entered_admit.is_set():
            entered_admit.set()
            await release_admit.wait()
        return await orig_admit(*args, **kwargs)

    exec_service._admit_run_in_session = paused_admit  # type: ignore[method-assign]

    try:
        # 1. Pause winner at DB await with cap=1.
        winner_task = asyncio.create_task(
            launch_service.launch(
                req,
                tenant_context=ctx,
                idempotency_key="c1",
                execution_policy=RoutingExecutionPolicy.fixture(),
                fixture_result={"summary": "coalesced"},
            )
        )
        await asyncio.wait_for(entered_admit.wait(), timeout=2.0)

        # Distinct request hits typed local saturation (429).
        with pytest.raises(ExecutionCapacitySaturatedError) as sat_exc:
            await launch_service.launch(
                req,
                tenant_context=ctx,
                idempotency_key="c2",
                execution_policy=RoutingExecutionPolicy.fixture(),
                fixture_result={"summary": "distinct"},
            )
        mapped = map_launch_error(sat_exc.value)
        assert mapped.status_code == 429
        assert mapped.detail["code"] == "CAPACITY_SATURATED"

        # Conflicting reuse of same key fails closed with 409.
        with pytest.raises(WorkflowIdempotencyConflictError):
            await launch_service.launch(
                _request(objective="Different conflicting objective"),
                tenant_context=ctx,
                idempotency_key="c1",
                execution_policy=RoutingExecutionPolicy.fixture(),
                fixture_result={"summary": "conflict"},
            )

        # Identical duplicate coalesces without consuming capacity.
        dup_task = asyncio.create_task(
            launch_service.launch(
                req,
                tenant_context=ctx,
                idempotency_key="c1",
                execution_policy=RoutingExecutionPolicy.fixture(),
                fixture_result={"summary": "coalesced"},
            )
        )
        await asyncio.sleep(0)
        assert not dup_task.done()

        release_admit.set()
        res_winner, res_dup = await asyncio.gather(winner_task, dup_task)
        assert res_winner.run_id == res_dup.run_id
        assert res_winner.execution_id == res_dup.execution_id
        assert res_winner.replayed is False
        assert res_dup.replayed is True
        assert bridge.admit_calls == 1
        assert (
            await _wait_run_terminal(app, res_winner.run_id, ORG_A)
            == RunStatus.SUCCEEDED.value
        )

        # 2. Caller-owned session rollback releases local capacity automatically.
        exec_service._admit_run_in_session = orig_admit  # type: ignore[method-assign]
        async with tenant_session(app, ORG_A) as rb_session:
            rb_result = await launch_service.launch(
                req,
                tenant_context=ctx,
                idempotency_key="r1",
                execution_policy=RoutingExecutionPolicy.fixture(),
                fixture_result={"summary": "rollback"},
                session=rb_session,
            )
            assert rb_result.admitted is not None
            with pytest.raises(ExecutionCapacitySaturatedError):
                await launch_service.launch(
                    req,
                    tenant_context=ctx,
                    idempotency_key="r2",
                    execution_policy=RoutingExecutionPolicy.fixture(),
                    fixture_result={"summary": "blocked"},
                )
            await rb_session.rollback()

        # After rollback, capacity is free and same key can be launched cleanly.
        # 3. Delayed dispatch holds capacity across commit until schedule_admitted transfers it.
        async with tenant_session(app, ORG_A) as commit_session:
            delayed = await launch_service.launch(
                req,
                tenant_context=ctx,
                idempotency_key="r1",
                execution_policy=RoutingExecutionPolicy.fixture(),
                fixture_result={"summary": "delayed"},
                session=commit_session,
            )
            await commit_session.commit()

        # Still held before schedule_admitted.
        with pytest.raises(ExecutionCapacitySaturatedError):
            await launch_service.launch(
                req,
                tenant_context=ctx,
                idempotency_key="r3",
                execution_policy=RoutingExecutionPolicy.fixture(),
                fixture_result={"summary": "blocked"},
            )

        launch_service.schedule_admitted(delayed)
        assert (
            await _wait_run_terminal(app, delayed.run_id, ORG_A)
            == RunStatus.SUCCEEDED.value
        )

        # Capacity returns after terminal completion.
        after = await launch_service.launch(
            req,
            tenant_context=ctx,
            idempotency_key="r4",
            execution_policy=RoutingExecutionPolicy.fixture(),
            fixture_result={"summary": "after"},
        )
        assert (
            await _wait_run_terminal(app, after.run_id, ORG_A)
            == RunStatus.SUCCEEDED.value
        )

        async with admin() as session:
            run_count = await session.scalar(text("SELECT count(*) FROM agent_runs"))
            assert run_count == 3
    finally:
        release_admit.set()
        await exec_service.close()


async def test_pg_pre_dispatch_unconfigured_provider_and_unaffordable_budget_zero_runs(
    app: Factory, maint: Factory, admin: Factory, monkeypatch: pytest.MonkeyPatch
) -> None:
    from decimal import Decimal

    from src.api.services.direct_execution_service import ProviderNotConfiguredError
    from src.api.services.launch_errors import map_launch_error
    from src.api.services.workflow_launch_service import (
        BudgetHint,
        WorkflowLaunchRejectedError,
    )
    from src.core.config import settings

    bridge = _RealTopologyCountingBridge()
    resolver = PersistedExecutionAuthorityResolver(
        session_factory=maint,
        write_session_factory=app,
    )
    exec_service = DirectExecutionService(
        masr_router=MASRouter(
            config=settings_to_router_config(get_settings(), fixture_mode=False)
        ),
        supervisor_bridge=bridge,
        supervisor_factory=Mock(),
        session_factory=app,
        maintenance_session_factory=maint,
        execution_authority_resolver=resolver,
        execution_plan_compiler=ExecutionPlanCompiler(),
    )
    launch_service = WorkflowLaunchService(
        _catalog(),
        execution_service=exec_service,
        session_factory=app,
    )
    ctx = TenantContext(user_id=USER_A, organization_id=ORG_A)

    try:
        # 1. Unconfigured provider -> 503 PROVIDER_NOT_CONFIGURED, zero runs, zero calls.
        monkeypatch.setattr(
            "src.api.services.direct_execution_service.configured_providers",
            lambda: {
                "deepseek": False,
                "gemini": False,
                "llama": False,
                "openrouter": False,
            },
        )
        with pytest.raises(ProviderNotConfiguredError) as uncfg:
            await launch_service.launch(
                _request(),
                tenant_context=ctx,
                idempotency_key="u1",
            )
        mapped = map_launch_error(uncfg.value)
        assert mapped.status_code == 503
        assert mapped.detail["code"] == "PROVIDER_NOT_CONFIGURED"

        # 2. Configured provider, unaffordable per-run max_cost_usd -> 422 BUDGET_EXCEEDED.
        monkeypatch.setattr(
            "src.api.services.direct_execution_service.configured_providers",
            lambda: {
                "deepseek": True,
                "gemini": False,
                "llama": False,
                "openrouter": False,
            },
        )
        with pytest.raises(WorkflowLaunchRejectedError) as unaffordable:
            await launch_service.launch(
                _request(budget=BudgetHint(max_cost_usd=Decimal("0.0001"))),
                tenant_context=ctx,
                idempotency_key="b1",
            )
        assert unaffordable.value.http_status == 422
        assert unaffordable.value.code == "BUDGET_EXCEEDED"

        # 3. Configured provider, daily spend cap below minimum initial call cost -> 429 DAILY_SPEND_CAP_EXCEEDED.
        monkeypatch.setattr(settings, "COST_DAILY_BUDGET_LIMIT", 0.0005)
        with pytest.raises(WorkflowLaunchRejectedError) as daily_cap:
            await launch_service.launch(
                _request(),
                tenant_context=ctx,
                idempotency_key="d1",
            )
        assert daily_cap.value.http_status == 429
        assert daily_cap.value.code == "DAILY_SPEND_CAP_EXCEEDED"

        assert bridge.admit_calls == 0
        assert bridge.execute_calls == 0
        async with admin() as session:
            run_count = await session.scalar(text("SELECT count(*) FROM agent_runs"))
            assert run_count == 0
    finally:
        await exec_service.close()


def _runs_auth_headers(
    org_id: str, user_id: str, *, idem_key: str | None = None
) -> dict[str, str]:
    headers = {"Authorization": f"Bearer {org_id}|{user_id}"}
    if idem_key is not None:
        headers["Idempotency-Key"] = idem_key
    return headers


def _build_pg_runs_http_app(
    launch_service: WorkflowLaunchService,
    exec_service: DirectExecutionService,
    session_factory: Factory,
) -> Any:
    """Mount ``runs.router`` with real ``get_tenant_context`` and ``get_session``."""
    from fastapi import FastAPI, HTTPException
    from fastapi.exceptions import RequestValidationError

    from src.api.middleware.error_envelope import (
        http_exception_handler,
        validation_exception_handler,
    )
    from src.api.routes import runs
    from src.api.services.direct_execution_service import (
        get_application_direct_execution_service,
    )
    from src.api.services.workflow_launch_service import (
        get_application_workflow_launch_service,
    )
    from src.auth.models import TokenPayload
    from src.middleware.auth_middleware import get_jwt_service
    from src.models.db.session import get_session

    class _ScopedJWT:
        async def validate_token(self, token: str) -> TokenPayload:
            org_id, user_id = token.split("|", 1)
            now = datetime.now(UTC)
            return TokenPayload(
                sub=user_id,
                email=f"{user_id}@example.com",
                organization_id=org_id,
                jti="j",
                iat=now,
                exp=now + timedelta(minutes=5),
                device_id=None,
                mfa=False,
            )

    async def _constrained_session() -> Any:
        async with session_factory() as db:
            try:
                yield db
                await db.commit()
            except Exception:
                await db.rollback()
                raise

    http_app = FastAPI()
    http_app.add_exception_handler(HTTPException, http_exception_handler)  # type: ignore[arg-type]
    http_app.add_exception_handler(RequestValidationError, validation_exception_handler)  # type: ignore[arg-type]
    http_app.include_router(runs.router, prefix="/api/v1")
    http_app.dependency_overrides[get_jwt_service] = _ScopedJWT
    http_app.dependency_overrides[get_session] = _constrained_session
    http_app.dependency_overrides[get_application_workflow_launch_service] = lambda: (
        launch_service
    )
    http_app.dependency_overrides[get_application_direct_execution_service] = lambda: (
        exec_service
    )
    return http_app


async def _seed_org_a_project(factory: Factory) -> str:
    async with tenant_session(factory, ORG_A) as seed_session:
        project_row = DBResearchProject(
            title="Pool Starvation Regression Project",
            query="What is photosynthesis?",
            domains=["research"],
            status=ProjectStatus.DRAFT,
            user_id=uuid.UUID(USER_A),
            organization_id=uuid.UUID(ORG_A),
        )
        seed_session.add(project_row)
        await seed_session.commit()
        return str(project_row.id)


@pytest.mark.parametrize("with_project", [True, False])
async def test_http_post_runs_releases_tenant_read_tx_before_launch_under_constrained_pg_pool(
    server: PostgresContainer, maint: Factory, admin: Factory, with_project: bool
) -> None:
    """Real-Postgres HTTP regression: POST /api/v1/runs must release the request
    read transaction opened by get_tenant_context (and optional project
    authorization) BEFORE calling launch(), so concurrent same-key POSTs do not
    starve a pool_size=1, max_overflow=0 PostgreSQL pool while preserving FORCE
    RLS, replay authorization, waiter cancellation, tenant isolation, and
    subsequent admissions."""
    import httpx
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
    from sqlalchemy.pool import QueuePool

    from tests.integration.test_rls_roles import _role_url

    await _seed_pg_users(admin)

    host, port = server.get_container_host_ip(), server.get_exposed_port(5432)
    admin_url = (
        f"postgresql://{server.username}:{server.password}"
        f"@{host}:{port}/{server.dbname}"
    )
    constrained_engine = create_async_engine(
        _role_url(admin_url, "cerebro_app"),
        pool_size=1,
        max_overflow=0,
        pool_timeout=2.0,
    )
    constrained_pool = constrained_engine.pool
    assert isinstance(constrained_pool, QueuePool)
    constrained_factory: Factory = async_sessionmaker(
        constrained_engine, expire_on_commit=False
    )

    project_id = (
        await _seed_org_a_project(constrained_factory) if with_project else None
    )
    launch_service, exec_service, bridge = _stack(constrained_factory, maint)
    exec_service.max_concurrent_executions = 2
    http_app = _build_pg_runs_http_app(
        launch_service, exec_service, constrained_factory
    )

    entered_precheck = asyncio.Event()
    release_precheck = asyncio.Event()
    waiters_entered = 0
    two_waiters_entered = asyncio.Event()
    checked_out_at_launch: list[int] = []

    orig_precheck = launch_service._precheck_launch
    orig_launch = launch_service.launch

    async def paused_precheck(*args: Any, **kwargs: Any) -> Any:
        if not entered_precheck.is_set():
            entered_precheck.set()
            await release_precheck.wait()
        return await orig_precheck(*args, **kwargs)

    async def tracked_launch(*args: Any, **kwargs: Any) -> Any:
        nonlocal waiters_entered
        checked_out_at_launch.append(constrained_pool.checkedout())
        if entered_precheck.is_set() and not release_precheck.is_set():
            waiters_entered += 1
            if waiters_entered >= 2:
                two_waiters_entered.set()
        return await orig_launch(*args, **kwargs)

    launch_service._precheck_launch = paused_precheck  # type: ignore[method-assign]
    launch_service.launch = tracked_launch  # type: ignore[method-assign]

    payload: dict[str, Any] = {
        "workflow_id": DEFAULT_RESEARCH_WORKFLOW_ID,
        "objective": "What is photosynthesis?",
        "dry_run": False,
    }
    if project_id is not None:
        payload["project_id"] = project_id

    idem_key = f"pg-pool-race-{'proj' if with_project else 'noproj'}"

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=http_app),
            base_url="http://testserver",
        ) as client:
            # 1. Start winner; pause it before its own DB acquisition.
            winner_task = asyncio.create_task(
                client.post(
                    "/api/v1/runs",
                    headers=_runs_auth_headers(ORG_A, USER_A, idem_key=idem_key),
                    json=payload,
                )
            )
            await asyncio.wait_for(entered_precheck.wait(), timeout=5.0)
            assert constrained_pool.checkedout() == 0

            # 2. Launch two same-key concurrent waiters on the pool_size=1 pool.
            waiter_cancel_task = asyncio.create_task(
                client.post(
                    "/api/v1/runs",
                    headers=_runs_auth_headers(ORG_A, USER_A, idem_key=idem_key),
                    json=payload,
                )
            )
            waiter_coalesce_task = asyncio.create_task(
                client.post(
                    "/api/v1/runs",
                    headers=_runs_auth_headers(ORG_A, USER_A, idem_key=idem_key),
                    json=payload,
                )
            )
            await asyncio.wait_for(two_waiters_entered.wait(), timeout=5.0)
            await asyncio.sleep(0.05)
            assert checked_out_at_launch == [0, 0, 0]
            assert constrained_pool.checkedout() == 0

            # 3. Cancel one waiter while in-flight; winner and other waiter stay healthy.
            waiter_cancel_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiter_cancel_task
            assert not winner_task.done()
            assert not waiter_coalesce_task.done()

            # 4. Release winner -> both winner and surviving waiter return 201 with RLS read.
            release_precheck.set()
            resp_winner, resp_waiter = await asyncio.gather(
                winner_task, waiter_coalesce_task
            )
            assert resp_winner.status_code == 201, resp_winner.text
            assert resp_waiter.status_code == 201, resp_waiter.text
            winner_body = resp_winner.json()
            waiter_body = resp_waiter.json()
            run_id = winner_body["run_id"]
            assert waiter_body["run_id"] == run_id
            assert winner_body["replayed"] is False
            assert waiter_body["replayed"] is True
            assert bridge.admit_calls == 1

            assert (
                await _wait_run_terminal(constrained_factory, run_id, ORG_A)
                == RunStatus.SUCCEEDED.value
            )

            async with admin() as session:
                run_count = await session.scalar(
                    text("SELECT count(*) FROM agent_runs")
                )
                started_count = await session.scalar(
                    text(
                        "SELECT count(*) FROM agent_run_events "
                        "WHERE event_type = 'run.started'"
                    )
                )
                assert run_count == 1
                assert started_count == 1

            # 5. Subsequent replay succeeds with RLS-scoped response read and no extra dispatch.
            replay_resp = await client.post(
                "/api/v1/runs",
                headers=_runs_auth_headers(ORG_A, USER_A, idem_key=idem_key),
                json=payload,
            )
            assert replay_resp.status_code == 201, replay_resp.text
            assert replay_resp.json()["run_id"] == run_id
            assert replay_resp.json()["replayed"] is True
            assert bridge.admit_calls == 1

            # 6. Tenant isolation & replay authorization under FORCE RLS.
            foreign_read = await client.get(
                f"/api/v1/runs/{run_id}",
                headers=_runs_auth_headers(ORG_B, USER_B),
            )
            assert foreign_read.status_code == 404, foreign_read.text

            own_read = await client.get(
                f"/api/v1/runs/{run_id}",
                headers=_runs_auth_headers(ORG_A, USER_A),
            )
            assert own_read.status_code == 200, own_read.text
            assert own_read.json()["run_id"] == run_id

            if with_project:
                foreign_replay = await client.post(
                    "/api/v1/runs",
                    headers=_runs_auth_headers(ORG_B, USER_B, idem_key=idem_key),
                    json=payload,
                )
                assert foreign_replay.status_code == 404, foreign_replay.text
                assert run_id not in foreign_replay.text

            # 7. Successful later admissions prove tenant isolation and no leaked resources.
            launch_service._precheck_launch = orig_precheck  # type: ignore[method-assign]
            launch_service.launch = orig_launch  # type: ignore[method-assign]

            org_b_launch = await client.post(
                "/api/v1/runs",
                headers=_runs_auth_headers(ORG_B, USER_B, idem_key=idem_key),
                json={
                    "workflow_id": DEFAULT_RESEARCH_WORKFLOW_ID,
                    "objective": "What is photosynthesis?",
                    "dry_run": False,
                },
            )
            assert org_b_launch.status_code == 201, org_b_launch.text
            org_b_run_id = org_b_launch.json()["run_id"]
            assert org_b_run_id != run_id
            assert org_b_launch.json()["replayed"] is False
            assert (
                await _wait_run_terminal(constrained_factory, org_b_run_id, ORG_B)
                == RunStatus.SUCCEEDED.value
            )

            later_a = await client.post(
                "/api/v1/runs",
                headers=_runs_auth_headers(ORG_A, USER_A, idem_key=f"{idem_key}-later"),
                json={
                    "workflow_id": DEFAULT_RESEARCH_WORKFLOW_ID,
                    "objective": "What is photosynthesis?",
                    "dry_run": False,
                },
            )
            assert later_a.status_code == 201, later_a.text
            later_a_run_id = later_a.json()["run_id"]
            assert later_a_run_id not in {run_id, org_b_run_id}
            assert later_a.json()["replayed"] is False
            assert (
                await _wait_run_terminal(constrained_factory, later_a_run_id, ORG_A)
                == RunStatus.SUCCEEDED.value
            )
            assert bridge.admit_calls == 3
        await exec_service.close()
        assert constrained_pool.checkedout() == 0
    finally:
        release_precheck.set()
        await exec_service.close()
        await constrained_engine.dispose()
