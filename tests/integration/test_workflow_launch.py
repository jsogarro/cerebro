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

    # Process B has a completely cold resolver (no warm_from_snapshots!) and sees it immediately.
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
