"""Proves ``src/api/main.py``'s actual lifespan wiring — not just the
primitives it calls — closes the Wave 3 Packet 3C restart hazard.

``tests/integration/test_direct_execution_restart_recovery.py`` proves
``DirectExecutionService.restore_active_executions`` rehydrates
``active_executions``, and ``PersistedExecutionAuthorityResolver.resolve_async``
resolves persisted authorities on demand from the database. Neither proves
``src/api/main.py`` actually wires the resolver and restart recovery into the
real lifespan in the right order before the app starts serving — that is what
this test targets: durable state seeded before "the process disappears"
(module-level DB globals reset, so ``init_db()`` reinitializes as if from
cold), read back by a brand-new ``FastAPI`` app entering ``main.lifespan`` for
the first time, exactly as happens on a real restart.
"""

import uuid
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession
from sqlalchemy.orm import sessionmaker

from src.api.services.direct_execution_service import DirectExecutionService
from src.api.services.execution_authority_resolver import (
    PersistedExecutionAuthorityResolver,
)
from src.core.contracts import (
    Attempt,
    ExecutionBudget,
    FallbackMode,
    PinnedVersions,
    ProviderModelPolicy,
    ProviderModelRoute,
    RunStatus,
    Task,
    TaskStatus,
    WorkerAssignment,
)
from src.models.execution_authority import (
    ExecutionAuthorityBinding,
    ExecutionAuthorityReference,
)
from src.repositories.execution_authority_repository import ExecutionAuthorityRepository
from src.repositories.run_lifecycle_repository import RunLifecycleRepository

pytestmark = [pytest.mark.integration]

ORG_ID = "00000000-0000-0000-0000-0000000000fe"


def _seeded_binding(run_id: str, *, now: datetime) -> ExecutionAuthorityBinding:
    import dataclasses

    raw = ExecutionAuthorityBinding.create_for_test(
        authority_id="lifespan-restart-authority",
        authority_version="1",
        run_id=run_id,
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
        ),
        edges=(),
        provider_model_policy=ProviderModelPolicy(
            primary=ProviderModelRoute(provider="gemini", model="gemini-2.5-pro"),
            fallback_mode=FallbackMode.FAIL_CLOSED,
            fallbacks=(),
            provider_allowlist=("gemini",),
            model_allowlist=("gemini-2.5-pro",),
        ),
        budget=ExecutionBudget(
            max_cost_usd=0,
            max_total_tokens=1,
            max_tool_invocations=0,
            max_parallel_tasks=1,
            max_attempts_per_task=1,
            task_timeout_seconds=60,
        ),
        stop_conditions=("complete",),
        evaluator_requirements=(),
        deadline=datetime.now(UTC) + timedelta(hours=1),
        compiled_at=now,
    )
    return dataclasses.replace(
        raw,
        run=raw.run.model_copy(
            update={"tenant_id": ORG_ID, "idempotency_key": f"key-{run_id}"}
        ),
    )


async def _seed_pre_restart_state(
    session_factory, *, run_id: str, execution_id: str, project_id: str
) -> None:
    """Write exactly the durable rows a real admitted-and-running execution
    would have left behind, using the same repositories production code
    uses — independent of any FastAPI app or lifespan."""

    now = datetime.now(UTC)
    binding = _seeded_binding(run_id, now=now)
    async with session_factory() as session:
        lifecycle_repo = RunLifecycleRepository(session)
        await lifecycle_repo.create_run(binding.run, organization_id=ORG_ID)
        run_row = await lifecycle_repo.get_run(run_id, organization_id=ORG_ID)
        assert run_row is not None
        run_transition_at = max(now, run_row.created_at)
        queued = binding.run.transition_to(RunStatus.QUEUED, at=run_transition_at)
        running = queued.transition_to(RunStatus.RUNNING, at=run_transition_at)
        await lifecycle_repo.record_run_transition(queued, organization_id=ORG_ID)
        await lifecycle_repo.record_run_transition(running, organization_id=ORG_ID)

        task = Task(
            task_id=str(uuid.uuid4()),
            run_id=run_id,
            task_key=execution_id,
            task_type="execution_plan",
            objective="Restart recovery via the real lifespan",
            idempotency_key=f"{binding.run.idempotency_key}:task",
            input={"project_id": project_id, "execution_id": execution_id},
            created_at=now,
            updated_at=now,
        )
        task_row = await lifecycle_repo.create_task(task, organization_id=ORG_ID)
        task_transition_at = max(now, task_row.created_at)
        ready = task.transition_to(TaskStatus.READY, at=task_transition_at)
        running_task = ready.transition_to(TaskStatus.RUNNING, at=task_transition_at)
        await lifecycle_repo.record_task_transition(ready, organization_id=ORG_ID)
        await lifecycle_repo.record_task_transition(
            running_task, organization_id=ORG_ID
        )

        attempt = Attempt(
            attempt_id=str(uuid.uuid4()),
            task_id=task.task_id,
            ordinal=1,
            idempotency_key=f"{task.idempotency_key}:attempt-1",
            created_at=now,
            updated_at=now,
        )
        await lifecycle_repo.create_attempt(
            attempt, run_id=run_id, organization_id=ORG_ID
        )

        await ExecutionAuthorityRepository(session).create(
            binding, organization_id=ORG_ID, is_template=False
        )
        resolver = PersistedExecutionAuthorityResolver(clock=lambda: now)
        await resolver.register(
            session,
            binding=binding,
            organization_id=ORG_ID,
            config_snapshot_id=f"snapshot-{run_id}",
            pinned_versions=PinnedVersions(
                workflow_definition_id="workflow-1",
                workflow_definition_version="1",
                routing_policy_id="policy-1",
                routing_policy_version="1",
                event_envelope_version="1.0",
            ),
        )
        await session.commit()


@pytest.mark.asyncio
async def test_main_lifespan_resolves_authority_and_restores_active_executions(
    test_engine: AsyncEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.api import main
    from src.api.services import (
        agent_execution_service,
        masr_routing_service,
        supervisor_coordination_service,
        talkhier_session_service,
    )
    from src.models.db import session as db_session_module

    # ``str(engine.url)`` masks the password; the real DSN is required for a
    # second, independent engine (main.lifespan's own ``init_db()``) to
    # authenticate against the same testcontainer.
    connection_url = test_engine.url.render_as_string(hide_password=False)
    run_id = "lifespan-restart-run"
    execution_id = "lifespan-restart-execution"
    project_id = str(uuid.uuid4())

    seed_session_factory = sessionmaker(
        test_engine, class_=AsyncSession, expire_on_commit=False
    )
    await _seed_pre_restart_state(
        seed_session_factory,
        run_id=run_id,
        execution_id=execution_id,
        project_id=project_id,
    )

    # Simulate "the process disappeared": reset the module-level engine/
    # session-factory globals so the next ``init_db()`` call inside
    # ``main.lifespan`` initializes fresh, the same way it would on a real
    # process restart — while pointing at the *same* database, so what it
    # finds there is exactly what a real restart would find.
    db_session_module._engine = None
    db_session_module._async_session_factory = None
    monkeypatch.setattr(main.settings, "DATABASE_URL", connection_url)
    # One superuser serves every role here; the roles themselves are covered
    # by test_rls_roles.
    monkeypatch.setattr(main.settings, "MAINTENANCE_DATABASE_URL", connection_url)

    class _Runtime:
        def __init__(self) -> None:
            self.router = SimpleNamespace(route=AsyncMock())

        async def close(self) -> None:
            return None

    class _LifespanService:
        def __init__(self, **_kwargs: object) -> None:
            pass

        async def close(self) -> None:
            return None

    monkeypatch.setattr(main.MASRRuntime, "create", AsyncMock(return_value=_Runtime()))
    monkeypatch.setattr(main.settings, "GEMINI_API_KEY", "")
    monkeypatch.setattr(main.event_publisher, "initialize", AsyncMock())
    monkeypatch.setattr(main.event_publisher, "shutdown", AsyncMock())
    monkeypatch.setattr(
        agent_execution_service,
        "configure_agent_execution_service",
        lambda **_kwargs: AsyncMock(),
    )
    monkeypatch.setattr(masr_routing_service, "MASRRoutingService", _LifespanService)
    monkeypatch.setattr(
        talkhier_session_service, "TalkHierSessionService", _LifespanService
    )
    monkeypatch.setattr(
        supervisor_coordination_service,
        "SupervisorCoordinationService",
        _LifespanService,
    )

    test_app = FastAPI(lifespan=main.lifespan)
    # Deliberately do NOT set ``test_app.state.execution_authority_resolver``
    # — that override branch is what every other lifespan test exercises.
    # Leaving it unset forces the real ``PersistedExecutionAuthorityResolver``
    # path, which starts with an empty cache and resolves persisted authorities
    # on demand via ``resolve_async``.

    try:
        with TestClient(test_app) as client:  # triggers lifespan
            service = test_app.state.direct_execution_service
            assert isinstance(service, DirectExecutionService)
            resolver = service.execution_authority_resolver
            assert isinstance(resolver, PersistedExecutionAuthorityResolver)
            assert resolver._bindings == {}

            assert client.portal is not None
            resolved = client.portal.call(
                lambda: resolver.resolve_async(
                    ExecutionAuthorityReference(
                        authority_id="lifespan-restart-authority",
                        authority_version="1",
                    ),
                    organization_id=ORG_ID,
                )
            )
            assert resolved.run.run_id == run_id

            assert execution_id in service.active_executions
            recovered = service.active_executions[execution_id]
            assert recovered.status == "running"
            assert recovered.run_id == run_id
            assert recovered.project_id == project_id
    finally:
        db_session_module._engine = None
        db_session_module._async_session_factory = None


@pytest.mark.asyncio
async def test_main_lifespan_starts_and_stops_the_run_event_wakeup_subscriber(
    test_engine: AsyncEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.api import main
    from src.api.services import (
        agent_execution_service,
        masr_routing_service,
        run_event_wakeup,
        supervisor_coordination_service,
        talkhier_session_service,
    )
    from src.models.db import session as db_session_module

    db_session_module._engine = None
    db_session_module._async_session_factory = None
    connection_url = test_engine.url.render_as_string(hide_password=False)
    monkeypatch.setattr(main.settings, "DATABASE_URL", connection_url)
    monkeypatch.setattr(main.settings, "MAINTENANCE_DATABASE_URL", connection_url)

    class _Runtime:
        router = SimpleNamespace(route=AsyncMock())

        async def close(self) -> None:
            return None

    class _LifespanService:
        def __init__(self, **_kwargs: object) -> None:
            pass

        async def close(self) -> None:
            return None

    events: list[str] = []

    class _RecordingSubscriber:
        def __init__(self, *, redis_client: object, session_factory: object) -> None:
            events.append("built")

        def start(self) -> None:
            events.append("start")

        async def stop(self) -> None:
            events.append("stop")

    monkeypatch.setattr(main.MASRRuntime, "create", AsyncMock(return_value=_Runtime()))
    monkeypatch.setattr(main.settings, "GEMINI_API_KEY", "")
    monkeypatch.setattr(main.event_publisher, "initialize", AsyncMock())
    monkeypatch.setattr(main.event_publisher, "shutdown", AsyncMock())
    monkeypatch.setattr(main.event_publisher, "redis_subscriber", object())
    monkeypatch.setattr(
        run_event_wakeup, "RunEventWakeupSubscriber", _RecordingSubscriber
    )
    monkeypatch.setattr(
        agent_execution_service,
        "configure_agent_execution_service",
        lambda **_kwargs: AsyncMock(),
    )
    monkeypatch.setattr(masr_routing_service, "MASRRoutingService", _LifespanService)
    monkeypatch.setattr(
        talkhier_session_service, "TalkHierSessionService", _LifespanService
    )
    monkeypatch.setattr(
        supervisor_coordination_service,
        "SupervisorCoordinationService",
        _LifespanService,
    )

    with TestClient(FastAPI(lifespan=main.lifespan)):
        assert events == ["built", "start"]

    assert events == ["built", "start", "stop"]


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", [True, False])
async def test_main_lifespan_registers_the_evaluation_handler_only_when_enabled(
    test_engine: AsyncEngine, monkeypatch: pytest.MonkeyPatch, enabled: bool
) -> None:
    from src.api import main
    from src.api.services import (
        agent_execution_service,
        masr_routing_service,
        outbox_relay,
        supervisor_coordination_service,
        talkhier_session_service,
    )
    from src.models.db import session as db_session_module

    db_session_module._engine = None
    db_session_module._async_session_factory = None
    connection_url = test_engine.url.render_as_string(hide_password=False)
    monkeypatch.setattr(main.settings, "DATABASE_URL", connection_url)
    monkeypatch.setattr(main.settings, "MAINTENANCE_DATABASE_URL", connection_url)

    class _Runtime:
        router = SimpleNamespace(route=AsyncMock())

        async def close(self) -> None:
            return None

    class _LifespanService:
        def __init__(self, **_kwargs: object) -> None:
            pass

        async def close(self) -> None:
            return None

    captured: dict[str, object] = {}

    class _RecordingRelay:
        def __init__(self, **kwargs: Any) -> None:
            captured.update(kwargs["handlers"])

        def start(self) -> None:
            return None

        async def stop(self) -> None:
            return None

    monkeypatch.setattr(main.settings, "EVALUATION_DISPATCH_ENABLED", enabled)
    monkeypatch.setattr(outbox_relay, "OutboxRelay", _RecordingRelay)

    monkeypatch.setattr(main.MASRRuntime, "create", AsyncMock(return_value=_Runtime()))
    monkeypatch.setattr(main.settings, "GEMINI_API_KEY", "")
    monkeypatch.setattr(main.event_publisher, "initialize", AsyncMock())
    monkeypatch.setattr(main.event_publisher, "shutdown", AsyncMock())
    monkeypatch.setattr(
        agent_execution_service,
        "configure_agent_execution_service",
        lambda **_kwargs: AsyncMock(),
    )
    monkeypatch.setattr(masr_routing_service, "MASRRoutingService", _LifespanService)
    monkeypatch.setattr(
        talkhier_session_service, "TalkHierSessionService", _LifespanService
    )
    monkeypatch.setattr(
        supervisor_coordination_service,
        "SupervisorCoordinationService",
        _LifespanService,
    )

    with TestClient(FastAPI(lifespan=main.lifespan)):
        pass

    assert sorted(captured) == (
        ["adaptive_outcome", "evaluation", "experiment_outcome", "library_ingestion"]
        if enabled
        else ["adaptive_outcome", "experiment_outcome", "library_ingestion"]
    )


@pytest.fixture
def durable_app(test_engine, monkeypatch):
    from src.api import main
    from src.models.db import session as db

    url = test_engine.url.render_as_string(hide_password=False)
    monkeypatch.setattr(db, "_engine", None)
    monkeypatch.setattr(db, "_async_session_factory", None)
    monkeypatch.setattr(main.settings, "DATABASE_URL", url)
    monkeypatch.setattr(main.settings, "MAINTENANCE_DATABASE_URL", url)
    monkeypatch.setattr(main.settings, "EVALUATION_DISPATCH_ENABLED", True)
    monkeypatch.setattr(main.settings, "GEMINI_API_KEY", "")
    monkeypatch.setattr(main.MASRRuntime, "create", AsyncMock(return_value=AsyncMock()))
    monkeypatch.setattr(main.event_publisher, "initialize", AsyncMock())
    monkeypatch.setattr(main.event_publisher, "shutdown", AsyncMock())
    return FastAPI(lifespan=main.lifespan)


async def test_main_lifespan_shares_one_hook_list_with_the_evaluation_handler(
    durable_app, monkeypatch
):
    from unittest.mock import Mock

    from src.api.services import outbox_relay

    relay = Mock(return_value=SimpleNamespace(start=lambda: None, stop=AsyncMock()))
    monkeypatch.setattr(outbox_relay, "OutboxRelay", relay)
    async with durable_app.router.lifespan_context(durable_app):
        handler = relay.call_args.kwargs["handlers"]["evaluation"]
        hooks = durable_app.state.evaluation_recorded_hooks
        assert handler.recorded_hooks is hooks
        hook = Mock()
        hooks.append(hook)
        assert handler.recorded_hooks[-1] is hook


@pytest.mark.parametrize(
    "mode", ["enabled", "tracing_off", "sdk_disabled", "init_false"]
)
async def test_lifespan_mirrors_committed_evaluation_when_otel_initializes(
    durable_app, monkeypatch, mode
):
    from functools import partial
    from unittest.mock import Mock

    from opentelemetry.sdk.logs.export import InMemoryLogRecordExporter
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
        InMemorySpanExporter,
    )

    from src.api import main
    from src.api.services import outbox_relay
    from src.api.services.evaluation_telemetry import evaluation_result_hook
    from src.core import otel
    from src.core.evaluation.events import EVALUATION_TRIGGER_EVENT
    from src.models.db.run_event import AgentRunEventOutbox
    from src.models.db.session import get_session_factory
    from src.repositories.evaluation_result_repository import EvaluationResultRepository

    logs = InMemoryLogRecordExporter()
    # Without a citation corpus or claim fixtures the registry holds a single
    # evaluator.
    for name in (
        "CITATION_CORPUS",
        "CITATION_CORPUS_SHA256",
        "CLAIM_SUPPORT_FIXTURE_MANIFEST",
        "CLAIM_SUPPORT_FIXTURE_MANIFEST_SHA256",
    ):
        monkeypatch.setattr(main.settings, name, None)
    monkeypatch.setattr(main.settings, "ENABLE_TRACING", mode != "tracing_off")
    monkeypatch.setenv(
        "OTEL_SDK_DISABLED", "true" if mode == "sdk_disabled" else "false"
    )
    init = partial(
        otel.init_otel, log_exporter=logs, span_exporter=InMemorySpanExporter()
    )
    monkeypatch.setattr(
        otel, "init_otel", Mock(return_value=False) if mode == "init_false" else init
    )
    relays = Mock(return_value=[])
    monkeypatch.setattr(outbox_relay, "build_outbox_relays", relays)

    async with durable_app.router.lifespan_context(durable_app):
        handler = relays.call_args.kwargs["handlers"]["evaluation"]
        hooks = durable_app.state.evaluation_recorded_hooks
        assert handler.recorded_hooks is hooks
        assert hooks.count(evaluation_result_hook) == int(mode == "enabled")

        run = _seeded_binding("telemetry-run", now=datetime.now(UTC)).run
        factory = get_session_factory()
        async with factory.begin() as session:
            await RunLifecycleRepository(session).create_run(
                run, organization_id=ORG_ID
            )
        assert await handler(
            AgentRunEventOutbox(
                run_id=run.run_id,
                organization_id=uuid.UUID(ORG_ID),
                payload={"event_type": EVALUATION_TRIGGER_EVENT},
            )
        )
        async with factory() as session:
            (result,) = await EvaluationResultRepository(
                session
            ).list_evaluations_for_run(run.run_id, organization_id=ORG_ID)
        records = logs.get_finished_logs()
        if mode == "enabled":
            (entry,) = records
            assert entry.log_record.event_name == "gen_ai.evaluation.result"
            attributes = entry.log_record.attributes
            assert attributes["cerebro.run_id"] == result.run_id
            assert attributes["cerebro.evaluator.id"] == result.evaluator_id
            assert attributes["gen_ai.evaluation.score.label"] == result.status
        else:
            assert not records

    if mode == "enabled":
        async with durable_app.router.lifespan_context(durable_app):
            new_hooks = durable_app.state.evaluation_recorded_hooks
            assert (
                relays.call_args.kwargs["handlers"]["evaluation"].recorded_hooks
                is new_hooks
            )
            assert new_hooks is not hooks
            assert new_hooks.count(evaluation_result_hook) == 1


async def test_main_lifespan_starts_and_stops_every_relay_from_the_factory(
    durable_app, monkeypatch
):
    from unittest.mock import Mock

    from src.api.services import outbox_relay

    relays = [SimpleNamespace(start=Mock(), stop=AsyncMock()) for _ in range(2)]
    factory = Mock(return_value=relays)
    monkeypatch.setattr(outbox_relay, "build_outbox_relays", factory, raising=False)
    async with durable_app.router.lifespan_context(durable_app):
        factory.assert_called_once()
        maps = factory.call_args.kwargs
        assert maps["long_handlers"] == {}
        assert "evaluation" in maps["handlers"]
        assert durable_app.state.outbox_routable_destinations == frozenset(
            maps["handlers"]
        )
        for relay in relays:
            relay.start.assert_called_once_with()
            relay.stop.assert_not_called()
    for relay in relays:
        relay.stop.assert_awaited_once_with()


async def test_lifespan_sets_routable_destinations_on_the_active_service(
    durable_app, monkeypatch
):
    from src.api.services import outbox_relay

    compose = outbox_relay.build_outbox_relays
    maps = {}

    def with_long_handler(**kwargs):
        kwargs["long_handlers"]["judge"] = AsyncMock(return_value=True)
        maps.update(main=set(kwargs["handlers"]), long=set(kwargs["long_handlers"]))
        return compose(**kwargs)

    restored = []

    async def restore(service):
        restored.append(service)
        assert {"evaluation", "judge"} <= service.routable_destinations
        return 0

    monkeypatch.setattr(outbox_relay, "build_outbox_relays", with_long_handler)
    monkeypatch.setattr(DirectExecutionService, "restore_active_executions", restore)
    async with durable_app.router.lifespan_context(durable_app):
        service = durable_app.state.direct_execution_service
        assert restored == [service]
        assert "evaluation" in maps["main"] and "judge" in maps["long"] - maps["main"]
        assert (
            service.routable_destinations
            == durable_app.state.outbox_routable_destinations
            == maps["main"] | maps["long"]
        )
