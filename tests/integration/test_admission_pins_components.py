"""Component identities captured by durable admission and delivered to plan workers."""

import asyncio
from dataclasses import replace
from unittest.mock import AsyncMock, Mock

import pytest
from prometheus_client import REGISTRY
from sqlalchemy.ext.asyncio import async_sessionmaker
from structlog.testing import capture_logs

from src.agents.literature_review_agent import LiteratureReviewAgent
from src.agents.models import AgentTask
from src.ai_brain.router.routing_types import RoutingExecutionPolicy
from src.api.services.direct_execution_service import ExecutionStatus
from src.api.services.execution_authority_resolver import (
    MappingExecutionAuthorityResolver,
)
from src.core.capabilities import PINNED_VERSIONS_CONTEXT_KEY
from src.core.claims.resolution import RESOLVER_EVALUATOR_VERSION
from src.core.config import settings
from src.core.contracts import (
    FallbackMode,
    PinnedVersions,
    ProviderModelPolicy,
    ProviderModelRoute,
)
from src.core.contracts import PinnedComponentKind as Kind
from src.core.contracts.base import canonical_sha256
from src.core.contracts.generation import (
    GENERATION_OVERRIDE_CONTEXT_KEY,
    WORKER_POLICY,
    GenerationOverride,
)
from src.core.contracts.pinning import ComponentChange
from src.core.evaluation.coverage import ClaimsCoverageEvaluator
from src.core.evaluation.registry import EvaluatorRegistry
from src.models.execution_authority import ExecutionAuthorityReference
from src.repositories.run_config_snapshot_repository import RunConfigSnapshotRepository
from src.services.prompts import agent_prompts
from tests.integration.crash_fixtures import ORG_ID, make_binding, make_project
from tests.integration.test_admission_version_pinning import _service

pytestmark = pytest.mark.integration


@pytest.fixture
def session_factory(test_engine):
    return async_sessionmaker(test_engine, expire_on_commit=False)


async def _snapshot(factory, binding, *, registry=None):
    service = _service(factory, MappingExecutionAuthorityResolver({}))
    service.evaluation_registry = registry
    project = make_project()
    status = ExecutionStatus(
        execution_id=binding.run.run_id,
        project_id=str(project.id),
        status="pending",
        current_phase="initialization",
    )
    try:
        await service._admit_run(status, binding, project)
        async with factory() as session:
            row = await RunConfigSnapshotRepository(session).get_by_run(
                binding.run.run_id, organization_id=ORG_ID
            )
            assert row is not None
            pins = PinnedVersions.model_validate(row.pinned_versions)
            return row, pins
    finally:
        await service.close()


async def test_snapshot_lists_prompt_model_policy_schema_and_evaluator_pins(
    session_factory,
):
    binding = make_binding("all-pins")
    primary = binding.provider_model_policy.primary
    fallback = ProviderModelRoute(provider="openrouter", model="deepseek/deepseek-chat")
    binding = replace(
        binding,
        workers=(
            binding.workers[0].model_copy(update={"worker_type": "literature_review"}),
        ),
        provider_model_policy=ProviderModelPolicy(
            primary=primary,
            fallbacks=(fallback,),
            fallback_mode=FallbackMode.ORDERED_PROVIDER_MODEL,
            provider_allowlist=(primary.provider, fallback.provider),
            model_allowlist=(primary.model, fallback.model),
        ),
    )
    row, pins = await _snapshot(session_factory, binding)
    assert {p.kind for p in pins.components} == {
        Kind.PROMPT,
        Kind.MODEL,
        Kind.POLICY,
        Kind.ARTIFACT_SCHEMA,
        Kind.EVALUATOR,
    }
    for role, route in (("primary", primary), ("fallback-1", fallback)):
        assert (
            pins.version_of(Kind.MODEL, f"route:{role}")
            == f"{route.provider}/{route.model}"
        )
        assert pins.content_hash_of(Kind.MODEL, f"route:{role}") == canonical_sha256(
            {"provider": route.provider, "model": route.model}
        )
    prompts = [p for p in pins.components if p.kind == Kind.PROMPT]
    assert {p.component_id for p in prompts} == {
        "literature_review:generate_literature_agent_prompt",
        "verification:generate_verification_agent_prompt",
        "worker.tool_call_instructions",
    }
    assert all(p.content_sha256 and len(p.content_sha256) == 64 for p in prompts)
    assert row.configuration["prompt_pins"] == [
        p.model_dump(mode="json") for p in prompts
    ]
    assert pins.version_of(Kind.POLICY, "generation-policy:worker") == "1"
    assert pins.content_hash_of(
        Kind.POLICY, "generation-policy:worker"
    ) == canonical_sha256(WORKER_POLICY.model_dump(mode="json"))
    assert (
        pins.version_of(Kind.EVALUATOR, "claim-support-resolver")
        == RESOLVER_EVALUATOR_VERSION
    )
    assert pins.content_hash_of(Kind.EVALUATOR, "claim-support-resolver") is None
    assert pins.version_of(Kind.EVALUATOR, "claims.coverage") == "1.0.0"
    assert all(p.component_id != "model-catalog" for p in pins.components)


async def test_gate_pin_tracks_verification_requirement(session_factory):
    binding = make_binding("unverified")
    _, off = await _snapshot(session_factory, binding)
    _, on = await _snapshot(
        session_factory,
        replace(
            binding,
            run=make_binding("verified").run,
            evaluator_requirements=("verification_loop",),
        ),
    )
    assert off.version_of(Kind.EVALUATOR, "verification-gate") is None
    assert on.version_of(Kind.EVALUATOR, "verification-gate") == "1/rounds=2"
    assert (
        on.content_hash_of(Kind.EVALUATOR, "verification-gate")
        == agent_prompts.get_agent_prompt_pin("verification").content_sha256
    )


@pytest.mark.parametrize(
    "keys",
    [
        [("custom.score", "1"), ("custom.score", "2"), ("custom.score@1", "3")],
        [
            ("claim-support-resolver", "1"),
            ("verification-gate", "2"),
            ('custom.雪@"', 'v"1'),
            ("x" * 255, "1" * 100),
        ],
    ],
    ids=["reviewer-collision", "reserved-and-long"],
)
async def test_registry_pin_ids_preserve_all_snapshot_components(session_factory, keys):
    registry = EvaluatorRegistry()
    for name, version in reversed(keys):
        evaluator = ClaimsCoverageEvaluator()
        evaluator.evaluator_id = name
        evaluator.evaluator_version = version
        registry.register(evaluator, input_sha256=canonical_sha256([name, version]))
    _, pins = await _snapshot(
        session_factory,
        replace(
            make_binding("registry"), evaluator_requirements=("verification_loop",)
        ),
        registry=registry,
    )
    assert {p.kind for p in pins.components} == {
        Kind.PROMPT,
        Kind.EVALUATOR,
        Kind.MODEL,
        Kind.ARTIFACT_SCHEMA,
        Kind.POLICY,
    }
    evaluators = pins.versions_for(Kind.EVALUATOR)
    names = {name for name, _ in keys}
    assert len(evaluators) == len(names) + 2
    for name in names:
        versions = sorted(version for key, version in keys if key == name)
        assert evaluators[name] == ",".join(versions)
        digests = [canonical_sha256([name, version]) for version in versions]
        assert pins.content_hash_of(Kind.EVALUATOR, name) == (
            digests[0] if len(digests) == 1 else canonical_sha256(digests)
        )
    assert sorted(evaluators[key] for key in evaluators.keys() - names) == sorted(
        [RESOLVER_EVALUATOR_VERSION, "1/rounds=2"]
    )


@pytest.mark.parametrize("long_field", ["model", "worker_id"])
async def test_long_authority_ids_preserve_all_components(session_factory, long_field):
    binding = make_binding("long")
    if long_field == "model":
        route = ProviderModelRoute(provider="gemini", model="m" * 96)
        binding = replace(
            binding,
            provider_model_policy=ProviderModelPolicy(
                primary=route,
                fallback_mode=FallbackMode.FAIL_CLOSED,
                fallbacks=(),
                provider_allowlist=(route.provider,),
                model_allowlist=(route.model,),
            ),
        )
    else:
        worker = type(binding.workers[0]).model_validate(
            {**binding.workers[0].model_dump(mode="json"), "worker_id": "w" * 240}
        )
        binding = replace(binding, workers=(worker,))
    _, pins = await _snapshot(session_factory, binding)
    route = binding.provider_model_policy.primary
    assert pins.content_hash_of(Kind.MODEL, "route:primary") == canonical_sha256(
        {"provider": route.provider, "model": route.model}
    )
    schema_pins = [p for p in pins.components if p.kind == Kind.ARTIFACT_SCHEMA]
    assert len(schema_pins) == 1
    assert schema_pins[0].content_sha256 == canonical_sha256({})


async def test_identical_pins_have_equal_pins_digest_but_different_snapshot_hash(
    session_factory,
):
    first = make_binding("first")
    second = replace(first, run=make_binding("second").run)
    a, before = await _snapshot(session_factory, first)
    b, after = await _snapshot(session_factory, second)
    assert before.pins_sha256() == after.pins_sha256()
    assert a.content_sha256 != b.content_sha256


async def test_a_prompt_edit_changes_exactly_that_pin(session_factory, monkeypatch):
    _, before = await _snapshot(session_factory, make_binding("before"))
    monkeypatch.setattr(
        agent_prompts, "TOOL_CALL_RESPONSE_INSTRUCTIONS", "Edited tool instructions"
    )
    _, after = await _snapshot(session_factory, make_binding("after"))
    assert before.diff(after) == (
        ComponentChange(
            kind=Kind.PROMPT,
            component_id="worker.tool_call_instructions",
            change="content",
        ),
    )


async def test_an_output_schema_edit_changes_exactly_that_pin(session_factory):
    _, before = await _snapshot(session_factory, make_binding("before"))
    binding = make_binding("after")
    schema = {"properties": {"refs": {"type": "array", "items": {"type": "string"}}}}
    worker = binding.workers[0]
    worker = type(worker).model_validate(
        {**worker.model_dump(mode="json"), "output_schema": schema}
    )
    _, after = await _snapshot(session_factory, replace(binding, workers=(worker,)))
    component_id = f"worker:{worker.worker_id}:output_schema"
    assert before.diff(after) == (
        ComponentChange(
            kind=Kind.ARTIFACT_SCHEMA, component_id=component_id, change="content"
        ),
    )
    digest = canonical_sha256(schema)
    assert after.content_hash_of(Kind.ARTIFACT_SCHEMA, component_id) == digest
    assert after.version_of(Kind.ARTIFACT_SCHEMA, component_id) == digest[:12]


@pytest.mark.parametrize(
    "failure", ["prompt", "duplicate", "serialization", "component-json"]
)
async def test_pin_collection_failure_admits_with_empty_components(
    session_factory, monkeypatch, failure
):
    if failure == "prompt":
        monkeypatch.setattr(
            agent_prompts,
            "get_tool_call_instructions_pin",
            Mock(side_effect=RuntimeError("unreadable prompt")),
        )
    elif failure == "duplicate":
        pin = agent_prompts.get_tool_call_instructions_pin()
        monkeypatch.setattr(
            "src.api.services.direct_execution_service.collect_run_pins",
            lambda *a, **kw: (pin, pin),
        )
    elif failure == "serialization":
        monkeypatch.setattr(
            type(agent_prompts.get_tool_call_instructions_pin()),
            "model_dump",
            Mock(side_effect=ValueError("unserializable prompt")),
        )
    else:
        dump = PinnedVersions.model_dump

        def dump_components(pins, **kwargs):
            if pins.versions_for(Kind.MODEL):
                raise ValueError("unserializable components")
            return dump(pins, **kwargs)

        monkeypatch.setattr(PinnedVersions, "model_dump", dump_components)
    counter = "cerebro_run_pins_failed_total"
    before = REGISTRY.get_sample_value(counter) or 0
    with capture_logs() as logs:
        row, pins = await _snapshot(session_factory, make_binding("failed-pins"))
    assert pins.components == ()
    assert ("prompt_pins" in row.configuration) == (
        failure in {"duplicate", "component-json"}
    )
    assert REGISTRY.get_sample_value(counter) == before + 1
    assert any(
        msg["event"] == "run_pins_collection_failed" and msg["log_level"] == "error"
        for msg in logs
    )


@pytest.mark.parametrize(
    "enabled", [False, True], ids=["flag-off", "collector-failure"]
)
async def test_admitted_tracked_worker_reaches_first_send(
    session_factory, monkeypatch, enabled
):
    monkeypatch.setattr(settings, "RUN_PINS_ENABLED", enabled)
    collect = Mock(side_effect=ValueError("catalog unavailable"))
    monkeypatch.setattr(
        "src.api.services.direct_execution_service.collect_run_pins", collect
    )
    binding = make_binding("tracked")
    binding = replace(
        binding,
        workers=(
            binding.workers[0].model_copy(update={"worker_type": "literature_review"}),
        ),
    )
    service = _service(session_factory, MappingExecutionAuthorityResolver({}))
    project = make_project()
    status = ExecutionStatus(
        execution_id="tracked",
        project_id=str(project.id),
        status="pending",
        current_phase="initialization",
    )
    try:
        await service._admit_run(status, binding, project)
        task = AgentTask(
            id="tracked-task",
            agent_type="literature_review",
            input_data={"query": "test"},
            context=service._durable_agent_task_context(status),
        )
        worker = LiteratureReviewAgent()
        send = AsyncMock(return_value=("ok", 1.0))
        monkeypatch.setattr(worker, "_send_with_routing", send)
        await worker._generate_tracked_with_routing(task, task.input_data)
        send.assert_awaited_once()
        assert collect.call_count == int(enabled)
        async with session_factory() as session:
            row = await RunConfigSnapshotRepository(session).get_by_run(
                "tracked", organization_id=ORG_ID
            )
            stored = PinnedVersions.model_validate(row.pinned_versions)
            assert stored.components == ()
            if enabled:
                assert row.configuration["prompt_pins"] == [
                    p.model_dump(mode="json") for p in status.pinned_versions.components
                ]
            else:
                assert "prompt_pins" not in row.configuration
            assert status.pinned_versions.components == (
                agent_prompts.get_agent_prompt_pin("literature_review"),
                agent_prompts.get_agent_prompt_pin("verification"),
                agent_prompts.get_tool_call_instructions_pin(),
            )
    finally:
        await service.close()


@pytest.mark.parametrize("fingerprint", ["available", "failed", "missing"])
async def test_task_context_carries_pins_override_and_observer(
    session_factory, fingerprint
):
    binding = make_binding("context")
    resolver = MappingExecutionAuthorityResolver({(binding.authority_id, "1"): binding})
    service = _service(session_factory, resolver)
    proposal = service.masr_router.route.return_value
    proposal.catalog_hash = "a" * 64
    routing_hash = "c" * 64 if fingerprint == "available" else None
    if fingerprint != "missing":
        proposal.routing_catalog_sha256 = routing_hash
    service.masr_router.catalog_hash = "b" * 64
    service.supervisor_bridge.execute_execution_plan.return_value = Mock(
        output={}, workers_used=0
    )
    override = GenerationOverride(seed=91, bypass_cache=True)
    try:
        execution_id = await service.start_research_execution(
            make_project(),
            organization_id=ORG_ID,
            authority_reference=ExecutionAuthorityReference(
                authority_id=binding.authority_id, authority_version="1"
            ),
            execution_policy=RoutingExecutionPolicy(generation=override),
        )
        await asyncio.wait_for(
            asyncio.gather(*tuple(service._background_tasks), return_exceptions=True),
            30,
        )
        task = service.supervisor_bridge.execute_execution_plan.await_args.args[1]
        pins = service.active_executions[execution_id].pinned_versions
        assert pins.version_of(Kind.MODEL, "route:primary") == "gemini/gemini-2.5-pro"
        assert pins.content_hash_of(Kind.POLICY, "model-catalog") == routing_hash
        async with session_factory() as session:
            row = await RunConfigSnapshotRepository(session).get_by_run(
                binding.run.run_id, organization_id=ORG_ID
            )
            assert row.configuration["model_catalog_hash"] == proposal.catalog_hash
        assert task.context[PINNED_VERSIONS_CONTEXT_KEY] == pins
        assert task.context[GENERATION_OVERRIDE_CONTEXT_KEY] == override
    finally:
        await service.close()


async def test_fixture_demo_run_also_gets_pins(session_factory):
    binding = make_binding("fixture")
    resolver = MappingExecutionAuthorityResolver({(binding.authority_id, "1"): binding})
    service = _service(session_factory, resolver)
    try:
        await service.start_research_execution(
            make_project(),
            organization_id=ORG_ID,
            authority_reference=ExecutionAuthorityReference(
                authority_id=binding.authority_id, authority_version="1"
            ),
            execution_policy=RoutingExecutionPolicy.fixture(),
            fixture_result={"ok": True},
        )
        await asyncio.wait_for(
            asyncio.gather(*tuple(service._background_tasks), return_exceptions=True),
            30,
        )
        async with session_factory() as session:
            row = await RunConfigSnapshotRepository(session).get_by_run(
                binding.run.run_id, organization_id=ORG_ID
            )
            pins = PinnedVersions.model_validate(row.pinned_versions)
            assert (
                pins.version_of(Kind.MODEL, "route:primary") == "gemini/gemini-2.5-pro"
            )
    finally:
        await service.close()
