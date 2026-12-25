"""Single-worker runtime qualification suite (P10-B1).

Exercises real launch, lifecycle, tool boundary, source acquisition, evidence
persistence, outbox/evaluator dispatch, and telemetry isolation seams against
PostgreSQL with deterministic in-process adapters (zero paid model calls).
"""

from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import json
import re
import uuid
from collections.abc import AsyncIterator, Callable, Iterator, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
import pytest_asyncio
from pydantic import BaseModel
from sqlalchemy import delete, select, text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from testcontainers.postgres import PostgresContainer

import src.ai_brain.integration.execution_plan_topology as topology_module
import src.ai_brain.integration.masr_supervisor_bridge as bridge_module
import src.core.tracing as tracing
import src.models.db  # noqa: F401 - register all ORM models on Base.metadata
import src.services.prompts.agent_prompts as agent_prompts_module
from src.agents.integrations.mcp_integration import MCPIntegration
from src.agents.integrations.mcp_tool_specs import (
    MCP_TOOL_OUTBOUND_HOSTS,
    TOOL_ACADEMIC_SEARCH,
)
from src.agents.literature_review_agent import LiteratureReviewAgent
from src.agents.models import AgentResult
from src.agents.schemas.literature_review import LiteratureAnalysisSchema
from src.agents.tools.durable_audit import SessionToolAuditStore
from src.ai_brain.providers import ModelRouter
from src.ai_brain.providers.base_provider import ModelResponse
from src.ai_brain.router.execution_plan_compiler import ExecutionPlanCompiler
from src.ai_brain.router.routing_types import RoutingExecutionPolicy, RoutingStrategy
from src.api.services.claim_support_evaluation_service import (
    ClaimSupportEvaluationService,
)
from src.api.services.direct_execution_service import DirectExecutionService
from src.api.services.execution_authority_resolver import (
    MappingExecutionAuthorityResolver,
    PersistedExecutionAuthorityResolver,
)
from src.api.services.outbox_relay import OutboxRelay
from src.api.services.workflow_catalog import (
    ExecutableWorkflowCatalog,
    WorkflowCatalogEntry,
    default_workflow_entries,
)
from src.api.services.workflow_launch_service import (
    WorkflowLaunchRequest,
    WorkflowLaunchService,
    WorkflowParentNotFoundError,
)
from src.core.acquisition.fetch_tool import (
    SOURCE_FETCH_TOOL,
    FetchedSource,
    SourceFetchInput,
    snapshot_fetch_tool,
)
from src.core.acquisition.service import (
    AcquisitionStatus,
    ExcerptRequest,
    SourceAcquisitionService,
)
from src.core.acquisition.snapshots import FilesystemSnapshotStore
from src.core.acquisition.sources import (
    LicenseDeclaration,
    SourceLicense,
    SourceType,
)
from src.core.claims.materiality import build_inventory
from src.core.claims.run_citations import bind_run_citations
from src.core.contracts import (
    ArtifactStatus,
    CapabilityGrant,
    ClaimSupportStatus,
    CollaborationMode,
    EvaluationResult,
    EvaluationStatus,
    ExecutionBudget,
    FallbackMode,
    PinnedComponentKind,
    PinnedVersions,
    ProviderModelPolicy,
    ProviderModelRoute,
    RoutingEdge,
    RoutingPolicy,
    RunStatus,
    SensitivityClass,
    TrustClassification,
    WorkerAssignment,
    WorkflowControlMode,
    WorkflowDefinition,
)
from src.core.evaluation.coverage import ClaimsCoverageEvaluator
from src.core.evaluation.dispatcher import EvaluationDispatcher
from src.core.evaluation.events import EVALUATOR_EXCEPTION_CODE
from src.core.evaluation.fixture_support import FixtureManifest
from src.core.evaluation.registry import EvaluationContext, EvaluatorRegistry
from src.core.kernel.component_keys import AGENT_KEYS
from src.core.tools import (
    NullEventPublisher,
    NullSecretProvider,
    ToolBoundary,
    ToolCallContext,
    ToolOutcomeStatus,
    ToolSpec,
)
from src.core.tools.prompts import (
    PromptIdentityVerifier,
    PromptRegistry,
    PromptRenderer,
    PromptTemplate,
)
from src.middleware.tenant_context import TenantContext
from src.models.db.base import Base
from src.models.db.evidence import AgentEvidence
from src.models.db.run_event import AgentRunEventOutbox, EventDeliveryStatus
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
from src.repositories.artifact_repository import ArtifactRepository
from src.repositories.capability_repository import CapabilityRepository
from src.repositories.claim_support_repository import ClaimSupportRepository
from src.repositories.evaluation_result_repository import EvaluationResultRepository
from src.repositories.evidence_repository import EvidenceRepository
from src.repositories.run_config_snapshot_repository import RunConfigSnapshotRepository
from src.repositories.run_event_repository import RunEventRepository
from src.repositories.run_lifecycle_repository import RunLifecycleRepository
from src.repositories.tenant_scope import TenantMismatchError
from src.repositories.tool_invocation_repository import ToolInvocationRepository
from src.services.prompts.agent_prompts import get_agent_prompt_pin
from tests.integration.test_direct_execution_run_persistence import register_stub_gemini
from tests.integration.wave4_helpers import seed_run_task_attempt

pytestmark = [
    pytest.mark.integration,
    pytest.mark.asyncio(loop_scope="module"),
]

ORG_A = "00000000-0000-0000-0000-0000000000a1"
ORG_B = "00000000-0000-0000-0000-0000000000b2"
USER_A = "00000000-0000-0000-0000-000000000101"
USER_B = "00000000-0000-0000-0000-000000000202"
NOW = datetime(2026, 11, 28, 12, 0, tzinfo=UTC)
AUTHORITY_ID = "runtime-qual-authority"
WORKER_ID = "worker-1"

ARXIV_URL = "https://arxiv.org/abs/2401.00001"
GROUNDED_QUOTE = "graph neural networks forecast inflation in out-of-sample tests"
GROUNDED_SOURCE = {
    "id": "2401.00001",
    "title": "Graph Neural Networks for Inflation Forecasting",
    "abstract": f"Empirical evaluation confirms that {GROUNDED_QUOTE}.",
    "url": ARXIV_URL,
    "source": "arxiv",
}


def _shown_refs(prompt: str) -> list[str]:
    return [
        line.split("Ref:", 1)[1].strip()
        for line in prompt.splitlines()
        if line.startswith("Ref:")
    ]


def _analysis_json(
    prompt: str,
    *,
    findings: list[str] | None = None,
    research_gaps: list[str] | None = None,
    methodologies_used: list[str] | None = None,
    quality_assessment: str = "Grounded in one retrieved empirical source.",
) -> str:
    refs = _shown_refs(prompt)[:1]
    texts = findings or [
        "Graph neural networks forecast inflation in out-of-sample tests."
    ]
    return json.dumps(
        {
            "literature_analysis": {
                "key_findings": [{"finding": text, "refs": refs} for text in texts],
                "research_gaps": research_gaps
                or ["Cross-country validation remains sparse."],
                "methodologies_used": methodologies_used or ["Graph neural networks"],
                "quality_assessment": quality_assessment,
            }
        }
    )


@pytest_asyncio.fixture(autouse=True, loop_scope="module")
async def cleanup_database() -> AsyncIterator[None]:
    """Override integration conftest's default DB fixture with module-scoped Postgres."""
    yield


@pytest_asyncio.fixture(autouse=True, loop_scope="module")
async def cleanup_redis() -> AsyncIterator[None]:
    """Override integration conftest's Redis fixture (not used by this module)."""
    yield


@pytest.fixture(name="pg_container", scope="module")
def pg_container_fixture() -> Iterator[PostgresContainer]:
    with PostgresContainer(image="pgvector/pgvector:pg16") as container:
        yield container


@pytest_asyncio.fixture(name="runtime_engine", scope="module", loop_scope="module")
async def runtime_engine_fixture(
    pg_container: PostgresContainer,
) -> AsyncIterator[AsyncEngine]:
    url = pg_container.get_connection_url().replace(
        "postgresql+psycopg2://", "postgresql+asyncpg://"
    )
    engine = create_async_engine(url, echo=False, pool_size=6, max_overflow=10)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    try:
        yield engine
    finally:
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.drop_all)
        await engine.dispose()


@pytest.fixture(name="session_factory", scope="module")
def session_factory_fixture(
    runtime_engine: AsyncEngine,
) -> async_sessionmaker[AsyncSession]:
    return async_sessionmaker(runtime_engine, expire_on_commit=False)


@pytest_asyncio.fixture(autouse=True, loop_scope="module")
async def _truncate_tables(
    session_factory: async_sessionmaker[AsyncSession],
) -> AsyncIterator[None]:
    async with session_factory() as session:
        await session.execute(
            text(
                "TRUNCATE research_projects, agent_execution_authorities, "
                "agent_runs, agent_run_tasks, agent_task_attempts, "
                "agent_run_config_snapshots, agent_run_events, "
                "agent_run_event_outbox, agent_capability_grants, "
                "agent_artifacts, agent_evidence, agent_tool_invocations, "
                "agent_claim_supports, agent_evaluation_results, "
                "model_call_reservations CASCADE"
            )
        )
        await session.commit()
    yield


@dataclass
class _AllocStub:
    supervisor_type: str | None = "research"
    worker_count: int = 1
    worker_types: list[str] = field(default_factory=lambda: ["literature_review"])


@dataclass
class _ComplexityStub:
    domains: list[str] = field(default_factory=lambda: ["research"])
    decomposition: None = None


@dataclass
class _RoutingStub:
    query_id: str = "runtime-qual-query"
    collaboration_mode: str = "hierarchical"
    agent_allocation: _AllocStub = field(default_factory=_AllocStub)
    complexity_analysis: _ComplexityStub = field(default_factory=_ComplexityStub)
    estimated_cost: float = 0.01
    estimated_latency_ms: int = 100
    estimated_quality: float = 0.9
    confidence_score: float = 0.9
    context: dict[str, Any] = field(default_factory=dict)
    routing_strategy: RoutingStrategy = RoutingStrategy.BALANCED
    optimization_result: Any = field(
        default_factory=lambda: type(
            "_Opt",
            (),
            {
                "primary_model": type(
                    "_Model",
                    (),
                    {"provider": "gemini", "model_name": "gemini-2.5-pro"},
                )(),
                "fallback_models": [],
            },
        )()
    )


async def _forbid_live_provider(*_args: Any, **_kwargs: Any) -> Any:
    raise AssertionError("qualification test attempted a live provider call")


def _single_worker_binding(
    run_id: str,
    *,
    organization_id: str = ORG_A,
    worker_type: str = "literature_review",
    output_schema: dict[str, Any] | None = None,
    with_search_grant: bool = True,
    task_timeout_seconds: int = 60,
    deadline_seconds: float = 600.0,
) -> ExecutionAuthorityBinding:
    now = datetime.now(UTC)
    grants = (TOOL_ACADEMIC_SEARCH,) if with_search_grant else ()
    hosts = MCP_TOOL_OUTBOUND_HOSTS[TOOL_ACADEMIC_SEARCH] if with_search_grant else ()
    raw = ExecutionAuthorityBinding.create_for_test(
        authority_id=AUTHORITY_ID,
        authority_version="1",
        run_id=run_id,
        workflow_definition_id="research.single-worker",
        routing_policy_id="research.single-worker.policy",
        strategy="balanced",
        collaboration_mode="hierarchical",
        domains=("research",),
        supervisor_id="supervisor-1",
        supervisor_type="research",
        workers=(
            WorkerAssignment(
                worker_id=WORKER_ID,
                worker_type=worker_type,
                objective="Answer the research objective from grounded evidence",
                output_schema=output_schema or {},
                permission_scopes=("research:read",) if with_search_grant else (),
                tool_allowlist=grants,
                allowed_outbound_hosts=hosts,
            ),
        ),
        edges=(
            RoutingEdge(
                source_node_id="supervisor-1",
                target_node_id=WORKER_ID,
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
            max_total_tokens=100_000,
            max_tool_invocations=10 if with_search_grant else 0,
            max_parallel_tasks=1,
            max_attempts_per_task=1,
            task_timeout_seconds=task_timeout_seconds,
        ),
        stop_conditions=("complete",),
        evaluator_requirements=(),
        deadline=now + timedelta(seconds=deadline_seconds),
        compiled_at=now,
    )
    return dataclasses.replace(
        raw,
        run=raw.run.model_copy(
            update={"tenant_id": organization_id, "idempotency_key": f"key-{run_id}"}
        ),
    )


def _mcp_client(search_result: dict[str, Any]) -> AsyncMock:
    client = AsyncMock()
    client.health_check.return_value = {"client": "healthy"}
    client.search_academic.return_value = search_result
    return client


async def _run_literature_worker(
    monkeypatch: pytest.MonkeyPatch,
    session_factory: async_sessionmaker[AsyncSession],
    snapshot_dir: Path,
    *,
    search_result: dict[str, Any],
    model_adapter: Callable[[Any, str, Any], Any],
    run_id: str | None = None,
    organization_id: str = ORG_A,
    output_schema: dict[str, Any] | None = None,
    task_timeout_seconds: int = 60,
    deadline_seconds: float = 600.0,
    pre_dispatch_target_remaining: float | None = None,
) -> tuple[DirectExecutionService, str, str, list[str]]:
    captured_prompts: list[str] = []

    async def _wrapped_generate(self: Any, prompt: str, task: Any) -> Any:
        captured_prompts.append(prompt)
        return await model_adapter(self, prompt, task)

    monkeypatch.setattr(
        bridge_module,
        "MCPIntegration",
        lambda **kwargs: MCPIntegration(
            mcp_client=_mcp_client(search_result), **kwargs
        ),
    )
    monkeypatch.setattr(
        bridge_module.settings, "SOURCE_SNAPSHOT_DIR", str(snapshot_dir)
    )
    monkeypatch.setattr(bridge_module.settings, "MULTI_PROVIDER_ROUTING_ENABLED", False)
    monkeypatch.setattr(ModelRouter, "route_and_generate", _forbid_live_provider)
    monkeypatch.setattr(LiteratureReviewAgent, "_send_with_routing", _wrapped_generate)

    gemini = AsyncMock()
    gemini.generate_structured_content = AsyncMock(
        return_value=LiteratureAnalysisSchema()
    )

    resolved_run_id = run_id or f"qual-run-{uuid.uuid4().hex[:10]}"
    router = AsyncMock()
    router.route.return_value = _RoutingStub()
    service = DirectExecutionService(
        masr_router=router,
        gemini_service=gemini,
        session_factory=session_factory,
        execution_authority_resolver=MappingExecutionAuthorityResolver(
            {
                (AUTHORITY_ID, "1"): _single_worker_binding(
                    resolved_run_id,
                    organization_id=organization_id,
                    output_schema=output_schema,
                    task_timeout_seconds=task_timeout_seconds,
                    deadline_seconds=deadline_seconds,
                )
            }
        ),
    )
    service.durable_write_max_attempts = 2
    service.durable_write_retry_seconds = 0
    if pre_dispatch_target_remaining is not None:
        real_execute_plan = service.supervisor_bridge.execute_execution_plan

        async def _delayed_execute_plan(execution_plan: Any, plan_task: Any) -> Any:
            delay = (
                execution_plan.deadline - datetime.now(UTC)
            ).total_seconds() - pre_dispatch_target_remaining
            if delay > 0:
                await asyncio.sleep(delay)
            return await real_execute_plan(execution_plan, plan_task)

        monkeypatch.setattr(
            service.supervisor_bridge,
            "execute_execution_plan",
            _delayed_execute_plan,
        )
    project = ResearchProject(
        title="Runtime qualification",
        query=ResearchQuery(
            text="Do graph neural networks forecast inflation?",
            domains=["research"],
            depth_level=ResearchDepth.COMPREHENSIVE,
        ),
        user_id=USER_A,
        scope=ResearchScope(max_sources=5),
    )
    execution_id = await service.start_research_execution(
        project,
        authority_reference=ExecutionAuthorityReference(
            authority_id=AUTHORITY_ID, authority_version="1"
        ),
        organization_id=organization_id,
    )
    await asyncio.wait_for(
        asyncio.gather(*service._workflow_tasks.values(), return_exceptions=True),
        timeout=30,
    )
    return service, execution_id, resolved_run_id, captured_prompts


async def _collect_run_records(
    session_factory: async_sessionmaker[AsyncSession],
    run_id: str,
    *,
    organization_id: str = ORG_A,
) -> dict[str, Any]:
    async with session_factory() as session:
        lifecycle = RunLifecycleRepository(session)
        run = await lifecycle.get_run(run_id, organization_id=organization_id)
        tasks = await lifecycle.get_tasks_for_run(
            run_id, organization_id=organization_id
        )
        attempts = (
            await lifecycle.get_attempts_for_task(
                tasks[0].task_id, organization_id=organization_id
            )
            if tasks
            else []
        )
        events = await RunEventRepository(session).read_events_after(
            run_id, after_sequence=0, organization_id=organization_id
        )
        artifacts = await ArtifactRepository(session).list_artifacts_for_run(
            run_id, organization_id=organization_id
        )
        evidence = await EvidenceRepository(session).list_evidence_for_run(
            run_id, organization_id=organization_id
        )
        tools = (
            await ToolInvocationRepository(session).list_tool_invocations_for_attempt(
                attempts[0].attempt_id, organization_id=organization_id
            )
            if attempts
            else []
        )
        supports = await ClaimSupportRepository(session).list_claim_supports_for_run(
            run_id, organization_id=organization_id
        )
        latest_supports = await ClaimSupportRepository(
            session
        ).list_claim_supports_for_run(
            run_id, organization_id=organization_id, latest_per_claim=True
        )
        evaluations = await EvaluationResultRepository(
            session
        ).list_evaluations_for_run(run_id, organization_id=organization_id, limit=100)
        config_snapshot = await RunConfigSnapshotRepository(session).get_by_run(
            run_id, organization_id=organization_id
        )
    return {
        "run": run,
        "tasks": tasks,
        "attempts": attempts,
        "events": events,
        "artifacts": artifacts,
        "evidence": evidence,
        "tools": tools,
        "supports": supports,
        "latest_supports": latest_supports,
        "evaluations": evaluations,
        "config_snapshot": config_snapshot,
    }


def _build_manifest_for_report(
    report_artifact: Any,
    evidence_sha256: str,
    *,
    quote: str = GROUNDED_QUOTE,
    include_all_claims: bool = True,
    claim_filter: Callable[[str], bool] | None = None,
) -> FixtureManifest:
    report_text = str(report_artifact.metadata_["content"])
    inventory = build_inventory(
        artifact_id=report_artifact.artifact_id,
        artifact_kind=report_artifact.kind,
        source=report_text,
    )
    entries = []
    for claim in inventory.claims:
        if (
            not include_all_claims
            and claim_filter is not None
            and not claim_filter(claim.text)
        ):
            continue
        entries.append(
            {
                "claim_text": claim.text,
                "status": "supported",
                "evidence_sha256": evidence_sha256,
                "quote": quote,
                "explanation": "Authored containment verdict against acquired evidence.",
                "authors": ["Smith"],
                "year": "2024",
                "doi": "10.1000/gnn-inflation",
            }
        )
    payload = json.dumps({"manifest_id": "p10b1-qual", "entries": entries})
    return FixtureManifest.from_json(
        payload, hashlib.sha256(payload.encode("utf-8")).hexdigest()
    )


def _assert_grounded_run_qualified(records: dict[str, Any]) -> None:
    """Qualification gate shared by the happy-path test and mutation tests."""
    run = records["run"]
    assert run is not None and run.status == RunStatus.SUCCEEDED.value
    assert records["tasks"] and records["tasks"][0].status == "succeeded"
    assert records["attempts"] and records["attempts"][0].status == "succeeded"
    assert len(records["evidence"]) >= 1
    assert any(a.kind == "research_report" for a in records["artifacts"])
    eval_by_dim = {row.dimension: row.status for row in records["evaluations"]}
    assert eval_by_dim.get("claims.support") == EvaluationStatus.PASSED.value
    assert eval_by_dim.get("claims.coverage") == EvaluationStatus.PASSED.value
    assert any(
        row.status == ClaimSupportStatus.SUPPORTED.value
        for row in records["latest_supports"]
    )


def _assert_deadline_enforced(records: dict[str, Any]) -> None:
    """Deadline qualification gate shared by the timeout test and mutation test."""
    run = records["run"]
    assert run is not None and run.status == RunStatus.FAILED.value
    terminal = records["events"][-1]
    assert terminal.event_type == "run.failed"
    failures = terminal.payload.get("failures", [])
    assert any(
        f.get("status") == "timed_out"
        and f.get("code") in {"DEADLINE_EXCEEDED", "TASK_TIMEOUT"}
        for f in failures
    ), failures
    assert not any(a.kind == "research_report" for a in records["artifacts"])


def _scrub_volatile(text_value: str, volatile_ids: Sequence[str]) -> str:
    scrubbed = text_value
    for value in sorted(set(volatile_ids), key=len, reverse=True):
        if value:
            scrubbed = scrubbed.replace(value, "<VOLATILE_ID>")
    return re.sub(
        r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})?",
        "<TIMESTAMP>",
        scrubbed,
    )


def _normalize_run_summary(records: dict[str, Any]) -> dict[str, Any]:
    """Strip volatile IDs/timestamps to verify deterministic reproducibility."""
    report = next(a for a in records["artifacts"] if a.kind == "research_report")
    volatile_ids = [
        records["run"].run_id,
        *(t.task_id for t in records["tasks"]),
        *(a.attempt_id for a in records["attempts"]),
        *(a.artifact_id for a in records["artifacts"]),
        *(e.evidence_id for e in records["evidence"]),
        *(e.snapshot_artifact_id for e in records["evidence"]),
        *(t.tool_invocation_id for t in records["tools"]),
    ]
    normalized_content = _scrub_volatile(str(report.metadata_["content"]), volatile_ids)
    return {
        "run_status": records["run"].status,
        "evidence_digests": sorted(e.content_sha256 for e in records["evidence"]),
        "evidence_uris": sorted(e.source_uri for e in records["evidence"]),
        "report_content": normalized_content,
        "report_sha256": hashlib.sha256(normalized_content.encode("utf-8")).hexdigest(),
        "latest_support_statuses": sorted(
            (_scrub_volatile(r.claim_text, volatile_ids), r.status, r.producer_kind)
            for r in records["latest_supports"]
        ),
        "evaluation_statuses": sorted(
            (r.evaluator_id, r.dimension, r.status, r.error_code)
            for r in records["evaluations"]
        ),
    }


def _materialize_tool_trajectory(
    tools: Sequence[Any], *, audit_available: bool
) -> dict[str, Any]:
    """Distinguish missing/unavailable audit from a recorded zero-tool run."""
    if not audit_available:
        return {"state": "unavailable", "tool_count": None, "invocations": []}
    return {
        "state": "recorded",
        "tool_count": len(tools),
        "invocations": [
            {
                "tool_name": row.tool_name,
                "status": row.status,
                "idempotency_key": row.idempotency_key,
            }
            for row in tools
        ],
    }


async def _evaluate_run_with_manifest(
    session_factory: async_sessionmaker[AsyncSession],
    store: FilesystemSnapshotStore,
    *,
    run_id: str,
    report_artifact_id: str,
    manifest: FixtureManifest,
    organization_id: str = ORG_A,
    trigger: str = "run.succeeded",
) -> int:
    registry = EvaluatorRegistry()
    registry.register(ClaimsCoverageEvaluator())
    registry.register(ClaimSupportEvaluationService(manifest, store))
    dispatcher = EvaluationDispatcher(
        session_factory=session_factory, registry=registry, clock=lambda: NOW
    )
    return await dispatcher.evaluate_run(
        run_id=run_id,
        organization_id=organization_id,
        trigger=trigger,
        artifact_id=report_artifact_id,
    )


# ---------------------------------------------------------------------------
# 1. Success with grounded excerpts + reproducibility
# ---------------------------------------------------------------------------


async def test_grounded_single_worker_run_persists_evidence_evaluates_and_reproduces(
    monkeypatch: pytest.MonkeyPatch,
    session_factory: async_sessionmaker[AsyncSession],
    tmp_path: Path,
) -> None:
    async def deterministic_model(
        self: Any, prompt: str, task: Any
    ) -> tuple[str, float]:
        assert GROUNDED_QUOTE in prompt
        return _analysis_json(prompt), 0.9

    store = FilesystemSnapshotStore(root=tmp_path)
    summaries: list[dict[str, Any]] = []
    for suffix in ("a", "b"):
        service, _, run_id, prompts = await _run_literature_worker(
            monkeypatch,
            session_factory,
            tmp_path,
            search_result={"success": True, "results": [GROUNDED_SOURCE]},
            model_adapter=deterministic_model,
            run_id=f"qual-grounded-{suffix}",
        )
        try:
            assert len(prompts) == 1
            pre = await _collect_run_records(session_factory, run_id)
            report = next(a for a in pre["artifacts"] if a.kind == "research_report")
            (ev,) = pre["evidence"]
            assert ev.source_uri == ARXIV_URL
            assert ev.producer_tool_invocation_id == pre["tools"][0].tool_invocation_id
            assert pre["config_snapshot"] is not None
            expected_pin = get_agent_prompt_pin("literature_review")
            assert expected_pin is not None
            pinned = PinnedVersions.model_validate(
                pre["config_snapshot"].pinned_versions
            )
            assert (
                pinned.content_hash_of(
                    PinnedComponentKind.PROMPT, expected_pin.component_id
                )
                == expected_pin.content_sha256
            )

            manifest = _build_manifest_for_report(report, ev.content_sha256)
            written = await _evaluate_run_with_manifest(
                session_factory,
                store,
                run_id=run_id,
                report_artifact_id=report.artifact_id,
                manifest=manifest,
            )
            assert written == 2

            records = await _collect_run_records(session_factory, run_id)
            _assert_grounded_run_qualified(records)

            async with session_factory() as session:
                bound = await bind_run_citations(
                    session,
                    run_id=run_id,
                    organization_id=ORG_A,
                    metadata_source=manifest.metadata_candidates,
                )
            assert bound is not None
            assert len(bound.minted) >= 1
            assert all(r.evidence_id == ev.evidence_id for r in bound.minted)
            assert bound.evidence[ev.evidence_id].content_sha256 == ev.content_sha256

            summaries.append(_normalize_run_summary(records))
        finally:
            await service.close()

    assert summaries[0] == summaries[1]


async def test_changed_prompt_source_and_evaluator_invalidate_pinned_results(
    monkeypatch: pytest.MonkeyPatch,
    session_factory: async_sessionmaker[AsyncSession],
    tmp_path: Path,
) -> None:
    prompt_marker = "[PROMPT_REVISION: v2]"

    async def prompt_aware_model(
        self: Any, prompt: str, task: Any
    ) -> tuple[str, float]:
        if prompt_marker in prompt:
            return (
                _analysis_json(
                    prompt,
                    findings=[
                        "Graph neural networks forecast inflation in out-of-sample tests under v2 prompt."
                    ],
                    research_gaps=["Long-horizon regime shifts remain untested."],
                    quality_assessment="Updated under prompt revision v2.",
                ),
                0.9,
            )
        return _analysis_json(prompt), 0.9

    store = FilesystemSnapshotStore(root=tmp_path)
    expected_pin = get_agent_prompt_pin("literature_review")
    assert expected_pin is not None

    # 1. Baseline pinned run
    svc_base, _, run_base, _ = await _run_literature_worker(
        monkeypatch,
        session_factory,
        tmp_path,
        search_result={"success": True, "results": [GROUNDED_SOURCE]},
        model_adapter=prompt_aware_model,
        run_id="qual-invalidation-base",
    )
    try:
        pre_base = await _collect_run_records(session_factory, run_base)
        report_base = next(
            a for a in pre_base["artifacts"] if a.kind == "research_report"
        )
        (ev_base,) = pre_base["evidence"]
        pinned_base = PinnedVersions.model_validate(
            pre_base["config_snapshot"].pinned_versions
        )
        base_prompt_version = pinned_base.version_of(
            PinnedComponentKind.PROMPT, expected_pin.component_id
        )
        base_prompt_digest = pinned_base.content_hash_of(
            PinnedComponentKind.PROMPT, expected_pin.component_id
        )
        baseline_manifest = _build_manifest_for_report(
            report_base, ev_base.content_sha256
        )

        written_initial = await _evaluate_run_with_manifest(
            session_factory,
            store,
            run_id=run_base,
            report_artifact_id=report_base.artifact_id,
            manifest=baseline_manifest,
        )
        assert written_initial == 2
        summary_base = _normalize_run_summary(
            await _collect_run_records(session_factory, run_base)
        )

        # Evaluator invalidation: same evaluator_version is idempotently skipped,
        # while bumping evaluator_version bypasses idempotency and appends a new row.
        written_repeat = await _evaluate_run_with_manifest(
            session_factory,
            store,
            run_id=run_base,
            report_artifact_id=report_base.artifact_id,
            manifest=baseline_manifest,
        )
        assert written_repeat == 0

        class _ClaimsCoverageV2(ClaimsCoverageEvaluator):
            evaluator_version = "2.0.0"

        bumped_registry = EvaluatorRegistry()
        bumped_registry.register(_ClaimsCoverageV2())
        bumped_dispatcher = EvaluationDispatcher(
            session_factory=session_factory,
            registry=bumped_registry,
            clock=lambda: NOW,
        )
        written_bumped = await bumped_dispatcher.evaluate_run(
            run_id=run_base,
            organization_id=ORG_A,
            trigger="run.succeeded",
            artifact_id=report_base.artifact_id,
        )
        assert written_bumped == 1

        after_bump = await _collect_run_records(session_factory, run_base)
        coverage_rows = [
            row
            for row in after_bump["evaluations"]
            if row.dimension == "claims.coverage"
        ]
        assert len(coverage_rows) == 2
        assert {row.evaluator_version for row in coverage_rows} == {"1.0.0", "2.0.0"}
        assert len({row.evaluation_result_id for row in coverage_rows}) == 2
    finally:
        await svc_base.close()

    # 2. Prompt invalidation: changing prompt version/content changes recorded pin & output.
    real_generate = agent_prompts_module.generate_literature_agent_prompt

    def _revised_literature_agent_prompt(task: dict[str, Any]) -> str:
        return f"{real_generate(task)}\n{prompt_marker}"

    svc_prompt: DirectExecutionService | None = None
    try:
        with monkeypatch.context() as mp:
            mp.setitem(
                agent_prompts_module.AGENT_PROMPT_TEMPLATE_METADATA,
                "literature_review",
                {"template": "generate_literature_agent_prompt", "version": "2.0.0"},
            )
            mp.setattr(
                agent_prompts_module,
                "generate_literature_agent_prompt",
                _revised_literature_agent_prompt,
            )
            get_agent_prompt_pin.cache_clear()
            agent_prompts_module.build_agent_prompt_registry.cache_clear()
            svc_prompt, _, run_prompt, prompts_v2 = await _run_literature_worker(
                monkeypatch,
                session_factory,
                tmp_path,
                search_result={"success": True, "results": [GROUNDED_SOURCE]},
                model_adapter=prompt_aware_model,
                run_id="qual-invalidation-prompt",
            )
    finally:
        get_agent_prompt_pin.cache_clear()
        agent_prompts_module.build_agent_prompt_registry.cache_clear()
        if svc_prompt is not None:
            await svc_prompt.close()

    assert len(prompts_v2) == 1
    assert prompt_marker in prompts_v2[0]
    rec_prompt = await _collect_run_records(session_factory, run_prompt)
    pinned_prompt = PinnedVersions.model_validate(
        rec_prompt["config_snapshot"].pinned_versions
    )
    new_prompt_version = pinned_prompt.version_of(
        PinnedComponentKind.PROMPT, expected_pin.component_id
    )
    new_prompt_digest = pinned_prompt.content_hash_of(
        PinnedComponentKind.PROMPT, expected_pin.component_id
    )
    assert new_prompt_version == "2.0.0"
    assert new_prompt_version != base_prompt_version
    assert new_prompt_digest is not None
    assert new_prompt_digest != base_prompt_digest
    summary_prompt = _normalize_run_summary(rec_prompt)
    assert summary_prompt["report_sha256"] != summary_base["report_sha256"]
    assert summary_prompt["report_content"] != summary_base["report_content"]

    # 3. Source invalidation: modified source content changes evidence digest and
    # fails the prior digest-pinned manifest binding.
    revised_source = {
        **GROUNDED_SOURCE,
        "abstract": "Revised empirical benchmark contradicts prior inflation forecasts.",
    }
    svc_source, _, run_source, _ = await _run_literature_worker(
        monkeypatch,
        session_factory,
        tmp_path,
        search_result={"success": True, "results": [revised_source]},
        model_adapter=prompt_aware_model,
        run_id="qual-invalidation-source",
    )
    try:
        pre_source = await _collect_run_records(session_factory, run_source)
        report_source = next(
            a for a in pre_source["artifacts"] if a.kind == "research_report"
        )
        (ev_source,) = pre_source["evidence"]
        assert ev_source.content_sha256 != ev_base.content_sha256

        # Pin the revised run's claims to the prior evidence digest so
        # containment rejects the stale digest binding instead of abstaining
        # on per-run report metadata differences.
        stale_digest_manifest = _build_manifest_for_report(
            report_source, ev_base.content_sha256
        )
        written_source = await _evaluate_run_with_manifest(
            session_factory,
            store,
            run_id=run_source,
            report_artifact_id=report_source.artifact_id,
            manifest=stale_digest_manifest,
        )
        assert written_source == 2
        rec_source = await _collect_run_records(session_factory, run_source)
        support_eval = next(
            row
            for row in rec_source["evaluations"]
            if row.dimension == "claims.support"
        )
        assert support_eval.status == EvaluationStatus.PASSED.value
        assert support_eval.error_code is None
        assert rec_source["latest_supports"]
        assert all(
            row.status == ClaimSupportStatus.UNSUPPORTED.value
            and row.absent_evidence_reason == "no_source_found"
            and "no run evidence has the labelled digest" in (row.explanation or "")
            for row in rec_source["latest_supports"]
        )
        async with session_factory() as session:
            stale_bound = await bind_run_citations(
                session,
                run_id=run_source,
                organization_id=ORG_A,
                metadata_source=stale_digest_manifest.metadata_candidates,
            )
        assert stale_bound is not None
        assert stale_bound.minted == ()
        with pytest.raises(AssertionError):
            _assert_grounded_run_qualified(rec_source)
    finally:
        await svc_source.close()


# ---------------------------------------------------------------------------
# 2. Failed worker
# ---------------------------------------------------------------------------


async def test_failed_worker_records_honest_failure_never_fabricated_success(
    monkeypatch: pytest.MonkeyPatch,
    session_factory: async_sessionmaker[AsyncSession],
    tmp_path: Path,
) -> None:
    async def failing_model(self: Any, prompt: str, task: Any) -> tuple[None, float]:
        return None, 0.0

    service, execution_id, run_id, _ = await _run_literature_worker(
        monkeypatch,
        session_factory,
        tmp_path,
        search_result={"success": True, "results": [GROUNDED_SOURCE]},
        model_adapter=failing_model,
        run_id="qual-failed-worker",
    )
    try:
        records = await _collect_run_records(session_factory, run_id)
        assert records["run"].status == RunStatus.FAILED.value
        assert records["tasks"][0].status == "failed"
        assert records["attempts"][0].status == "failed"
        assert service.active_executions[execution_id].status == "failed"
        assert not any(a.kind == "research_report" for a in records["artifacts"])
        assert "run.succeeded" not in [e.event_type for e in records["events"]]
        terminal = records["events"][-1]
        assert terminal.event_type == "run.failed"
        assert terminal.payload["failure_code"] == "WORKER_FAILED"
        assert terminal.payload["failures"][0]["code"] == "ANALYSIS_FAILED"
    finally:
        await service.close()


# ---------------------------------------------------------------------------
# 3. Expired deadline
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    (
        "run_id",
        "task_timeout_seconds",
        "deadline_seconds",
        "pre_dispatch_target_remaining",
        "expected_code",
    ),
    [
        ("qual-expired-task-timeout", 1, 120.0, None, "TASK_TIMEOUT"),
        # Capability admission requires grant TTL <= plan deadline; queueing
        # before dispatch leaves remaining < task_timeout_seconds so the run
        # deadline expires ahead of the per-task timeout.
        ("qual-expired-run-deadline", 4, 5.5, 2.5, "DEADLINE_EXCEEDED"),
    ],
)
async def test_expired_deadline_records_timeout_outcome_with_provenance(
    monkeypatch: pytest.MonkeyPatch,
    session_factory: async_sessionmaker[AsyncSession],
    tmp_path: Path,
    run_id: str,
    task_timeout_seconds: int,
    deadline_seconds: float,
    pre_dispatch_target_remaining: float | None,
    expected_code: str,
) -> None:
    async def slow_model(self: Any, prompt: str, task: Any) -> tuple[str, float]:
        await asyncio.sleep(10.0)
        return _analysis_json(prompt), 0.9

    service, execution_id, resolved_run_id, _ = await _run_literature_worker(
        monkeypatch,
        session_factory,
        tmp_path,
        search_result={"success": True, "results": [GROUNDED_SOURCE]},
        model_adapter=slow_model,
        run_id=run_id,
        task_timeout_seconds=task_timeout_seconds,
        deadline_seconds=deadline_seconds,
        pre_dispatch_target_remaining=pre_dispatch_target_remaining,
    )
    try:
        records = await _collect_run_records(session_factory, resolved_run_id)
        _assert_deadline_enforced(records)
        failures = records["events"][-1].payload["failures"]
        assert any(f.get("code") == expected_code for f in failures), failures
        assert service.active_executions[execution_id].status == "failed"
    finally:
        await service.close()


# ---------------------------------------------------------------------------
# 4. Truncated / schema-invalid output
# ---------------------------------------------------------------------------


async def test_truncated_and_schema_invalid_outputs_rejected_honestly(
    monkeypatch: pytest.MonkeyPatch,
    session_factory: async_sessionmaker[AsyncSession],
    tmp_path: Path,
) -> None:
    # Part A: truncated JSON from provider to LiteratureReviewAgent
    async def truncated_model(self: Any, prompt: str, task: Any) -> tuple[str, float]:
        return '{"literature_analysis": {"key_findings": ["truncated', 0.9

    service_a, _, run_a, _ = await _run_literature_worker(
        monkeypatch,
        session_factory,
        tmp_path,
        search_result={"success": True, "results": [GROUNDED_SOURCE]},
        model_adapter=truncated_model,
        run_id="qual-truncated-output",
    )
    try:
        records_a = await _collect_run_records(session_factory, run_a)
        assert records_a["run"].status == RunStatus.FAILED.value
        assert not any(a.kind == "research_report" for a in records_a["artifacts"])
        assert (
            records_a["events"][-1].payload["failures"][0]["code"] == "ANALYSIS_FAILED"
        )
    finally:
        await service_a.close()

    # Part B: schema-invalid output via WorkflowLaunchService + DraftingAgent
    register_stub_gemini(monkeypatch)
    monkeypatch.setattr(bridge_module.settings, "MCP_TOOL_PATH_ENABLED", False)

    async def plain_response(self: Any, request: Any, routing_decision: Any = None):
        return ModelResponse(
            request_id="req-schema",
            content="Plain prose without required verdict key.",
            success=True,
            confidence_score=0.9,
            total_tokens=20,
        )

    monkeypatch.setattr(ModelRouter, "route_and_generate", plain_response)

    strict_workflow = WorkflowDefinition(
        workflow_definition_id="drafting.strict-schema",
        workflow_version="1",
        name="Strict schema drafting",
        description="Single drafting worker requiring a verdict field.",
        control_mode=WorkflowControlMode.PREDEFINED,
        task_types=("content",),
        input_schema={
            "type": "object",
            "properties": {"objective": {"type": "string", "minLength": 1}},
            "required": ["objective"],
        },
        output_schema={"type": "object", "required": ["verdict"]},
        default_routing_policy_id="drafting.strict.policy",
        default_routing_policy_version="1",
        created_at=NOW,
    )
    strict_policy = RoutingPolicy(
        routing_policy_id="drafting.strict.policy",
        routing_policy_version="1",
        strategy="balanced",
        collaboration_mode=CollaborationMode.FAST_PATH.value,
        worker_types=("drafting",),
        max_parallel_tasks=1,
        max_attempts_per_task=1,
        task_timeout_seconds=60,
        provider_allowlist=("gemini",),
    )
    catalog = ExecutableWorkflowCatalog(
        [
            WorkflowCatalogEntry(
                workflow=strict_workflow,
                routing_policy=strict_policy,
                domains=("content",),
                budget_ceiling=ExecutionBudget(
                    max_cost_usd=Decimal("1.00"),
                    max_total_tokens=50_000,
                    max_tool_invocations=0,
                    max_parallel_tasks=1,
                    max_attempts_per_task=1,
                    task_timeout_seconds=60,
                ),
            )
        ],
        registered_workers=tuple(AGENT_KEYS),
    )
    router_b = AsyncMock()
    router_b.route.return_value = _RoutingStub(
        collaboration_mode=CollaborationMode.FAST_PATH.value,
        agent_allocation=_AllocStub(
            supervisor_type=None, worker_count=1, worker_types=["drafting"]
        ),
        complexity_analysis=_ComplexityStub(domains=["content"]),
    )
    exec_b = DirectExecutionService(
        masr_router=router_b,
        gemini_service=object(),
        session_factory=session_factory,
        execution_authority_resolver=PersistedExecutionAuthorityResolver(
            session_factory=session_factory
        ),
        execution_plan_compiler=ExecutionPlanCompiler(),
    )
    launch_b = WorkflowLaunchService(
        catalog, execution_service=exec_b, session_factory=session_factory
    )
    try:
        launched = await launch_b.launch(
            WorkflowLaunchRequest(
                workflow_id="drafting.strict-schema",
                objective="Produce a structured verdict object.",
            ),
            tenant_context=TenantContext(user_id=USER_A, organization_id=ORG_A),
            idempotency_key="qual-schema-invalid-1",
        )
        await asyncio.wait_for(
            asyncio.gather(*exec_b._workflow_tasks.values(), return_exceptions=True),
            timeout=30,
        )
        records_b = await _collect_run_records(session_factory, launched.run_id)
        assert records_b["run"].status == RunStatus.FAILED.value
        (failure,) = records_b["events"][-1].payload["failures"]
        assert failure["status"] == "invalid_output"
        assert failure["code"] == "OUTPUT_SCHEMA_VIOLATION"
    finally:
        await exec_b.close()


# ---------------------------------------------------------------------------
# 5. Wrong tenant isolation
# ---------------------------------------------------------------------------


async def test_wrong_tenant_reads_evaluation_and_restart_are_denied(
    monkeypatch: pytest.MonkeyPatch,
    session_factory: async_sessionmaker[AsyncSession],
    tmp_path: Path,
) -> None:
    async def ok_model(self: Any, prompt: str, task: Any) -> tuple[str, float]:
        return _analysis_json(prompt), 0.9

    service, _, run_id, _ = await _run_literature_worker(
        monkeypatch,
        session_factory,
        tmp_path,
        search_result={"success": True, "results": [GROUNDED_SOURCE]},
        model_adapter=ok_model,
        run_id="qual-tenant-a-run",
        organization_id=ORG_A,
    )
    try:
        org_a_records = await _collect_run_records(
            session_factory, run_id, organization_id=ORG_A
        )
        report = next(
            a for a in org_a_records["artifacts"] if a.kind == "research_report"
        )
        (ev,) = org_a_records["evidence"]
        store = FilesystemSnapshotStore(root=tmp_path)
        manifest = _build_manifest_for_report(report, ev.content_sha256)
        await _evaluate_run_with_manifest(
            session_factory,
            store,
            run_id=run_id,
            report_artifact_id=report.artifact_id,
            manifest=manifest,
            organization_id=ORG_A,
        )

        # Cross-tenant reads return None / empty
        org_b_records = await _collect_run_records(
            session_factory, run_id, organization_id=ORG_B
        )
        assert org_b_records["run"] is None
        assert org_b_records["artifacts"] == []
        assert org_b_records["evidence"] == []
        assert org_b_records["evaluations"] == []
        assert org_b_records["supports"] == []

        # Cross-tenant evaluation dispatch is denied
        with pytest.raises(TenantMismatchError):
            await _evaluate_run_with_manifest(
                session_factory,
                store,
                run_id=run_id,
                report_artifact_id=report.artifact_id,
                manifest=manifest,
                organization_id=ORG_B,
            )

        # Cross-tenant restart via parent_run_id fails with 404
        catalog = ExecutableWorkflowCatalog(
            default_workflow_entries(), registered_workers=tuple(AGENT_KEYS)
        )
        launch_service = WorkflowLaunchService(
            catalog, execution_service=service, session_factory=session_factory
        )
        with pytest.raises(WorkflowParentNotFoundError) as exc_info:
            await launch_service.launch(
                WorkflowLaunchRequest(
                    workflow_id="research.single-worker",
                    objective="Attempt cross-tenant restart.",
                    parent_run_id=run_id,
                ),
                tenant_context=TenantContext(user_id=USER_B, organization_id=ORG_B),
                idempotency_key="qual-cross-tenant-restart",
                execution_policy=RoutingExecutionPolicy.fixture(),
            )
        assert exc_info.value.http_status == 404
    finally:
        await service.close()


# ---------------------------------------------------------------------------
# 6. Absent / corrupt source
# ---------------------------------------------------------------------------


async def test_absent_and_corrupt_source_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
    session_factory: async_sessionmaker[AsyncSession],
    tmp_path: Path,
) -> None:
    # Part A: Absent source (search tool fails -> INSUFFICIENT_EVIDENCE)
    model_called = False

    async def should_not_run(self: Any, prompt: str, task: Any) -> tuple[str, float]:
        nonlocal model_called
        model_called = True
        return _analysis_json(prompt), 0.9

    service_absent, _, run_absent, _ = await _run_literature_worker(
        monkeypatch,
        session_factory,
        tmp_path,
        search_result={"success": False, "error": "upstream unavailable"},
        model_adapter=should_not_run,
        run_id="qual-absent-source",
    )
    try:
        records = await _collect_run_records(session_factory, run_absent)
        assert records["run"].status == RunStatus.FAILED.value
        assert records["evidence"] == []
        assert model_called is False
        assert records["events"][-1].payload["failures"][0]["code"] == (
            "INSUFFICIENT_EVIDENCE"
        )
    finally:
        await service_absent.close()

    # Part B: Corrupt source snapshot (acquired via SourceAcquisitionService, then tampered)
    snapshot_dir = tmp_path / "corrupt-snapshots"
    store = FilesystemSnapshotStore(root=snapshot_dir)
    page = (
        b"Empirical evaluation confirms that graph neural networks forecast inflation."
    )

    async def fetch_page(
        request: SourceFetchInput, context: ToolCallContext
    ) -> FetchedSource:
        return FetchedSource(
            content=page,
            media_type="text/plain",
            final_uri=request.source_uri,
            license=SourceLicense(
                identifier="CC-BY-4.0",
                declared_by=LicenseDeclaration.HTTP_HEADER,
                statement="CC BY 4.0",
            ),
        )

    prompt_registry = PromptRegistry()
    prompt_registry.register(
        PromptTemplate(prompt_id="acq.p10", version="1.0.0", source="Acquire $topic")
    )
    rendered = PromptRenderer(
        registry=prompt_registry, secret_provider=NullSecretProvider()
    ).render(prompt_id="acq.p10", version="1.0.0", variables={"topic": "inflation"})

    grant = CapabilityGrant(
        grant_id="grant-acq-corrupt",
        run_id="qual-corrupt-run",
        task_id="qual-corrupt-task",
        capability_scope="research.acquire",
        tool_name=SOURCE_FETCH_TOOL,
        tool_versions=("1.0.0",),
        sensitivity=SensitivityClass.READ_ONLY,
        max_input_trust=TrustClassification.DERIVED_UNTRUSTED,
        requires_approval=False,
        issued_at=NOW - timedelta(hours=1),
        expires_at=NOW + timedelta(hours=1),
    )

    async with session_factory() as session:
        await seed_run_task_attempt(
            session,
            organization_id=uuid.UUID(ORG_A),
            run_id="qual-corrupt-run",
            task_id="qual-corrupt-task",
            attempt_id="qual-corrupt-attempt",
        )
        await CapabilityRepository(session).create_grant(grant, organization_id=ORG_A)
        await session.commit()

    audit_store = SessionToolAuditStore(session_factory, clock=lambda: NOW)
    boundary = ToolBoundary(
        secret_provider=NullSecretProvider(),
        audit_store=audit_store,
        event_publisher=NullEventPublisher(),
        clock=lambda: NOW,
        prompt_verifier=PromptIdentityVerifier(registry=prompt_registry),
    )
    boundary.register(
        snapshot_fetch_tool(store=store, fetcher=fetch_page, timeout_seconds=5.0)
    )

    async with session_factory() as session:
        acquisition = SourceAcquisitionService(
            boundary=boundary,
            store=store,
            artifacts=ArtifactRepository(session),
            evidence=EvidenceRepository(session),
            secret_provider=NullSecretProvider(),
            clock=lambda: NOW,
            source_types={SOURCE_FETCH_TOOL: SourceType.WEB_PAGE},
        )
        acq_result = await acquisition.acquire(
            run_id="qual-corrupt-run",
            task_id="qual-corrupt-task",
            attempt_id="qual-corrupt-attempt",
            organization_id=ORG_A,
            source_uri="https://example.org/inflation-study",
            capability_scope="research.acquire",
            grants=[grant],
            prompt=rendered,
            excerpts=[ExcerptRequest("char", 0, len(page))],
        )
        assert acq_result.status is AcquisitionStatus.ACQUIRED
        assert len(acq_result.evidence) == 1
        ev_digest = acq_result.evidence[0].content_sha256

        report_text = "Graph neural networks forecast inflation in the empirical study."
        from src.core.contracts import Artifact, ProducerKind

        report = Artifact(
            artifact_id="qual-corrupt-report",
            run_id="qual-corrupt-run",
            kind="research_report",
            media_type="application/json",
            storage_uri="inline://qual-corrupt-report",
            content_sha256=hashlib.sha256(report_text.encode("utf-8")).hexdigest(),
            status=ArtifactStatus.FINAL,
            trust=TrustClassification.DERIVED_UNTRUSTED,
            producer="direct_execution_service",
            producer_kind=ProducerKind.SYSTEM,
            created_at=NOW,
            metadata={"content": report_text},
        )
        await ArtifactRepository(session).create_artifact(report, organization_id=ORG_A)
        await session.commit()

    # Corrupt the stored snapshot bytes on disk so digest verification fails.
    snap_path = snapshot_dir / ev_digest[:2] / ev_digest
    snap_path.chmod(0o644)
    snap_path.write_bytes(b"TAMPERED BYTES THAT DO NOT MATCH DIGEST")

    manifest_payload = json.dumps(
        {
            "manifest_id": "corrupt-fx",
            "entries": [
                {
                    "claim_text": report_text,
                    "status": "supported",
                    "evidence_sha256": ev_digest,
                    "quote": "graph neural networks forecast inflation",
                    "explanation": "Authored.",
                }
            ],
        }
    )
    manifest = FixtureManifest.from_json(
        manifest_payload, hashlib.sha256(manifest_payload.encode("utf-8")).hexdigest()
    )
    await _evaluate_run_with_manifest(
        session_factory,
        store,
        run_id="qual-corrupt-run",
        report_artifact_id="qual-corrupt-report",
        manifest=manifest,
    )

    records = await _collect_run_records(session_factory, "qual-corrupt-run")
    support_eval = next(
        row for row in records["evaluations"] if row.dimension == "claims.support"
    )
    assert support_eval.status == EvaluationStatus.FAILED.value
    assert support_eval.error_code == "fixture_evidence_integrity"
    (latest_claim,) = records["latest_supports"]
    assert latest_claim.status == ClaimSupportStatus.UNSUPPORTED.value
    assert latest_claim.absent_evidence_reason == "retrieval_failed"

    async with session_factory() as session:
        bound = await bind_run_citations(
            session, run_id="qual-corrupt-run", organization_id=ORG_A
        )
    assert bound is not None and bound.minted == ()


# ---------------------------------------------------------------------------
# 7. Unsupported / negated claim
# ---------------------------------------------------------------------------


async def test_negated_and_unsupported_claims_never_pass_claim_support(
    monkeypatch: pytest.MonkeyPatch,
    session_factory: async_sessionmaker[AsyncSession],
    tmp_path: Path,
) -> None:
    async def negated_model(self: Any, prompt: str, task: Any) -> tuple[str, float]:
        return (
            _analysis_json(
                prompt,
                findings=[
                    "Graph neural networks do not forecast inflation in out-of-sample tests.",
                    "Zinc supplements cure every viral infection in clinical trials.",
                ],
                research_gaps=["Further randomized studies are needed."],
                quality_assessment="Contains negated and unsupported statements.",
            ),
            0.9,
        )

    service, _, run_id, _ = await _run_literature_worker(
        monkeypatch,
        session_factory,
        tmp_path,
        search_result={"success": True, "results": [GROUNDED_SOURCE]},
        model_adapter=negated_model,
        run_id="qual-negated-claim",
    )
    try:
        pre = await _collect_run_records(session_factory, run_id)
        report = next(a for a in pre["artifacts"] if a.kind == "research_report")
        (ev,) = pre["evidence"]
        store = FilesystemSnapshotStore(root=tmp_path)

        # Manifest labels only the positive assertion (absent from this report) and
        # marks the unsupported claim with a quote absent from the snapshot.
        inventory = build_inventory(
            artifact_id=report.artifact_id,
            artifact_kind=report.kind,
            source=str(report.metadata_["content"]),
        )
        zinc_claim = next(
            c.text for c in inventory.claims if "Zinc supplements" in c.text
        )
        manifest_payload = json.dumps(
            {
                "manifest_id": "negation-fx",
                "entries": [
                    {
                        "claim_text": "Graph neural networks forecast inflation in out-of-sample tests.",
                        "status": "supported",
                        "evidence_sha256": ev.content_sha256,
                        "quote": GROUNDED_QUOTE,
                        "explanation": "Positive claim only.",
                    },
                    {
                        "claim_text": zinc_claim,
                        "status": "supported",
                        "evidence_sha256": ev.content_sha256,
                        "quote": "zinc supplements cure every viral infection",
                        "explanation": "Span absent from snapshot.",
                    },
                ],
            }
        )
        manifest = FixtureManifest.from_json(
            manifest_payload,
            hashlib.sha256(manifest_payload.encode("utf-8")).hexdigest(),
        )
        await _evaluate_run_with_manifest(
            session_factory,
            store,
            run_id=run_id,
            report_artifact_id=report.artifact_id,
            manifest=manifest,
        )

        records = await _collect_run_records(session_factory, run_id)
        assert not any(
            row.status == ClaimSupportStatus.SUPPORTED.value
            for row in records["latest_supports"]
        )
        support_eval = next(
            row for row in records["evaluations"] if row.dimension == "claims.support"
        )
        assert support_eval.status == EvaluationStatus.FAILED.value

        async with session_factory() as session:
            bound = await bind_run_citations(
                session, run_id=run_id, organization_id=ORG_A
            )
        assert bound is not None and bound.minted == ()
    finally:
        await service.close()


# ---------------------------------------------------------------------------
# 8. Repeated tool request + missing audit vs zero tools distinction
# ---------------------------------------------------------------------------


class _LookupInput(BaseModel):
    query: str


class _LookupOutput(BaseModel):
    hits: int


async def test_repeated_tool_request_is_idempotent_and_audit_distinguishes_missing(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    grant = CapabilityGrant(
        grant_id="grant-qual-lookup",
        run_id="qual-tool-run",
        task_id="qual-tool-task",
        capability_scope="research:read",
        tool_name="qual.lookup",
        tool_versions=("1.0",),
        sensitivity=SensitivityClass.READ_ONLY,
        max_input_trust=TrustClassification.EXTERNAL_UNTRUSTED,
        requires_approval=False,
        issued_at=NOW - timedelta(hours=1),
        expires_at=NOW + timedelta(hours=1),
    )
    async with session_factory() as session:
        await seed_run_task_attempt(
            session,
            organization_id=uuid.UUID(ORG_A),
            run_id="qual-tool-run",
            task_id="qual-tool-task",
            attempt_id="qual-tool-attempt",
        )
        await CapabilityRepository(session).create_grant(grant, organization_id=ORG_A)
        await seed_run_task_attempt(
            session,
            organization_id=uuid.UUID(ORG_A),
            run_id="qual-zero-tool-run",
            task_id="qual-zero-tool-task",
            attempt_id="qual-zero-tool-attempt",
        )
        await session.commit()

    executions = 0

    async def lookup(args: _LookupInput, ctx: ToolCallContext) -> dict[str, Any]:
        nonlocal executions
        executions += 1
        return {"hits": 3}

    audit_store = SessionToolAuditStore(session_factory, clock=lambda: NOW)
    boundary = ToolBoundary(
        secret_provider=NullSecretProvider(),
        audit_store=audit_store,
        event_publisher=NullEventPublisher(),
        clock=lambda: NOW,
    )
    boundary.register(
        ToolSpec(
            name="qual.lookup",
            version="1.0",
            sensitivity=SensitivityClass.READ_ONLY,
            input_model=_LookupInput,
            output_model=_LookupOutput,
            timeout_seconds=5.0,
            handler=lookup,
        )
    )

    first = await boundary.invoke(
        tool_name="qual.lookup",
        run_id="qual-tool-run",
        task_id="qual-tool-task",
        attempt_id="qual-tool-attempt",
        organization_id=ORG_A,
        capability_scope="research:read",
        arguments={"query": "inflation"},
        input_trust=TrustClassification.USER_SUPPLIED,
        grants=[grant],
        idempotency_key="tool-key-repeat-1",
    )
    second = await boundary.invoke(
        tool_name="qual.lookup",
        run_id="qual-tool-run",
        task_id="qual-tool-task",
        attempt_id="qual-tool-attempt",
        organization_id=ORG_A,
        capability_scope="research:read",
        arguments={"query": "inflation"},
        input_trust=TrustClassification.USER_SUPPLIED,
        grants=[grant],
        idempotency_key="tool-key-repeat-1",
    )
    # Unauthorized extra tool call is denied and audited honestly.
    denied = await boundary.invoke(
        tool_name="qual.lookup",
        run_id="qual-tool-run",
        task_id="qual-tool-task",
        attempt_id="qual-tool-attempt",
        organization_id=ORG_A,
        capability_scope="research:read",
        arguments={"query": "inflation"},
        input_trust=TrustClassification.USER_SUPPLIED,
        grants=[],
        idempotency_key="tool-key-denied-2",
    )

    assert first.status is ToolOutcomeStatus.SUCCEEDED
    assert second.status is ToolOutcomeStatus.SUCCEEDED
    assert second.invocation.output == first.invocation.output
    assert second.invocation.tool_invocation_id == first.invocation.tool_invocation_id
    assert executions == 1
    assert denied.status is ToolOutcomeStatus.DENIED

    async with session_factory() as session:
        repo = ToolInvocationRepository(session)
        recorded_tools = await repo.list_tool_invocations_for_attempt(
            "qual-tool-attempt", organization_id=ORG_A
        )
        zero_tools = await repo.list_tool_invocations_for_attempt(
            "qual-zero-tool-attempt", organization_id=ORG_A
        )

    assert len(recorded_tools) == 2
    assert {row.status for row in recorded_tools} == {"succeeded", "denied"}

    traj_recorded = _materialize_tool_trajectory(recorded_tools, audit_available=True)
    traj_zero = _materialize_tool_trajectory(zero_tools, audit_available=True)
    traj_missing = _materialize_tool_trajectory([], audit_available=False)

    assert traj_recorded["state"] == "recorded" and traj_recorded["tool_count"] == 2
    assert traj_zero["state"] == "recorded" and traj_zero["tool_count"] == 0
    assert traj_missing["state"] == "unavailable" and traj_missing["tool_count"] is None
    assert traj_missing != traj_zero


# ---------------------------------------------------------------------------
# 9. Evaluator exception + dead-letter isolation
# ---------------------------------------------------------------------------


class _RaisingEvaluator:
    evaluator_id = "qual.exploding"
    evaluator_version = "1.0.0"
    dimension = "qual.boom"
    reads_claim_support = False

    async def evaluate(self, ctx: EvaluationContext) -> Sequence[EvaluationResult]:
        raise RuntimeError("sensitive-secret-in-evaluator-crash")


async def test_evaluator_exception_records_error_without_mutating_terminal_run(
    monkeypatch: pytest.MonkeyPatch,
    session_factory: async_sessionmaker[AsyncSession],
    tmp_path: Path,
) -> None:
    async def ok_model(self: Any, prompt: str, task: Any) -> tuple[str, float]:
        return _analysis_json(prompt), 0.9

    service, _, run_id, _ = await _run_literature_worker(
        monkeypatch,
        session_factory,
        tmp_path,
        search_result={"success": True, "results": [GROUNDED_SOURCE]},
        model_adapter=ok_model,
        run_id="qual-eval-exception",
    )
    try:
        before = await _collect_run_records(session_factory, run_id)
        report_before = next(
            a for a in before["artifacts"] if a.kind == "research_report"
        )
        run_status_before = before["run"].status
        run_updated_before = before["run"].updated_at
        report_digest_before = report_before.content_sha256

        registry = EvaluatorRegistry()
        registry.register(_RaisingEvaluator())
        registry.register(ClaimsCoverageEvaluator())
        dispatcher = EvaluationDispatcher(
            session_factory=session_factory, registry=registry, clock=lambda: NOW
        )
        written = await dispatcher.evaluate_run(
            run_id=run_id,
            organization_id=ORG_A,
            trigger="run.succeeded",
            artifact_id=report_before.artifact_id,
        )
        assert written == 2

        after = await _collect_run_records(session_factory, run_id)
        boom = next(row for row in after["evaluations"] if row.dimension == "qual.boom")
        assert boom.status == EvaluationStatus.ERROR.value
        assert boom.error_code == EVALUATOR_EXCEPTION_CODE
        assert boom.details["exception_class"] == "RuntimeError"
        assert "sensitive-secret" not in json.dumps(boom.details)
        assert any(row.dimension == "claims.coverage" for row in after["evaluations"])

        # Terminal run and report artifact are unmutated.
        report_after = next(
            a for a in after["artifacts"] if a.kind == "research_report"
        )
        assert after["run"].status == run_status_before == RunStatus.SUCCEEDED.value
        assert after["run"].updated_at == run_updated_before
        assert report_after.content_sha256 == report_digest_before

        # Outbox delivery exception dead-letters without altering the terminal run.
        event_id = str(uuid.uuid4())
        async with session_factory() as session:
            await RunEventRepository(session).append_event(
                run_id=run_id,
                organization_id=ORG_A,
                event_id=event_id,
                aggregate_type="run",
                aggregate_id=run_id,
                event_type="run.evaluation_requested",
                event_type_version="1",
                occurred_at=NOW,
                producer="test",
                deduplication_key=event_id,
                payload={},
                destinations=("evaluation",),
            )
            await session.commit()

        async def broken_handler(_row: AgentRunEventOutbox) -> bool:
            raise ConnectionError("evaluator backend unavailable")

        class _NoopPublisher:
            async def publish_run_event(self, **_: Any) -> bool:
                return True

        relay = OutboxRelay(
            session_factory=session_factory,
            event_publisher=_NoopPublisher(),  # type: ignore[arg-type]
            handlers={"evaluation": broken_handler},
            max_attempts=1,
        )
        # Sibling redis outbox rows still deliver while the evaluation row dead-letters.
        assert await relay.run_once() >= 0

        async with session_factory() as session:
            outbox_row = (
                await session.execute(
                    select(AgentRunEventOutbox).where(
                        AgentRunEventOutbox.event_id == event_id,
                        AgentRunEventOutbox.destination == "evaluation",
                    )
                )
            ).scalar_one()
        assert outbox_row.status == EventDeliveryStatus.FAILED.value
        assert "dead-lettered" in (outbox_row.last_error or "")

        final_records = await _collect_run_records(session_factory, run_id)
        assert final_records["run"].status == RunStatus.SUCCEEDED.value
    finally:
        await service.close()


# ---------------------------------------------------------------------------
# 10. Disconnected / raising telemetry
# ---------------------------------------------------------------------------


async def test_disconnected_or_raising_telemetry_changes_zero_workload_outcomes(
    monkeypatch: pytest.MonkeyPatch,
    session_factory: async_sessionmaker[AsyncSession],
    tmp_path: Path,
) -> None:
    from types import SimpleNamespace

    from src.models.db.model_call_reservation import ModelCallReservation
    from src.services.model_invocation import (
        MODEL_INVOCATION_CONTEXT_KEY,
        CallPrice,
        invoke_model,
        price_digest,
    )

    async def ok_model(self: Any, prompt: str, task: Any) -> tuple[str, float]:
        ctx = task.context.get(MODEL_INVOCATION_CONTEXT_KEY)
        assert ctx is not None
        assert ctx.journal is not None
        assert ctx.ledger is not None

        async def fake_provider(_remaining: float | None) -> Any:
            return SimpleNamespace(
                success=True,
                content=_analysis_json(prompt),
                finish_reason="completed",
                prompt_tokens=50,
                completion_tokens=20,
                total_tokens=70,
                cost_estimate=0.001,
                provider="gemini",
                model_name="gemini-2.5-pro",
                request_id="qual-req",
                error_message=None,
            )

        with tracing.trace_masr_routing("qual-trace", prompt):
            result = await invoke_model(
                ctx,
                fake_provider,
                estimated_tokens=70,
                price=CallPrice(
                    cost_usd=Decimal("0.001"),
                    digest=price_digest("gemini", "gemini-2.5-pro", "qual"),
                ),
            )
        assert result.succeeded and result.content is not None
        return result.content, 0.9

    store = FilesystemSnapshotStore(root=tmp_path)

    # Run 1: telemetry disabled
    tracing.reset_langfuse_state()
    monkeypatch.setattr(tracing, "_tracing_enabled", lambda: False)
    svc_off, _, run_off, _ = await _run_literature_worker(
        monkeypatch,
        session_factory,
        tmp_path,
        search_result={"success": True, "results": [GROUNDED_SOURCE]},
        model_adapter=ok_model,
        run_id="qual-telemetry-off",
    )
    try:
        rec_off = await _collect_run_records(session_factory, run_off)
        rep_off = next(a for a in rec_off["artifacts"] if a.kind == "research_report")
        manifest_off = _build_manifest_for_report(
            rep_off, rec_off["evidence"][0].content_sha256
        )
        await _evaluate_run_with_manifest(
            session_factory,
            store,
            run_id=run_off,
            report_artifact_id=rep_off.artifact_id,
            manifest=manifest_off,
        )
        summary_off = _normalize_run_summary(
            await _collect_run_records(session_factory, run_off)
        )
    finally:
        await svc_off.close()

    # Run 2: telemetry enabled with an exporter that raises on every call
    tracing.reset_langfuse_state()
    broken_client = MagicMock(name="BrokenLangfuseClient")
    broken_client.create_trace_id.side_effect = RuntimeError("exporter disconnected")
    broken_client.start_observation.side_effect = RuntimeError("exporter disconnected")
    broken_client.flush.side_effect = RuntimeError("exporter disconnected")
    broken_client.shutdown.side_effect = RuntimeError("exporter disconnected")
    monkeypatch.setattr(tracing, "_tracing_enabled", lambda: True)
    monkeypatch.setattr(tracing, "get_langfuse_client", lambda: broken_client)

    svc_err, _, run_err, _ = await _run_literature_worker(
        monkeypatch,
        session_factory,
        tmp_path,
        search_result={"success": True, "results": [GROUNDED_SOURCE]},
        model_adapter=ok_model,
        run_id="qual-telemetry-broken",
    )
    try:
        rec_err = await _collect_run_records(session_factory, run_err)
        rep_err = next(a for a in rec_err["artifacts"] if a.kind == "research_report")
        manifest_err = _build_manifest_for_report(
            rep_err, rec_err["evidence"][0].content_sha256
        )
        await _evaluate_run_with_manifest(
            session_factory,
            store,
            run_id=run_err,
            report_artifact_id=rep_err.artifact_id,
            manifest=manifest_err,
        )
        summary_err = _normalize_run_summary(
            await _collect_run_records(session_factory, run_err)
        )
    finally:
        await svc_err.close()
        tracing.reset_langfuse_state()

    expected_err_trace = tracing.run_trace_id(run_err)
    assert expected_err_trace is not None
    assert broken_client.create_trace_id.called
    assert broken_client.start_observation.called
    assert any(
        call.kwargs.get("name") == "model_call"
        and call.kwargs.get("trace_context") == {"trace_id": expected_err_trace}
        for call in broken_client.start_observation.call_args_list
    )
    async with session_factory() as session:
        for tracked_run in (run_off, run_err):
            rows = (
                (
                    await session.execute(
                        select(ModelCallReservation).where(
                            ModelCallReservation.owner_id == tracked_run
                        )
                    )
                )
                .scalars()
                .all()
            )
            assert rows
            assert all(
                r.settlement_state == "settled_known"
                and r.actual_tokens == 70
                and r.actual_cost_usd == Decimal("0.001")
                for r in rows
            )
    assert summary_off == summary_err


# ---------------------------------------------------------------------------
# Explicit mutation tests proving the qualification assertions catch defects
# ---------------------------------------------------------------------------


async def test_mutation_inverting_worker_success_turns_grounded_assertion_red(
    monkeypatch: pytest.MonkeyPatch,
    session_factory: async_sessionmaker[AsyncSession],
    tmp_path: Path,
) -> None:
    real_execute = LiteratureReviewAgent.execute

    async def mutated_execute(self: Any, task: Any) -> AgentResult:
        result = await real_execute(self, task)
        return AgentResult(
            task_id=result.task_id,
            status="failed",
            output={"error_code": "MUTATED_FAILURE"},
            confidence=0.0,
        )

    async def ok_model(self: Any, prompt: str, task: Any) -> tuple[str, float]:
        return _analysis_json(prompt), 0.9

    monkeypatch.setattr(LiteratureReviewAgent, "execute", mutated_execute)
    service, _, run_id, _ = await _run_literature_worker(
        monkeypatch,
        session_factory,
        tmp_path,
        search_result={"success": True, "results": [GROUNDED_SOURCE]},
        model_adapter=ok_model,
        run_id="qual-mutation-worker-status",
    )
    try:
        records = await _collect_run_records(session_factory, run_id)
        with pytest.raises(AssertionError):
            _assert_grounded_run_qualified(records)
    finally:
        await service.close()


async def test_mutation_dropping_evidence_persistence_turns_grounded_assertion_red(
    monkeypatch: pytest.MonkeyPatch,
    session_factory: async_sessionmaker[AsyncSession],
    tmp_path: Path,
) -> None:
    async def ok_model(self: Any, prompt: str, task: Any) -> tuple[str, float]:
        return _analysis_json(prompt), 0.9

    service, _, run_id, _ = await _run_literature_worker(
        monkeypatch,
        session_factory,
        tmp_path,
        search_result={"success": True, "results": [GROUNDED_SOURCE]},
        model_adapter=ok_model,
        run_id="qual-mutation-drop-evidence",
    )
    try:
        pre = await _collect_run_records(session_factory, run_id)
        report = next(a for a in pre["artifacts"] if a.kind == "research_report")
        ev_digest = pre["evidence"][0].content_sha256
        manifest = _build_manifest_for_report(report, ev_digest)

        # Mutate: drop persisted evidence rows before qualification check.
        async with session_factory() as session:
            await session.execute(
                delete(AgentEvidence).where(AgentEvidence.run_id == run_id)
            )
            await session.commit()

        await _evaluate_run_with_manifest(
            session_factory,
            FilesystemSnapshotStore(root=tmp_path),
            run_id=run_id,
            report_artifact_id=report.artifact_id,
            manifest=manifest,
        )
        records = await _collect_run_records(session_factory, run_id)
        with pytest.raises(AssertionError):
            _assert_grounded_run_qualified(records)
    finally:
        await service.close()


async def test_mutation_bypassing_deadline_enforcement_turns_deadline_assertion_red(
    monkeypatch: pytest.MonkeyPatch,
    session_factory: async_sessionmaker[AsyncSession],
    tmp_path: Path,
) -> None:
    class _NoOpTimeout:
        def __init__(self, delay: float | None) -> None:
            self.delay = delay

        async def __aenter__(self) -> _NoOpTimeout:
            return self

        async def __aexit__(self, *_exc: object) -> bool:
            return False

        def expired(self) -> bool:
            return False

    timeout_delays: list[float | None] = []

    def _bypass_timeout(delay: float | None) -> _NoOpTimeout:
        timeout_delays.append(delay)
        return _NoOpTimeout(delay)

    async def overrunning_model(self: Any, prompt: str, task: Any) -> tuple[str, float]:
        await asyncio.sleep(1.2)
        return _analysis_json(prompt), 0.9

    # Mutate: disable production timeout enforcement while the worker exceeds
    # its 1-second task timeout budget.
    monkeypatch.setattr(topology_module.asyncio, "timeout", _bypass_timeout)
    service, _, run_id, _ = await _run_literature_worker(
        monkeypatch,
        session_factory,
        tmp_path,
        search_result={"success": True, "results": [GROUNDED_SOURCE]},
        model_adapter=overrunning_model,
        run_id="qual-mutation-bypass-deadline",
        task_timeout_seconds=1,
        deadline_seconds=120.0,
    )
    try:
        assert timeout_delays and min(d for d in timeout_delays if d is not None) <= 1.0
        records = await _collect_run_records(session_factory, run_id)
        assert records["run"].status == RunStatus.SUCCEEDED.value
        with pytest.raises(AssertionError):
            _assert_deadline_enforced(records)
    finally:
        await service.close()
