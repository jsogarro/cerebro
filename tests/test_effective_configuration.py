"""Behavioral effect assertions for retained Settings fields and doc coverage."""

from __future__ import annotations

import asyncio
import json
import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from tenacity import RetryError

from src.agents.base import BaseAgent
from src.agents.models import AgentResult, AgentTask
from src.agents.supervisors.base_supervisor import BaseSupervisor
from src.ai_brain.integration.masr_supervisor_bridge import (
    ResourcePool,
    SupervisorConfiguration,
    SupervisorExecutionStatus,
    SupervisorExecutor,
)
from src.ai_brain.providers.base_provider import (
    BaseProvider,
    ModelRequest,
    ModelResponse,
    ProviderHealthStatus,
)
from src.ai_brain.providers.model_router import ModelRouter
from src.ai_brain.router.factory import create_masr_router
from src.ai_brain.router.query_analyzer import ComplexityAnalysis, ComplexityLevel
from src.ai_brain.router.routing_types import CollaborationMode
from src.api.services.agent_execution_service import AgentExecutionService
from src.api.services.supervisor_coordination_service import (
    SupervisorCoordinationService,
)
from src.core.config import Settings, settings
from src.models.agent_api_models import AgentExecutionRequest, AgentType
from src.models.supervisor_api_models import (
    MultiSupervisorOrchestrationRequest,
    SupervisorType,
)
from tests.architecture.test_settings_read_sites import KNOWN_UNREAD, unread_settings

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DOC = REPO_ROOT / "docs" / "reference" / "02-configuration.md"


def _doc_section(text: str, heading: str) -> str:
    pattern = re.compile(rf"^## {re.escape(heading)}\n(.*?)(?=^## |\Z)", re.M | re.S)
    match = pattern.search(text)
    assert match is not None, f"Missing section '## {heading}' in {CONFIG_DOC}"
    return match.group(1)


def _table_settings(section: str) -> set[str]:
    rows = re.findall(r"^\|\s*`([A-Z][A-Z0-9_]+)`\s*\|", section, re.M)
    duplicates = sorted({name for name in rows if rows.count(name) > 1})
    assert not duplicates, f"Duplicate setting rows in {CONFIG_DOC}: {duplicates}"
    return set(rows)


def test_configuration_doc_accounts_for_every_settings_field() -> None:
    """Every Settings field must be documented in the matching 02-configuration.md table."""
    doc = CONFIG_DOC.read_text(encoding="utf-8")
    read_section = _doc_section(doc, "Settings read by code")
    no_effect_section = _doc_section(doc, "Settings with no effect")

    documented_read = _table_settings(read_section)
    documented_no_effect = _table_settings(no_effect_section)
    declared = set(Settings.model_fields)
    unread = unread_settings()

    assert unread == KNOWN_UNREAD
    assert documented_read & documented_no_effect == set(), (
        "Settings must not appear in both read and no-effect tables: "
        f"{sorted(documented_read & documented_no_effect)}"
    )
    assert declared - (documented_read | documented_no_effect) == set(), (
        "Undocumented Settings fields in 02-configuration.md: "
        f"{sorted(declared - (documented_read | documented_no_effect))}"
    )
    assert (documented_read | documented_no_effect) - declared == set(), (
        "Removed Settings fields still listed in 02-configuration.md: "
        f"{sorted((documented_read | documented_no_effect) - declared)}"
    )
    assert documented_no_effect == unread, (
        "02-configuration.md 'Settings with no effect' drifted from unread_settings(): "
        f"extra={sorted(documented_no_effect - unread)}, "
        f"missing={sorted(unread - documented_no_effect)}"
    )


def test_unrelated_and_retired_env_vars_are_tolerated() -> None:
    loaded = Settings(
        _env_file=None,
        SECRET_KEY="x" * 32,
        TEMPORAL_HOST="legacy-temporal:7233",
        UNRELATED_OPERATIONAL_FLAG="ignored",
    )
    assert not hasattr(loaded, "TEMPORAL_HOST")
    assert not hasattr(loaded, "API_HOST")
    assert not hasattr(loaded, "JWT_ALGORITHM")
    assert not hasattr(loaded, "AGENTS_ENABLE_DYNAMIC_SPAWNING")


@pytest.mark.parametrize(
    "field_name",
    [
        "AGENTS_MAX_CONCURRENT",
        "AGENTS_MAX_SUPERVISORS",
        "AGENTS_DEFAULT_TIMEOUT",
        "AGENTS_MAX_RETRIES",
        "MODEL_ROUTER_HEALTH_CHECK_INTERVAL",
    ],
)
def test_wired_agent_and_router_settings_require_positive_values(
    field_name: str,
) -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, SECRET_KEY="x" * 32, **{field_name: 0})


def test_memory_informed_routing_fails_fast_when_enabled() -> None:
    enabled = Settings(
        _env_file=None,
        SECRET_KEY="x" * 32,
        MEMORY_INFORMED_ROUTING_ENABLED=True,
    )
    with pytest.raises(ValueError, match="MEMORY_INFORMED_ROUTING_ENABLED"):
        create_masr_router(enabled)


def test_example_env_files_have_valid_cors_json_and_no_removed_keys() -> None:
    allowed_non_settings_keys = {
        "DB_PASSWORD",
        "GEMINI_MODEL",
        "GRAFANA_PASSWORD",
        "JWT_PRIVATE_KEY_FILE",
        "JWT_PUBLIC_KEY_FILE",
        "REDIS_PASSWORD",
    }
    allowed_keys = set(Settings.model_fields) | allowed_non_settings_keys
    for name in (".env.example", ".env.production.example"):
        env_map: dict[str, str] = {}
        for raw_line in (REPO_ROOT / name).read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            env_map[key.strip()] = value.strip()
        unknown_keys = sorted(env_map.keys() - allowed_keys)
        assert not unknown_keys, (
            f"{name} advertises keys not in Settings or documented deployment "
            f"variables: {unknown_keys}"
        )
        cors = json.loads(env_map["CORS_ORIGINS"])
        assert isinstance(cors, list) and all(isinstance(item, str) for item in cors)


@pytest.mark.asyncio
async def test_agents_max_concurrent_enforces_concurrency_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started = asyncio.Event()
    release = asyncio.Event()

    class _BlockingAgent:
        async def execute(self, task: AgentTask) -> AgentResult:
            started.set()
            await release.wait()
            return AgentResult(
                task_id=task.id,
                status="success",
                output={"ok": True},
                confidence=0.9,
                execution_time=0.01,
            )

    monkeypatch.setattr(settings, "AGENTS_MAX_CONCURRENT", 1)
    service_one = AgentExecutionService()

    async def _fake_get_agent(_agent_type: AgentType) -> Any:
        return _BlockingAgent()

    monkeypatch.setattr(service_one, "_get_agent_instance", _fake_get_agent)

    req = AgentExecutionRequest(query="check concurrency cap")
    first = asyncio.create_task(
        service_one.execute_single_agent(AgentType.LITERATURE_REVIEW, req)
    )
    await started.wait()
    with pytest.raises(RuntimeError, match=r"Maximum concurrent executions \(1\)"):
        await service_one.execute_single_agent(AgentType.LITERATURE_REVIEW, req)
    release.set()
    assert (await first).status == "success"

    started.clear()
    release.clear()
    monkeypatch.setattr(settings, "AGENTS_MAX_CONCURRENT", 2)
    service_two = AgentExecutionService()
    monkeypatch.setattr(service_two, "_get_agent_instance", _fake_get_agent)

    first_two = asyncio.create_task(
        service_two.execute_single_agent(AgentType.LITERATURE_REVIEW, req)
    )
    second_two = asyncio.create_task(
        service_two.execute_single_agent(AgentType.LITERATURE_REVIEW, req)
    )
    await started.wait()
    release.set()
    results = await asyncio.gather(first_two, second_two)
    assert [r.status for r in results] == ["success", "success"]


@pytest.mark.asyncio
async def test_agents_default_timeout_bounds_single_agent_execution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _SlowAgent:
        def __init__(self, delay: float) -> None:
            self.delay = delay

        async def execute(self, task: AgentTask) -> AgentResult:
            await asyncio.sleep(self.delay)
            return AgentResult(
                task_id=task.id,
                status="success",
                output={"done": True},
                confidence=0.9,
                execution_time=self.delay,
            )

    req = AgentExecutionRequest(query="check default timeout")

    monkeypatch.setattr(settings, "AGENTS_DEFAULT_TIMEOUT", 0.05)
    tight_service = AgentExecutionService()

    async def _get_slow(_agent_type: AgentType) -> Any:
        return _SlowAgent(delay=0.25)

    monkeypatch.setattr(tight_service, "_get_agent_instance", _get_slow)
    timed_out = await tight_service.execute_single_agent(
        AgentType.LITERATURE_REVIEW, req
    )
    assert timed_out.status == "failed"
    assert any("0.05" in err for err in timed_out.errors)

    monkeypatch.setattr(settings, "AGENTS_DEFAULT_TIMEOUT", 2)
    generous_service = AgentExecutionService()

    async def _get_fast(_agent_type: AgentType) -> Any:
        return _SlowAgent(delay=0.02)

    monkeypatch.setattr(generous_service, "_get_agent_instance", _get_fast)
    succeeded = await generous_service.execute_single_agent(
        AgentType.LITERATURE_REVIEW, req
    )
    assert succeeded.status == "success"


@pytest.mark.asyncio
async def test_agents_default_timeout_flows_through_masr_and_supervisor_executor() -> (
    None
):
    tight_settings = Settings(
        _env_file=None, SECRET_KEY="x" * 32, AGENTS_DEFAULT_TIMEOUT=42
    )
    router = create_masr_router(tight_settings)
    complexity = ComplexityAnalysis(
        level=ComplexityLevel.COMPLEX,
        score=0.8,
        factors={},
        domains=["research"],
        subtask_count=3,
        uncertainty=0.5,
    )
    allocation = router._allocate_agents(complexity, CollaborationMode.HIERARCHICAL)
    assert allocation.timeout_seconds == 42

    closed = 0

    class _DummySupervisor(BaseSupervisor):
        def _register_worker_types(self) -> None:
            pass

        def _build_workflow_graph(self) -> None:
            pass

        async def _coordinate_workers(self, state: Any) -> Any:
            return state

        async def execute(self, task: AgentTask) -> AgentResult:
            await asyncio.sleep(0.25)
            return AgentResult(
                task_id=task.id,
                status="success",
                output={},
                confidence=1.0,
                execution_time=0.25,
            )

        async def validate_result(self, result: AgentResult) -> bool:
            return True

        async def close(self) -> None:
            nonlocal closed
            closed += 1

    pool = ResourcePool()
    executor = SupervisorExecutor(pool)
    cfg = SupervisorConfiguration(
        supervisor_type="research",
        domain="research",
        worker_allocation=[],
        quality_threshold=0.8,
        max_refinement_rounds=1,
        timeout_seconds=0.05,  # type: ignore[arg-type]
    )
    outcome = await executor.execute(
        _DummySupervisor,
        cfg,
        AgentTask(id="t-1", agent_type="research", input_data={"query": "q"}),
    )
    assert outcome.status is SupervisorExecutionStatus.FAILED
    assert any("timed out" in err.lower() and "0.05" in err for err in outcome.errors)
    assert closed == 1


@pytest.mark.asyncio
async def test_agents_max_supervisors_bounds_pool_and_orchestration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _PoolableSupervisor:
        supervisor_type = "research"

        def __init__(self) -> None:
            self.closed = False

        async def close(self) -> None:
            self.closed = True

    monkeypatch.setattr(settings, "AGENTS_MAX_SUPERVISORS", 1)
    pool_one = ResourcePool()
    s1, s2 = _PoolableSupervisor(), _PoolableSupervisor()
    await pool_one.return_supervisor(s1)  # type: ignore[arg-type]
    await pool_one.return_supervisor(s2)  # type: ignore[arg-type]
    assert pool_one.pool_stats["evicted"] == 1
    assert s1.closed is False
    assert s2.closed is True

    monkeypatch.setattr(settings, "AGENTS_MAX_SUPERVISORS", 2)
    pool_two = ResourcePool()
    s3, s4 = _PoolableSupervisor(), _PoolableSupervisor()
    await pool_two.return_supervisor(s3)  # type: ignore[arg-type]
    await pool_two.return_supervisor(s4)  # type: ignore[arg-type]
    assert pool_two.pool_stats["evicted"] == 0
    assert s3.closed is False
    assert s4.closed is False

    monkeypatch.setattr(settings, "AGENTS_MAX_SUPERVISORS", 1)
    coord = SupervisorCoordinationService()
    with pytest.raises(ValueError, match="maximum allowed is 1"):
        await coord.orchestrate_multi_supervisor(
            MultiSupervisorOrchestrationRequest(
                query="cross-domain check",
                supervisor_types=[SupervisorType.RESEARCH, SupervisorType.CONTENT],
            )
        )


@pytest.mark.asyncio
async def test_agents_max_retries_controls_base_agent_retry_attempts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FlakyAgent(BaseAgent):
        def __init__(self, fail_before_success: int) -> None:
            super().__init__()
            self.fail_before_success = fail_before_success
            self.attempts = 0

        async def execute(self, task: AgentTask) -> AgentResult:
            self.attempts += 1
            if self.attempts <= self.fail_before_success:
                raise ConnectionError("transient failure")
            return AgentResult(
                task_id=task.id,
                status="success",
                output={"attempts": self.attempts},
                confidence=1.0,
                execution_time=0.01,
            )

        async def validate_result(self, result: AgentResult) -> bool:
            return True

    task = AgentTask(id="retry-1", agent_type="flaky", input_data={})

    monkeypatch.setattr(settings, "AGENTS_MAX_RETRIES", 1)
    agent_one = _FlakyAgent(fail_before_success=1)
    with pytest.raises(RetryError):
        await agent_one.execute_with_retry(task)
    assert agent_one.attempts == 1

    monkeypatch.setattr(settings, "AGENTS_MAX_RETRIES", 2)
    agent_two = _FlakyAgent(fail_before_success=1)
    result = await agent_two.execute_with_retry(task)
    assert result.status == "success"
    assert agent_two.attempts == 2


@pytest.mark.asyncio
async def test_agents_max_retries_retries_timeouts_and_propagates_cancellation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _TimeoutAgent(BaseAgent):
        def __init__(self) -> None:
            super().__init__()
            self.calls = 0

        async def execute(self, task: AgentTask) -> AgentResult:
            self.calls += 1
            await asyncio.sleep(0.2)
            return AgentResult(
                task_id=task.id,
                status="success",
                output={},
                confidence=1.0,
                execution_time=0.2,
            )

        async def validate_result(self, result: AgentResult) -> bool:
            return True

    class _CancellingAgent(BaseAgent):
        def __init__(self) -> None:
            super().__init__()
            self.calls = 0

        async def execute(self, task: AgentTask) -> AgentResult:
            self.calls += 1
            raise asyncio.CancelledError

        async def validate_result(self, result: AgentResult) -> bool:
            return True

    monkeypatch.setattr(settings, "AGENTS_MAX_RETRIES", 3)

    timeout_agent = _TimeoutAgent()
    timed_out = await timeout_agent.execute_with_retry(
        AgentTask(
            id="timeout-retry-1",
            agent_type="timeout",
            input_data={},
            timeout=0.02,  # type: ignore[arg-type]
        )
    )
    assert timeout_agent.calls == 3
    assert timed_out.status == "timeout"
    assert timeout_agent.get_state().status == "idle"

    cancelling_agent = _CancellingAgent()
    with pytest.raises(asyncio.CancelledError):
        await cancelling_agent.execute_with_retry(
            AgentTask(id="cancel-1", agent_type="cancel", input_data={})
        )
    assert cancelling_agent.calls == 1
    assert cancelling_agent.get_state().status == "idle"


def test_model_router_health_check_interval_controls_outage_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _StubProvider(BaseProvider):
        def _get_provider_name(self) -> str:
            return "stub"

        async def generate(
            self, request: ModelRequest, model_name: str | None = None
        ) -> ModelResponse:
            return ModelResponse(
                request_id=request.request_id, provider="stub", content="ok"
            )

        async def generate_stream(
            self, request: ModelRequest, model_name: str | None = None
        ) -> Any:
            yield "ok"

        async def health_check(self) -> ProviderHealthStatus:
            return ProviderHealthStatus(provider_name="stub", healthy=True)

        def estimate_cost(self, request: ModelRequest, model_name: str) -> float:
            return 0.0

        def get_model_info(self, model_name: str) -> dict[str, Any]:
            return {}

    monkeypatch.setattr(settings, "MODEL_ROUTER_HEALTH_CHECK_INTERVAL", 60)
    router_long = ModelRouter({"providers": {}})
    router_long.registry.providers["stub"] = _StubProvider({})
    router_long.registry.health_status["stub"] = ProviderHealthStatus(
        provider_name="stub", healthy=False
    )
    router_long.registry.last_health_check["stub"] = datetime.now() - timedelta(
        seconds=10
    )
    assert router_long._is_observed_unhealthy("stub") is True

    monkeypatch.setattr(settings, "MODEL_ROUTER_HEALTH_CHECK_INTERVAL", 5)
    router_short = ModelRouter({"providers": {}})
    router_short.registry.providers["stub"] = _StubProvider({})
    router_short.registry.health_status["stub"] = ProviderHealthStatus(
        provider_name="stub", healthy=False
    )
    router_short.registry.last_health_check["stub"] = datetime.now() - timedelta(
        seconds=10
    )
    assert router_short._is_observed_unhealthy("stub") is False
    assert router_short.health_check_interval == 5


def test_tool_boundary_replay_hmac_previous_keys_empty_env_does_not_raise_settings_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Empty TOOL_BOUNDARY_REPLAY_HMAC_PREVIOUS_KEYS= in the process env must normalize to [] without SettingsError."""

    key_with_trailing_space = "r" * 31 + " "

    with monkeypatch.context() as mp:
        mp.setenv("SECRET_KEY", "s" * 32)
        mp.setenv("TOOL_BOUNDARY_REPLAY_HMAC_KEY", "")
        mp.setenv("TOOL_BOUNDARY_REPLAY_HMAC_PREVIOUS_KEYS", "")
        loaded = Settings(_env_file=None)
        assert loaded.TOOL_BOUNDARY_REPLAY_HMAC_KEY is None
        assert loaded.TOOL_BOUNDARY_REPLAY_HMAC_PREVIOUS_KEYS == []

    with monkeypatch.context() as mp:
        mp.setenv("SECRET_KEY", "s" * 32)
        mp.setenv("TOOL_BOUNDARY_REPLAY_HMAC_KEY", key_with_trailing_space)
        mp.setenv(
            "TOOL_BOUNDARY_REPLAY_HMAC_PREVIOUS_KEYS",
            json.dumps([key_with_trailing_space]),
        )
        loaded_populated = Settings(_env_file=None)
        assert key_with_trailing_space == loaded_populated.TOOL_BOUNDARY_REPLAY_HMAC_KEY
        assert [
            key_with_trailing_space
        ] == loaded_populated.TOOL_BOUNDARY_REPLAY_HMAC_PREVIOUS_KEYS

    for bad_value in ("not-json", "   ", '{"k": "v"}', json.dumps(["short"])):
        with monkeypatch.context() as mp:
            mp.setenv("SECRET_KEY", "s" * 32)
            mp.setenv("TOOL_BOUNDARY_REPLAY_HMAC_PREVIOUS_KEYS", bad_value)
            with pytest.raises((ValidationError, TypeError)):
                Settings(_env_file=None)


def test_replay_hmac_retirement_docs_require_full_cutover_without_rolling_overlap() -> (
    None
):
    """Retirement guidance must forbid rolling overlap with any worker still listing the outgoing key."""

    doc = CONFIG_DOC.read_text(encoding="utf-8")
    row_match = re.search(
        r"^\|\s*`TOOL_BOUNDARY_REPLAY_HMAC_PREVIOUS_KEYS`\s*\|.*$", doc, re.M
    )
    assert row_match is not None
    row = row_match.group(0).lower()

    assert "verify zero `a`-only workers remain" not in row
    for required_phrase in (
        "stop new admissions",
        "drain",
        "stop every worker still listing the outgoing key",
        "start workers without",
        "no rolling overlap",
    ):
        assert required_phrase in row, f"Missing {required_phrase!r} in config doc row"

    env_example = (REPO_ROOT / ".env.example").read_text(encoding="utf-8").lower()
    for required_phrase in (
        "stop new admissions",
        "drain",
        "stop every worker still listing the outgoing key",
        "start workers without",
        "no rolling overlap",
    ):
        assert required_phrase in env_example, (
            f"Missing {required_phrase!r} in .env.example"
        )
