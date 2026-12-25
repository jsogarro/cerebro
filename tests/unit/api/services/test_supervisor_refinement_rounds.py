"""Tests for honest supervisor refinement_rounds (counted as completed_passes)."""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import AsyncMock, MagicMock, Mock

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from src.agents.communication.consensus_builder import ConsensusScore
from src.agents.communication.talkhier_message import (
    MessageType,
    TalkHierContent,
    TalkHierMessage,
)
from src.agents.models import AgentResult, AgentTask
from src.agents.supervisors.analytics_supervisor import AnalyticsSupervisor
from src.agents.supervisors.content_supervisor import ContentSupervisor
from src.agents.supervisors.finance_supervisor import FinanceSupervisor
from src.agents.supervisors.research_supervisor import ResearchSupervisor
from src.ai_brain.integration.masr_supervisor_bridge import (
    MASRSupervisorBridge,
    SupervisorConfiguration,
)
from src.api.services.real_supervisor_executor import RealSupervisorExecutor
from src.api.services.supervisor_coordination_service import (
    SupervisorCoordinationService,
)
from src.auth.models import TokenPayload
from src.middleware.auth_middleware import get_jwt_service
from src.models.db.session import get_session


class _StubJWT:
    async def validate_token(self, token: str) -> TokenPayload:
        now = datetime.now(UTC)
        return TokenPayload(
            sub="user-n16",
            email="n16@example.com",
            roles=["researcher"],
            permissions=["read:projects"],
            organization_id="org-n16",
            jti="jti-n16-rr",
            iat=now,
            exp=now + timedelta(minutes=5),
        )


def _wire_stub_research_supervisor(
    supervisor: ResearchSupervisor,
    consensus_scores: list[tuple[float, float]],
) -> list[int]:
    """Attach stub workers and deterministic consensus scores to a real ResearchSupervisor."""
    pass_counter: list[int] = []

    for worker_type in supervisor.worker_definitions:
        supervisor.active_workers[worker_type] = MagicMock()

    async def fake_send_verified(
        worker_type: str,
        message_type: MessageType,
        content: TalkHierContent | str,
        context: dict[str, Any] | None = None,
    ) -> TalkHierMessage:
        del message_type, content, context
        if worker_type == "literature_review":
            pass_counter.append(1)
        return TalkHierMessage(
            from_agent=worker_type,
            to_agent=supervisor.get_agent_type(),
            message_type=MessageType.WORKER_REPORT,
            content=TalkHierContent(
                content=f"{worker_type} output", confidence_score=0.9
            ),
        )

    supervisor._send_worker_verified = AsyncMock(side_effect=fake_send_verified)  # type: ignore[method-assign]
    supervisor.execution_coordinator.send_talkhier_message = (
        supervisor._send_worker_verified
    )
    supervisor.quality_validator._run_verification_via_supervisor = AsyncMock(  # type: ignore[method-assign]
        return_value={"verdict": "pass", "report": "ok"}
    )

    score_iter = iter(consensus_scores)
    last_pair = consensus_scores[-1]

    async def fake_consensus(_messages: list[TalkHierMessage]) -> ConsensusScore:
        overall, quality = next(score_iter, last_pair)
        return ConsensusScore(
            overall_score=overall,
            evidence_quality=quality,
        )

    supervisor.communication_protocol.consensus_builder.evaluate_consensus = AsyncMock(  # type: ignore[method-assign]
        side_effect=fake_consensus
    )
    return pass_counter


def _wire_stub_single_pass_supervisor(
    supervisor: Any, quality_score: float = 0.2
) -> None:
    """Attach stub workers to Content/Analytics/Finance supervisor with no network."""
    for worker_type in supervisor.worker_definitions:
        supervisor.active_workers[worker_type] = MagicMock()

    async def fake_send_verified(
        worker_type: str,
        message_type: MessageType,
        content: TalkHierContent | str,
        context: dict[str, Any] | None = None,
    ) -> TalkHierMessage:
        del message_type, content, context
        return TalkHierMessage(
            from_agent=worker_type,
            to_agent=supervisor.get_agent_type(),
            message_type=MessageType.WORKER_REPORT,
            content=TalkHierContent(
                content=f"{worker_type} output", confidence_score=quality_score
            ),
        )

    supervisor._send_worker_verified = AsyncMock(side_effect=fake_send_verified)  # type: ignore[method-assign]
    supervisor._run_verification = AsyncMock(  # type: ignore[method-assign]
        return_value={"verdict": "pass", "report": "ok"}
    )


@contextmanager
def _http_client_with_executor(real_executor: Any) -> Iterator[TestClient]:
    from src.api.main import app

    service = SupervisorCoordinationService()
    service._real_executor = real_executor
    missing = object()
    previous = getattr(app.state, "supervisor_coordination_service", missing)
    app.state.supervisor_coordination_service = service

    async def _session() -> AsyncIterator[Mock]:
        yield Mock(sync_session=Session())

    app.dependency_overrides[get_jwt_service] = _StubJWT
    app.dependency_overrides[get_session] = _session
    client = TestClient(app, headers={"Authorization": "Bearer n16"})
    try:
        yield client
    finally:
        client.close()
        app.dependency_overrides.pop(get_jwt_service, None)
        app.dependency_overrides.pop(get_session, None)
        if previous is missing:
            del app.state.supervisor_coordination_service
        else:
            app.state.supervisor_coordination_service = previous


@pytest.mark.asyncio
async def test_research_single_pass_producer_exports_completed_passes_1() -> None:
    """Step 6: real research graph reaching consensus on pass 1 exports completed_passes=1."""
    supervisor = ResearchSupervisor(
        gemini_service=None,
        config={"quality_threshold": 0.8, "max_refinement_rounds": 2},
    )
    passes = _wire_stub_research_supervisor(supervisor, [(0.92, 0.92)])

    result = await supervisor.execute(
        AgentTask(id="t-1pass", agent_type="research", input_data={"query": "test"})
    )

    assert len(passes) == 1
    assert result.output["supervision_quality"]["completed_passes"] == 1
    assert result.metadata["completed_passes"] == 1
    # Cursor stays unchanged (starts at 1, incremented after pass 1 -> 2).
    assert result.output["supervision_quality"]["refinement_rounds"] == 2


def test_research_two_passes_http_response_reports_refinement_rounds_2() -> None:
    """Step 7: two passes with final quality 0.95 report refinement_rounds=2 via HTTP."""
    bridge = MASRSupervisorBridge(config={})

    class _TwoPassResearchSupervisor(ResearchSupervisor):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.gemini_service = None
            _wire_stub_research_supervisor(self, [(0.50, 0.50), (0.95, 0.95)])

    executor = RealSupervisorExecutor(
        supervisor_registry={"research": _TwoPassResearchSupervisor},
        masr_bridge=bridge,
    )

    with _http_client_with_executor(executor) as client:
        response = client.post(
            "/api/v1/supervisors/research/execute",
            json={
                "query": "Evaluate iterative consensus",
                "supervision_strategy": "iterative",
                "quality_threshold": 0.85,
            },
        )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["status"] == "completed"
    assert body["quality_score"] == pytest.approx(0.95)
    assert body["refinement_rounds"] == 2


def test_single_pass_content_supervisor_under_iterative_with_low_quality_reports_1() -> (
    None
):
    """Step 8: ContentSupervisor under iterative strategy with quality 0.2 reports 1."""
    bridge = MASRSupervisorBridge(config={})

    class _LowQualityContentSupervisor(ContentSupervisor):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.gemini_service = None
            _wire_stub_single_pass_supervisor(self, quality_score=0.2)

        async def _evaluate_quality_phase(
            self, langgraph_state: dict[str, Any]
        ) -> dict[str, Any]:
            langgraph_state = await super()._evaluate_quality_phase(langgraph_state)
            state = langgraph_state["supervision_state"]
            state.quality_score = 0.2
            state.consensus_score = 0.2
            return langgraph_state

    executor = RealSupervisorExecutor(
        supervisor_registry={"content": _LowQualityContentSupervisor},
        masr_bridge=bridge,
    )

    with _http_client_with_executor(executor) as client:
        response = client.post(
            "/api/v1/supervisors/content/execute",
            json={
                "query": "Write a brief summary",
                "supervision_strategy": "iterative",
                "quality_threshold": 0.8,
            },
        )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["status"] == "completed"
    assert body["quality_score"] == pytest.approx(0.2)
    assert body["refinement_rounds"] == 1


@pytest.mark.asyncio
async def test_analytics_and_finance_supervisors_export_completed_passes_1() -> None:
    """Producer check for analytics and finance single-pass supervisors."""
    analytics = AnalyticsSupervisor(gemini_service=None)
    _wire_stub_single_pass_supervisor(analytics)
    analytics_res = await analytics.execute(
        AgentTask(id="t-ana", agent_type="analytics", input_data={"query": "analyze"})
    )
    assert analytics_res.output["supervision_quality"]["completed_passes"] == 1
    assert analytics_res.metadata["completed_passes"] == 1

    finance = FinanceSupervisor(gemini_service=None)
    _wire_stub_single_pass_supervisor(finance)
    finance_res = await finance.execute(
        AgentTask(id="t-fin", agent_type="finance", input_data={"query": "value"})
    )
    assert finance_res.output["supervision_quality"]["completed_passes"] == 1
    assert finance_res.metadata["completed_passes"] == 1


def test_failed_execution_reports_refinement_rounds_null() -> None:
    """Step 9: failed execution reports refinement_rounds=None even if a pass completed."""

    class _FailingExecutor:
        async def execute_with_workers(
            self, *args: Any, **kwargs: Any
        ) -> dict[str, Any]:
            return {
                "status": "failed",
                "error": "supervisor failed",
                "_execution_metadata": {"completed_passes": 1, "refinement_rounds": 1},
            }

    with _http_client_with_executor(_FailingExecutor()) as client:
        response = client.post(
            "/api/v1/supervisors/research/execute",
            json={
                "query": "Failing run",
                "supervision_strategy": "iterative",
            },
        )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["status"] == "failed"
    assert body["refinement_rounds"] is None


def test_supervisor_exception_through_real_executor_returns_failed_and_null_rounds() -> (
    None
):
    """Supervisor exception caught by handle_error propagates as status=failed, refinement_rounds=null."""
    bridge = MASRSupervisorBridge(config={})

    class _ExplodingResearchSupervisor(ResearchSupervisor):
        async def _execute_supervision_workflow(
            self, state: Any, task: AgentTask
        ) -> Any:
            raise RuntimeError("workflow exploded")

    executor = RealSupervisorExecutor(
        supervisor_registry={"research": _ExplodingResearchSupervisor},
        masr_bridge=bridge,
    )

    with _http_client_with_executor(executor) as client:
        response = client.post(
            "/api/v1/supervisors/research/execute",
            json={
                "query": "Trigger supervisor exception",
                "supervision_strategy": "iterative",
            },
        )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["status"] == "failed"
    assert body["refinement_rounds"] is None
    assert body["result"] is None
    assert "workflow exploded" in body["metadata"].get("error", "")


@pytest.mark.asyncio
async def test_bridge_defaults_missing_completed_passes_to_none_not_zero() -> None:
    """Step 9 (bridge): missing completed_passes yields None, never 0."""
    bridge = MASRSupervisorBridge(config={})

    class _NoCountSupervisor(ContentSupervisor):
        async def execute(self, task: AgentTask) -> AgentResult:
            return AgentResult(
                task_id=task.id,
                status="completed",
                output={"supervision_quality": {"final_consensus_score": 0.9}},
                confidence=0.9,
                execution_time=0.01,
            )

    config = SupervisorConfiguration(
        supervisor_type="content",
        domain="content",
        worker_allocation=[],
        quality_threshold=0.8,
        max_refinement_rounds=1,
        timeout_seconds=30,
    )
    exec_result = await bridge.executor.execute(
        _NoCountSupervisor,
        config,
        AgentTask(id="t-missing", agent_type="content", input_data={"query": "q"}),
    )
    assert exec_result.completed_passes is None
    assert exec_result.refinement_rounds is None


@pytest.mark.asyncio
async def test_research_loop_bound_remains_max_refinement_rounds() -> None:
    """Step 10: with max_refinement_rounds=2 and consensus always below threshold, 2 passes run."""
    supervisor = ResearchSupervisor(
        gemini_service=None,
        config={"quality_threshold": 0.9, "max_refinement_rounds": 2},
    )
    passes = _wire_stub_research_supervisor(
        supervisor, [(0.3, 0.3), (0.4, 0.4), (0.5, 0.5)]
    )

    result = await supervisor.execute(
        AgentTask(id="t-bound", agent_type="research", input_data={"query": "bound"})
    )

    assert len(passes) == 2
    assert result.output["supervision_quality"]["completed_passes"] == 2
    assert result.output["supervision_quality"]["refinement_rounds"] == 3


@pytest.mark.asyncio
async def test_supervisors_with_all_workers_returning_none_report_zero_completed_passes() -> (
    None
):
    """A pass with zero worker reports must not increment completed_passes."""
    research = ResearchSupervisor(
        gemini_service=None,
        config={"quality_threshold": 0.8, "max_refinement_rounds": 2},
    )
    for worker_type in research.worker_definitions:
        research.active_workers[worker_type] = MagicMock()
    research._send_worker_verified = AsyncMock(return_value=None)  # type: ignore[method-assign]
    research.execution_coordinator.send_talkhier_message = (
        research._send_worker_verified
    )
    research.quality_validator._run_verification_via_supervisor = AsyncMock(  # type: ignore[method-assign]
        return_value={"verdict": "pass", "report": "ok"}
    )
    research_res = await research.execute(
        AgentTask(id="t-res-none", agent_type="research", input_data={"query": "q"})
    )
    assert research_res.output["supervision_quality"]["completed_passes"] == 0
    assert research_res.metadata["completed_passes"] == 0

    for supervisor_cls, agent_type in (
        (ContentSupervisor, "content"),
        (AnalyticsSupervisor, "analytics"),
        (FinanceSupervisor, "finance"),
    ):
        sup = supervisor_cls(gemini_service=None)
        for worker_type in sup.worker_definitions:
            sup.active_workers[worker_type] = MagicMock()
        sup._send_worker_verified = AsyncMock(return_value=None)  # type: ignore[method-assign]
        sup._run_verification = AsyncMock(  # type: ignore[method-assign]
            return_value={"verdict": "pass", "report": "ok"}
        )
        res = await sup.execute(
            AgentTask(
                id=f"t-{agent_type}-none",
                agent_type=agent_type,
                input_data={"query": "q"},
            )
        )
        assert res.output["supervision_quality"]["completed_passes"] == 0, agent_type
        assert res.metadata["completed_passes"] == 0, agent_type


@pytest.mark.asyncio
async def test_research_second_pass_with_zero_worker_reports_does_not_increment() -> (
    None
):
    """When pass 1 succeeds (below threshold) and pass 2 yields no worker reports, completed_passes stays 1."""
    research = ResearchSupervisor(
        gemini_service=None,
        config={"quality_threshold": 0.9, "max_refinement_rounds": 2},
    )
    for worker_type in research.worker_definitions:
        research.active_workers[worker_type] = MagicMock()

    lit_calls = 0

    async def send_pass1_only(
        worker_type: str,
        message_type: MessageType,
        content: TalkHierContent | str,
        context: dict[str, Any] | None = None,
    ) -> TalkHierMessage | None:
        nonlocal lit_calls
        del message_type, content, context
        if worker_type == "literature_review":
            lit_calls += 1
        if lit_calls >= 2:
            return None
        return TalkHierMessage(
            from_agent=worker_type,
            to_agent=research.get_agent_type(),
            message_type=MessageType.WORKER_REPORT,
            content=TalkHierContent(content=f"{worker_type} p1", confidence_score=0.5),
        )

    research._send_worker_verified = AsyncMock(side_effect=send_pass1_only)  # type: ignore[method-assign]
    research.execution_coordinator.send_talkhier_message = (
        research._send_worker_verified
    )
    research.quality_validator._run_verification_via_supervisor = AsyncMock(  # type: ignore[method-assign]
        return_value={"verdict": "pass", "report": "ok"}
    )
    research.communication_protocol.consensus_builder.evaluate_consensus = AsyncMock(  # type: ignore[method-assign]
        return_value=ConsensusScore(overall_score=0.5, evidence_quality=0.5)
    )

    res = await research.execute(
        AgentTask(id="t-res-p2-none", agent_type="research", input_data={"query": "q"})
    )
    assert lit_calls == 2
    assert res.output["supervision_quality"]["completed_passes"] == 1
    assert res.metadata["completed_passes"] == 1
    assert res.output["supervision_quality"]["refinement_rounds"] == 3


def test_cursor_only_execution_metadata_without_completed_passes_returns_null() -> None:
    """Missing completed_passes must not fall back to the legacy refinement_rounds cursor."""

    class _CursorOnlyExecutor:
        async def execute_with_workers(
            self, *args: Any, **kwargs: Any
        ) -> dict[str, Any]:
            return {
                "supervision_type": "research",
                "_execution_metadata": {
                    "quality_score": 0.9,
                    "refinement_rounds": 2,
                },
            }

    with _http_client_with_executor(_CursorOnlyExecutor()) as client:
        response = client.post(
            "/api/v1/supervisors/research/execute",
            json={
                "query": "Legacy cursor only metadata",
                "supervision_strategy": "iterative",
            },
        )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["status"] == "completed"
    assert body["refinement_rounds"] is None
