"""Regression tests for supervisor-path wiring and background propagation."""

from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.agents.communication.communication_protocol import CommunicationProtocol
from src.agents.communication.talkhier_message import (
    MessageType,
    TalkHierContent,
    TalkHierMessage,
)
from src.agents.finance_agents import ValuationAgent
from src.agents.models import AgentTask
from src.agents.supervisors.base_supervisor import (
    BaseSupervisor,
    SupervisionMode,
    SupervisionState,
)
from src.agents.supervisors.content_supervisor import ContentSupervisor
from src.agents.supervisors.research_supervisor import ResearchSupervisor
from src.core.config import settings


@pytest.mark.asyncio
async def test_background_from_talkhier_reaches_worker_llm_prompt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TalkHier background must reach the rendered LLM prompt of a real worker."""
    monkeypatch.setattr(settings, "MULTI_PROVIDER_ROUTING_ENABLED", False)
    captured_prompts: list[str] = []

    class _RecordingGemini:
        async def generate_content(self, prompt: str) -> str:
            captured_prompts.append(prompt)
            return "Valuation summary based on provided context."

    worker = ValuationAgent(gemini_service=_RecordingGemini())
    sentinel = "BACKGROUND-PROMPT-SENTINEL-42c9"
    message = TalkHierMessage(
        from_agent="finance_supervisor",
        to_agent="valuation",
        message_type=MessageType.SUPERVISOR_ASSIGNMENT,
        content=TalkHierContent(
            content="Value ACME Corp using provided figures",
            background=sentinel,
        ),
        conversation_id="conv-bg-1",
    )

    await CommunicationProtocol()._send_message_to_agent(worker, message)

    assert len(captured_prompts) == 1
    assert sentinel in captured_prompts[0]


@pytest.mark.asyncio
async def test_content_supervisor_executes_content_planning_and_passes_plan_to_drafting() -> (
    None
):
    supervisor = ContentSupervisor(gemini_service=MagicMock())
    supervisor.active_workers = {
        "content_planning": MagicMock(),
        "drafting": MagicMock(),
    }
    sent_calls: list[tuple[str, TalkHierContent]] = []

    async def fake_send_verified(
        worker_type: str,
        message_type: MessageType,
        content: TalkHierContent | str,
        context: dict[str, Any] | None = None,
    ) -> TalkHierMessage:
        assert isinstance(content, TalkHierContent)
        sent_calls.append((worker_type, content))
        reply = (
            "PLAN-OUTLINE-SENTINEL: 1. Intro 2. Body"
            if worker_type == "content_planning"
            else "Drafted article body."
        )
        return TalkHierMessage(
            from_agent=worker_type,
            to_agent="content_supervisor",
            message_type=MessageType.WORKER_REPORT,
            content=TalkHierContent(content=reply),
        )

    supervisor._send_worker_verified = fake_send_verified  # type: ignore[method-assign]

    state = SupervisionState(
        task_id="t-content",
        original_query="Write an article about observability",
        domain="content",
    )
    task = AgentTask(
        id="t-content",
        agent_type="content",
        input_data={"query": "Write an article about observability"},
    )
    lg_state: dict[str, Any] = {"supervision_state": state, "original_task": task}

    lg_state = await supervisor._plan_content_phase(lg_state)
    lg_state = await supervisor._coordinate_drafting_phase(lg_state)

    assert [worker for worker, _ in sent_calls] == ["content_planning", "drafting"]
    assert "content_planning" in state.worker_results
    assert "PLAN-OUTLINE-SENTINEL" in sent_calls[1][1].background


class _MinimalSupervisor(BaseSupervisor):
    def _register_worker_types(self) -> None:
        pass

    def _build_workflow_graph(self) -> None:
        from langgraph.graph import END, StateGraph

        graph: StateGraph[Any, Any, Any, Any] = StateGraph(dict)

        async def dispatch_node(lg_state: dict[str, Any]) -> dict[str, Any]:
            state = lg_state["supervision_state"]
            resp = await self.send_talkhier_message(
                "worker_a",
                MessageType.SUPERVISOR_ASSIGNMENT,
                TalkHierContent(content="Analyze the target"),
            )
            if resp:
                state.worker_results["worker_a"] = resp.talkhier_content
            return lg_state

        graph.add_node("dispatch", dispatch_node)
        graph.set_entry_point("dispatch")
        graph.add_edge("dispatch", END)
        self.workflow_graph = graph.compile()  # type: ignore[assignment]

    async def _coordinate_workers(self, state, task):  # type: ignore[no-untyped-def]
        return state


@pytest.mark.asyncio
async def test_constraint_registry_is_retained_request_locally_and_injected() -> None:
    supervisor = _MinimalSupervisor(supervisor_type="test", domain="research")
    supervisor.active_workers = {"worker_a": MagicMock()}
    observed_messages: list[TalkHierMessage] = []

    async def fake_send(_worker: Any, message: TalkHierMessage) -> TalkHierMessage:
        observed_messages.append(message)
        return TalkHierMessage(
            from_agent="worker_a",
            to_agent="test_supervisor",
            message_type=MessageType.WORKER_REPORT,
            content=TalkHierContent(content="done", confidence_score=0.9),
        )

    supervisor.communication_protocol._send_message_to_agent = AsyncMock(  # type: ignore[method-assign]
        side_effect=fake_send
    )

    cfg = MagicMock()
    cfg.ENABLE_CONSTRAINT_PINNING = True
    cfg.CONSTRAINT_TYPES = ["routing", "format"]

    with patch("src.core.config.get_settings", return_value=cfg):
        task = AgentTask(
            id="t-constraints",
            agent_type="test",
            input_data={
                "query": "Analyze markets. routing strategy: quality_focused. format: JSON."
            },
        )
        await supervisor.execute(task)

    assert not hasattr(supervisor, "constraint_registry")
    assert len(observed_messages) == 1
    sent_text = observed_messages[0].talkhier_content.content
    assert "[PINNED CONSTRAINTS]" in sent_text
    assert "quality_focused" in sent_text


@pytest.mark.asyncio
async def test_broadcast_to_workers_delegates_to_execute_workers_parallel() -> None:
    supervisor = _MinimalSupervisor(supervisor_type="test", domain="research")
    supervisor.active_workers = {"w1": MagicMock(), "w2": MagicMock()}
    reply_1 = TalkHierMessage(
        from_agent="w1",
        to_agent="test_supervisor",
        message_type=MessageType.WORKER_REPORT,
        content=TalkHierContent(content="r1"),
    )
    reply_2 = TalkHierMessage(
        from_agent="w2",
        to_agent="test_supervisor",
        message_type=MessageType.WORKER_REPORT,
        content=TalkHierContent(content="r2"),
    )

    with patch.object(
        supervisor,
        "execute_workers_parallel",
        new=AsyncMock(return_value={"w1": reply_1, "w2": reply_2}),
    ) as spy:
        responses = await supervisor.broadcast_to_workers(
            MessageType.REFINEMENT_REQUEST,
            TalkHierContent(content="refine"),
            worker_subset=["w1", "w2"],
            supervision_mode=SupervisionMode.PARALLEL,
        )

    spy.assert_awaited_once()
    assert responses == [reply_1, reply_2]


def test_research_supervisor_refinement_guard_continues_when_below_threshold_then_stops() -> (
    None
):
    supervisor = ResearchSupervisor(
        gemini_service=MagicMock(),
        config={"quality_threshold": 0.85, "max_refinement_rounds": 2},
    )
    # SupervisionState starts at refinement_round=1 and evaluate_consensus increments to 2.
    state = SupervisionState(
        task_id="t-ref",
        original_query="q",
        domain="research",
        refinement_round=2,
        consensus_score=0.60,
    )
    assert (
        supervisor._should_continue_refinement({"supervision_state": state})
        == "continue"
    )

    # Once the second round finishes (refinement_round=3 > max_refinement_rounds=2), stop.
    state.refinement_round = 3
    assert (
        supervisor._should_continue_refinement({"supervision_state": state})
        == "complete"
    )


@pytest.mark.asyncio
async def test_constraint_registry_contextvar_is_isolated_across_concurrent_and_nested_calls() -> (
    None
):
    from src.agents.supervisors.base_supervisor import _ACTIVE_CONSTRAINT_REGISTRY

    supervisor = _MinimalSupervisor(supervisor_type="test", domain="research")
    supervisor.active_workers = {"worker_a": MagicMock()}
    sent_by_query: dict[str, str] = {}
    entered_pinned = asyncio.Event()
    release_pinned = asyncio.Event()

    async def fake_send(_worker: Any, message: TalkHierMessage) -> TalkHierMessage:
        text = message.talkhier_content.content
        if "[PINNED CONSTRAINTS]" in text:
            sent_by_query["pinned"] = text
            entered_pinned.set()
            await release_pinned.wait()
        else:
            sent_by_query["unpinned"] = text
        return TalkHierMessage(
            from_agent="worker_a",
            to_agent="test_supervisor",
            message_type=MessageType.WORKER_REPORT,
            content=TalkHierContent(content="done", confidence_score=0.9),
        )

    supervisor.communication_protocol._send_message_to_agent = AsyncMock(  # type: ignore[method-assign]
        side_effect=fake_send
    )

    pinned_cfg = MagicMock(
        ENABLE_CONSTRAINT_PINNING=True, CONSTRAINT_TYPES=["routing", "format"]
    )
    unpinned_cfg = MagicMock(ENABLE_CONSTRAINT_PINNING=False, CONSTRAINT_TYPES=[])

    async def run_pinned() -> None:
        with patch("src.core.config.get_settings", return_value=pinned_cfg):
            await supervisor.execute(
                AgentTask(
                    id="t-pinned",
                    agent_type="test",
                    input_data={
                        "query": "Analyze markets. routing strategy: quality_focused."
                    },
                )
            )

    async def run_unpinned() -> None:
        await entered_pinned.wait()
        with patch("src.core.config.get_settings", return_value=unpinned_cfg):
            await supervisor.execute(
                AgentTask(
                    id="t-unpinned",
                    agent_type="test",
                    input_data={"query": "Simple question"},
                )
            )
        release_pinned.set()

    await asyncio.gather(run_pinned(), run_unpinned())

    assert "[PINNED CONSTRAINTS]" in sent_by_query["pinned"]
    assert "[PINNED CONSTRAINTS]" not in sent_by_query["unpinned"]
    assert _ACTIVE_CONSTRAINT_REGISTRY.get() is None
